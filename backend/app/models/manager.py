import hashlib
import json
import logging
import os
import shutil
import sqlite3
import struct
import threading
from dataclasses import replace
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, NoReturn
from uuid import uuid4

logger = logging.getLogger(__name__)

_MODEL_DATABASE_INIT_LOCK = threading.Lock()
CHUNK_SIZE_BYTES = 8 * 1024 * 1024
MAX_MODEL_SIZE_BYTES = 100 * 1024**3
MAX_SAFETENSORS_HEADER_SIZE = 100_000_000
SUPPORTED_DTYPES = {
    "BOOL",
    "U8",
    "I8",
    "U16",
    "I16",
    "U32",
    "I32",
    "U64",
    "I64",
    "F16",
    "BF16",
    "F32",
    "F64",
    "F8_E4M3",
    "F8_E4M3FN",
    "F8_E4M3FNUZ",
    "F8_E5M2",
    "F8_E5M2FNUZ",
    "F8_E8M0FNU",
    "F4_E2M1FN_X2",
    "C64",
}
SUPPORTED_MODEL_TYPES = {"checkpoint", "lora", "vae", "embedding", "controlnet"}
SORT_COLUMNS = {
    "recent": "imported_at DESC",
    "oldest": "imported_at ASC",
    "name": "filename COLLATE NOCASE ASC",
    "size": "file_size_bytes DESC",
}
ArchitectureSource = Literal["inferred", "user_confirmed", "unknown", "legacy"]


class ModelManagerError(Exception):
    status_code = 500


class ModelValidationError(ModelManagerError):
    status_code = 422


class DuplicateModelError(ModelManagerError):
    status_code = 409


class ModelNotFoundError(ModelManagerError):
    status_code = 404


class ModelStorageError(ModelManagerError):
    status_code = 500


@dataclass(frozen=True)
class ModelInspection:
    model_type: str
    architecture: str
    architecture_source: ArchitectureSource
    metadata: dict[str, str]


@dataclass(frozen=True)
class ModelRecord:
    id: int
    filename: str
    file_size_bytes: int
    architecture: str
    model_type: str
    imported_at: str
    source_path: str
    file_path: str
    file_exists: bool
    architecture_source: ArchitectureSource = "legacy"
    provider: str | None = None
    creator: str | None = None
    source_url: str | None = None
    version: str | None = None
    license_name: str | None = None
    provider_model_id: str | None = None
    sha256: str = ""
    trigger_tokens: tuple[str, ...] = ()
    preview_images: tuple[str, ...] = ()


class ModelManager:
    def __init__(self, app_data_dir: Path, storage_dir: Path) -> None:
        self.app_data_dir = app_data_dir
        self.storage_dir = storage_dir
        self.database_path = app_data_dir / "database" / "model-library.sqlite3"

        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            with _MODEL_DATABASE_INIT_LOCK:
                with self._connect() as connection:
                    connection.execute("PRAGMA journal_mode = WAL")
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS models (
                            id INTEGER PRIMARY KEY,
                            filename TEXT NOT NULL,
                            source_path TEXT NOT NULL UNIQUE,
                            file_path TEXT NOT NULL UNIQUE,
                            file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes > 0),
                            sha256 TEXT NOT NULL UNIQUE,
                            architecture TEXT NOT NULL,
                            model_type TEXT NOT NULL,
                            imported_at TEXT NOT NULL,
                            metadata_json TEXT NOT NULL,
                            architecture_source TEXT NOT NULL DEFAULT 'legacy'
                        )
                        """
                    )
                    model_columns = {
                        row["name"] for row in connection.execute("PRAGMA table_info(models)")
                    }
                    for column in (
                        "provider",
                        "creator",
                        "source_url",
                        "version",
                        "license_name",
                        "provider_model_id",
                    ):
                        if column not in model_columns:
                            connection.execute(
                                f"ALTER TABLE models ADD COLUMN {column} TEXT"
                            )
                            model_columns.add(column)
                    if "architecture_source" not in model_columns:
                        connection.execute(
                            """
                            ALTER TABLE models ADD COLUMN architecture_source
                            TEXT NOT NULL DEFAULT 'legacy'
                            """
                        )
                    connection.execute(
                        """
                        UPDATE models
                        SET architecture_source = 'inferred'
                        WHERE architecture_source = 'detected'
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS model_architecture_overrides (
                            sha256 TEXT PRIMARY KEY,
                            architecture TEXT NOT NULL,
                            confirmed_at TEXT NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_settings (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO app_settings (key, value)
                        VALUES ('model_storage_directory', ?)
                        """,
                        (str(self.storage_dir),),
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO app_settings (key, value)
                        VALUES ('temporary_download_directory', ?)
                        """,
                        (str(self.app_data_dir / "downloads"),),
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO app_settings (key, value)
                        VALUES ('temporary_download_configured', 'false')
                        """
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO app_settings (key, value)
                        VALUES ('model_storage_configured', 'false')
                        """
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO app_settings (key, value)
                        VALUES ('inference_engine', 'automatic')
                        """
                    )
                    preference_migrated = connection.execute(
                        "SELECT value FROM app_settings WHERE key = 'inference_engine_preference_v2'"
                    ).fetchone()
                    if preference_migrated is None:
                        current_engine = connection.execute(
                            "SELECT value FROM app_settings WHERE key = 'inference_engine'"
                        ).fetchone()
                        legacy_engine = current_engine["value"] if current_engine else "diffusers"
                        if legacy_engine in {"diffusers", "comfyui"}:
                            connection.execute(
                                """INSERT INTO app_settings (key, value) VALUES ('manual_inference_engine', ?)
                                   ON CONFLICT(key) DO NOTHING""",
                                (legacy_engine,),
                            )
                            connection.execute(
                                "UPDATE app_settings SET value = 'automatic' WHERE key = 'inference_engine'"
                            )
                        connection.execute(
                            "INSERT INTO app_settings (key, value) VALUES ('inference_engine_preference_v2', 'true')"
                        )
                    connection.commit()
            settings = self.get_storage_settings()
            self.storage_dir = Path(settings["model_storage_directory"])
            with self._connect() as connection:
                configured = connection.execute(
                    "SELECT value FROM app_settings WHERE key = 'model_storage_configured'"
                ).fetchone()
            if (
                configured is not None
                and configured["value"] == "false"
                and not self.storage_dir.exists()
            ):
                self.storage_dir.mkdir(parents=True, exist_ok=True)
            storage_settings = self.get_storage_settings()
            if not storage_settings["temporary_download_configured"]:
                Path(storage_settings["temporary_download_directory"]).mkdir(
                    parents=True,
                    exist_ok=True,
                )
        except (OSError, sqlite3.Error) as error:
            raise ModelStorageError(f"Could not initialize model storage: {error}") from error

    @classmethod
    def from_environment(cls) -> "ModelManager":
        configured_app_data = os.environ.get("FISALIA_APP_DATA_DIR")
        if configured_app_data:
            app_data_dir = Path(configured_app_data)
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            app_data_dir = (
                Path(local_app_data) / "Fisalia" / "ImageStudio"
                if local_app_data
                else Path.home() / "AppData" / "Local" / "Fisalia" / "ImageStudio"
            )

        configured_storage = os.environ.get("FISALIA_MODEL_STORAGE_DIR")
        storage_dir = Path(configured_storage) if configured_storage else app_data_dir / "models"
        return cls(app_data_dir=app_data_dir, storage_dir=storage_dir)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    @property
    def storage_directory(self) -> str:
        return str(self.storage_dir)

    @staticmethod
    def _validate_directory(path: str) -> Path:
        candidate = Path(path).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_dir():
                raise ModelValidationError("The selected storage path is not a directory.")
            if not os.access(resolved, os.W_OK | os.X_OK):
                raise ModelValidationError("The selected storage directory is not writable.")
            probe = resolved / f".fisalia-write-test-{uuid4().hex}"
            with probe.open("xb") as file:
                file.write(b"fisalia")
            probe.unlink()
            shutil.disk_usage(resolved)
            return resolved
        except ModelValidationError:
            raise
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelValidationError(
                f"The selected storage directory is unavailable or not writable: {error}"
            ) from error

    def get_storage_settings(self) -> dict[str, Any]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT key, value FROM app_settings
                    WHERE key IN (
                        'model_storage_directory',
                        'temporary_download_directory',
                        'temporary_download_configured'
                    )
                    """
                ).fetchall()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read storage settings: {error}") from error
        settings = {row["key"]: row["value"] for row in rows}
        model_directory = Path(settings["model_storage_directory"])
        temporary_directory = Path(settings["temporary_download_directory"])
        model_free = shutil.disk_usage(model_directory).free if model_directory.is_dir() else None
        temporary_free = (
            shutil.disk_usage(temporary_directory).free
            if temporary_directory.is_dir()
            else None
        )
        return {
            "model_storage_directory": str(model_directory),
            "temporary_download_directory": str(temporary_directory),
            "model_storage_free_bytes": model_free,
            "temporary_download_free_bytes": temporary_free,
            "temporary_download_configured": settings.get(
                "temporary_download_configured", "false"
            )
            == "true",
        }

    def get_inference_engine(self) -> str:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM app_settings WHERE key = 'inference_engine'"
                ).fetchone()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read inference engine setting: {error}") from error
        return row["value"] if row is not None else "diffusers"

    def get_manual_inference_engine(self) -> str:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM app_settings WHERE key = 'manual_inference_engine'"
                ).fetchone()
                if row is None:
                    row = connection.execute(
                        "SELECT value FROM app_settings WHERE key = 'inference_engine'"
                    ).fetchone()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read manual inference engine setting: {error}") from error
        engine = row["value"] if row is not None else "diffusers"
        return engine if engine in {"diffusers", "comfyui"} else "diffusers"

    def get_generation_preview_enabled(self) -> bool:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM app_settings WHERE key = 'generation_preview_enabled'"
                ).fetchone()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read generation preview setting: {error}") from error
        return row is None or row["value"] == "true"

    def set_generation_preview_enabled(self, enabled: bool) -> bool:
        try:
            with self._connect() as connection:
                connection.execute(
                    """INSERT INTO app_settings (key, value)
                       VALUES ('generation_preview_enabled', ?)
                       ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                    ("true" if enabled else "false",),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not save generation preview setting: {error}") from error
        return enabled

    def set_inference_engine(self, engine: str) -> str:
        if engine not in {"automatic", "diffusers", "comfyui"}:
            raise ModelValidationError("Select Automatic, Diffusers, or ComfyUI as the inference engine.")
        try:
            with self._connect() as connection:
                if engine in {"diffusers", "comfyui"}:
                    connection.execute(
                        """INSERT INTO app_settings (key, value) VALUES ('manual_inference_engine', ?)
                           ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                        (engine,),
                    )
                connection.execute(
                    """
                    INSERT INTO app_settings (key, value) VALUES ('inference_engine', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (engine,),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not save inference engine setting: {error}") from error
        return engine

    def update_storage_settings(
        self,
        *,
        model_storage_directory: str | None = None,
        temporary_download_directory: str | None = None,
    ) -> dict[str, Any]:
        model_path = (
            self._validate_directory(model_storage_directory)
            if model_storage_directory is not None
            else None
        )
        temporary_path = (
            self._validate_directory(temporary_download_directory)
            if temporary_download_directory is not None
            else None
        )
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if model_path is not None:
                    connection.execute(
                        """
                        UPDATE app_settings SET value = ?
                        WHERE key = 'model_storage_directory'
                        """,
                        (str(model_path),),
                    )
                    connection.execute(
                        """
                        UPDATE app_settings SET value = 'true'
                        WHERE key = 'model_storage_configured'
                        """
                    )
                if temporary_path is not None:
                    connection.execute(
                        """
                        UPDATE app_settings SET value = ?
                        WHERE key = 'temporary_download_directory'
                        """,
                        (str(temporary_path),),
                    )
                    connection.execute(
                        """
                        UPDATE app_settings SET value = 'true'
                        WHERE key = 'temporary_download_configured'
                        """
                    )
                connection.commit()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not save storage settings: {error}") from error
        if model_path is not None:
            self.storage_dir = model_path
        return self.get_storage_settings()

    def storage_migration_preview(self, destination: str) -> dict[str, Any]:
        destination_path = self._validate_directory(destination)
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id, filename, file_path, file_size_bytes FROM models"
                ).fetchall()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not inspect model files: {error}") from error
        total_size = sum(int(row["file_size_bytes"]) for row in rows)
        free_bytes = shutil.disk_usage(destination_path).free
        return {
            "destination": str(destination_path),
            "model_count": len(rows),
            "total_size_bytes": total_size,
            "free_bytes": free_bytes,
            "sufficient_space": free_bytes >= total_size,
        }

    def storage_migration_targets(self, destination: str) -> list[Path]:
        destination_path = self._validate_directory(destination)
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id, filename FROM models ORDER BY id"
                ).fetchall()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not inspect model files: {error}") from error
        targets = [
            destination_path / f"model-{row['id']}" / row["filename"]
            for row in rows
        ]
        existing = [target for target in targets if target.exists()]
        if existing:
            raise DuplicateModelError(
                f"Migration destination already contains {existing[0]}."
            )
        return targets

    def migrate_storage(
        self,
        destination: str,
        *,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
        migration_id: str | None = None,
    ) -> dict[str, Any]:
        destination_path = self._validate_directory(destination)
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id, filename, file_path, file_size_bytes, sha256 FROM models"
                ).fetchall()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not inspect model files: {error}") from error
        total_size = sum(int(row["file_size_bytes"]) for row in rows)
        if shutil.disk_usage(destination_path).free < total_size:
            raise ModelValidationError(
                "The destination does not have enough free space for all registered models."
            )

        updates: list[tuple[int, str]] = []
        created_files: list[Path] = []
        copied_size = 0
        try:
            for row in rows:
                if cancelled and cancelled():
                    raise ModelValidationError("Model storage migration was cancelled.")
                source = Path(row["file_path"])
                if not source.is_file():
                    raise ModelValidationError(
                        f"Cannot migrate missing model file: {source}"
                    )
                target_directory = destination_path / f"model-{row['id']}"
                target_directory.mkdir(parents=True, exist_ok=True)
                target = target_directory / row["filename"]
                if target.exists():
                    raise DuplicateModelError(
                        f"Migration destination already contains {target}."
                    )
                source_digest = hashlib.sha256()
                copied_count = 0
                with source.open("rb") as source_file, target.open("xb") as target_file:
                    created_files.append(target)
                    while chunk := source_file.read(CHUNK_SIZE_BYTES):
                        if cancelled and cancelled():
                            raise ModelValidationError(
                                "Model storage migration was cancelled."
                            )
                        source_digest.update(chunk)
                        target_file.write(chunk)
                        copied_count += len(chunk)
                        copied_size += len(chunk)
                        if progress:
                            progress(copied_size, total_size)
                    target_file.flush()
                    os.fsync(target_file.fileno())
                destination_digest = hashlib.sha256()
                with target.open("rb") as destination_file:
                    while chunk := destination_file.read(CHUNK_SIZE_BYTES):
                        destination_digest.update(chunk)
                if (
                    copied_count != row["file_size_bytes"]
                    or target.stat().st_size != row["file_size_bytes"]
                    or source_digest.digest() != destination_digest.digest()
                    or source_digest.hexdigest() != row["sha256"]
                ):
                    raise ModelStorageError(
                        f"File verification failed while migrating {row['filename']}."
                    )
                updates.append((row["id"], str(target)))

            if cancelled and cancelled():
                raise ModelValidationError("Model storage migration was cancelled.")
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                for model_id, target_path in updates:
                    connection.execute(
                        "UPDATE models SET file_path = ? WHERE id = ?",
                        (target_path, model_id),
                    )
                connection.execute(
                    """
                    UPDATE app_settings SET value = ?
                    WHERE key = 'model_storage_directory'
                    """,
                    (str(destination_path),),
                )
                connection.execute(
                    """
                    UPDATE app_settings SET value = 'true'
                    WHERE key = 'model_storage_configured'
                    """
                )
                if migration_id is not None:
                    cursor = connection.execute(
                        """
                        UPDATE storage_migrations
                        SET status = 'completed', copied_bytes = ?,
                            error = NULL, updated_at = ?
                        WHERE id = ? AND status IN ('queued', 'running')
                        """,
                        (
                            total_size,
                            datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            migration_id,
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise ModelStorageError(
                            "The migration state changed before model paths were committed."
                        )
                connection.commit()
        except (OSError, sqlite3.Error):
            for created_file in created_files:
                try:
                    created_file.unlink(missing_ok=True)
                    created_file.parent.rmdir()
                except OSError:
                    logger.exception("Could not clean failed migration file %s", created_file)
            raise
        except Exception:
            for created_file in created_files:
                try:
                    created_file.unlink(missing_ok=True)
                    created_file.parent.rmdir()
                except OSError:
                    logger.exception("Could not clean failed migration file %s", created_file)
            raise
        self.storage_dir = destination_path
        return self.get_storage_settings()

    @staticmethod
    def _canonical_path(path: Path) -> str:
        return os.path.normcase(str(path.resolve(strict=True)))

    @staticmethod
    def _classify_model(
        metadata: dict[str, str],
        tensors: dict[str, Any],
    ) -> ModelInspection:
        normalized_metadata = " ".join(
            f"{key} {value}" for key, value in metadata.items()
        ).casefold()
        normalized_keys = [key.casefold() for key in tensors]

        has_lora_weights = any(
            marker in key
            for key in normalized_keys
            for marker in ("lora_down", "lora_up", "lora_a", "lora_b", "lora_unet_")
        )
        has_controlnet_weights = any(
            marker in key
            for key in normalized_keys
            for marker in (
                "control_model.",
                "controlnet.",
                "controlnet_cond_embedding",
                "controlnet_down_blocks",
            )
        )
        vae_prefixes = (
            "encoder.",
            "decoder.",
            "quant_conv.",
            "post_quant_conv.",
            "first_stage_model.encoder.",
            "first_stage_model.decoder.",
            "first_stage_model.quant_conv.",
            "first_stage_model.post_quant_conv.",
        )
        has_vae_weights = (
            any("encoder." in key or "encoder_" in key for key in normalized_keys)
            and any("decoder." in key or "decoder_" in key for key in normalized_keys)
            and all(
                key.startswith(vae_prefixes)
                or key.startswith(("encoder_", "decoder_", "quant_conv.", "post_quant_conv"))
                for key in normalized_keys
            )
        )
        has_embedding_weights = any(
            "string_to_param" in key
            or "emb_params" in key
            or key in {"clip_l", "clip_g", "text_encoder"}
            or key.startswith(("clip_l.", "clip_g.", "text_encoder.", "embeddings."))
            for key in normalized_keys
        )
        has_embedding_metadata = any(
            marker in normalized_metadata
            for marker in (
                "textual_inversion",
                "textual inversion",
                "learned_embeds",
                "embedding",
                "ss_learned_words",
            )
        )
        checkpoint_markers = (
            "model.diffusion_model.",
            "diffusion_model.",
            "unet.",
            "double_blocks.",
            "single_blocks.",
            "joint_blocks.",
            "transformer_blocks.",
        )
        has_checkpoint_weights = any(
            key.startswith(checkpoint_markers) for key in normalized_keys
        )
        is_likely_embedding = (
            has_embedding_weights
            and not has_lora_weights
            and not has_controlnet_weights
            and not has_checkpoint_weights
            and (
                len(normalized_keys) <= 12
                or has_embedding_metadata
            )
        )

        if has_lora_weights or "ss_network_module" in normalized_metadata:
            model_type = "lora"
        elif has_controlnet_weights:
            model_type = "controlnet"
        elif has_vae_weights:
            model_type = "vae"
        elif is_likely_embedding:
            model_type = "embedding"
        elif has_checkpoint_weights:
            model_type = "checkpoint"
        else:
            raise ModelValidationError(
                "The Safetensors file is valid, but its model type could not be identified. "
                "Only checkpoints, LoRAs, VAEs, embeddings, and ControlNets are supported."
            )

        architecture, architecture_source = ModelManager._detect_architecture(
            metadata, normalized_keys, tensors
        )
        return ModelInspection(
            model_type=model_type,
            architecture=architecture,
            architecture_source=architecture_source,
            metadata=metadata,
        )

    @staticmethod
    def _detect_architecture(
        metadata: dict[str, str],
        keys: list[str],
        tensors: dict[str, Any],
    ) -> tuple[str, ArchitectureSource]:
        architecture_metadata = " ".join(
            f"{key} {value}"
            for key, value in metadata.items()
            if key.casefold()
            in {
                "architecture",
                "model_architecture",
                "modelspec.architecture",
                "ss_base_model_version",
            }
        ).casefold()
        if "flux" in architecture_metadata or any(
            key.startswith(("double_blocks.", "single_blocks.", "joint_blocks."))
            or "lora_transformer_" in key
            for key in keys
        ):
            return "Flux", "inferred"
        if (
            any(
                term in architecture_metadata
                for term in ("sdxl", "stable-diffusion-xl", "xl_base")
            )
            or any(
                marker in key
                for key in keys
                for marker in (
                    "conditioner.embedders.1",
                    "lora_te2_",
                    "text_encoder_2.",
                )
            )
        ):
            return "Stable Diffusion XL", "inferred"
        if any(
            term in architecture_metadata
            for term in (
                "sd_v1-5",
                "sd_v1_5",
                "stable-diffusion-v1-5",
                "stable-diffusion-v1_5",
                "stable-diffusion-v1.5",
                "sd 1.5",
                "sd1.5",
                "stable diffusion 1.5",
                "sd_v1.5",
                "sd-v1.5",
            )
        ):
            return "Stable Diffusion 1.5", "inferred"
        tensor_shapes = {
            key.casefold(): tuple(value.get("shape", ()))
            for key, value in tensors.items()
            if isinstance(value, dict)
        }
        attention_width_768 = any(
            key.startswith("model.diffusion_model.")
            and ".attn2.to_k.weight" in key
            and len(shape) == 2
            and shape[1] == 768
            for key, shape in tensor_shapes.items()
        )
        if (
            tensor_shapes.get(
                "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight"
            )
            == (77, 768)
            and tensor_shapes.get(
                "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"
            )
            == (49408, 768)
            and tensor_shapes.get("model.diffusion_model.input_blocks.0.0.weight")
            == (320, 4, 3, 3)
            and attention_width_768
        ):
            return "Stable Diffusion 1.x (version unverified)", "inferred"
        return "Unknown", "unknown"

    @staticmethod
    def _inspect_safetensors(file_path: Path) -> ModelInspection:
        try:
            with file_path.open("rb") as model_file:
                file_size = os.fstat(model_file.fileno()).st_size
                prefix = model_file.read(8)
                if len(prefix) != 8:
                    raise ModelValidationError(
                        "The Safetensors file is truncated before its header."
                    )

                header_size = struct.unpack("<Q", prefix)[0]
                if (
                    header_size == 0
                    or header_size > MAX_SAFETENSORS_HEADER_SIZE
                    or header_size > file_size - 8
                ):
                    raise ModelValidationError(
                        "The Safetensors header has an invalid or unsupported size."
                    )

                header_bytes = model_file.read(header_size)
                if len(header_bytes) != header_size:
                    raise ModelValidationError("The Safetensors header is truncated.")

                try:
                    header = json.loads(
                        header_bytes.decode("utf-8"),
                        object_pairs_hook=ModelManager._reject_duplicate_keys,
                        parse_constant=ModelManager._reject_json_constant,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                    raise ModelValidationError(
                        f"The Safetensors header is not valid JSON: {error}"
                    ) from error

                metadata, _keys = ModelManager._validate_header(
                    header,
                    payload_size=file_size - 8 - header_size,
                )
                return ModelManager._classify_model(metadata, header)
        except ModelValidationError:
            raise
        except OSError as error:
            raise ModelValidationError(
                f"The file is not a valid, readable Safetensors model: {error}"
            ) from error

    @staticmethod
    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"duplicate JSON key {key!r}")
            values[key] = value
        return values

    @staticmethod
    def _reject_json_constant(value: str) -> NoReturn:
        raise ValueError(f"non-standard JSON constant {value!r}")

    @staticmethod
    def _validate_header(
        header: Any,
        *,
        payload_size: int,
    ) -> tuple[dict[str, str], list[str]]:
        if not isinstance(header, dict):
            raise ModelValidationError("The Safetensors header must be a JSON object.")

        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in metadata.items()
        ):
            raise ModelValidationError(
                "The Safetensors metadata must contain only string keys and values."
            )

        if not header:
            raise ModelValidationError("The Safetensors file contains no tensors.")

        ranges: list[tuple[int, int]] = []
        for name, tensor in header.items():
            if not isinstance(name, str) or not name or not isinstance(tensor, dict):
                raise ModelValidationError(
                    "The Safetensors header contains an invalid tensor entry."
                )

            dtype = tensor.get("dtype")
            shape = tensor.get("shape")
            offsets = tensor.get("data_offsets")
            if not isinstance(dtype, str) or dtype not in SUPPORTED_DTYPES:
                raise ModelValidationError(
                    f"Tensor {name!r} has unsupported dtype {dtype!r}."
                )
            if not isinstance(shape, list) or any(
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 0
                for dimension in shape
            ):
                raise ModelValidationError(
                    f"Tensor {name!r} has an invalid shape."
                )
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(
                    isinstance(offset, bool) or not isinstance(offset, int)
                    for offset in offsets
                )
            ):
                raise ModelValidationError(
                    f"Tensor {name!r} has invalid data offsets."
                )

            start, end = offsets
            if start < 0 or end < start or end > payload_size:
                raise ModelValidationError(
                    f"Tensor {name!r} points outside the Safetensors payload."
                )
            ranges.append((start, end))

        ranges.sort()
        current_offset = 0
        for start, end in ranges:
            if start != current_offset:
                raise ModelValidationError(
                    "Safetensors tensor data contains gaps or overlapping offsets."
                )
            current_offset = end
        if current_offset != payload_size:
            raise ModelValidationError(
                "Safetensors tensor offsets do not cover the complete payload."
            )

        return metadata, list(header)

    @staticmethod
    def _trigger_tokens_from_metadata(metadata: Any) -> tuple[str, ...]:
        if not isinstance(metadata, dict):
            return ()
        raw_tokens = (
            metadata.get("ss_learned_words")
            or metadata.get("trained_words")
            or metadata.get("trigger")
            or metadata.get("trigger_token")
            or metadata.get("emb_name")
            or metadata.get("name")
        )
        if not isinstance(raw_tokens, str):
            return ()
        return tuple(
            token.strip()
            for token in raw_tokens.replace("\n", ",").replace(";", ",").split(",")
            if token.strip()
        )

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> ModelRecord:
        file_path = Path(row["file_path"])
        try:
            metadata = json.loads(row["metadata_json"])
        except (json.JSONDecodeError, TypeError):
            metadata = {}
        trigger_tokens = ModelManager._trigger_tokens_from_metadata(metadata)
        preview_images = metadata.get("_fisalimage_preview_images", [])
        if not isinstance(preview_images, list):
            preview_images = []
        return ModelRecord(
            id=row["id"],
            filename=row["filename"],
            file_size_bytes=row["file_size_bytes"],
            architecture=row["architecture"],
            architecture_source=row["architecture_source"],
            model_type=row["model_type"],
            imported_at=row["imported_at"],
            source_path=str(row["source_path"]),
            file_path=str(file_path),
            file_exists=file_path.is_file(),
            provider=row["provider"],
            creator=row["creator"],
            source_url=row["source_url"],
            version=row["version"],
            license_name=row["license_name"],
            provider_model_id=row["provider_model_id"],
            sha256=row["sha256"],
            trigger_tokens=trigger_tokens,
            preview_images=tuple(
                image for image in preview_images
                if isinstance(image, str) and image.startswith("https://")
            ),
        )

    def list_models(
        self,
        query: str = "",
        model_type: str | None = None,
        architecture: str | None = None,
        sort: str = "recent",
    ) -> list[ModelRecord]:
        order_clause = SORT_COLUMNS.get(sort)
        if order_clause is None:
            raise ModelValidationError("Unsupported model sort order.")

        conditions: list[str] = []
        values: list[str] = []
        if query.strip():
            conditions.append("filename LIKE ? COLLATE NOCASE")
            values.append(f"%{query.strip()}%")
        if model_type:
            if model_type not in SUPPORTED_MODEL_TYPES:
                raise ModelValidationError("Unsupported model type filter.")
            conditions.append("model_type = ?")
            values.append(model_type)
        if architecture:
            conditions.append("architecture = ?")
            values.append(architecture)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    f"""
                    SELECT id, filename, file_size_bytes, architecture, model_type,
                           imported_at, source_path, file_path, architecture_source, provider,
                           creator, source_url, version, license_name, provider_model_id,
                           sha256, metadata_json
                    FROM models
                    {where_clause}
                    ORDER BY {order_clause}
                    """,
                    values,
                ).fetchall()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read the model library: {error}") from error

        records = [self._record_from_row(row) for row in rows]
        # Older releases kept Hub preview metadata in the download history but
        # did not copy it into the model-library record. Recover it locally;
        # this never touches or downloads the checkpoint itself.
        return [self._restore_download_preview_metadata(record) for record in records]

    def _restore_download_preview_metadata(self, model: ModelRecord) -> ModelRecord:
        if model.preview_images:
            return model
        history_path = self.app_data_dir / "database" / "model-hub.sqlite3"
        if not history_path.is_file():
            return model
        try:
            with sqlite3.connect(history_path, timeout=2) as connection:
                row = connection.execute(
                    """SELECT provider_metadata_json FROM model_downloads
                       WHERE installed_model_id = ? AND status = 'completed'
                       ORDER BY updated_at DESC LIMIT 1""",
                    (model.id,),
                ).fetchone()
            if row is None:
                return model
            metadata = json.loads(row[0])
            images = metadata.get("preview_images", []) if isinstance(metadata, dict) else []
            previews = tuple(
                value[:2048] for value in images[:4]
                if isinstance(value, str) and value.startswith("https://")
            ) if isinstance(images, list) else ()
            if not previews:
                return model
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT metadata_json FROM models WHERE id = ?", (model.id,)
                ).fetchone()
                current = json.loads(row[0]) if row else {}
                current["_fisalimage_preview_images"] = list(previews)
                connection.execute(
                    "UPDATE models SET metadata_json = ? WHERE id = ?",
                    (json.dumps(current, sort_keys=True), model.id),
                )
            return replace(model, preview_images=previews)
        except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError, ValueError):
            logger.debug("Could not restore preview metadata for model %s", model.id, exc_info=True)
            return model

    def store_preview_metadata(self, model_id: int, previews: tuple[str, ...]) -> None:
        safe_previews = [
            value[:2048] for value in previews[:4]
            if isinstance(value, str) and value.startswith("https://")
        ]
        if not safe_previews:
            return
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT metadata_json FROM models WHERE id = ?", (model_id,)
                ).fetchone()
                if row is None:
                    raise ModelNotFoundError("This model is no longer in the library.")
                metadata = json.loads(row[0])
                if not isinstance(metadata, dict):
                    metadata = {}
                metadata["_fisalimage_preview_images"] = safe_previews
                connection.execute(
                    "UPDATE models SET metadata_json = ? WHERE id = ?",
                    (json.dumps(metadata, sort_keys=True), model_id),
                )
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not save model preview metadata: {error}") from error

    def get_model(self, model_id: int) -> ModelRecord:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT id, filename, file_size_bytes, architecture, model_type,
                           imported_at, source_path, file_path, architecture_source, provider,
                           creator, source_url, version, license_name, provider_model_id,
                           sha256, metadata_json
                    FROM models
                    WHERE id = ?
                    """,
                    (model_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not read the model library: {error}") from error

        if row is None:
            raise ModelNotFoundError("This model is no longer in the library.")
        return self._record_from_row(row)

    def confirm_architecture(
        self,
        model_id: int,
        architecture: str,
    ) -> ModelRecord:
        if architecture not in {"Stable Diffusion 1.5", "Stable Diffusion XL"}:
            raise ModelValidationError(
                "Only Stable Diffusion 1.5 and Stable Diffusion XL can be confirmed."
            )

        confirmed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT sha256, file_path, architecture, model_type
                    FROM models WHERE id = ?
                    """,
                    (model_id,),
                ).fetchone()
                if row is None:
                    raise ModelNotFoundError("This model is no longer in the library.")
                if row["model_type"] not in {"checkpoint", "lora", "vae", "embedding"}:
                    raise ModelValidationError(
                        "Only checkpoints, LoRAs, VAEs, and embeddings can be confirmed."
                    )
                if (
                    architecture == "Stable Diffusion 1.5"
                    and row["architecture"] in {"Stable Diffusion XL", "Flux"}
                ):
                    raise ModelValidationError(
                        "The detected architecture conflicts with Stable Diffusion 1.5."
                    )
                if (
                    architecture == "Stable Diffusion XL"
                    and row["architecture"] in {"Stable Diffusion 1.5", "Flux"}
                ):
                    raise ModelValidationError(
                        "The detected architecture conflicts with Stable Diffusion XL."
                    )
                if not Path(row["file_path"]).is_file():
                    raise ModelValidationError(
                        "The model file is missing and cannot be classified."
                    )
                connection.execute(
                    """
                    INSERT INTO model_architecture_overrides (
                        sha256, architecture, confirmed_at
                    ) VALUES (?, ?, ?)
                    ON CONFLICT(sha256) DO UPDATE SET
                        architecture = excluded.architecture,
                        confirmed_at = excluded.confirmed_at
                    """,
                    (row["sha256"], architecture, confirmed_at),
                )
                connection.execute(
                    """
                    UPDATE models
                    SET architecture = ?, architecture_source = 'user_confirmed'
                    WHERE id = ?
                    """,
                    (architecture, model_id),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise ModelStorageError(
                f"Could not save the confirmed architecture: {error}"
            ) from error
        return self.get_model(model_id)

    def _copy_to_temporary_file(
        self,
        source_path: Path,
        temporary_path: Path,
        expected_size: int,
        expected_modified_ns: int,
    ) -> str:
        digest = hashlib.sha256()
        copied_size = 0
        try:
            with source_path.open("rb") as source, temporary_path.open("xb") as target:
                while chunk := source.read(CHUNK_SIZE_BYTES):
                    target.write(chunk)
                    digest.update(chunk)
                    copied_size += len(chunk)
                target.flush()
                os.fsync(target.fileno())
        except OSError as error:
            raise ModelStorageError(f"Could not copy the selected model file: {error}") from error

        try:
            source_after_copy = source_path.stat()
        except OSError as error:
            raise ModelValidationError(
                f"The selected file became unavailable during import: {error}"
            ) from error

        if (
            copied_size != expected_size
            or source_after_copy.st_size != expected_size
            or source_after_copy.st_mtime_ns != expected_modified_ns
        ):
            raise ModelValidationError(
                "The selected file changed while it was being imported. Please try again."
            )
        return digest.hexdigest()

    @staticmethod
    def _remove_owned_file(path: Path | None) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Could not clean up temporary model file %s: %s", path, error)

    def import_model(
        self,
        raw_source_path: str,
        provider_metadata: dict[str, Any] | None = None,
    ) -> ModelRecord:
        self._validate_directory(str(self.storage_dir))
        if not raw_source_path.strip():
            raise ModelValidationError("Select a Safetensors file to import.")

        source_path = Path(raw_source_path)
        try:
            source_path = source_path.resolve(strict=True)
            source_stat = source_path.stat()
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelValidationError(
                f"The selected model file does not exist or cannot be accessed: {error}"
            ) from error

        if not source_path.is_file():
            raise ModelValidationError("The selected path is not a file.")
        if source_path.suffix.casefold() != ".safetensors":
            raise ModelValidationError("Only .safetensors files can be imported.")
        if source_stat.st_size <= 0:
            raise ModelValidationError("The selected model file is empty.")
        if source_stat.st_size > MAX_MODEL_SIZE_BYTES:
            raise ModelValidationError(
                "The selected model exceeds the 100 GiB import size limit."
            )

        try:
            canonical_source_path = self._canonical_path(source_path)
        except (OSError, RuntimeError) as error:
            raise ModelValidationError(
                f"Could not resolve the selected model path: {error}"
            ) from error

        with self._connect() as connection:
            existing_source = connection.execute(
                "SELECT file_path FROM models WHERE source_path = ?",
                (canonical_source_path,),
            ).fetchone()
        if existing_source and Path(existing_source["file_path"]).is_file():
            raise DuplicateModelError("This source file is already registered.")

        provider_metadata = provider_metadata or {}
        requested_filename = provider_metadata.get("filename")
        managed_filename = (
            Path(requested_filename).name
            if isinstance(requested_filename, str)
            and requested_filename.casefold().endswith(".safetensors")
            else source_path.name
        )
        import_directory = self.storage_dir / uuid4().hex
        temporary_path = import_directory / "model.importing"
        managed_file_path: Path | None = None
        keep_import_directory = False
        try:
            import_directory.mkdir(parents=False, exist_ok=False)
            file_hash = self._copy_to_temporary_file(
                source_path,
                temporary_path,
                source_stat.st_size,
                source_stat.st_mtime_ns,
            )
            inspection = self._inspect_safetensors(temporary_path)
            provider_architecture = provider_metadata.get("architecture")
            known_architectures = {
                "Stable Diffusion 1.5",
                "Stable Diffusion XL",
                "Flux",
            }
            if (
                inspection.architecture == "Unknown"
                and provider_architecture in known_architectures
            ):
                inspection = ModelInspection(
                    model_type=inspection.model_type,
                    architecture=provider_architecture,
                    architecture_source="inferred",
                    metadata=inspection.metadata,
                )

            try:
                with self._connect() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    duplicate = connection.execute(
                        """
                        SELECT id, source_path, filename, file_path FROM models
                        WHERE source_path = ? OR sha256 = ?
                        """,
                        (canonical_source_path, file_hash),
                    ).fetchone()
                    if duplicate:
                        if not Path(duplicate["file_path"]).is_file():
                            managed_file_path = import_directory / managed_filename
                            temporary_path.rename(managed_file_path)
                            imported_at = datetime.now(timezone.utc).isoformat()
                            connection.execute(
                                """
                                UPDATE models
                                SET source_path = ?, file_path = ?, file_size_bytes = ?,
                                    imported_at = ?
                                WHERE id = ?
                                """,
                                (
                                    canonical_source_path,
                                    str(managed_file_path),
                                    source_stat.st_size,
                                    imported_at,
                                    duplicate["id"],
                                ),
                            )
                            connection.commit()
                            keep_import_directory = True
                            return self.get_model(int(duplicate["id"]))
                        reason = (
                            "This source file is already registered."
                            if duplicate["source_path"] == canonical_source_path
                            else "A file with identical content is already registered."
                        )
                        raise DuplicateModelError(reason)

                    override = connection.execute(
                        """
                        SELECT architecture FROM model_architecture_overrides
                        WHERE sha256 = ?
                        """,
                        (file_hash,),
                    ).fetchone()
                    architecture = (
                        override["architecture"]
                        if override
                        else inspection.architecture
                    )
                    architecture_source = (
                        "user_confirmed" if override else inspection.architecture_source
                    )
                    managed_file_path = import_directory / managed_filename
                    temporary_path.rename(managed_file_path)
                    imported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    stored_metadata = dict(inspection.metadata)
                    provider_previews = provider_metadata.get("preview_images")
                    if isinstance(provider_previews, list):
                        stored_metadata["_fisalimage_preview_images"] = [
                            image[:2048]
                            for image in provider_previews[:4]
                            if isinstance(image, str) and image.startswith("https://")
                        ]
                    cursor = connection.execute(
                        """
                        INSERT INTO models (
                            filename, source_path, file_path, file_size_bytes, sha256,
                            architecture, model_type, imported_at, metadata_json,
                            architecture_source, provider, creator, source_url,
                            version, license_name, provider_model_id
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            managed_filename,
                            canonical_source_path,
                            str(managed_file_path),
                            source_stat.st_size,
                            file_hash,
                            architecture,
                            inspection.model_type,
                            imported_at,
                            json.dumps(stored_metadata, sort_keys=True),
                            architecture_source,
                            provider_metadata.get("provider"),
                            provider_metadata.get("creator"),
                            provider_metadata.get("source_url"),
                            provider_metadata.get("version"),
                            provider_metadata.get("license"),
                            provider_metadata.get("provider_model_id"),
                        ),
                    )
                    connection.commit()
            except sqlite3.IntegrityError as error:
                raise DuplicateModelError(
                    "This model or its source file is already registered."
                ) from error
            except sqlite3.Error as error:
                raise ModelStorageError(
                    f"Could not register the imported model: {error}"
                ) from error

            keep_import_directory = True
            return ModelRecord(
                id=int(cursor.lastrowid),
                filename=managed_filename,
                file_size_bytes=source_stat.st_size,
                architecture=architecture,
                architecture_source=architecture_source,
                model_type=inspection.model_type,
                imported_at=imported_at,
                source_path=canonical_source_path,
                file_path=str(managed_file_path),
                file_exists=True,
                provider=provider_metadata.get("provider"),
                creator=provider_metadata.get("creator"),
                source_url=provider_metadata.get("source_url"),
                version=provider_metadata.get("version"),
                license_name=provider_metadata.get("license"),
                provider_model_id=provider_metadata.get("provider_model_id"),
                sha256=file_hash,
                trigger_tokens=ModelManager._trigger_tokens_from_metadata(
                    inspection.metadata
                ),
                preview_images=tuple(
                    image[:2048]
                    for image in provider_metadata.get("preview_images", [])[:4]
                    if isinstance(image, str) and image.startswith("https://")
                ) if isinstance(provider_metadata.get("preview_images", []), list) else (),
            )
        except OSError as error:
            raise ModelStorageError(f"Could not store the model file: {error}") from error
        finally:
            self._remove_owned_file(temporary_path)
            if managed_file_path is not None and not keep_import_directory:
                self._remove_owned_file(managed_file_path)
            if not keep_import_directory:
                try:
                    import_directory.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as error:
                    logger.warning(
                        "Could not remove empty import directory %s: %s",
                        import_directory,
                        error,
                    )

    def remove_model(self, model_id: int) -> None:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute("DELETE FROM models WHERE id = ?", (model_id,))
                if cursor.rowcount == 0:
                    raise ModelNotFoundError("This model is no longer in the library.")
                connection.commit()
        except sqlite3.Error as error:
            raise ModelStorageError(f"Could not remove the model from the library: {error}") from error

    def remove_model_from_disk(self, model_id: int) -> tuple[bool, bool, int]:
        managed_file_deleted = False
        source_key: str | None = None
        deleted_bytes = 0
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT source_path, file_path, file_size_bytes FROM models WHERE id = ?",
                    (model_id,),
                ).fetchone()
                if row is None:
                    raise ModelNotFoundError("This model is no longer in the library.")

                source_path = Path(row["source_path"])
                managed_path = Path(row["file_path"])
                if managed_path.is_symlink():
                    raise ModelValidationError(
                        "The managed model path is a symbolic link and cannot be deleted safely."
                    )
                if source_path.is_symlink():
                    raise ModelValidationError(
                        "The original model source is a symbolic link and cannot be deleted safely."
                    )

                targets: dict[str, tuple[Path, str]] = {}
                if managed_path.exists():
                    try:
                        storage_root = self.storage_dir.resolve(strict=True)
                        resolved_managed_path = managed_path.resolve(strict=True)
                        resolved_managed_path.relative_to(storage_root)
                    except (OSError, RuntimeError, ValueError) as error:
                        raise ModelValidationError(
                            "This file is outside the managed model storage and was not deleted."
                        ) from error
                    if not resolved_managed_path.is_file():
                        raise ModelValidationError(
                            "The managed model path is not a regular file."
                        )
                    managed_key = os.path.normcase(str(resolved_managed_path))
                    targets[managed_key] = (resolved_managed_path, "managed")

                if source_path.exists():
                    try:
                        resolved_source_path = source_path.resolve(strict=True)
                    except (OSError, RuntimeError, ValueError) as error:
                        raise ModelValidationError(
                            "The original model source could not be verified safely."
                        ) from error
                    if not resolved_source_path.is_file():
                        raise ModelValidationError(
                            "The original model source is not a regular file."
                        )
                    source_key = os.path.normcase(str(resolved_source_path))
                    targets.setdefault(source_key, (resolved_source_path, "source"))

                other_rows = connection.execute(
                    "SELECT id, source_path, file_path FROM models WHERE id != ?",
                    (model_id,),
                ).fetchall()
                target_keys = set(targets)
                for other_row in other_rows:
                    for column in ("source_path", "file_path"):
                        try:
                            other_path = Path(other_row[column]).resolve(strict=False)
                        except (OSError, RuntimeError, ValueError):
                            continue
                        if os.path.normcase(str(other_path)) in target_keys:
                            raise ModelValidationError(
                                "Another library entry references one of these files; no files were deleted."
                            )

                for key, (target, kind) in targets.items():
                    target_size = target.stat().st_size
                    target.unlink()
                    deleted_bytes += target_size
                    if kind == "managed":
                        managed_file_deleted = True
                source_file_deleted = source_key is not None and source_key in targets

                connection.execute("DELETE FROM models WHERE id = ?", (model_id,))
                connection.commit()
        except (ModelNotFoundError, ModelValidationError):
            if "connection" in locals() and connection.in_transaction:
                connection.rollback()
            raise
        except sqlite3.Error as error:
            if "connection" in locals() and connection.in_transaction:
                connection.rollback()
            raise ModelStorageError(
                f"Could not delete the managed model file: {error}"
            ) from error
        except OSError as error:
            if "connection" in locals() and connection.in_transaction:
                connection.rollback()
            raise ModelStorageError(
                f"Could not delete the managed model file: {error}"
            ) from error
        return managed_file_deleted, source_file_deleted, deleted_bytes
