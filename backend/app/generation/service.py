import json
import hashlib
import base64
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterator
from uuid import uuid4

from PIL import Image

from app.api.schemas.generation import (
    GenerationRequest,
    GenerationStatus,
    LoRASelection,
    EmbeddingSelection,
)
from app.generation.engine import (
    GenerationCancelled,
    InferenceEngine,
    InferenceOutOfMemoryError,
    InferenceUnavailableError,
)
from app.models.manager import ModelManager, ModelRecord

logger = logging.getLogger(__name__)


class GenerationServiceError(Exception):
    status_code = 500


class GenerationRequestError(GenerationServiceError):
    status_code = 422


class GenerationUnavailableError(GenerationServiceError):
    status_code = 503


class GenerationConflictError(GenerationServiceError):
    status_code = 409


class GenerationNotFoundError(GenerationServiceError):
    status_code = 404


@dataclass(frozen=True)
class GenerationLoRA:
    model_id: int
    filename: str
    weight: float
    sha256: str


@dataclass(frozen=True)
class GenerationVAE:
    mode: str
    model_id: int | None
    filename: str | None
    sha256: str | None


@dataclass(frozen=True)
class GenerationEmbedding:
    model_id: int
    filename: str
    sha256: str
    trigger_tokens: tuple[str, ...]
    enabled: bool


@dataclass(frozen=True)
class GenerationJob:
    id: str
    model_id: int
    model_filename: str
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    seed: int
    batch_size: int
    scheduler: str
    loras: tuple[GenerationLoRA, ...]
    vae: GenerationVAE
    embeddings: tuple[GenerationEmbedding, ...]
    architecture: str
    memory_profile: str
    generation_mode: str
    denoising_strength: float
    input_image_asset_id: str | None
    input_image_filename: str | None
    input_image_width: int | None
    input_image_height: int | None
    input_image_sha256: str | None
    mask_image_asset_id: str | None
    status: GenerationStatus
    progress: float
    current_step: int
    total_steps: int
    output_filename: str | None
    image_filenames: tuple[str, ...]
    image_seeds: tuple[int, ...]
    error: str | None
    duration_seconds: float | None
    created_at: str
    updated_at: str


class GenerationStore:
    _UPDATE_COLUMNS = {
        "status",
        "progress",
        "current_step",
        "output_filename",
        "error",
        "duration_seconds",
    }

    def __init__(self, database_path: Path, gallery_directory: Path) -> None:
        self.database_path = database_path
        self.gallery_directory = gallery_directory
        self.input_image_directory = gallery_directory.parent / "input-images"
        self.preview_directory = gallery_directory.parent / "temp" / "generation-previews"
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self.gallery_directory.mkdir(parents=True, exist_ok=True)
            self.input_image_directory.mkdir(parents=True, exist_ok=True)
            self.preview_directory.mkdir(parents=True, exist_ok=True)
            for stale_preview in self.preview_directory.iterdir():
                if stale_preview.is_file():
                    stale_preview.unlink(missing_ok=True)
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_input_images (
                        asset_id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        managed_sha256 TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                input_image_columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(generation_input_images)"
                    )
                }
                if "managed_sha256" not in input_image_columns:
                    connection.execute(
                        "ALTER TABLE generation_input_images ADD COLUMN managed_sha256 TEXT"
                    )
                legacy_assets = connection.execute(
                    "SELECT asset_id, file_path FROM generation_input_images "
                    "WHERE managed_sha256 IS NULL"
                ).fetchall()
                for asset in legacy_assets:
                    managed_path = Path(asset["file_path"])
                    if managed_path.is_file():
                        managed_hash = self._sha256_file(managed_path)
                        connection.execute(
                            "UPDATE generation_input_images SET managed_sha256 = ? "
                            "WHERE asset_id = ?",
                            (managed_hash, asset["asset_id"]),
                        )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_jobs (
                        id TEXT PRIMARY KEY,
                        model_id INTEGER NOT NULL,
                        model_filename TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        negative_prompt TEXT NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL,
                        steps INTEGER NOT NULL,
                        guidance_scale REAL NOT NULL,
                        seed INTEGER NOT NULL,
                        batch_size INTEGER NOT NULL DEFAULT 1,
                        scheduler TEXT NOT NULL,
                        loras_json TEXT NOT NULL DEFAULT '[]',
                        vae_json TEXT NOT NULL DEFAULT '{\"mode\":\"automatic\",\"model_id\":null,\"filename\":null,\"sha256\":null}',
                        embeddings_json TEXT NOT NULL DEFAULT '[]',
                        architecture TEXT NOT NULL DEFAULT 'Stable Diffusion 1.5',
                        memory_profile TEXT NOT NULL DEFAULT 'balanced',
                        generation_mode TEXT NOT NULL DEFAULT 'text2img',
                        denoising_strength REAL NOT NULL DEFAULT 0.55,
                        input_image_asset_id TEXT,
                        input_image_filename TEXT,
                        input_image_width INTEGER,
                        input_image_height INTEGER,
                        input_image_sha256 TEXT,
                        mask_image_asset_id TEXT,
                        status TEXT NOT NULL,
                        progress REAL NOT NULL,
                        current_step INTEGER NOT NULL,
                        total_steps INTEGER NOT NULL,
                        output_filename TEXT,
                        error TEXT,
                        duration_seconds REAL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(generation_jobs)"
                    )
                }
                if "duration_seconds" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN duration_seconds REAL"
                    )
                if "batch_size" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN batch_size "
                        "INTEGER NOT NULL DEFAULT 1"
                    )
                if "loras_json" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN "
                        "loras_json TEXT NOT NULL DEFAULT '[]'"
                    )
                if "vae_json" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN vae_json "
                        "TEXT NOT NULL DEFAULT "
                        "'{\"mode\":\"automatic\",\"model_id\":null,\"filename\":null,\"sha256\":null}'"
                    )
                if "embeddings_json" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN "
                        "embeddings_json TEXT NOT NULL DEFAULT '[]'"
                    )
                if "architecture" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN architecture "
                        "TEXT NOT NULL DEFAULT 'Stable Diffusion 1.5'"
                    )
                if "memory_profile" not in columns:
                    connection.execute(
                        "ALTER TABLE generation_jobs ADD COLUMN memory_profile "
                        "TEXT NOT NULL DEFAULT 'balanced'"
                    )
                for column, definition in {
                    "generation_mode": "TEXT NOT NULL DEFAULT 'text2img'",
                    "denoising_strength": "REAL NOT NULL DEFAULT 0.55",
                    "input_image_asset_id": "TEXT",
                    "input_image_filename": "TEXT",
                    "input_image_width": "INTEGER",
                    "input_image_height": "INTEGER",
                    "input_image_sha256": "TEXT",
                    "mask_image_asset_id": "TEXT",
                }.items():
                    if column not in columns:
                        connection.execute(
                            f"ALTER TABLE generation_jobs ADD COLUMN {column} {definition}"
                        )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_job_images (
                        job_id TEXT NOT NULL,
                        image_index INTEGER NOT NULL,
                        filename TEXT NOT NULL,
                        seed INTEGER NOT NULL,
                        PRIMARY KEY (job_id, image_index),
                        UNIQUE (filename)
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_queue (
                        job_id TEXT PRIMARY KEY,
                        position INTEGER NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_queue_settings (
                        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                        paused INTEGER NOT NULL CHECK (paused IN (0, 1))
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO generation_queue_settings (singleton, paused)
                    VALUES (1, 1)
                    """
                )
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'failed',
                        error = 'Application stopped during this generation. Retry it explicitly.',
                        updated_at = ?
                    WHERE status IN ('loading_model', 'running')
                    """,
                    (timestamp,),
                )
                connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'cancelled',
                        error = NULL,
                        updated_at = ?
                    WHERE status = 'cancelling'
                    """,
                    (timestamp,),
                )
                connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'failed',
                        error = 'This job was interrupted before queue persistence was available. Retry it explicitly.',
                        updated_at = ?
                    WHERE status = 'queued'
                    AND NOT EXISTS (
                        SELECT 1 FROM generation_queue
                        WHERE generation_queue.job_id = generation_jobs.id
                    )
                    """,
                    (timestamp,),
                )
                connection.execute(
                    "UPDATE generation_queue_settings SET paused = 1 WHERE singleton = 1"
                )
                connection.commit()
        except (OSError, sqlite3.Error) as error:
            raise GenerationServiceError(
                f"Could not initialize generation history: {error}"
            ) from error

    @classmethod
    def from_environment(cls) -> "GenerationStore":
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

        configured_gallery = os.environ.get("FISALIA_GALLERY_DIR")
        gallery_directory = (
            Path(configured_gallery)
            if configured_gallery and configured_gallery.strip()
            else app_data_dir / "gallery"
        )
        return cls(
            database_path=app_data_dir / "database" / "generation-history.sqlite3",
            gallery_directory=gallery_directory,
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _job_from_row(
        row: sqlite3.Row,
        images: tuple[tuple[str, int], ...] = (),
    ) -> GenerationJob:
        image_filenames = tuple(filename for filename, _seed in images)
        image_seeds = tuple(seed for _filename, seed in images)
        if not image_filenames and row["output_filename"] is not None:
            image_filenames = (row["output_filename"],)
            image_seeds = (row["seed"],)
        try:
            lora_rows = json.loads(row["loras_json"])
            if not isinstance(lora_rows, list):
                raise ValueError("The stored LoRA configuration is not a list.")
            loras = tuple(
                GenerationLoRA(
                    model_id=item["model_id"],
                    filename=item["filename"],
                    weight=item["weight"],
                    sha256=item["sha256"],
                )
                for item in lora_rows
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise GenerationServiceError(
                f"Generation job {row['id']} has invalid stored LoRA metadata."
            ) from error
        vae = GenerationVAE(
            mode="automatic",
            model_id=None,
            filename=None,
            sha256=None,
        )
        try:
            vae_row = json.loads(row["vae_json"])
            if not isinstance(vae_row, dict):
                raise ValueError("The stored VAE configuration is not an object.")
            mode = vae_row.get("mode", "automatic")
            if mode not in {"automatic", "external"}:
                raise ValueError("The stored VAE mode is invalid.")
            vae = GenerationVAE(
                mode=mode,
                model_id=vae_row.get("model_id"),
                filename=vae_row.get("filename"),
                sha256=vae_row.get("sha256"),
            )
            if mode == "external" and (
                not isinstance(vae.model_id, int)
                or not isinstance(vae.filename, str)
                or not isinstance(vae.sha256, str)
            ):
                raise ValueError("The stored external VAE snapshot is incomplete.")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise GenerationServiceError(
                f"Generation job {row['id']} has invalid stored VAE metadata."
            ) from error
        try:
            embedding_rows = json.loads(row["embeddings_json"])
            if not isinstance(embedding_rows, list):
                raise ValueError("The stored embedding configuration is not a list.")
            embeddings = tuple(
                GenerationEmbedding(
                    model_id=item["model_id"],
                    filename=item["filename"],
                    sha256=item["sha256"],
                    trigger_tokens=tuple(item.get("trigger_tokens", [])),
                    enabled=item.get("enabled", True),
                )
                for item in embedding_rows
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise GenerationServiceError(
                f"Generation job {row['id']} has invalid stored embedding metadata."
            ) from error
        return GenerationJob(
            id=row["id"],
            model_id=row["model_id"],
            model_filename=row["model_filename"],
            prompt=row["prompt"],
            negative_prompt=row["negative_prompt"],
            width=row["width"],
            height=row["height"],
            steps=row["steps"],
            guidance_scale=row["guidance_scale"],
            seed=row["seed"],
            batch_size=row["batch_size"],
            scheduler=row["scheduler"],
            loras=loras,
            vae=vae,
            embeddings=embeddings,
            architecture=row["architecture"],
            memory_profile=row["memory_profile"],
            generation_mode=row["generation_mode"],
            denoising_strength=row["denoising_strength"],
            input_image_asset_id=row["input_image_asset_id"],
            input_image_filename=row["input_image_filename"],
            input_image_width=row["input_image_width"],
            input_image_height=row["input_image_height"],
            input_image_sha256=row["input_image_sha256"],
            mask_image_asset_id=row["mask_image_asset_id"] if "mask_image_asset_id" in row.keys() else None,
            status=row["status"],
            progress=row["progress"],
            current_step=row["current_step"],
            total_steps=row["total_steps"],
            output_filename=row["output_filename"],
            image_filenames=image_filenames,
            image_seeds=image_seeds,
            error=row["error"],
            duration_seconds=row["duration_seconds"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def store_input_image(self, raw_source_path: str) -> dict[str, Any]:
        source = Path(raw_source_path).expanduser()
        try:
            source = source.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise GenerationRequestError(
                f"The source image does not exist or cannot be accessed: {error}"
            ) from error
        if not source.is_file():
            raise GenerationRequestError("The selected input image is not a file.")
        if source.suffix.casefold() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise GenerationRequestError(
                "Only PNG, JPEG, and WebP input images are supported."
            )
        try:
            with Image.open(source) as image:
                image.verify()
        except (OSError, ValueError) as error:
            raise GenerationRequestError(
                f"The selected input image is unreadable or corrupted: {error}"
            ) from error
        try:
            with Image.open(source) as image:
                image_format = image.format
                width, height = image.size
                if image_format not in {"PNG", "JPEG", "WEBP"}:
                    raise GenerationRequestError(
                        "Only PNG, JPEG, and WebP input images are supported."
                    )
                if width < 64 or height < 64 or width > 8192 or height > 8192:
                    raise GenerationRequestError(
                        "Input dimensions must be between 64 and 8192 pixels."
                    )
        except GenerationRequestError:
            raise
        except OSError as error:
            raise GenerationRequestError(
                f"The selected input image could not be read: {error}"
            ) from error

        try:
            asset_id = uuid4().hex
            extension = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[image_format]
            destination = self.input_image_directory / f"{asset_id}{extension}"
            digest = hashlib.sha256()
            try:
                with source.open("rb") as source_file, destination.open("xb") as managed_file:
                    while chunk := source_file.read(1024 * 1024):
                        digest.update(chunk)
                        managed_file.write(chunk)
            except OSError:
                destination.unlink(missing_ok=True)
                raise
            sha256 = digest.hexdigest()
            with Image.open(destination) as managed_image:
                if managed_image.format != image_format or managed_image.size != (width, height):
                    raise GenerationRequestError(
                        "The input image changed while it was being copied. Select it again."
                    )
                managed_image.verify()
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO generation_input_images (
                        asset_id, filename, file_path, width, height, sha256,
                        managed_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        source.name,
                        str(destination),
                        width,
                        height,
                        sha256,
                        sha256,
                        now,
                    ),
                )
                connection.commit()
        except GenerationRequestError:
            destination.unlink(missing_ok=True)
            raise
        except (OSError, sqlite3.Error, ValueError) as error:
            if "destination" in locals():
                destination.unlink(missing_ok=True)
            raise GenerationServiceError(
                f"Could not preserve the input image: {error}"
            ) from error
        return {
            "asset_id": asset_id,
            "filename": source.name,
            "width": width,
            "height": height,
            "sha256": sha256,
            "path": str(destination),
        }

    def store_input_image_data(self, data_url: str, filename: str = "inpainting-mask.png") -> dict[str, Any]:
        match = re.fullmatch(r"data:image/png;base64,([A-Za-z0-9+/=]+)", data_url)
        if match is None:
            raise GenerationRequestError("The inpainting mask must be a PNG image.")
        try:
            raw = base64.b64decode(match.group(1), validate=True)
            asset_id = uuid4().hex
            destination = self.input_image_directory / f"{asset_id}.png"
            with destination.open("xb") as output:
                output.write(raw)
            with Image.open(destination) as image:
                if image.format != "PNG" or image.width > 8192 or image.height > 8192:
                    raise GenerationRequestError("The inpainting mask is invalid or too large.")
                image.verify()
            # Reuse the existing integrity metadata path after validating the generated file.
            width, height = Image.open(destination).size
            sha256 = self._sha256_file(destination)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO generation_input_images (asset_id, filename, file_path, width, height, sha256, managed_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (asset_id, Path(filename).name[:128], str(destination), width, height, sha256, sha256, now),
                )
                connection.commit()
        except GenerationRequestError:
            destination.unlink(missing_ok=True)
            raise
        except (OSError, ValueError, sqlite3.Error) as error:
            if "destination" in locals(): destination.unlink(missing_ok=True)
            raise GenerationRequestError(f"Could not save the inpainting mask: {error}") from error
        return {"asset_id": asset_id, "filename": Path(filename).name[:128], "width": width,
                "height": height, "sha256": sha256, "path": str(destination)}

    def get_input_image(self, asset_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", asset_id):
            raise GenerationRequestError("Invalid input image asset ID.")
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM generation_input_images WHERE asset_id = ?",
                    (asset_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read the input image asset: {error}"
            ) from error
        if row is None:
            raise GenerationRequestError("The selected input image asset was not found.")
        path = Path(row["file_path"])
        if not path.is_file():
            raise GenerationRequestError("The selected input image file is missing.")
        try:
            actual_hash = self._sha256_file(path)
        except OSError as error:
            raise GenerationRequestError(
                "The selected input image file could not be read."
            ) from error
        if actual_hash != row["managed_sha256"]:
            raise GenerationRequestError(
                "The selected input image file was modified since it was uploaded."
            )
        return {
            "asset_id": row["asset_id"],
            "filename": row["filename"],
            "width": row["width"],
            "height": row["height"],
            "sha256": row["sha256"],
            "path": str(path),
        }

    def create(
        self,
        model: ModelRecord,
        request: GenerationRequest,
        *,
        enqueue: bool = False,
        lora_models: Sequence[ModelRecord] = (),
        vae_model: ModelRecord | None = None,
        embedding_models: Sequence[tuple[ModelRecord, bool]] = (),
    ) -> GenerationJob:
        if tuple(selection.model_id for selection in request.loras) != tuple(
            lora.id for lora in lora_models
        ):
            raise ValueError("The validated LoRA records do not match the job request.")
        lora_snapshot = [
            {
                "model_id": lora.id,
                "filename": lora.filename,
                "weight": selection.weight,
                "sha256": lora.sha256,
            }
            for selection, lora in zip(request.loras, lora_models, strict=True)
        ]
        if request.vae_id is None:
            if vae_model is not None:
                raise ValueError("Automatic VAE selection cannot include a VAE record.")
            vae_snapshot = {
                "mode": "automatic",
                "model_id": None,
                "filename": None,
                "sha256": None,
            }
        else:
            if vae_model is None:
                raise ValueError("External VAE selection requires a validated VAE record.")
            vae_snapshot = {
                "mode": "external",
                "model_id": vae_model.id,
                "filename": vae_model.filename,
                "sha256": vae_model.sha256,
            }
        embedding_snapshot = [
            {
                "model_id": embedding.id,
                "filename": embedding.filename,
                "sha256": embedding.sha256,
                "trigger_tokens": list(embedding.trigger_tokens),
                "enabled": enabled,
            }
            for embedding, enabled in embedding_models
        ]
        input_image_snapshot: dict[str, Any] | None = None
        mask_image_snapshot: dict[str, Any] | None = None
        if request.generation_mode in {"img2img", "inpaint"}:
            if not request.input_image_asset_id:
                raise ValueError("Image-to-Image requires an input image asset.")
            input_image_snapshot = self.get_input_image(request.input_image_asset_id)
            if request.generation_mode == "inpaint":
                if not request.mask_image_asset_id:
                    raise ValueError("Inpainting requires a painted mask image.")
                mask_image_snapshot = self.get_input_image(request.mask_image_asset_id)
                if (mask_image_snapshot["width"], mask_image_snapshot["height"]) != (
                    input_image_snapshot["width"], input_image_snapshot["height"]
                ):
                    raise ValueError("The inpainting mask dimensions must match the source image.")
            elif request.mask_image_asset_id is not None:
                raise ValueError("Image-to-Image jobs cannot include an inpainting mask.")
        elif request.input_image_asset_id is not None or request.mask_image_asset_id is not None:
            raise ValueError("Text-to-Image jobs cannot include an input image asset.")
        job_id = uuid4().hex
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO generation_jobs (
                        id, model_id, model_filename, prompt, negative_prompt,
                        width, height, steps, guidance_scale, seed, batch_size, scheduler,
                        loras_json, vae_json, embeddings_json, status, progress, current_step, total_steps, created_at,
                        updated_at, architecture, memory_profile,
                        generation_mode, denoising_strength,
                        input_image_asset_id, input_image_filename,
                        input_image_width, input_image_height, input_image_sha256,
                        mask_image_asset_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        model.id,
                        model.filename,
                        request.prompt,
                        request.negative_prompt,
                        request.width,
                        request.height,
                        request.steps,
                        request.guidance_scale,
                        request.seed,
                        request.batch_size,
                        request.scheduler,
                        json.dumps(lora_snapshot, sort_keys=True),
                        json.dumps(vae_snapshot, sort_keys=True),
                        json.dumps(embedding_snapshot, sort_keys=True),
                        0,
                        0,
                        request.steps * request.batch_size,
                        now,
                        now,
                        model.architecture,
                        request.memory_profile,
                        request.generation_mode,
                        request.denoising_strength,
                        input_image_snapshot["asset_id"] if input_image_snapshot else None,
                        input_image_snapshot["filename"] if input_image_snapshot else None,
                        input_image_snapshot["width"] if input_image_snapshot else None,
                        input_image_snapshot["height"] if input_image_snapshot else None,
                        input_image_snapshot["sha256"] if input_image_snapshot else None,
                        mask_image_snapshot["asset_id"] if mask_image_snapshot else None,
                    ),
                )
                if enqueue:
                    position = connection.execute(
                        "SELECT COALESCE(MAX(position), -1) + 1 FROM generation_queue"
                    ).fetchone()[0]
                    connection.execute(
                        "INSERT INTO generation_queue (job_id, position) VALUES (?, ?)",
                        (job_id, position),
                    )
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not save generation history: {error}"
            ) from error
        return self.get(job_id)

    def get(self, job_id: str) -> GenerationJob:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM generation_jobs WHERE id = ?", (job_id,)
                ).fetchone()
                images = (
                    connection.execute(
                        """
                        SELECT filename, seed FROM generation_job_images
                        WHERE job_id = ? ORDER BY image_index
                        """,
                        (job_id,),
                    ).fetchall()
                    if row is not None
                    else []
                )
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read generation history: {error}"
            ) from error
        if row is None:
            raise GenerationNotFoundError("Generation job was not found.")
        return self._job_from_row(
            row,
            tuple((image["filename"], image["seed"]) for image in images),
        )

    def list(self, limit: int = 50) -> list[GenerationJob]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT * FROM generation_jobs
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                image_rows = connection.execute(
                    """
                    SELECT job_id, filename, seed FROM generation_job_images
                    ORDER BY job_id, image_index
                    """
                ).fetchall()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read generation history: {error}"
            ) from error
        images_by_job: dict[str, list[tuple[str, int]]] = {}
        for image in image_rows:
            images_by_job.setdefault(image["job_id"], []).append(
                (image["filename"], image["seed"])
            )
        return [
            self._job_from_row(
                row,
                tuple(images_by_job.get(row["id"], ())),
            )
            for row in rows
        ]

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status in {
            "queued",
            "loading_model",
            "running",
            "cancelling",
        }:
            raise GenerationConflictError(
                "An active generation cannot be removed from history."
            )
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM generation_jobs WHERE id = ?",
                    (job_id,),
                )
                if cursor.rowcount == 0:
                    raise GenerationNotFoundError("Generation job was not found.")
                connection.execute(
                    "DELETE FROM generation_queue WHERE job_id = ?", (job_id,)
                )
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not remove the generation history entry: {error}"
            ) from error

    def delete_image(self, job_id: str) -> GenerationJob:
        job = self.get(job_id)
        if job.status in {"queued", "loading_model", "running", "cancelling"}:
            raise GenerationConflictError("Images from an active batch cannot be deleted yet.")
        if not job.image_filenames or job.output_filename != f"{job_id}.png":
            raise GenerationNotFoundError("This generation has no completed image.")
        try:
            for filename in job.image_filenames:
                (self.gallery_directory / filename).unlink(missing_ok=True)
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM generation_job_images WHERE job_id = ?",
                    (job_id,),
                )
                cursor = connection.execute(
                    """
                    UPDATE generation_jobs
                    SET output_filename = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        None,
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        job_id,
                    ),
                )
                if cursor.rowcount == 0:
                    raise GenerationNotFoundError("Generation job was not found.")
                connection.commit()
        except (OSError, sqlite3.Error) as error:
            raise GenerationServiceError(
                f"Could not delete the generated image: {error}"
            ) from error
        return self.get(job_id)

    def update(self, job_id: str, **values: Any) -> GenerationJob:
        if not values or not values.keys() <= self._UPDATE_COLUMNS:
            raise ValueError("Unsupported generation history update.")
        updates = {**values, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        assignments = ", ".join(f"{column} = ?" for column in updates)
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    f"UPDATE generation_jobs SET {assignments} WHERE id = ?",
                    (*updates.values(), job_id),
                )
                if cursor.rowcount == 0:
                    raise GenerationNotFoundError("Generation job was not found.")
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not update generation history: {error}"
            ) from error
        return self.get(job_id)

    def mark_cancelling(self, job_id: str) -> GenerationJob:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'cancelling', updated_at = ?
                    WHERE id = ? AND status IN (
                        'queued', 'loading_model', 'running', 'cancelling'
                    )
                    """,
                    (timestamp, job_id),
                )
                row = connection.execute(
                    "SELECT * FROM generation_jobs WHERE id = ?", (job_id,)
                ).fetchone()
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not update generation history: {error}"
            ) from error
        if row is None:
            raise GenerationNotFoundError("Generation job was not found.")
        return self._job_from_row(row)

    def image_path(self, job_id: str) -> Path:
        return self.image_path_for_index(job_id, 0)

    def image_path_for_index(self, job_id: str, image_index: int) -> Path:
        job = self.get(job_id)
        if image_index < 0:
            raise GenerationNotFoundError("This generated image is not available.")
        if image_index >= len(job.image_filenames):
            raise GenerationNotFoundError("This generated image is not available.")
        image_path = self.gallery_directory / job.image_filenames[image_index]
        if not image_path.is_file():
            raise GenerationNotFoundError("The generated image is no longer available.")
        return image_path

    def store_generated_image_as_input(self, job_id: str, image_index: int) -> dict[str, Any]:
        return self.store_input_image(str(self.image_path_for_index(job_id, image_index)))

    def publish_image(
        self,
        job_id: str,
        image_index: int,
        filename: str,
        seed: int,
        temporary_path: Path,
    ) -> Path:
        output_path = self.gallery_directory / filename
        moved = False
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT status FROM generation_jobs WHERE id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    raise GenerationNotFoundError("Generation job was not found.")
                if row["status"] not in {"running", "loading_model", "cancelling"}:
                    raise GenerationConflictError(
                        "This generation is no longer accepting completed images."
                    )
                os.replace(temporary_path, output_path)
                moved = True
                connection.execute(
                    """
                    INSERT INTO generation_job_images
                        (job_id, image_index, filename, seed)
                    VALUES (?, ?, ?, ?)
                    """,
                    (job_id, image_index, filename, seed),
                )
                connection.execute(
                    """
                    UPDATE generation_jobs
                    SET output_filename = COALESCE(output_filename, ?), updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        filename,
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        job_id,
                    ),
                )
                connection.commit()
        except (sqlite3.Error, OSError):
            if moved:
                output_path.unlink(missing_ok=True)
            raise
        return output_path

    def update_preview(
        self,
        job_id: str,
        image_index: int,
        step: int,
        image: Image.Image,
    ) -> None:
        filename = f"{job_id}-{image_index:02d}-{step:04d}.jpg"
        output_path = self.preview_directory / filename
        temporary_path = self.preview_directory / f".{filename}.tmp"
        try:
            image.save(temporary_path, format="JPEG", quality=78, optimize=False)
            os.replace(temporary_path, output_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def latest_preview_path(self, job_id: str, image_index: int) -> Path:
        job = self.get(job_id)
        if job.status not in {"loading_model", "running", "cancelling"}:
            raise GenerationNotFoundError("This generation has no live preview.")
        if image_index < 0 or image_index >= job.batch_size:
            raise GenerationNotFoundError("This batch image is not available.")
        previews = sorted(
            self.preview_directory.glob(f"{job_id}-{image_index:02d}-*.jpg")
        )
        if not previews:
            raise GenerationNotFoundError("A preview for this image is not available yet.")
        return previews[-1]

    def cleanup_previews(self, job_id: str) -> None:
        for pattern in (f"{job_id}-*.jpg", f".{job_id}-*.jpg.tmp"):
            for preview in self.preview_directory.glob(pattern):
                try:
                    preview.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove temporary generation preview %s", preview)

    def add_to_queue(self, job_id: str) -> None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT COALESCE(MAX(position), -1) + 1 FROM generation_queue"
                ).fetchone()
                connection.execute(
                    "INSERT INTO generation_queue (job_id, position) VALUES (?, ?)",
                    (job_id, row[0]),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not add the generation to the queue: {error}"
            ) from error

    def is_queue_entry(self, job_id: str) -> bool:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT 1 FROM generation_queue WHERE job_id = ?", (job_id,)
                ).fetchone()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not inspect the generation queue: {error}"
            ) from error
        return row is not None

    def queue_entries(self) -> list[tuple[GenerationJob, int, float | None]]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT g.*, q.position
                    FROM generation_queue q
                    JOIN generation_jobs g ON g.id = q.job_id
                    ORDER BY q.position, g.created_at, g.id
                    """
                ).fetchall()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read the generation queue: {error}"
            ) from error
        entries: list[tuple[GenerationJob, int, float | None]] = []
        for row in rows:
            job = self.get(row["id"])
            entries.append(
                (job, row["position"], self.estimated_duration(job))
            )
        return entries

    def queue_is_paused(self) -> bool:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT paused FROM generation_queue_settings WHERE singleton = 1"
                ).fetchone()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read queue processing state: {error}"
            ) from error
        if row is None:
            raise GenerationServiceError("Queue processing state is unavailable.")
        return bool(row["paused"])

    def set_queue_paused(self, paused: bool) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE generation_queue_settings SET paused = ?
                    WHERE singleton = 1
                    """,
                    (int(paused),),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not save queue processing state: {error}"
            ) from error

    def next_queued_job(self) -> GenerationJob | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT g.id FROM generation_queue q
                    JOIN generation_jobs g ON g.id = q.job_id
                    WHERE g.status = 'queued'
                    ORDER BY q.position, g.created_at, g.id LIMIT 1
                    """
                ).fetchone()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not read the next queued generation: {error}"
            ) from error
        return self.get(row["id"]) if row is not None else None

    def claim_next_queued_job(self) -> GenerationJob | None:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                state = connection.execute(
                    "SELECT paused FROM generation_queue_settings WHERE singleton = 1"
                ).fetchone()
                if state is None or state["paused"]:
                    connection.rollback()
                    return None
                row = connection.execute(
                    """
                    SELECT g.id FROM generation_queue q
                    JOIN generation_jobs g ON g.id = q.job_id
                    WHERE g.status = 'queued'
                    ORDER BY q.position, g.created_at, g.id LIMIT 1
                    """
                ).fetchone()
                if row is None:
                    connection.commit()
                    return None
                updated = connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'loading_model', updated_at = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        row["id"],
                    ),
                )
                if updated.rowcount != 1:
                    connection.rollback()
                    return None
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not claim the next queued generation: {error}"
            ) from error
        return self.get(row["id"])

    def has_queued_jobs(self) -> bool:
        return self.next_queued_job() is not None

    def remove_queue_entry(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status not in {"completed", "failed", "cancelled"}:
            raise GenerationConflictError(
                "Only completed, failed, or cancelled queue entries can be removed."
            )
        try:
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM generation_queue WHERE job_id = ?", (job_id,)
                )
                if connection.total_changes == 0:
                    raise GenerationNotFoundError("Queue entry was not found.")
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not remove the queue entry: {error}"
            ) from error

    def reorder_queue(self, job_ids: list[str]) -> None:
        if len(job_ids) != len(set(job_ids)):
            raise GenerationRequestError("Queue order contains duplicate job IDs.")
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                queued_ids = [
                    row["id"]
                    for row in connection.execute(
                        """
                        SELECT g.id FROM generation_queue q
                        JOIN generation_jobs g ON g.id = q.job_id
                        WHERE g.status = 'queued'
                        ORDER BY q.position
                        """
                    )
                ]
                if set(job_ids) != set(queued_ids):
                    raise GenerationConflictError(
                        "Queue order must include every pending job exactly once."
                    )
                for position, job_id in enumerate(job_ids):
                    connection.execute(
                        "UPDATE generation_queue SET position = ? WHERE job_id = ?",
                        (position, job_id),
                    )
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not reorder queued generations: {error}"
            ) from error

    def estimated_duration(self, job: GenerationJob) -> float | None:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT duration_seconds FROM generation_jobs
                    WHERE status = 'completed' AND duration_seconds IS NOT NULL
                      AND model_id = ? AND width = ? AND height = ?
                      AND steps = ? AND guidance_scale = ? AND scheduler = ?
                      AND batch_size = ?
                    ORDER BY created_at DESC LIMIT 20
                    """,
                    (
                        job.model_id,
                        job.width,
                        job.height,
                        job.steps,
                        job.guidance_scale,
                        job.scheduler,
                        job.batch_size,
                    ),
                ).fetchall()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not estimate generation duration: {error}"
            ) from error
        if len(rows) < 3:
            return None
        return float(median(row["duration_seconds"] for row in rows))

    def complete(
        self,
        job_id: str,
        image_files: list[tuple[str, int]],
        duration_seconds: float,
    ) -> GenerationJob:
        if not image_files:
            raise ValueError("A completed generation must contain an image.")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "DELETE FROM generation_job_images WHERE job_id = ?", (job_id,)
                )
                connection.executemany(
                    """
                    INSERT INTO generation_job_images
                        (job_id, image_index, filename, seed)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (job_id, index, filename, seed)
                        for index, (filename, seed) in enumerate(image_files)
                    ],
                )
                cursor = connection.execute(
                    """
                    UPDATE generation_jobs
                    SET status = 'completed', progress = 1, output_filename = ?,
                        current_step = total_steps, error = NULL,
                        duration_seconds = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (image_files[0][0], duration_seconds, now, job_id),
                )
                if cursor.rowcount == 0:
                    raise GenerationNotFoundError("Generation job was not found.")
                connection.commit()
        except sqlite3.Error as error:
            raise GenerationServiceError(
                f"Could not save completed generation: {error}"
            ) from error
        return self.get(job_id)


class GenerationCoordinator:
    def __init__(
        self,
        model_manager: ModelManager,
        store: GenerationStore,
        engine: InferenceEngine,
    ) -> None:
        self.model_manager = model_manager
        self.store = store
        self.engine = engine
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fisalia-inference",
        )
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[None]] = {}
        self._loaded_model_id: int | None = None
        self._loaded_model_filename: str | None = None
        self._pipeline_loaded = False
        self._runtime_status = "unloaded"
        self._generation_status = "idle"
        self._queue_paused = True
        self._stopping = False

    @classmethod
    def from_environment(
        cls,
        model_manager: ModelManager,
        engine: InferenceEngine,
    ) -> "GenerationCoordinator":
        return cls(model_manager, GenerationStore.from_environment(), engine)

    @property
    def gallery_directory(self) -> str:
        return str(self.store.gallery_directory)

    def store_input_image(self, source_path: str) -> dict[str, Any]:
        return self.store.store_input_image(source_path)

    def store_input_image_data(self, data_url: str, filename: str) -> dict[str, Any]:
        return self.store.store_input_image_data(data_url, filename)

    def store_generated_image_as_input(self, job_id: str, image_index: int) -> dict[str, Any]:
        return self.store.store_generated_image_as_input(job_id, image_index)

    def system_info(self) -> dict[str, Any]:
        info = self.engine.system_info()
        info.setdefault("torch_allocated_vram_bytes", None)
        info.setdefault("torch_reserved_vram_bytes", None)
        info.setdefault("system_gpu_used_vram_bytes", None)
        info.setdefault("system_gpu_total_vram_bytes", None)
        info.setdefault("gpu_utilization_percent", None)
        with self._lock:
            info.update(
                {
                    "current_generation_status": self._generation_status,
                    "pipeline_status": self._pipeline_status(),
                    "pipeline_loaded": self._pipeline_loaded,
                    "loaded_model_id": self._loaded_model_id,
                    "loaded_model_filename": self._loaded_model_filename,
                }
            )
        vae_runtime = getattr(self.engine, "vae_runtime", None)
        if callable(vae_runtime):
            info.update(vae_runtime())
        else:
            info.update({
                "vae_status": "automatic",
                "vae_model_id": None,
                "vae_filename": None,
            })
        return info

    def model_runtime(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_id": self._loaded_model_id,
                "model_filename": self._loaded_model_filename,
                "status": self._pipeline_status(),
                "generation_status": self._generation_status,
            }

    def _pipeline_status(self) -> str:
        if self._runtime_status in {"loading", "unloading", "error"}:
            return self._runtime_status
        return "loaded" if self._pipeline_loaded else "unloaded"

    def _active_job_exists(self) -> bool:
        return any(not future.done() for future in self._futures.values())

    def _validated_checkpoint(self, model_id: int) -> ModelRecord:
        model = self.model_manager.get_model(model_id)
        if model.model_type != "checkpoint":
            raise GenerationRequestError(
                "Text-to-image currently supports checkpoint models only."
            )
        if model.architecture not in {
            "Stable Diffusion 1.5",
            "Stable Diffusion XL",
        }:
            raise GenerationRequestError(
                "Select a checkpoint identified as Stable Diffusion 1.5 or Stable Diffusion XL."
            )
        if model.architecture_source not in {"inferred", "user_confirmed"}:
            raise GenerationRequestError(
                "Confirm this checkpoint as Stable Diffusion 1.5 or Stable Diffusion XL "
                "in Model Library before loading it."
            )
        if not model.file_exists or not Path(model.file_path).is_file():
            raise GenerationRequestError(
                "The managed checkpoint file is missing. Re-import the model."
            )
        return model

    def _validated_loras(
        self,
        selections: Sequence[LoRASelection],
        checkpoint_architecture: str = "Stable Diffusion 1.5",
    ) -> list[ModelRecord]:
        models: list[ModelRecord] = []
        for selection in selections:
            model = self.model_manager.get_model(selection.model_id)
            if model.model_type != "lora":
                raise GenerationRequestError(
                    f"'{model.filename}' is not registered as a LoRA."
                )
            if model.architecture != checkpoint_architecture or (
                model.architecture_source not in {"inferred", "user_confirmed"}
            ):
                raise GenerationRequestError(
                    f"LoRA '{model.filename}' is not verified for "
                    f"{checkpoint_architecture}. It is not compatible with "
                    "the selected checkpoint architecture."
                )
            if not model.file_exists or not Path(model.file_path).is_file():
                raise GenerationRequestError(
                    f"The selected LoRA '{model.filename}' is missing. Re-import it."
                )
            models.append(model)
        return models

    def _validated_vae(
        self,
        vae_id: int | None,
        checkpoint_architecture: str = "Stable Diffusion 1.5",
    ) -> ModelRecord | None:
        if vae_id is None:
            return None
        model = self.model_manager.get_model(vae_id)
        if model.model_type != "vae":
            raise GenerationRequestError(f"'{model.filename}' is not registered as a VAE.")
        if model.architecture != checkpoint_architecture or (
            model.architecture_source not in {"inferred", "user_confirmed"}
        ):
            raise GenerationRequestError(
                f"VAE '{model.filename}' is not verified for Stable Diffusion "
                "1.5. Confirm its architecture in Model Library before use."
            )
        if not model.file_exists or not Path(model.file_path).is_file():
            raise GenerationRequestError(
                f"The selected VAE '{model.filename}' is missing. Re-import it."
            )
        try:
            digest = hashlib.sha256()
            with Path(model.file_path).open("rb") as vae_file:
                for chunk in iter(lambda: vae_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != model.sha256:
                raise GenerationRequestError(
                    f"The selected VAE '{model.filename}' was modified. Re-import it."
                )
        except OSError as error:
            raise GenerationRequestError(
                f"The selected VAE '{model.filename}' could not be read."
            ) from error
        return model

    def _validated_vae_snapshot(
        self,
        snapshot: GenerationVAE,
        checkpoint_architecture: str = "Stable Diffusion 1.5",
    ) -> ModelRecord | None:
        if snapshot.mode == "automatic":
            return None
        if snapshot.model_id is None or snapshot.filename is None or snapshot.sha256 is None:
            raise GenerationRequestError("The queued job has an invalid VAE snapshot.")
        model = self.model_manager.get_model(snapshot.model_id)
        if model.model_type != "vae":
            raise GenerationRequestError(
                f"The queued VAE '{snapshot.filename}' is no longer a compatible VAE."
            )
        if model.architecture != checkpoint_architecture:
            raise GenerationRequestError(
                f"The queued VAE '{snapshot.filename}' is incompatible with "
                f"{checkpoint_architecture}."
            )
        if model.filename != snapshot.filename:
            raise GenerationRequestError(
                "The queued VAE name changed since the job was submitted."
            )
        if model.sha256 != snapshot.sha256:
            raise GenerationRequestError(
                "The queued VAE file changed since the job was submitted."
            )
        if not model.file_exists or not Path(model.file_path).is_file():
            raise GenerationRequestError(
                f"The queued VAE '{snapshot.filename}' is missing."
            )
        try:
            digest = hashlib.sha256()
            with Path(model.file_path).open("rb") as vae_file:
                for chunk in iter(lambda: vae_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_hash = digest.hexdigest()
        except OSError as error:
            raise GenerationRequestError(
                f"The queued VAE '{snapshot.filename}' could not be read."
            ) from error
        if actual_hash != snapshot.sha256:
            raise GenerationRequestError(
                f"The queued VAE '{snapshot.filename}' was modified since the job was submitted."
            )
        return model

    def _validated_embeddings(
        self,
        selections: Sequence[EmbeddingSelection],
        checkpoint_architecture: str = "Stable Diffusion 1.5",
    ) -> list[tuple[ModelRecord, bool]]:
        models: list[tuple[ModelRecord, bool]] = []
        for selection in selections:
            model = self.model_manager.get_model(selection.model_id)
            if checkpoint_architecture == "Stable Diffusion XL":
                raise GenerationRequestError(
                    "SDXL textual inversion embeddings are not supported in this milestone."
                )
            if model.model_type != "embedding":
                raise GenerationRequestError(
                    f"'{model.filename}' is not registered as an embedding."
                )
            if model.architecture != "Stable Diffusion 1.5" or (
                model.architecture_source not in {"inferred", "user_confirmed"}
            ):
                raise GenerationRequestError(
                    f"Embedding '{model.filename}' is not verified for Stable Diffusion "
                    "1.5. Confirm its architecture in Model Library before use."
                )
            if not model.file_exists or not Path(model.file_path).is_file():
                raise GenerationRequestError(
                    f"The selected embedding '{model.filename}' is missing. Re-import it."
                )
            try:
                actual_hash = hashlib.sha256(
                    Path(model.file_path).read_bytes()
                ).hexdigest()
            except OSError as error:
                raise GenerationRequestError(
                    f"The selected embedding '{model.filename}' could not be read."
                ) from error
            if actual_hash != model.sha256:
                raise GenerationRequestError(
                    f"The selected embedding '{model.filename}' was modified. Re-import it."
                )
            models.append((model, selection.enabled))
        return models

    def _validated_embedding_snapshot(
        self,
        embeddings: tuple[GenerationEmbedding, ...],
        checkpoint_architecture: str = "Stable Diffusion 1.5",
    ) -> list[tuple[ModelRecord, bool]]:
        if checkpoint_architecture == "Stable Diffusion XL" and embeddings:
            raise GenerationRequestError(
                "SDXL textual inversion embeddings are not supported in this milestone."
            )
        models: list[tuple[ModelRecord, bool]] = []
        for snapshot in embeddings:
            model = self.model_manager.get_model(snapshot.model_id)
            if model.model_type != "embedding":
                raise GenerationRequestError(
                    f"The queued embedding '{snapshot.filename}' is no longer an embedding."
                )
            if model.filename != snapshot.filename:
                raise GenerationRequestError(
                    "The queued embedding name changed since the job was submitted."
                )
            if model.sha256 != snapshot.sha256:
                raise GenerationRequestError(
                    "The queued embedding file changed since the job was submitted."
                )
            if not model.file_exists or not Path(model.file_path).is_file():
                raise GenerationRequestError(
                    f"The queued embedding '{snapshot.filename}' is missing."
                )
            try:
                actual_hash = hashlib.sha256(
                    Path(model.file_path).read_bytes()
                ).hexdigest()
            except OSError as error:
                raise GenerationRequestError(
                    f"The queued embedding '{snapshot.filename}' could not be read."
                ) from error
            if actual_hash != snapshot.sha256:
                raise GenerationRequestError(
                    f"The queued embedding '{snapshot.filename}' was modified."
                )
            models.append((model, snapshot.enabled))
        return models

    def load_model(self, model_id: int) -> dict[str, Any]:
        model = self._validated_checkpoint(model_id)
        with self._lock:
            if self._active_job_exists():
                raise GenerationConflictError(
                    "Wait for the current generation to finish before loading a model."
                )
            if self._runtime_status in {"loading", "unloading"}:
                raise GenerationConflictError(
                    "Another model runtime operation is already in progress."
                )
            if self._loaded_model_id == model.id and self._runtime_status == "loaded":
                return {
                    "model_id": self._loaded_model_id,
                    "model_filename": self._loaded_model_filename,
                    "status": self._runtime_status,
                    "generation_status": self._generation_status,
                }
            previous_model_id = self._loaded_model_id
            switching_models = previous_model_id is not None
            self._runtime_status = "unloading" if switching_models else "loading"

        try:
            if switching_models:
                self.engine.unload_model()
                with self._lock:
                    self._loaded_model_id = None
                    self._loaded_model_filename = None
                    self._pipeline_loaded = False
                    self._runtime_status = "loading"
            self.engine.load_model(model)
        except InferenceUnavailableError as error:
            with self._lock:
                self._loaded_model_id = None
                self._loaded_model_filename = None
                self._pipeline_loaded = False
                self._runtime_status = "error"
            raise GenerationUnavailableError(str(error)) from error
        except (ImportError, ModuleNotFoundError) as error:
            with self._lock:
                self._loaded_model_id = None
                self._loaded_model_filename = None
                self._pipeline_loaded = False
                self._runtime_status = "error"
            raise GenerationUnavailableError(
                "A required inference runtime dependency is missing. Open Settings > Runtime "
                f"to repair the managed runtime. Details: {error}"
            ) from error
        except Exception:
            with self._lock:
                self._loaded_model_id = None
                self._loaded_model_filename = None
                self._pipeline_loaded = False
                self._runtime_status = "error"
            raise

        with self._lock:
            self._loaded_model_id = model.id
            self._loaded_model_filename = model.filename
            self._pipeline_loaded = True
            self._runtime_status = "loaded"
            return {
                "model_id": self._loaded_model_id,
                "model_filename": self._loaded_model_filename,
                "status": self._runtime_status,
                "generation_status": self._generation_status,
            }

    def unload_model(self, model_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._active_job_exists():
                raise GenerationConflictError(
                    "Wait for the current generation to finish before unloading a model."
                )
            if model_id is not None and self._loaded_model_id not in {None, model_id}:
                raise GenerationConflictError(
                    "The requested model is not the checkpoint currently loaded."
                )
            if self._runtime_status in {"loading", "unloading"}:
                raise GenerationConflictError(
                    "Another model runtime operation is already in progress."
                )
            if self._loaded_model_id is None and self._runtime_status == "unloaded":
                return {
                    "model_id": None,
                    "model_filename": None,
                    "status": self._runtime_status,
                    "generation_status": self._generation_status,
                }
            self._runtime_status = "unloading"

        try:
            self.engine.unload_model()
        except InferenceUnavailableError as error:
            with self._lock:
                self._runtime_status = "error"
            raise GenerationUnavailableError(str(error)) from error
        except Exception:
            with self._lock:
                self._runtime_status = "error"
            raise

        with self._lock:
            self._loaded_model_id = None
            self._loaded_model_filename = None
            self._pipeline_loaded = False
            self._runtime_status = "unloaded"
            return {
                "model_id": None,
                "model_filename": None,
                "status": self._runtime_status,
                "generation_status": self._generation_status,
            }

    def start(self, request: GenerationRequest) -> GenerationJob:
        model = self._validated_checkpoint(request.model_id)
        lora_models = self._validated_loras(request.loras, model.architecture)
        vae_model = self._validated_vae(request.vae_id, model.architecture)
        embedding_models = self._validated_embeddings(
            request.embeddings, model.architecture
        )
        system_info = self.engine.system_info()
        if not system_info.get("cuda_available"):
            detail = system_info.get("runtime_error") or "CUDA is not available."
            raise GenerationUnavailableError(str(detail))

        seeded_request = request.model_copy(
            update={"seed": request.seed if request.seed is not None else secrets.randbits(32)}
        )
        cancel_event = threading.Event()
        with self._lock:
            if self._active_job_exists():
                raise GenerationConflictError(
                    "A generation is already queued or running."
                )
            if not self._queue_paused and self.store.has_queued_jobs():
                raise GenerationConflictError(
                    "The generation queue is processing. Add work from the Queue page."
                )
            if self._runtime_status in {"loading", "unloading"}:
                raise GenerationConflictError(
                    "Wait for the model runtime operation to finish."
                )
            job = self.store.create(
                model,
                seeded_request,
                lora_models=lora_models,
                vae_model=vae_model,
                embedding_models=embedding_models,
            )
            self._runtime_status = "queued"
            self._generation_status = "queued"
            self._cancel_events[job.id] = cancel_event
            try:
                self._futures[job.id] = self._executor.submit(
                    self._run_job,
                    job.id,
                    seeded_request,
                    cancel_event,
                )
            except RuntimeError as error:
                self._cancel_events.pop(job.id, None)
                self.store.update(
                    job.id,
                    status="failed",
                    error=f"Could not start the inference worker: {error}",
                )
                self._runtime_status = (
                    "loaded" if self._loaded_model_id is not None else "unloaded"
                )
                self._generation_status = "idle"
                raise GenerationUnavailableError(
                    "The inference worker is shutting down."
                ) from error
        return self.store.get(job.id)

    def get(self, job_id: str) -> GenerationJob:
        return self.store.get(job_id)

    def history(self, limit: int = 50) -> list[GenerationJob]:
        return self.store.list(limit)

    def queue_status(self) -> dict[str, Any]:
        items = self.store.queue_entries()
        with self._lock:
            active_job_id = next(
                (
                    job_id
                    for job_id, future in self._futures.items()
                    if not future.done() and self.store.is_queue_entry(job_id)
                ),
                None,
            )
            paused = self.store.queue_is_paused()
        return {
            "paused": paused,
            "active_job_id": active_job_id,
            "items": items,
        }

    def enqueue(self, request: GenerationRequest) -> GenerationJob:
        model = self._validated_checkpoint(request.model_id)
        lora_models = self._validated_loras(request.loras, model.architecture)
        vae_model = self._validated_vae(request.vae_id, model.architecture)
        embedding_models = self._validated_embeddings(
            request.embeddings, model.architecture
        )
        seeded_request = request.model_copy(
            update={
                "seed": request.seed
                if request.seed is not None
                else secrets.randbits(32)
            }
        )
        with self._lock:
            if self._stopping:
                raise GenerationUnavailableError("The inference worker is shutting down.")
            job = self.store.create(
                model,
                seeded_request,
                enqueue=True,
                lora_models=lora_models,
                vae_model=vae_model,
                embedding_models=embedding_models,
            )
        self._dispatch_next_queue_job()
        return self.store.get(job.id)

    def start_queue(self) -> None:
        system_info = self.engine.system_info()
        if not system_info.get("cuda_available"):
            detail = system_info.get("runtime_error") or "CUDA is not available."
            raise GenerationUnavailableError(str(detail))
        with self._lock:
            if self._stopping:
                raise GenerationUnavailableError("The inference worker is shutting down.")
            self._queue_paused = False
            self.store.set_queue_paused(False)
        self._dispatch_next_queue_job()

    def pause_queue(self) -> None:
        with self._lock:
            self._queue_paused = True
            self.store.set_queue_paused(True)

    def reorder_queue(self, job_ids: list[str]) -> None:
        with self._lock:
            self.store.reorder_queue(job_ids)

    def remove_queue_entry(self, job_id: str) -> None:
        self.store.remove_queue_entry(job_id)

    def retry_queue_job(self, job_id: str) -> GenerationJob:
        failed_job = self.store.get(job_id)
        if failed_job.status != "failed":
            raise GenerationConflictError("Only failed generation jobs can be retried.")
        model = self._validated_checkpoint(failed_job.model_id)
        request = GenerationRequest(
            model_id=failed_job.model_id,
            prompt=failed_job.prompt,
            negative_prompt=failed_job.negative_prompt,
            width=failed_job.width,
            height=failed_job.height,
            steps=failed_job.steps,
            guidance_scale=failed_job.guidance_scale,
            seed=failed_job.seed,
            scheduler=failed_job.scheduler,
            batch_size=failed_job.batch_size,
            vae_id=failed_job.vae.model_id if failed_job.vae.mode == "external" else None,
            generation_mode=failed_job.generation_mode,
            denoising_strength=failed_job.denoising_strength,
            input_image_asset_id=failed_job.input_image_asset_id,
            loras=[
                LoRASelection(model_id=lora.model_id, weight=lora.weight)
                for lora in failed_job.loras
            ],
            architecture=(
                "Stable Diffusion XL"
                if failed_job.architecture == "Stable Diffusion XL"
                else "Stable Diffusion 1.5"
            ),
            memory_profile=(
                "low_vram"
                if failed_job.memory_profile == "low_vram"
                else "balanced"
            ),
            embeddings=[
                EmbeddingSelection(
                    model_id=embedding.model_id,
                    enabled=embedding.enabled,
                )
                for embedding in failed_job.embeddings
            ],
        )
        lora_models = self._validated_loras(request.loras, model.architecture)
        vae_model = self._validated_vae_snapshot(
            failed_job.vae, model.architecture
        )
        embedding_models = self._validated_embedding_snapshot(
            failed_job.embeddings, model.architecture
        )
        with self._lock:
            if self._stopping:
                raise GenerationUnavailableError("The inference worker is shutting down.")
            retried = self.store.create(
                model,
                request,
                enqueue=True,
                lora_models=lora_models,
                vae_model=vae_model,
                embedding_models=embedding_models,
            )
        self._dispatch_next_queue_job()
        return self.store.get(retried.id)

    def _dispatch_next_queue_job(self) -> None:
        with self._lock:
            if (
                self._stopping
                or self._queue_paused
                or self._active_job_exists()
                or self._runtime_status in {"loading", "unloading"}
            ):
                return
            job = self.store.claim_next_queued_job()
            if job is None:
                return
            request = GenerationRequest(
                model_id=job.model_id,
                prompt=job.prompt,
                negative_prompt=job.negative_prompt,
                width=job.width,
                height=job.height,
                steps=job.steps,
                guidance_scale=job.guidance_scale,
                seed=job.seed,
                scheduler=job.scheduler,
                batch_size=job.batch_size,
                vae_id=job.vae.model_id if job.vae.mode == "external" else None,
                generation_mode=job.generation_mode,
                denoising_strength=job.denoising_strength,
                input_image_asset_id=job.input_image_asset_id,
                architecture=(
                    "Stable Diffusion XL"
                    if job.architecture == "Stable Diffusion XL"
                    else "Stable Diffusion 1.5"
                ),
                memory_profile=(
                    "low_vram"
                    if job.memory_profile == "low_vram"
                    else "balanced"
                ),
                loras=[
                    LoRASelection(model_id=lora.model_id, weight=lora.weight)
                    for lora in job.loras
                ],
                embeddings=[
                    EmbeddingSelection(
                        model_id=embedding.model_id,
                        enabled=embedding.enabled,
                    )
                    for embedding in job.embeddings
                ],
            )
            cancel_event = threading.Event()
            self._cancel_events[job.id] = cancel_event
            self._runtime_status = "queued"
            self._generation_status = "queued"
            try:
                self._futures[job.id] = self._executor.submit(
                    self._run_job,
                    job.id,
                    request,
                    cancel_event,
                )
            except RuntimeError as error:
                self._cancel_events.pop(job.id, None)
                self.store.update(
                    job.id,
                    status="failed",
                    error=f"Could not start the inference worker: {error}",
                )
                self._runtime_status = (
                    "loaded" if self._loaded_model_id is not None else "unloaded"
                )
                self._generation_status = "idle"

    def cancel(self, job_id: str) -> GenerationJob:
        job = self.store.get(job_id)
        if job.status not in {"queued", "loading_model", "running", "cancelling"}:
            return job

        should_dispatch = False
        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            future = self._futures.get(job_id)
            if cancel_event is None:
                if job.status == "queued" and self.store.is_queue_entry(job_id):
                    job = self.store.update(
                        job_id,
                        status="cancelled",
                        error=None,
                        duration_seconds=0.0,
                    )
                    should_dispatch = True
                else:
                    return self.store.get(job_id)
            else:
                cancel_event.set()
                if future is not None and future.cancel():
                    job = self.store.update(
                        job_id,
                        status="cancelled",
                        error=None,
                        duration_seconds=0.0,
                    )
                    self._cancel_events.pop(job_id, None)
                    self._futures.pop(job_id, None)
                    self._runtime_status = (
                        "loaded" if self._loaded_model_id is not None else "unloaded"
                    )
                    self._generation_status = "idle"
                    should_dispatch = True
                else:
                    job = self.store.mark_cancelling(job_id)
                    self._runtime_status = "cancelling"
                    self._generation_status = "cancelling"
        if should_dispatch:
            self._dispatch_next_queue_job()
        return job

    def delete_history(self, job_id: str) -> None:
        self.store.delete(job_id)

    def delete_image(self, job_id: str) -> GenerationJob:
        return self.store.delete_image(job_id)

    def _run_job(
        self,
        job_id: str,
        request: GenerationRequest,
        cancel_event: threading.Event,
    ) -> None:
        temporary_paths: list[Path] = []
        started_at = time.perf_counter()
        try:
            if cancel_event.is_set():
                raise GenerationCancelled("Generation was cancelled.")
            model = self._validated_checkpoint(request.model_id)
            lora_models = self._validated_loras(request.loras, model.architecture)
            job_snapshot = self.store.get(job_id)
            vae_model = self._validated_vae_snapshot(
                job_snapshot.vae, model.architecture
            )
            embedding_models = self._validated_embedding_snapshot(
                job_snapshot.embeddings, model.architecture
            )
            logger.info(
                "Generation %s: preparing %s job with model %s, %dx%d, %d steps, batch %d, scheduler %s",
                job_id,
                job_snapshot.generation_mode,
                model.filename,
                request.width,
                request.height,
                request.steps,
                request.batch_size,
                request.scheduler,
            )
            input_image = None
            input_mask = None
            if job_snapshot.generation_mode in {"img2img", "inpaint"}:
                if not job_snapshot.input_image_asset_id:
                    raise GenerationRequestError(
                        "The queued Image-to-Image job has no input image snapshot."
                    )
                input_image = self.store.get_input_image(
                    job_snapshot.input_image_asset_id
                )
                if (
                    input_image["sha256"] != job_snapshot.input_image_sha256
                    or input_image["width"] != job_snapshot.input_image_width
                    or input_image["height"] != job_snapshot.input_image_height
                ):
                    raise GenerationRequestError(
                        "The queued input image no longer matches its saved snapshot."
                    )
                if job_snapshot.generation_mode == "inpaint":
                    if not job_snapshot.mask_image_asset_id:
                        raise GenerationRequestError("The queued inpainting mask is missing.")
                    input_mask = self.store.get_input_image(job_snapshot.mask_image_asset_id)
            self.store.update(job_id, status="loading_model", error=None)
            with self._lock:
                self._generation_status = "loading_model"
                previous_model_id = self._loaded_model_id
                switching_models = (
                    previous_model_id is not None and previous_model_id != model.id
                )
                self._runtime_status = (
                    "unloading" if switching_models else "loading"
                )
            if switching_models:
                logger.info(
                    "Generation %s: unloading the previous model before loading %s",
                    job_id,
                    model.filename,
                )
                try:
                    self.engine.unload_model()
                except Exception:
                    with self._lock:
                        self._loaded_model_id = None
                        self._loaded_model_filename = None
                        self._pipeline_loaded = False
                        self._runtime_status = "error"
                    raise
                with self._lock:
                    self._loaded_model_id = None
                    self._loaded_model_filename = None
                    self._pipeline_loaded = False
                    self._runtime_status = "loading"
            logger.info("Generation %s: loading model %s", job_id, model.filename)
            self.engine.load_model(model)
            with self._lock:
                self._loaded_model_id = model.id
                self._loaded_model_filename = model.filename
                self._pipeline_loaded = True
                self._runtime_status = "generating"
                self._generation_status = "running"
            logger.info(
                "Generation %s: model loaded; starting %d image(s)",
                job_id,
                request.batch_size,
            )

            image_files: list[tuple[str, int]] = []
            for image_index in range(request.batch_size):
                if cancel_event.is_set():
                    raise GenerationCancelled("Generation was cancelled.")
                image_seed = (request.seed + image_index) % 4_294_967_296
                logger.info(
                    "Generation %s: starting image %d/%d (seed %d)",
                    job_id,
                    image_index + 1,
                    request.batch_size,
                    image_seed,
                )
                image_request = request.model_copy(
                    update={"seed": image_seed, "batch_size": 1}
                )

                def report_preview(step: int, preview: Image.Image) -> None:
                    try:
                        self.store.update_preview(
                            job_id,
                            image_index,
                            step,
                            preview,
                        )
                    except Exception:
                        logger.exception(
                            "Could not save live preview for generation job %s",
                            job_id,
                        )

                def report_progress(step: int, _total_steps: int) -> None:
                    if cancel_event.is_set():
                        raise GenerationCancelled("Generation was cancelled.")
                    current_step = image_index * request.steps + step
                    with self._lock:
                        self._loaded_model_id = model.id
                        self._loaded_model_filename = model.filename
                        self._pipeline_loaded = True
                        self._runtime_status = "generating"
                        self._generation_status = "running"
                    self.store.update(
                        job_id,
                        status="running",
                        progress=min(
                            current_step / (request.steps * request.batch_size), 1.0
                        ),
                        current_step=current_step,
                    )
                    progress_log_interval = max(1, request.steps // 5)
                    if (
                        step == 1
                        or step % progress_log_interval == 0
                        or step == request.steps
                    ):
                        logger.info(
                            "Generation %s: image %d/%d, step %d/%d",
                            job_id,
                            image_index + 1,
                            request.batch_size,
                            step,
                            request.steps,
                        )

                if self.model_manager.get_generation_preview_enabled():
                    report_progress.on_preview = report_preview

                generated_loras = tuple(
                        (lora_model, selection.weight)
                        for lora_model, selection in zip(
                            lora_models,
                            request.loras,
                            strict=True,
                        )
                    )
                if vae_model is None:
                    image = self.engine.generate(
                        model,
                        image_request,
                        report_progress,
                        cancel_event,
                        loras=generated_loras,
                        embeddings=tuple(
                            (embedding_model, enabled)
                            for embedding_model, enabled in embedding_models
                            if enabled
                        ),
                        input_image=input_image,
                        input_mask=input_mask,
                        denoising_strength=job_snapshot.denoising_strength,
                    )
                else:
                    image = self.engine.generate(
                        model,
                        image_request,
                        report_progress,
                        cancel_event,
                        loras=generated_loras,
                        vae=vae_model,
                        embeddings=tuple(
                            (embedding_model, enabled)
                            for embedding_model, enabled in embedding_models
                            if enabled
                        ),
                        input_image=input_image,
                        input_mask=input_mask,
                        denoising_strength=job_snapshot.denoising_strength,
                    )
                if cancel_event.is_set():
                    raise GenerationCancelled("Generation was cancelled.")
                if (
                    job_snapshot.generation_mode in {"img2img", "inpaint"}
                    and image.size != (job_snapshot.width, job_snapshot.height)
                ):
                    actual_size = image.size
                    image.close()
                    raise GenerationServiceError(
                        "The image-to-image pipeline returned "
                        f"{actual_size[0]}×{actual_size[1]} instead of the requested "
                        f"{job_snapshot.width}×{job_snapshot.height}. The result was not saved."
                    )
                filename = (
                    f"{job_id}.png"
                    if image_index == 0
                    else f"{job_id}-{image_index + 1:02d}.png"
                )
                temporary_path = (
                    self.store.gallery_directory
                    / f".{job_id}-{image_index}.tmp"
                )
                temporary_paths.append(temporary_path)
                try:
                    image.save(temporary_path, format="PNG")
                finally:
                    image.close()
                self.store.publish_image(
                    job_id,
                    image_index,
                    filename,
                    image_seed,
                    temporary_path,
                )
                temporary_paths.remove(temporary_path)
                image_files.append((filename, image_seed))
                logger.info(
                    "Generation %s: image %d/%d saved to Gallery (%s)",
                    job_id,
                    image_index + 1,
                    request.batch_size,
                    filename,
                )

            with self._lock:
                self._loaded_model_id = model.id
                self._loaded_model_filename = model.filename
                self._pipeline_loaded = True
                self._runtime_status = "loaded"

            with self._lock:
                self._generation_status = "idle"
            self.store.complete(
                job_id,
                image_files,
                round(time.perf_counter() - started_at, 3),
            )
            logger.info(
                "Generation %s: batch completed successfully (%d images, %.1f seconds)",
                job_id,
                len(image_files),
                time.perf_counter() - started_at,
            )
        except GenerationCancelled:
            with self._lock:
                self._generation_status = "idle"
            self.store.update(
                job_id,
                status="cancelled",
                error=None,
                duration_seconds=round(time.perf_counter() - started_at, 3),
            )
            try:
                self.store.delete_image(job_id)
            except GenerationNotFoundError:
                pass
            except GenerationServiceError:
                logger.exception(
                    "Could not discard partial Gallery images for cancelled job %s",
                    job_id,
                )
            with self._lock:
                if not self._pipeline_loaded:
                    self._loaded_model_id = None
                    self._loaded_model_filename = None
                self._runtime_status = (
                    "loaded" if self._pipeline_loaded else "unloaded"
                )
        except InferenceOutOfMemoryError as error:
            logger.warning("Generation job %s ran out of CUDA memory: %s", job_id, error)
            with self._lock:
                self._generation_status = "idle"
            self.store.update(
                job_id,
                status="failed",
                error=str(error),
                duration_seconds=round(time.perf_counter() - started_at, 3),
            )
            with self._lock:
                if not self._pipeline_loaded:
                    self._loaded_model_id = None
                    self._loaded_model_filename = None
                self._runtime_status = (
                    "loaded" if self._pipeline_loaded else "error"
                )
        except Exception as error:
            logger.exception("Generation job %s failed", job_id)
            with self._lock:
                self._generation_status = "idle"
            self.store.update(
                job_id,
                status="failed",
                error=str(error) or "Generation failed unexpectedly.",
                duration_seconds=round(time.perf_counter() - started_at, 3),
            )
            with self._lock:
                if not self._pipeline_loaded:
                    self._loaded_model_id = None
                    self._loaded_model_filename = None
                self._runtime_status = (
                    "loaded" if self._pipeline_loaded else "error"
                )
        finally:
            self.store.cleanup_previews(job_id)
            for temporary_path in temporary_paths:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception(
                        "Could not remove temporary output for generation job %s",
                        job_id,
                    )
            with self._lock:
                self._cancel_events.pop(job_id, None)
                self._futures.pop(job_id, None)
                self._generation_status = "idle"
            self._dispatch_next_queue_job()

    def shutdown(self) -> None:
        with self._lock:
            self._stopping = True
            self._queue_paused = True
            self.store.set_queue_paused(True)
            for cancel_event in self._cancel_events.values():
                cancel_event.set()
            futures = list(self._futures.items())
        for job_id, future in futures:
            if future.cancel():
                if not self.store.is_queue_entry(job_id):
                    self.store.update(job_id, status="cancelled", error=None)
        self._executor.shutdown(wait=True, cancel_futures=True)
        shutdown_engine = getattr(self.engine, "shutdown", None)
        if callable(shutdown_engine):
            shutdown_engine()
        with self._lock:
            self._cancel_events.clear()
            self._futures.clear()
            self._generation_status = "idle"
