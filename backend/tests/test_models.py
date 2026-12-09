import ctypes
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from safetensors import TensorSpec, serialize

from app.api.routes.models import get_model_manager
from app.main import app
from app.model_hub.storage import StorageMigrationManager
from app.models.manager import ModelManager, ModelStorageError, ModelValidationError


def request(
    method: str,
    path: str,
    *,
    json_body: Any = None,
) -> httpx.Response:
    async def send_request() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path, json=json_body)

    return anyio.run(send_request)


@pytest.fixture
def model_manager(tmp_path: Path) -> ModelManager:
    return ModelManager(tmp_path / "app-data", tmp_path / "models")


def test_concurrent_initialization_serializes_model_schema_migrations(
    tmp_path: Path,
) -> None:
    app_data_dir = tmp_path / "shared-app-data"
    database_path = app_data_dir / "database" / "model-library.sqlite3"
    database_path.parent.mkdir(parents=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE models (
                id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                source_path TEXT NOT NULL UNIQUE,
                file_path TEXT NOT NULL UNIQUE,
                file_size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                architecture TEXT NOT NULL,
                model_type TEXT NOT NULL,
                imported_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                architecture_source TEXT NOT NULL DEFAULT 'legacy'
            )
            """
        )

    barrier = threading.Barrier(6)

    def initialize_manager(_index: int) -> ModelManager:
        barrier.wait()
        return ModelManager(app_data_dir, tmp_path / "models")

    with ThreadPoolExecutor(max_workers=6) as executor:
        managers = list(executor.map(initialize_manager, range(6)))

    assert all(manager.list_models() == [] for manager in managers)
    with sqlite3.connect(database_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(models)")}
        settings = {
            row[0] for row in connection.execute("SELECT key FROM app_settings")
        }
    assert {
        "provider",
        "creator",
        "source_url",
        "version",
        "license_name",
        "provider_model_id",
    }.issubset(columns)
    assert {
        "model_storage_directory",
        "temporary_download_directory",
        "temporary_download_configured",
    }.issubset(settings)


@pytest.fixture
def model_api(model_manager: ModelManager) -> Iterator[ModelManager]:
    app.dependency_overrides[get_model_manager] = lambda: model_manager
    try:
        yield model_manager
    finally:
        app.dependency_overrides.pop(get_model_manager, None)


def create_safetensors(
    path: Path,
    *,
    tensor_name: str = "model.diffusion_model.input_blocks.0.weight",
    metadata: dict[str, str] | None = None,
) -> None:
    tensor_data = ctypes.create_string_buffer(4)
    path.write_bytes(
        serialize(
            {
                tensor_name: TensorSpec(
                    dtype="float32",
                    shape=[1],
                    data_ptr=ctypes.addressof(tensor_data),
                    data_len=4,
                )
            },
            metadata=metadata,
        )
    )


def create_lora(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    create_safetensors(
        path,
        tensor_name=(
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_"
            "attn1_to_q.lora_down.weight"
        ),
        metadata=metadata,
    )


def create_embedding(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    tensor_data = ctypes.create_string_buffer(2 * 768 * 4)
    path.write_bytes(
        serialize(
            {
                "emb_params": TensorSpec(
                    dtype="float32",
                    shape=[2, 768],
                    data_ptr=ctypes.addressof(tensor_data),
                    data_len=2 * 768 * 4,
                )
            },
            metadata=metadata,
        )
    )


def create_vae(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    tensor_data = ctypes.create_string_buffer(4)
    path.write_bytes(
        serialize(
            {
                "first_stage_model.encoder.conv_in.weight": TensorSpec(
                    dtype="float32",
                    shape=[1],
                    data_ptr=ctypes.addressof(tensor_data),
                    data_len=4,
                ),
                "first_stage_model.decoder.conv_out.weight": TensorSpec(
                    dtype="float32",
                    shape=[1],
                    data_ptr=ctypes.addressof(tensor_data),
                    data_len=4,
                ),
            },
            metadata=metadata,
        )
    )


def import_file(path: Path) -> httpx.Response:
    return request(
        "POST",
        "/api/v1/models/import",
        json_body={"source_path": str(path)},
    )


def test_embedding_import_duplicate_and_missing_file(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "example-embedding.safetensors"
    create_embedding(
        source,
        metadata={
            "architecture": "stable-diffusion-v1-5",
            "ss_learned_words": "<example-token>",
        },
    )

    response = import_file(source)

    assert response.status_code == 201
    model = response.json()["model"]
    assert model["model_type"] == "embedding"
    assert model["architecture"] == "Stable Diffusion 1.5"
    assert model["trigger_tokens"] == ["<example-token>"]
    assert model["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert Path(model["file_path"]).is_file()

    duplicate = import_file(source)
    assert duplicate.status_code == 409

    managed = Path(model["file_path"])
    managed.unlink()
    assert model_api.get_model(model["id"]).file_exists is False


def test_ambiguous_embedding_is_not_guessed(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "ambiguous.safetensors"
    create_embedding(source)

    response = import_file(source)

    assert response.status_code == 201
    model = response.json()["model"]
    assert model["model_type"] == "embedding"
    assert model["trigger_tokens"] == []
    assert model["architecture_source"] in {"unknown", "inferred", "legacy"}


def test_import_registers_model_metadata_and_preserves_original(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "sd15-checkpoint.safetensors"
    create_safetensors(source, metadata={"ss_base_model_version": "sd_v1-5"})

    response = import_file(source)

    assert response.status_code == 201
    model = response.json()["model"]
    managed_file = Path(model["file_path"])
    assert model["filename"] == source.name
    assert model["model_type"] == "checkpoint"
    assert model["architecture"] == "Stable Diffusion 1.5"
    assert model["architecture_source"] == "inferred"
    assert model["file_size_bytes"] == source.stat().st_size
    assert model["file_exists"] is True
    assert model["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert managed_file.read_bytes() == source.read_bytes()
    assert managed_file != source
    assert source.exists()


def test_vae_import_duplicate_and_missing_file(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "sd15-vae.safetensors"
    create_vae(source, metadata={"architecture": "stable-diffusion-v1-5"})

    response = import_file(source)

    assert response.status_code == 201
    model = response.json()["model"]
    assert model["model_type"] == "vae"
    assert model["architecture"] == "Stable Diffusion 1.5"
    assert model["file_exists"] is True
    assert model["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()

    duplicate = import_file(source)
    assert duplicate.status_code == 409

    managed = Path(model["file_path"])
    managed.unlink()
    missing = model_manager_fixture = model_api.get_model(model["id"])
    assert missing.file_exists is False


def test_duplicate_source_and_identical_content_are_rejected(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "first.safetensors"
    identical_copy = tmp_path / "second.safetensors"
    create_safetensors(source)
    identical_copy.write_bytes(source.read_bytes())

    first = import_file(source)
    same_path = import_file(source)
    same_content = import_file(identical_copy)
    library = request("GET", "/api/v1/models")

    assert first.status_code == 201
    assert same_path.status_code == 409
    assert same_content.status_code == 409
    assert len(library.json()["items"]) == 1


def test_duplicate_lora_content_is_rejected_by_sha256(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    first = tmp_path / "first-lora.safetensors"
    second = tmp_path / "second-lora.safetensors"
    create_lora(first, metadata={"ss_base_model_version": "sd_v1-5"})
    second.write_bytes(first.read_bytes())

    imported = import_file(first)
    duplicate = import_file(second)

    assert imported.status_code == 201
    assert imported.json()["model"]["model_type"] == "lora"
    assert duplicate.status_code == 409


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("not-a-model.txt", b"not a model", "Only .safetensors files"),
        ("empty.safetensors", b"", "file is empty"),
        ("broken.safetensors", b"not a safetensors file", "invalid"),
    ],
)
def test_invalid_files_are_rejected(
    model_api: ModelManager,
    tmp_path: Path,
    filename: str,
    content: bytes,
    message: str,
) -> None:
    source = tmp_path / filename
    source.write_bytes(content)

    response = import_file(source)

    assert response.status_code == 422
    assert message.casefold() in response.json()["detail"].casefold()


def test_missing_and_unidentified_models_return_clear_errors(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.safetensors"
    unidentified = tmp_path / "unidentified.safetensors"
    create_safetensors(unidentified, tensor_name="unrecognized.weight")

    missing_response = import_file(missing)
    unidentified_response = import_file(unidentified)

    assert missing_response.status_code == 422
    assert "does not exist" in missing_response.json()["detail"]
    assert unidentified_response.status_code == 422
    assert "model type could not be identified" in unidentified_response.json()["detail"]


def test_removal_unregisters_without_deleting_source_or_managed_file(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "keep.safetensors"
    create_safetensors(source)
    imported = import_file(source).json()["model"]
    managed_file = Path(imported["file_path"])

    response = request("DELETE", f"/api/v1/models/{imported['id']}")

    assert response.status_code == 200
    assert response.json() == {"removed": True, "file_preserved": True}
    assert source.exists()
    assert managed_file.exists()
    assert request("GET", "/api/v1/models").json()["items"] == []


def test_confirmed_architecture_survives_removal_and_reimport(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "confirmed.safetensors"
    create_safetensors(source)

    imported = import_file(source).json()["model"]
    assert imported["architecture"] == "Unknown"
    assert imported["architecture_source"] == "unknown"

    confirmed_response = request(
        "PATCH",
        f"/api/v1/models/{imported['id']}/architecture",
        json_body={"architecture": "Stable Diffusion 1.5"},
    )
    assert confirmed_response.status_code == 200
    assert confirmed_response.json()["architecture_source"] == "user_confirmed"

    removed = request("DELETE", f"/api/v1/models/{imported['id']}")
    assert removed.status_code == 200
    restarted_manager = ModelManager(
        model_api.app_data_dir,
        model_api.storage_dir,
    )
    reimported = restarted_manager.import_model(str(source))

    assert reimported.architecture == "Stable Diffusion 1.5"
    assert reimported.architecture_source == "user_confirmed"


def test_unknown_lora_is_not_assumed_sd15_and_can_be_manually_confirmed(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "unverified-lora.safetensors"
    create_lora(source)

    imported = import_file(source).json()["model"]

    assert imported["model_type"] == "lora"
    assert imported["architecture"] == "Unknown"
    assert imported["architecture_source"] == "unknown"

    confirmed = request(
        "PATCH",
        f"/api/v1/models/{imported['id']}/architecture",
        json_body={"architecture": "Stable Diffusion 1.5"},
    )

    assert confirmed.status_code == 200
    assert confirmed.json()["architecture"] == "Stable Diffusion 1.5"
    assert confirmed.json()["architecture_source"] == "user_confirmed"


def test_lora_metadata_infers_architecture_and_hash_persists(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "creator-lora.safetensors"
    create_lora(source, metadata={"ss_base_model_version": "sd_v1-5"})

    imported = model_api.import_model(str(source))
    reopened = ModelManager(model_api.app_data_dir, model_api.storage_dir)

    assert imported.model_type == "lora"
    assert imported.architecture == "Stable Diffusion 1.5"
    assert imported.architecture_source == "inferred"
    assert reopened.get_model(imported.id).sha256 == imported.sha256


@pytest.mark.parametrize(
    ("tensor_name", "expected_architecture"),
    [
        (
            "lora_te2_text_model_encoder_layers_0.lora_down.weight",
            "Stable Diffusion XL",
        ),
        (
            "lora_transformer_double_blocks_0.lora_A.weight",
            "Flux",
        ),
    ],
)
def test_unsupported_lora_tensor_signatures_are_not_confirmed_as_sd15(
    model_api: ModelManager,
    tmp_path: Path,
    tensor_name: str,
    expected_architecture: str,
) -> None:
    source = tmp_path / "unsupported-lora.safetensors"
    create_safetensors(source, tensor_name=tensor_name)

    imported = model_api.import_model(str(source))

    assert imported.model_type == "lora"
    assert imported.architecture == expected_architecture
    assert imported.architecture_source == "inferred"
    with pytest.raises(ModelValidationError, match="conflicts"):
        model_api.confirm_architecture(
            imported.id,
            "Stable Diffusion 1.5",
        )


def test_legacy_detected_architecture_source_migrates_to_inferred(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "legacy-detected.safetensors"
    create_safetensors(source, metadata={"ss_base_model_version": "sd_v1-5"})
    model = model_api.import_model(str(source))
    with sqlite3.connect(model_api.database_path) as connection:
        connection.execute(
            "UPDATE models SET architecture_source = 'detected' WHERE id = ?",
            (model.id,),
        )

    restarted_manager = ModelManager(model_api.app_data_dir, model_api.storage_dir)

    assert restarted_manager.get_model(model.id).architecture_source == "inferred"


def test_multiple_checkpoints_persist_and_remove_independently(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    first_source = tmp_path / "creator-one.safetensors"
    second_source = tmp_path / "creator-two.safetensors"
    create_safetensors(
        first_source,
        metadata={"ss_base_model_version": "sd_v1-5", "creator": "one"},
    )
    create_safetensors(
        second_source,
        metadata={"ss_base_model_version": "sd_v1-5", "creator": "two"},
    )

    first = model_api.import_model(str(first_source))
    second = model_api.import_model(str(second_source))

    assert first.id != second.id
    assert first.file_path != second.file_path
    assert first.architecture == second.architecture == "Stable Diffusion 1.5"
    assert first.architecture_source == second.architecture_source == "inferred"

    reopened = ModelManager(model_api.app_data_dir, model_api.storage_dir)
    persisted = reopened.list_models(sort="name")
    assert [record.id for record in persisted] == [first.id, second.id]
    assert [record.filename for record in persisted] == [
        first_source.name,
        second_source.name,
    ]

    reopened.remove_model(first.id)

    remaining = reopened.list_models()
    assert [record.id for record in remaining] == [second.id]
    assert Path(first.file_path).is_file()
    assert Path(second.file_path).is_file()
    assert first_source.is_file()
    assert second_source.is_file()


def test_storage_settings_accept_unicode_paths_and_migrate_only_explicitly(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "existing.safetensors"
    create_safetensors(source, metadata={"ss_base_model_version": "sd_v1-5"})
    model = model_api.import_model(str(source))
    original_managed_path = Path(model.file_path)
    destination = tmp_path / "External Drive 模型"
    destination.mkdir()

    preview = model_api.storage_migration_preview(str(destination))

    assert preview["model_count"] == 1
    assert preview["total_size_bytes"] == source.stat().st_size
    assert preview["sufficient_space"] is True
    assert Path(model_api.get_model(model.id).file_path) == original_managed_path

    model_api.migrate_storage(str(destination))
    migrated = model_api.get_model(model.id)

    assert Path(migrated.file_path).parent == destination / f"model-{model.id}"
    assert Path(migrated.file_path).read_bytes() == source.read_bytes()
    assert original_managed_path.is_file()
    assert model_api.storage_directory == str(destination.resolve())


def test_cancelled_storage_migration_keeps_original_database_paths(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "preserve.safetensors"
    create_safetensors(source)
    model = model_api.import_model(str(source))
    original_path = Path(model_api.get_model(model.id).file_path)
    destination = tmp_path / "cancelled-migration"
    destination.mkdir()

    with pytest.raises(ModelValidationError, match="cancelled"):
        model_api.migrate_storage(
            str(destination),
            cancelled=lambda: True,
        )

    assert Path(model_api.get_model(model.id).file_path) == original_path
    assert original_path.is_file()
    assert list(destination.iterdir()) == []


def test_storage_migration_persists_verified_completion(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "verified.safetensors"
    create_safetensors(source)
    record = manager.import_model(str(source))
    original_path = Path(record.file_path)
    destination = tmp_path / "verified-migration"
    destination.mkdir()
    migrations = StorageMigrationManager(manager)

    try:
        started = migrations.start(str(destination))
        deadline = time.monotonic() + 5
        job = started
        while time.monotonic() < deadline:
            job = migrations.get(str(started["id"]))
            if job["status"] not in {"queued", "running", "cancelling"}:
                break
            time.sleep(0.01)

        assert job["status"] == "completed"
        migrated = manager.get_model(record.id)
        assert Path(migrated.file_path) != original_path
        assert Path(migrated.file_path).read_bytes() == original_path.read_bytes()
        assert original_path.is_file()
        assert manager.storage_directory == str(destination.resolve())
    finally:
        migrations.shutdown()


def test_interrupted_storage_migration_recovers_without_changing_model_paths(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "interrupted.safetensors"
    create_safetensors(source)
    record = manager.import_model(str(source))
    original_path = Path(record.file_path)
    destination = tmp_path / "interrupted-migration"
    destination.mkdir()
    migration_id = "interrupted-migration-job"
    target = destination / f"model-{record.id}" / record.filename
    target.parent.mkdir()
    target.write_bytes(b"partial copy")

    migrations = StorageMigrationManager(manager)
    migrations.shutdown()
    with manager._connect() as connection:
        timestamp = "2026-01-01T00:00:00+00:00"
        connection.execute(
            """
            INSERT INTO storage_migrations (
                id, destination, model_count, total_size_bytes,
                copied_bytes, status, error, target_paths_json,
                created_at, updated_at
            ) VALUES (?, ?, 1, 100, 12, 'running', NULL, ?, ?, ?)
            """,
            (
                migration_id,
                str(destination),
                json.dumps([str(target)]),
                timestamp,
                timestamp,
            ),
        )
        connection.commit()

    recovered = StorageMigrationManager(manager)
    try:
        job = recovered.get(migration_id)
        assert job["status"] == "failed"
        assert "Original model paths were preserved" in str(job["error"])
        assert Path(manager.get_model(record.id).file_path) == original_path
        assert original_path.is_file()
        assert not target.exists()
    finally:
        recovered.shutdown()


def test_storage_migration_detects_source_hash_mismatch_and_preserves_original(
    model_manager: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "mutated.safetensors"
    create_safetensors(source)
    record = model_manager.import_model(str(source))
    original_path = Path(record.file_path)
    original_path.write_bytes(b"mutated after import")
    destination = tmp_path / "hash-mismatch"
    destination.mkdir()

    with pytest.raises(ModelStorageError, match="verification failed"):
        model_manager.migrate_storage(str(destination))

    assert Path(model_manager.get_model(record.id).file_path) == original_path
    assert original_path.read_bytes() == b"mutated after import"
    assert list(destination.iterdir()) == []


def test_confirming_architecture_rejects_conflicts_and_allows_loras(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    flux = tmp_path / "flux.safetensors"
    lora = tmp_path / "style-lora.safetensors"
    create_safetensors(flux, tensor_name="double_blocks.0.weight")
    create_safetensors(lora, tensor_name="lora_unet_down.weight")

    imported_flux = model_api.import_model(str(flux))
    imported_lora = model_api.import_model(str(lora))

    flux_response = request(
        "PATCH",
        f"/api/v1/models/{imported_flux.id}/architecture",
        json_body={"architecture": "Stable Diffusion 1.5"},
    )
    lora_response = request(
        "PATCH",
        f"/api/v1/models/{imported_lora.id}/architecture",
        json_body={"architecture": "Stable Diffusion 1.5"},
    )

    assert flux_response.status_code == 422
    assert "conflicts" in flux_response.json()["detail"]
    assert lora_response.status_code == 200
    assert lora_response.json()["architecture_source"] == "user_confirmed"


def test_sd1_family_signature_does_not_claim_sd15() -> None:
    tensors = {
        "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight": {
            "shape": [77, 768]
        },
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": {
            "shape": [49408, 768]
        },
        "model.diffusion_model.input_blocks.0.0.weight": {
            "shape": [320, 4, 3, 3]
        },
        "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight": {
            "shape": [320, 768]
        },
    }

    inspection = ModelManager._classify_model({}, tensors)

    assert inspection.architecture == "Stable Diffusion 1.x (version unverified)"
    assert inspection.architecture_source == "inferred"


def test_unknown_checkpoint_architecture_is_not_inferred_as_sd15(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    source = tmp_path / "unknown-checkpoint.safetensors"
    create_safetensors(source)

    model = model_api.import_model(str(source))

    assert model.architecture == "Unknown"
    assert model.architecture_source == "unknown"


def test_descriptive_metadata_does_not_claim_an_architecture() -> None:
    inspection = ModelManager._classify_model(
        {"creator": "Flux artist", "description": "SD 1.5 inspired checkpoint"},
        {"model.diffusion_model.input_blocks.0.weight": {"shape": [1]}},
    )

    assert inspection.architecture == "Unknown"
    assert inspection.architecture_source == "unknown"


def test_search_filter_sort_and_missing_managed_file(
    model_api: ModelManager,
    tmp_path: Path,
) -> None:
    lora = tmp_path / "a-style-lora.safetensors"
    checkpoint = tmp_path / "z-checkpoint.safetensors"
    create_safetensors(lora, tensor_name="lora_unet_down.weight")
    create_safetensors(checkpoint)
    imported_lora = import_file(lora).json()["model"]
    import_file(checkpoint)

    all_models = request("GET", "/api/v1/models")
    sorted_models = request("GET", "/api/v1/models?sort=name")
    lora_models = request("GET", "/api/v1/models?model_type=lora&search=style")
    Path(imported_lora["file_path"]).unlink()
    missing_file = request("GET", "/api/v1/models?model_type=lora")

    assert len(all_models.json()["items"]) == 2
    assert [item["filename"] for item in sorted_models.json()["items"]] == [
        "a-style-lora.safetensors",
        "z-checkpoint.safetensors",
    ]
    assert [item["model_type"] for item in lora_models.json()["items"]] == ["lora"]
    assert missing_file.json()["items"][0]["file_exists"] is False
