import ctypes
import hashlib
import sqlite3
import time
from collections.abc import Iterator
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import pytest
from PIL import Image
from safetensors import TensorSpec, serialize

from app.api.routes.generation import get_generation_coordinator
from app.api.schemas.generation import GenerationRequest
from app.generation import engine as engine_module
from app.generation.engine import (
    GenerationCancelled,
    InferenceOutOfMemoryError,
    InferenceUnavailableError,
)
from app.generation.engine import (
    ArchitectureInferenceEngine,
    StableDiffusion15Engine,
    StableDiffusionXLEngine,
)
from app.generation.service import GenerationCoordinator, GenerationJob, GenerationStore
from app.main import app
from app.models.manager import ModelManager, ModelRecord


def api_request(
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


def create_checkpoint(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    tensor_data = ctypes.create_string_buffer(4)
    path.write_bytes(
        serialize(
            {
                "model.diffusion_model.input_blocks.0.weight": TensorSpec(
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
    tensor_data = ctypes.create_string_buffer(4)
    path.write_bytes(
        serialize(
            {
                "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight": TensorSpec(
                    dtype="float32",
                    shape=[1],
                    data_ptr=ctypes.addressof(tensor_data),
                    data_len=4,
                )
            },
            metadata=metadata,
        )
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


class FakeEngine:
    def __init__(self) -> None:
        self.started = Event()
        self.cuda_available = True
        self.loaded_model_id: int | None = None
        self.runtime_calls: list[tuple[str, int | None]] = []
        self.generated_model_ids: list[int] = []
        self.generated_prompts: list[str] = []
        self.generated_seeds: list[int] = []
        self.generated_loras: list[tuple[tuple[int, float], ...]] = []
        self.generated_vaes: list[tuple[str, int | None, str | None] | None] = []
        self.generated_embeddings: list[tuple[tuple[int, bool], ...]] = []
        self.generated_input_images: list[dict[str, Any] | None] = []
        self.generated_denoising_strengths: list[float] = []

    def system_info(self) -> dict[str, Any]:
        return {
            "torch_available": True,
            "cuda_available": self.cuda_available,
            "device_name": "Test CUDA device" if self.cuda_available else None,
            "total_vram_bytes": 8 * 1024**3 if self.cuda_available else None,
            "free_vram_bytes": 6 * 1024**3 if self.cuda_available else None,
            "runtime_error": None if self.cuda_available else "CUDA is not available.",
            "optimization": "Test inference engine",
        }

    def load_model(self, model: ModelRecord) -> None:
        self.loaded_model_id = model.id
        self.runtime_calls.append(("load", model.id))

    def unload_model(self) -> None:
        self.runtime_calls.append(("unload", self.loaded_model_id))
        self.loaded_model_id = None

    def generate(
        self,
        model,
        request,
        progress,
        cancel_event,
        loras=(),
        vae=None,
        embeddings=(),
        input_image=None,
        denoising_strength=0.55,
    ):
        self.generated_model_ids.append(model.id)
        self.generated_prompts.append(request.prompt)
        self.generated_seeds.append(request.seed)
        self.generated_loras.append(
            tuple((lora.id, weight) for lora, weight in loras)
        )
        self.generated_vaes.append(
            None
            if vae is None
            else (vae.filename, vae.id, vae.sha256)
        )
        self.generated_embeddings.append(
            tuple((embedding.id, enabled) for embedding, enabled in embeddings)
        )
        self.generated_input_images.append(input_image)
        self.generated_denoising_strengths.append(denoising_strength)
        self.started.set()
        for step in range(request.steps):
            if cancel_event.is_set():
                raise GenerationCancelled("Generation was cancelled.")
            progress(step + 1, request.steps)
        return Image.new("RGB", (request.width, request.height), color=(12, 34, 56))


class BlockingEngine(FakeEngine):
    def generate(
        self,
        model,
        request,
        progress,
        cancel_event,
        loras=(),
        vae=None,
        embeddings=(),
        input_image=None,
        denoising_strength=0.55,
    ):
        progress(1, request.steps)
        self.started.set()
        if not cancel_event.wait(timeout=5):
            raise RuntimeError("The test cancellation timed out.")
        raise GenerationCancelled("Generation was cancelled.")


class OutOfMemoryEngine(FakeEngine):
    def generate(
        self,
        model,
        request,
        progress,
        cancel_event,
        loras=(),
        vae=None,
        embeddings=(),
        input_image=None,
        denoising_strength=0.55,
    ):
        raise InferenceOutOfMemoryError(
            "CUDA ran out of memory. Try a smaller resolution."
        )


class FailFirstGenerationEngine(FakeEngine):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def generate(
        self,
        model,
        request,
        progress,
        cancel_event,
        loras=(),
        vae=None,
        embeddings=(),
        input_image=None,
        denoising_strength=0.55,
    ):
        self.calls += 1
        if self.calls == 1:
            raise InferenceOutOfMemoryError("CUDA ran out of memory.")
        return super().generate(model, request, progress, cancel_event, loras)


@pytest.fixture
def generation_api(tmp_path: Path) -> Iterator[tuple[ModelManager, GenerationCoordinator, FakeEngine]]:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "sd15-checkpoint.safetensors"
    create_checkpoint(source, metadata={"ss_base_model_version": "sd_v1-5"})
    manager.import_model(str(source))
    engine = FakeEngine()
    coordinator = GenerationCoordinator(
        manager,
        GenerationStore(
            tmp_path / "app-data" / "database" / "generation-history.sqlite3",
            tmp_path / "app-data" / "gallery",
        ),
        engine,
    )
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        yield manager, coordinator, engine
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def generation_payload(model_id: int, **overrides: Any) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "prompt": "A test image",
        "negative_prompt": "blurry",
        "width": 512,
        "height": 512,
        "steps": 3,
        "guidance_scale": 7.0,
        "seed": 1234,
        "scheduler": "DPM++ 2M",
        **overrides,
    }


def wait_for_terminal_job(job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = api_request("GET", f"/api/v1/generation/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("Generation job did not reach a terminal state.")


def test_input_image_asset_and_img2img_snapshot(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    _manager, _coordinator, engine = generation_api
    source = tmp_path / "input.png"
    Image.new("RGB", (96, 72), color=(120, 160, 200)).save(source)

    imported = api_request(
        "POST",
        "/api/v1/generation/input-image",
        json_body={"source_path": str(source)},
    )
    assert imported.status_code == 200
    asset = imported.json()
    assert asset["width"] == 96
    assert asset["height"] == 72
    assert len(asset["sha256"]) == 64

    created = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body={
            "model_id": 1,
            "prompt": "A detailed transform",
            "width": 512,
            "height": 512,
            "steps": 2,
            "denoising_strength": 0.35,
            "generation_mode": "img2img",
            "input_image_asset_id": asset["asset_id"],
        },
    )
    assert created.status_code == 202
    completed = wait_for_terminal_job(created.json()["id"])
    assert completed["status"] == "completed"
    assert completed["generation_mode"] == "img2img"
    assert completed["denoising_strength"] == 0.35
    assert completed["input_image_asset_id"] == asset["asset_id"]
    assert completed["input_image_sha256"] == asset["sha256"]
    assert engine.generated_input_images[-1] == asset
    assert engine.generated_denoising_strengths[-1] == 0.35


@pytest.mark.parametrize(
    ("image_format", "extension", "media_type"),
    [("JPEG", ".jpg", "image/jpeg"), ("WEBP", ".webp", "image/webp")],
)
def test_input_image_preserves_original_bytes_and_reports_preview_type(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
    image_format: str,
    extension: str,
    media_type: str,
) -> None:
    _manager, coordinator, _engine = generation_api
    source = tmp_path / f"source{extension}"
    Image.new("RGB", (96, 72), color=(30, 80, 140)).save(source, format=image_format)
    original_bytes = source.read_bytes()

    asset = coordinator.store_input_image(str(source))

    assert Path(asset["path"]).suffix == extension
    assert Path(asset["path"]).read_bytes() == original_bytes
    assert asset["sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert coordinator.store.get_input_image(asset["asset_id"])["sha256"] == asset["sha256"]
    preview = api_request(
        "GET",
        f"/api/v1/generation/input-image/{asset['asset_id']}/preview",
    )
    assert preview.status_code == 200
    assert preview.headers["content-type"].startswith(media_type)

    Path(asset["path"]).write_bytes(original_bytes + b"changed")
    with pytest.raises(Exception, match="modified since it was uploaded"):
        coordinator.store.get_input_image(asset["asset_id"])


def test_input_image_managed_hash_migration_preserves_legacy_assets(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "database" / "generation-history.sqlite3"
    gallery = tmp_path / "gallery"
    input_directory = tmp_path / "input-images"
    input_directory.mkdir(parents=True)
    managed_path = input_directory / "legacy-asset.png"
    Image.new("RGB", (96, 72), color=(200, 90, 40)).save(managed_path)
    source_sha256 = "a" * 64
    asset_id = "a1" * 16
    database_path.parent.mkdir(parents=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE generation_input_images (
                asset_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
                file_path TEXT NOT NULL, width INTEGER NOT NULL,
                height INTEGER NOT NULL, sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO generation_input_images VALUES (?, ?, ?, ?, ?, ?, ?)",
            (asset_id, "legacy-source.jpg", str(managed_path), 96, 72,
             source_sha256, "2026-12-08T00:00:00+00:00"),
        )

    store = GenerationStore(database_path, gallery)

    assert store.get_input_image(asset_id)["sha256"] == source_sha256
    with sqlite3.connect(database_path) as connection:
        managed_sha256 = connection.execute(
            "SELECT managed_sha256 FROM generation_input_images WHERE asset_id = ?",
            (asset_id,),
        ).fetchone()[0]
    assert managed_sha256 == hashlib.sha256(managed_path.read_bytes()).hexdigest()


def test_generation_saves_png_and_persists_history(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id),
    )

    assert response.status_code == 202
    created = response.json()
    assert created["seed"] == 1234
    completed = wait_for_terminal_job(created["id"])
    image_path = coordinator.store.image_path(created["id"])
    image_response = api_request(
        "GET",
        f"/api/v1/generation/jobs/{created['id']}/image",
    )
    history_response = api_request("GET", "/api/v1/generation/history")

    assert completed["status"] == "completed"
    assert completed["duration_seconds"] is not None
    assert completed["duration_seconds"] >= 0
    assert completed["progress"] == 1
    assert completed["image_url"] == f"/api/v1/generation/jobs/{created['id']}/image"
    assert image_path.is_file()
    assert Image.open(image_path).format == "PNG"
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    assert history_response.json()["items"][0]["id"] == created["id"]
    system_info = coordinator.system_info()
    assert system_info["current_generation_status"] == "idle"
    assert system_info["pipeline_status"] == "loaded"
    assert system_info["pipeline_loaded"] is True
    assert system_info["loaded_model_id"] == model_id
    assert coordinator.model_runtime()["status"] == "loaded"
    assert coordinator.model_runtime()["generation_status"] == "idle"
    reopened = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )
    assert reopened.get(created["id"]).status == "completed"


def test_generation_uses_and_persists_multiple_lora_weights(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, coordinator, engine = generation_api
    checkpoint = manager.list_models()[0]
    lora_sources = [
        tmp_path / "style-one.safetensors",
        tmp_path / "style-two.safetensors",
    ]
    for index, source in enumerate(lora_sources):
        create_lora(
            source,
            metadata={
                "ss_base_model_version": "sd_v1-5",
                "creator": f"creator-{index}",
            },
        )
    loras = [manager.import_model(str(source)) for source in lora_sources]
    selections = [
        {"model_id": loras[0].id, "weight": 0.6},
        {"model_id": loras[1].id, "weight": 1.15},
    ]

    created = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(checkpoint.id, loras=selections),
    ).json()
    completed = wait_for_terminal_job(created["id"])
    reopened = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )
    manager.remove_model(loras[0].id)
    history_after_removal = coordinator.get(created["id"])

    assert completed["status"] == "completed"
    assert engine.generated_loras == [
        ((loras[0].id, 0.6), (loras[1].id, 1.15))
    ]
    assert [
        (item["model_id"], item["filename"], item["weight"], item["sha256"])
        for item in completed["loras"]
    ] == [
        (lora.id, lora.filename, selection["weight"], lora.sha256)
        for lora, selection in zip(loras, selections, strict=True)
    ]
    assert reopened.get(created["id"]).loras == history_after_removal.loras
    assert history_after_removal.loras[0].filename == loras[0].filename


def test_unverified_lora_is_rejected_without_sd15_fallback(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, _coordinator, _engine = generation_api
    checkpoint = manager.list_models()[0]
    source = tmp_path / "unknown-architecture.safetensors"
    create_lora(source)
    lora = manager.import_model(str(source))

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(
            checkpoint.id,
            loras=[{"model_id": lora.id, "weight": 0.8}],
        ),
    )

    assert lora.architecture == "Unknown"
    assert response.status_code == 422
    assert "not verified for Stable Diffusion 1.5" in response.json()["detail"]


def test_missing_lora_and_duplicate_selections_are_rejected(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, _coordinator, _engine = generation_api
    checkpoint = manager.list_models()[0]
    source = tmp_path / "removable-lora.safetensors"
    create_lora(source, metadata={"ss_base_model_version": "sd_v1-5"})
    lora = manager.import_model(str(source))
    payload = generation_payload(
        checkpoint.id,
        loras=[
            {"model_id": lora.id, "weight": 0.8},
            {"model_id": lora.id, "weight": 0.6},
        ],
    )

    duplicate = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=payload,
    )
    manager_file = Path(lora.file_path)
    manager_file.unlink()
    missing = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(
            checkpoint.id,
            loras=[{"model_id": lora.id, "weight": 0.8}],
        ),
    )

    assert duplicate.status_code == 422
    assert "only be selected once" in str(duplicate.json()["detail"])
    assert missing.status_code == 422
    assert "LoRA" in missing.json()["detail"]
    assert "missing" in missing.json()["detail"]


def test_lora_configuration_survives_queue_retry_and_restart(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    checkpoint_source = tmp_path / "queue-checkpoint.safetensors"
    lora_source = tmp_path / "queue-style.safetensors"
    create_checkpoint(checkpoint_source, metadata={"ss_base_model_version": "sd_v1-5"})
    create_lora(lora_source, metadata={"ss_base_model_version": "sd_v1-5"})
    checkpoint = manager.import_model(str(checkpoint_source))
    lora = manager.import_model(str(lora_source))
    engine = FailFirstGenerationEngine()
    store = GenerationStore(
        tmp_path / "app-data" / "database" / "generation-history.sqlite3",
        tmp_path / "app-data" / "gallery",
    )
    coordinator = GenerationCoordinator(manager, store, engine)
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        created = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(
                checkpoint.id,
                loras=[{"model_id": lora.id, "weight": 0.45}],
            ),
        ).json()
        persisted = GenerationStore(store.database_path, store.gallery_directory)
        assert persisted.get(created["id"]).loras[0].weight == 0.45

        api_request("POST", "/api/v1/generation/queue/start")
        failed = wait_for_terminal_job(created["id"])
        assert failed["status"] == "failed"

        retried = api_request(
            "POST",
            f"/api/v1/generation/queue/jobs/{created['id']}/retry",
        ).json()
        completed = wait_for_terminal_job(retried["id"])

        assert completed["status"] == "completed"
        assert completed["loras"][0]["model_id"] == lora.id
        assert completed["loras"][0]["weight"] == 0.45
        assert engine.generated_loras == [((lora.id, 0.45),)]
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def test_history_removal_preserves_generated_image(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    created = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id),
    ).json()
    completed = wait_for_terminal_job(created["id"])
    image_path = coordinator.store.image_path(created["id"])

    response = api_request(
        "DELETE",
        f"/api/v1/generation/history/{created['id']}",
    )

    assert response.status_code == 200
    assert response.json() == {"removed": True, "image_preserved": True}
    assert image_path.is_file()
    assert coordinator.history() == []
    assert api_request("GET", f"/api/v1/generation/jobs/{completed['id']}").status_code == 404


def test_image_deletion_preserves_generation_history(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    created = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id),
    ).json()
    completed = wait_for_terminal_job(created["id"])
    image_path = coordinator.store.image_path(created["id"])

    response = api_request(
        "DELETE",
        f"/api/v1/generation/history/{created['id']}/image",
    )
    history = api_request("GET", "/api/v1/generation/history").json()

    assert response.status_code == 200
    assert response.json()["id"] == completed["id"]
    assert response.json()["output_filename"] is None
    assert response.json()["image_url"] is None
    assert history["items"][0]["id"] == completed["id"]
    assert not image_path.exists()
    assert api_request(
        "GET",
        f"/api/v1/generation/jobs/{created['id']}/image",
    ).status_code == 404


def test_model_load_switches_checkpoints_and_unloads_previous_model(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, _coordinator, engine = generation_api
    first_model = manager.list_models()[0]
    second_source = tmp_path / "second-sd15.safetensors"
    create_checkpoint(
        second_source,
        metadata={"ss_base_model_version": "sd_v1-5", "test_model": "second"},
    )
    second_model = manager.import_model(str(second_source))

    loaded = api_request("POST", f"/api/v1/models/{first_model.id}/load")
    switched = api_request("POST", f"/api/v1/models/{second_model.id}/load")
    unloaded = api_request("POST", f"/api/v1/models/{second_model.id}/unload")

    assert loaded.status_code == 200
    assert switched.status_code == 200
    assert switched.json() == {
        "model_id": second_model.id,
        "model_filename": second_model.filename,
        "status": "loaded",
        "generation_status": "idle",
    }
    assert unloaded.status_code == 200
    assert unloaded.json()["status"] == "unloaded"
    assert engine.loaded_model_id is None
    assert engine.runtime_calls == [
        ("load", first_model.id),
        ("unload", first_model.id),
        ("load", second_model.id),
        ("unload", second_model.id),
    ]


def test_generation_switches_to_the_selected_checkpoint(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, coordinator, engine = generation_api
    first_model = manager.list_models()[0]
    second_source = tmp_path / "another-creator.safetensors"
    create_checkpoint(
        second_source,
        metadata={"ss_base_model_version": "sd_v1-5", "test_model": "different"},
    )
    second_model = manager.import_model(str(second_source))

    loaded = api_request("POST", f"/api/v1/models/{first_model.id}/load")
    started = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(second_model.id),
    )
    completed = wait_for_terminal_job(started.json()["id"])

    assert loaded.status_code == 200
    assert started.status_code == 202
    assert completed["status"] == "completed"
    assert completed["model_id"] == second_model.id
    assert engine.generated_model_ids == [second_model.id]
    assert engine.loaded_model_id == second_model.id
    assert engine.runtime_calls == [
        ("load", first_model.id),
        ("unload", first_model.id),
        ("load", second_model.id),
    ]


def test_random_seed_is_assigned_and_returned(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id, seed=None),
    )

    assert response.status_code == 202
    assert 0 <= response.json()["seed"] <= 4_294_967_295
    assert wait_for_terminal_job(response.json()["id"])["status"] == "completed"


def test_sdxl_checkpoint_is_accepted_by_architecture_validation(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, _coordinator, _engine = generation_api
    source = tmp_path / "sdxl-checkpoint.safetensors"
    create_checkpoint(source, metadata={"ss_base_model_version": "sdxl"})
    model = manager.import_model(str(source))

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model.id),
    )

    assert response.status_code == 202
    assert response.json()["architecture"] == "Stable Diffusion XL"


def test_architecture_router_selects_separate_sdxl_engine(
    tmp_path: Path,
) -> None:
    router = ArchitectureInferenceEngine()
    checkpoint = ModelRecord(
        id=1,
        filename="test-sdxl.safetensors",
        file_size_bytes=1,
        architecture="Stable Diffusion XL",
        model_type="checkpoint",
        imported_at="2026-12-08T00:00:00+00:00",
        file_path=str(tmp_path / "test-sdxl.safetensors"),
        file_exists=False,
    )

    calls: list[str] = []
    router.sd15.load_model = lambda model: calls.append("sd15")
    router.sdxl.load_model = lambda model: calls.append("sdxl")
    router.sdxl.unload_model = lambda: calls.append("unload-sdxl")
    router.sd15.unload_model = lambda: calls.append("unload-sd15")

    router.load_model(checkpoint)

    assert calls == ["unload-sd15", "sdxl"]
    assert router._active_architecture == "Stable Diffusion XL"


def test_sdxl_memory_profile_configures_supported_optimizations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = SimpleNamespace(set_grad_enabled=lambda enabled: None)
    monkeypatch.setattr(
        StableDiffusionXLEngine,
        "_torch",
        staticmethod(lambda: fake_torch),
    )
    engine = StableDiffusionXLEngine()
    pipeline = SimpleNamespace(
        vae=SimpleNamespace(
            enable_slicing=lambda: None,
            enable_tiling=lambda: None,
        ),
        enable_attention_slicing=lambda mode: setattr(
            pipeline,
            "attention_slice",
            mode,
        ),
        enable_model_cpu_offload=lambda: setattr(
            pipeline,
            "offload",
            "model",
        ),
        enable_sequential_cpu_offload=lambda: setattr(
            pipeline,
            "offload",
            "sequential",
        ),
        set_progress_bar_config=lambda disable: setattr(
            pipeline,
            "progress_disabled",
            disable,
        ),
    )

    engine._configure_memory_profile(pipeline, "low_vram")

    assert pipeline.offload == "sequential"
    assert pipeline.attention_slice == "auto"
    assert pipeline.progress_disabled is True


def test_sdxl_pipeline_switches_evict_stale_pipeline_and_unload_clears_both(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = StableDiffusionXLEngine()
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )
    )
    monkeypatch.setattr(
        StableDiffusionXLEngine,
        "_torch",
        staticmethod(lambda: fake_torch),
    )
    monkeypatch.setattr(
        engine,
        "_load_pipeline",
        lambda path, profile: ("text", path, profile),
    )
    monkeypatch.setattr(
        engine,
        "_load_i2i_pipeline",
        lambda path, profile: ("img2img", path, profile),
    )
    model_path = tmp_path / "sdxl.safetensors"

    text_pipeline = engine._get_pipeline(model_path, "balanced")
    image_pipeline = engine._get_i2i_pipeline(model_path, "low_vram")

    assert text_pipeline[0] == "text"
    assert image_pipeline[0] == "img2img"
    assert engine._pipeline is None
    assert engine._i2i_pipeline is image_pipeline
    assert engine._pipeline_memory_profile == "low_vram"

    text_pipeline = engine._get_pipeline(model_path, "low_vram")
    assert text_pipeline[0] == "text"
    assert engine._i2i_pipeline is None

    engine.unload_model()
    assert engine._pipeline is None
    assert engine._i2i_pipeline is None
    assert engine._i2i_pipeline_model_path is None
    assert engine._pipeline_memory_profile is None


def test_unknown_checkpoint_requires_explicit_architecture_confirmation(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, _coordinator, _engine = generation_api
    unknown_source = tmp_path / "unknown-checkpoint.safetensors"
    create_checkpoint(unknown_source)
    unknown_model = manager.import_model(str(unknown_source))

    assert unknown_model.architecture == "Unknown"
    assert unknown_model.architecture_source == "unknown"

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(unknown_model.id),
    )

    assert response.status_code == 422
    assert "identified as Stable Diffusion 1.5" in response.json()["detail"]


def test_generation_requires_cuda(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, engine = generation_api
    engine.cuda_available = False
    model_id = coordinator.model_manager.list_models()[0].id

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id),
    )

    assert response.status_code == 503
    assert "CUDA is not available" in response.json()["detail"]
    assert coordinator.history() == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"width": 513},
        {"height": 128},
        {"steps": 0},
        {"scheduler": "unsupported"},
        {"prompt": "   "},
    ],
)
def test_generation_settings_are_validated(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    overrides: dict[str, Any],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id, **overrides),
    )

    assert response.status_code == 422


def test_cancellation_stops_worker_without_saving_an_image(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "sd15-checkpoint.safetensors"
    create_checkpoint(source, metadata={"ss_base_model_version": "sd_v1-5"})
    manager.import_model(str(source))
    engine = BlockingEngine()
    coordinator = GenerationCoordinator(
        manager,
        GenerationStore(
            tmp_path / "app-data" / "database" / "generation-history.sqlite3",
            tmp_path / "app-data" / "gallery",
        ),
        engine,
    )
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        model_id = manager.list_models()[0].id
        response = api_request(
            "POST",
            "/api/v1/generation/jobs",
            json_body=generation_payload(model_id),
        )
        assert response.status_code == 202
        job_id = response.json()["id"]
        assert engine.started.wait(timeout=2)
        active_status = coordinator.system_info()
        assert active_status["current_generation_status"] == "running"
        assert active_status["pipeline_status"] == "loaded"
        assert active_status["pipeline_loaded"] is True
        active_model_runtime = coordinator.model_runtime()
        assert active_model_runtime["status"] == "loaded"
        assert active_model_runtime["generation_status"] == "running"

        cancel_response = api_request(
            "POST",
            f"/api/v1/generation/jobs/{job_id}/cancel",
        )
        cancelled = wait_for_terminal_job(job_id)

        assert cancel_response.status_code == 200
        assert cancelled["status"] == "cancelled"
        assert cancelled["output_filename"] is None
        settled_status = coordinator.system_info()
        assert settled_status["current_generation_status"] == "idle"
        assert settled_status["pipeline_status"] == "loaded"
        assert list(coordinator.store.gallery_directory.iterdir()) == []
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def test_cuda_oom_is_reported_as_a_failed_job(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "sd15-checkpoint.safetensors"
    create_checkpoint(source, metadata={"ss_base_model_version": "sd_v1-5"})
    manager.import_model(str(source))
    coordinator = GenerationCoordinator(
        manager,
        GenerationStore(
            tmp_path / "app-data" / "database" / "generation-history.sqlite3",
            tmp_path / "app-data" / "gallery",
        ),
        OutOfMemoryEngine(),
    )
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        model_id = manager.list_models()[0].id
        response = api_request(
            "POST",
            "/api/v1/generation/jobs",
            json_body=generation_payload(model_id),
        )
        failed = wait_for_terminal_job(response.json()["id"])

        assert failed["status"] == "failed"
        assert "ran out of memory" in failed["error"]
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def test_generation_status_reports_cuda_device(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    response = api_request("GET", "/api/v1/generation/system")

    assert response.status_code == 200
    assert response.json()["cuda_available"] is True
    assert response.json()["device_name"] == "Test CUDA device"


@pytest.mark.parametrize(
    ("width", "tiling_enabled"),
    [(512, False), (768, True)],
)
def test_sd15_engine_loads_only_local_safetensors_and_reports_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    tiling_enabled: bool,
) -> None:
    config_directory = tmp_path / "sd15-config"
    config_directory.mkdir()
    load_options: dict[str, Any] = {}
    loaded_paths: list[str] = []
    call_options: dict[str, Any] = {}
    progress_steps: list[int] = []

    class FakeGenerator:
        def manual_seed(self, value: int) -> "FakeGenerator":
            self.seed = value
            return self

    class FakeScheduler:
        @classmethod
        def from_config(cls, config: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(name=cls.__name__, config=config)

    class FakePipeline:
        def __init__(self) -> None:
            self.scheduler = SimpleNamespace(config={"steps_offset": 1})
            self.vae_slicing_enabled = False
            self.vae_tiling_enabled = False
            self.loaded_loras: list[tuple[str, str]] = []
            self.adapter_calls: list[tuple[list[str], list[float]]] = []
            self.unload_lora_calls = 0
            self.fail_lora_loading = False
            self.vae = SimpleNamespace(
                enable_slicing=self.enable_vae_slicing,
                enable_tiling=self.enable_vae_tiling,
            )

        def enable_vae_slicing(self) -> None:
            self.vae_slicing_enabled = True

        def enable_vae_tiling(self) -> None:
            self.vae_tiling_enabled = True

        def enable_model_cpu_offload(self) -> None:
            pass

        def set_progress_bar_config(self, *, disable: bool) -> None:
            assert disable is True

        def load_lora_weights(self, path: str, *, adapter_name: str) -> None:
            if self.fail_lora_loading:
                self.fail_lora_loading = False
                raise RuntimeError("corrupted LoRA weights")
            self.loaded_loras.append((path, adapter_name))

        def set_adapters(
            self,
            adapter_names: list[str],
            *,
            adapter_weights: list[float],
        ) -> None:
            self.adapter_calls.append((adapter_names, adapter_weights))

        def unload_lora_weights(self) -> None:
            self.unload_lora_calls += 1
            self.loaded_loras.clear()

        def __call__(self, **kwargs: Any) -> Any:
            call_options.update(kwargs)
            for step in range(kwargs["num_inference_steps"]):
                kwargs["callback_on_step_end"](self, step, None, {})
            return SimpleNamespace(
                images=[Image.new("RGB", (kwargs["width"], kwargs["height"]))]
            )

    pipeline = FakePipeline()

    class FakePipelineFactory:
        @staticmethod
        def from_single_file(path: str, **kwargs: Any) -> FakePipeline:
            loaded_paths.append(path)
            load_options.update({"path": path, **kwargs})
            return pipeline

    diffusers = SimpleNamespace(
        StableDiffusionPipeline=FakePipelineFactory,
        DPMSolverMultistepScheduler=FakeScheduler,
        EulerDiscreteScheduler=FakeScheduler,
        EulerAncestralDiscreteScheduler=FakeScheduler,
        DDIMScheduler=FakeScheduler,
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: None,
        ),
        float16="float16",
        Generator=lambda device: FakeGenerator(),
        inference_mode=nullcontext,
    )
    original_import = engine_module.importlib.import_module

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "diffusers":
            return diffusers
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(engine_module.importlib, "import_module", fake_import)
    monkeypatch.setattr(StableDiffusion15Engine, "_torch", staticmethod(lambda: fake_torch))
    monkeypatch.setenv("FISALIA_SD15_CONFIG_DIR", str(config_directory))

    model_path = tmp_path / "checkpoint.safetensors"
    model = ModelRecord(
        id=1,
        filename=model_path.name,
        file_size_bytes=100,
        architecture="Stable Diffusion 1.5",
        model_type="checkpoint",
        imported_at="2026-01-01T00:00:00+00:00",
        file_path=str(model_path),
        file_exists=True,
    )
    request = GenerationRequest(
        model_id=model.id,
        prompt="A locally generated image",
        width=width,
        height=512,
        steps=3,
        seed=17,
    )

    engine = StableDiffusion15Engine()
    image = engine.generate(
        model,
        request,
        lambda step, _total: progress_steps.append(step),
        Event(),
    )

    assert load_options["path"] == str(model_path)
    assert load_options["use_safetensors"] is True
    assert load_options["local_files_only"] is True
    assert load_options["config"] == str(config_directory)
    assert load_options["torch_dtype"] == "float16"
    assert pipeline.vae_slicing_enabled is True
    assert pipeline.vae_tiling_enabled is tiling_enabled
    assert progress_steps == [1, 2, 3]
    assert call_options["prompt"] == request.prompt
    assert call_options["negative_prompt"] == request.negative_prompt
    assert call_options["generator"].seed == request.seed
    assert image.size == (request.width, request.height)

    first_lora = ModelRecord(
        id=11,
        filename="first.safetensors",
        file_size_bytes=100,
        architecture="Stable Diffusion 1.5",
        architecture_source="inferred",
        model_type="lora",
        imported_at="2026-01-03T00:00:00+00:00",
        file_path=str(tmp_path / "first.safetensors"),
        file_exists=True,
        sha256="first-hash",
    )
    second_lora = ModelRecord(
        id=12,
        filename="second.safetensors",
        file_size_bytes=100,
        architecture="Stable Diffusion 1.5",
        architecture_source="user_confirmed",
        model_type="lora",
        imported_at="2026-01-04T00:00:00+00:00",
        file_path=str(tmp_path / "second.safetensors"),
        file_exists=True,
        sha256="second-hash",
    )
    engine.generate(
        model,
        request,
        lambda _step, _total: None,
        Event(),
        loras=((first_lora, 0.65), (second_lora, 1.2)),
    )
    assert pipeline.adapter_calls == [
        (["fisalia_lora_11", "fisalia_lora_12"], [0.65, 1.2])
    ]
    assert pipeline.loaded_loras == []
    assert pipeline.unload_lora_calls == 1

    engine.generate(model, request, lambda _step, _total: None, Event())
    assert pipeline.loaded_loras == []
    assert pipeline.unload_lora_calls == 1
    pipeline.fail_lora_loading = True
    with pytest.raises(InferenceUnavailableError, match="Could not load requested LoRA"):
        engine.generate(
            model,
            request,
            lambda _step, _total: None,
            Event(),
            loras=((first_lora, 0.8),),
        )
    assert pipeline.loaded_loras == []
    assert pipeline.unload_lora_calls == 1
    engine.generate(model, request, lambda _step, _total: None, Event())

    second_path = tmp_path / "another-creator.safetensors"
    second_model = ModelRecord(
        id=2,
        filename=second_path.name,
        file_size_bytes=100,
        architecture="Stable Diffusion 1.5",
        architecture_source="user_confirmed",
        model_type="checkpoint",
        imported_at="2026-01-02T00:00:00+00:00",
        file_path=str(second_path),
        file_exists=True,
    )
    engine.load_model(second_model)

    assert loaded_paths == [str(model_path), str(second_path)]


def test_interrupted_jobs_are_reconciled_when_history_reopens(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    manager, coordinator, _engine = generation_api
    model = manager.list_models()[0]
    request = GenerationRequest(
        model_id=model.id,
        prompt="Interrupted generation",
        seed=10,
    )
    stale_job = coordinator.store.create(model, request)
    coordinator.store.update(stale_job.id, status="running")

    reopened = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )

    recovered = reopened.get(stale_job.id)
    assert recovered.status == "failed"
    assert recovered.error == (
        "Application stopped during this generation. Retry it explicitly."
    )


def test_queue_persists_pending_jobs_and_starts_paused_after_reopen(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    first = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model_id, prompt="First queued image"),
    ).json()
    second = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model_id, prompt="Second queued image"),
    ).json()

    assert first["status"] == second["status"] == "queued"
    assert api_request("GET", "/api/v1/generation/queue").json()["paused"] is True
    coordinator.store.set_queue_paused(False)
    reopened = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )

    assert reopened.queue_is_paused() is True
    assert [job.id for job, _position, _estimate in reopened.queue_entries()] == [
        first["id"],
        second["id"],
    ]
    assert engine.generated_prompts == []


def test_queue_claim_is_single_and_interrupted_claim_requires_retry(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, _engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    queued = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model_id, prompt="Claim exactly once"),
    ).json()
    second_store = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )

    assert coordinator.store.claim_next_queued_job() is None
    coordinator.store.set_queue_paused(False)
    barrier = Barrier(2)

    def claim(store: GenerationStore) -> GenerationJob | None:
        barrier.wait()
        return store.claim_next_queued_job()

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(
            executor.map(claim, (coordinator.store, second_store))
        )

    claimed_jobs = [job for job in claims if job is not None]
    assert len(claimed_jobs) == 1
    assert claimed_jobs[0].id == queued["id"]
    assert claimed_jobs[0].status == "loading_model"
    assert second_store.claim_next_queued_job() is None

    reopened = GenerationStore(
        coordinator.store.database_path,
        coordinator.store.gallery_directory,
    )
    recovered = reopened.get(queued["id"])
    assert recovered.status == "failed"
    assert "Retry it explicitly" in recovered.error


def test_queue_processes_jobs_sequentially_in_order_and_preserves_history(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    prompts = ["Queued first", "Queued second", "Queued third"]
    jobs = [
        api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(model_id, prompt=prompt),
        ).json()
        for prompt in prompts
    ]

    reorder_response = api_request(
        "PATCH",
        "/api/v1/generation/queue/order",
        json_body={"job_ids": [jobs[2]["id"], jobs[0]["id"], jobs[1]["id"]]},
    )
    assert reorder_response.status_code == 200
    assert [
        entry["job"]["id"] for entry in reorder_response.json()["items"]
    ] == [jobs[2]["id"], jobs[0]["id"], jobs[1]["id"]]

    started = api_request("POST", "/api/v1/generation/queue/start")
    assert started.status_code == 200
    completed = [wait_for_terminal_job(job["id"]) for job in jobs]

    assert [job["status"] for job in completed] == ["completed"] * 3
    assert engine.generated_prompts == ["Queued third", "Queued first", "Queued second"]
    assert len(engine.generated_model_ids) == 3
    assert api_request("GET", "/api/v1/generation/queue").json()["paused"] is False
    removed = api_request("DELETE", f"/api/v1/generation/queue/jobs/{jobs[2]['id']}")
    assert removed.json() == {"removed": True, "history_preserved": True}
    assert coordinator.get(jobs[2]["id"]).status == "completed"


def test_queue_can_cancel_a_pending_job_without_dropping_the_next_job(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    first = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model_id, prompt="Cancel this pending job"),
    ).json()
    second = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model_id, prompt="Keep this pending job"),
    ).json()

    cancelled = api_request(
        "POST",
        f"/api/v1/generation/queue/jobs/{first['id']}/cancel",
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    api_request("POST", "/api/v1/generation/queue/start")
    completed = wait_for_terminal_job(second["id"])

    assert completed["status"] == "completed"
    assert engine.generated_prompts == ["Keep this pending job"]
    assert coordinator.get(first["id"]).status == "cancelled"


def test_queue_retries_failed_jobs_as_new_entries_and_keeps_later_jobs(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    source = tmp_path / "sd15-checkpoint.safetensors"
    create_checkpoint(source, metadata={"ss_base_model_version": "sd_v1-5"})
    model = manager.import_model(str(source))
    engine = FailFirstGenerationEngine()
    coordinator = GenerationCoordinator(
        manager,
        GenerationStore(
            tmp_path / "app-data" / "database" / "generation-history.sqlite3",
            tmp_path / "app-data" / "gallery",
        ),
        engine,
    )
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        failed = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(
                model.id,
                prompt="Retain this failed configuration",
                batch_size=2,
            ),
        ).json()
        next_job = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(model.id, prompt="Continue after failure"),
        ).json()
        api_request("POST", "/api/v1/generation/queue/start")
        failed_result = wait_for_terminal_job(failed["id"])
        next_result = wait_for_terminal_job(next_job["id"])

        assert failed_result["status"] == "failed"
        assert next_result["status"] == "completed"
        retry = api_request(
            "POST",
            f"/api/v1/generation/queue/jobs/{failed['id']}/retry",
        )
        assert retry.status_code == 202
        retried_result = wait_for_terminal_job(retry.json()["id"])

        assert retry.json()["id"] != failed["id"]
        assert retry.json()["prompt"] == failed["prompt"]
        assert retry.json()["model_id"] == failed["model_id"]
        assert retry.json()["batch_size"] == 2
        assert retried_result["status"] == "completed"
        assert coordinator.get(failed["id"]).status == "failed"
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def test_queue_fails_explicitly_when_selected_model_disappears(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    manager, coordinator, engine = generation_api
    model = manager.list_models()[0]
    queued = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body=generation_payload(model.id),
    ).json()
    manager.remove_model(model.id)
    api_request("POST", "/api/v1/generation/queue/start")
    failed = wait_for_terminal_job(queued["id"])

    assert failed["status"] == "failed"
    assert failed["model_id"] == model.id
    assert "model" in failed["error"].casefold()
    assert engine.generated_model_ids == []


def test_queue_switches_models_and_cancels_the_active_job(
    tmp_path: Path,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "models")
    first_source = tmp_path / "first.safetensors"
    second_source = tmp_path / "second.safetensors"
    create_checkpoint(first_source, metadata={"ss_base_model_version": "sd_v1-5"})
    create_checkpoint(
        second_source,
        metadata={"ss_base_model_version": "sd_v1-5", "test_model": "second"},
    )
    first_model = manager.import_model(str(first_source))
    second_model = manager.import_model(str(second_source))
    engine = FakeEngine()
    coordinator = GenerationCoordinator(
        manager,
        GenerationStore(
            tmp_path / "app-data" / "database" / "generation-history.sqlite3",
            tmp_path / "app-data" / "gallery",
        ),
        engine,
    )
    app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
    try:
        first = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(first_model.id, prompt="First model"),
        ).json()
        second = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(second_model.id, prompt="Second model"),
        ).json()
        api_request("POST", "/api/v1/generation/queue/start")
        assert wait_for_terminal_job(first["id"])["status"] == "completed"
        assert wait_for_terminal_job(second["id"])["status"] == "completed"
        assert engine.generated_model_ids == [first_model.id, second_model.id]
        assert engine.runtime_calls == [
            ("load", first_model.id),
            ("unload", first_model.id),
            ("load", second_model.id),
        ]

        blocking_engine = BlockingEngine()
        coordinator.shutdown()
        coordinator = GenerationCoordinator(
            manager,
            GenerationStore(
                tmp_path / "app-data" / "database" / "generation-history.sqlite3",
                tmp_path / "app-data" / "gallery",
            ),
            blocking_engine,
        )
        app.dependency_overrides[get_generation_coordinator] = lambda: coordinator
        active = api_request(
            "POST",
            "/api/v1/generation/queue/jobs",
            json_body=generation_payload(first_model.id, prompt="Cancel active"),
        ).json()
        api_request("POST", "/api/v1/generation/queue/start")
        assert blocking_engine.started.wait(timeout=2)
        cancelled_response = api_request(
            "POST",
            f"/api/v1/generation/queue/jobs/{active['id']}/cancel",
        )
        cancelled = wait_for_terminal_job(active["id"])
        assert cancelled_response.status_code == 200
        assert cancelled["status"] == "cancelled"
    finally:
        coordinator.shutdown()
        app.dependency_overrides.pop(get_generation_coordinator, None)


def test_embedding_snapshot_persists_and_missing_file_fails(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, coordinator, engine = generation_api
    source = tmp_path / "sd15-embedding.safetensors"
    create_embedding(
        source,
        metadata={
            "architecture": "stable-diffusion-v1-5",
            "ss_learned_words": "<milestone11>",
        },
    )
    embedding = manager.import_model(str(source))

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body={
            "model_id": 1,
            "prompt": "A portrait with <milestone11>",
            "negative_prompt": "no <milestone11>",
            "width": 512,
            "height": 512,
            "steps": 2,
            "embeddings": [
                {"model_id": embedding.id, "enabled": True},
            ],
        },
    )
    assert response.status_code == 202
    job_id = response.json()["id"]
    completed = wait_for_terminal_job(job_id)

    assert completed["status"] == "completed"
    assert completed["prompt"] == "A portrait with <milestone11>"
    assert completed["negative_prompt"] == "no <milestone11>"
    assert completed["embeddings"][0]["filename"] == embedding.filename
    assert completed["embeddings"][0]["trigger_tokens"] == ["<milestone11>"]
    assert engine.generated_embeddings[-1] == ((embedding.id, True),)

    Path(embedding.file_path).unlink()
    missing = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body={
            "model_id": 1,
            "prompt": "<milestone11>",
            "width": 512,
            "height": 512,
            "steps": 2,
            "embeddings": [
                {"model_id": embedding.id, "enabled": True},
            ],
        },
    )
    assert missing.status_code == 422
    assert "missing" in missing.json()["detail"].lower()


def test_external_vae_snapshot_persists_and_missing_file_fails(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, coordinator, engine = generation_api
    source = tmp_path / "external-sd15-vae.safetensors"
    create_vae(source, metadata={"architecture": "stable-diffusion-v1-5"})
    vae = manager.import_model(str(source))

    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body={
            "model_id": 1,
            "prompt": "A test image",
            "width": 512,
            "height": 512,
            "steps": 2,
            "vae_id": vae.id,
        },
    )
    assert response.status_code == 202
    job_id = response.json()["id"]
    completed = wait_for_terminal_job(job_id)
    assert completed["status"] == "completed"
    assert completed["vae"]["mode"] == "external"
    assert completed["vae"]["model_id"] == vae.id
    assert completed["vae"]["filename"] == vae.filename
    assert completed["vae"]["sha256"] == vae.sha256
    assert engine.generated_vaes[-1] == (vae.filename, vae.id, vae.sha256)

    managed = Path(vae.file_path)
    managed.unlink()
    queued = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body={
            "model_id": 1,
            "prompt": "Missing VAE should fail",
            "width": 512,
            "height": 512,
            "steps": 2,
            "vae_id": vae.id,
        },
    )
    assert queued.status_code == 422
    assert "missing" in queued.json()["detail"].lower()


def test_modified_queued_vae_fails_without_fallback(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
    tmp_path: Path,
) -> None:
    manager, coordinator, engine = generation_api
    source = tmp_path / "queued-vae.safetensors"
    create_vae(source, metadata={"architecture": "stable-diffusion-v1-5"})
    vae = manager.import_model(str(source))

    queued = api_request(
        "POST",
        "/api/v1/generation/queue/jobs",
        json_body={
            "model_id": 1,
            "prompt": "Use the snapshotted VAE",
            "width": 512,
            "height": 512,
            "steps": 2,
            "vae_id": vae.id,
        },
    )
    assert queued.status_code == 202
    job_id = queued.json()["id"]

    Path(vae.file_path).write_bytes(Path(vae.file_path).read_bytes() + b"modified")

    api_request("POST", "/api/v1/generation/queue/start")
    failed = wait_for_terminal_job(job_id)

    assert failed["status"] == "failed"
    assert "modified" in (failed["error"] or "").lower()
    assert engine.generated_vaes == []


def test_batch_size_runs_sequentially_and_saves_every_image(
    generation_api: tuple[ModelManager, GenerationCoordinator, FakeEngine],
) -> None:
    _manager, coordinator, engine = generation_api
    model_id = coordinator.model_manager.list_models()[0].id
    response = api_request(
        "POST",
        "/api/v1/generation/jobs",
        json_body=generation_payload(model_id, batch_size=2),
    )
    completed = wait_for_terminal_job(response.json()["id"])
    job = coordinator.get(response.json()["id"])

    assert completed["status"] == "completed"
    assert completed["batch_size"] == 2
    assert completed["image_url"] == f"/api/v1/generation/jobs/{job.id}/image"
    assert len(completed["image_urls"]) == 2
    assert job.current_step == job.total_steps == 6
    assert job.image_seeds == (1234, 1235)
    assert engine.generated_seeds == [1234, 1235]
    assert all(
        coordinator.store.image_path_for_index(job.id, index).is_file()
        for index in range(2)
    )
