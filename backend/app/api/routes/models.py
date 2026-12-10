from dataclasses import asdict
import re
from typing import Annotated
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.dependencies import get_generation_coordinator, get_model_manager
from app.api.schemas.models import (
    ModelArchitectureConfirmation,
    ModelImportRequest,
    ModelListResponse,
    ManagedModelRemovalResponse,
    ModelRemovalResponse,
    ModelRuntimeResponse,
    ModelSort,
    ModelSummary,
    ModelTypeFilter,
)
from app.generation.service import GenerationConflictError, GenerationCoordinator
from app.models.manager import ModelManager
from app.models.preview_cache import cached_preview
from app.model_hub.providers import provider_detail, provider_search

router = APIRouter()


def _civitai_model_id(model: object) -> str | None:
    provider = getattr(model, "provider", None)
    model_id = getattr(model, "provider_model_id", None)
    if provider != "civitai":
        return None
    if isinstance(model_id, str) and model_id.isdigit():
        return model_id
    source_url = getattr(model, "source_url", None)
    if isinstance(source_url, str):
        parsed = urlparse(source_url)
        parts = parsed.path.strip("/").split("/")
        if parsed.hostname in {"civitai.com", "www.civitai.com"} and len(parts) >= 2 and parts[0] == "models" and parts[1].isdigit():
            return parts[1]
    return None


def _match_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _find_imported_model_previews(model: object) -> tuple[str, ...]:
    filename = getattr(model, "filename", "")
    model_type = getattr(model, "model_type", "")
    architecture = getattr(model, "architecture", "")
    if not isinstance(filename, str) or model_type not in {"checkpoint", "lora"}:
        return ()
    stem = filename.rsplit(".", 1)[0]
    allowed_architectures = {"Stable Diffusion 1.5", "Stable Diffusion XL", "Flux"}
    results = provider_search(
        "civitai",
        stem,
        model_type,
        architecture if architecture in allowed_architectures else None,
        None,
        "popular",
        limit=12,
        include_nsfw=False,
    )
    target = _match_key(stem)
    for candidate in results:
        names = [candidate.get("name", "")]
        for version in candidate.get("versions", []):
            if isinstance(version, dict):
                names.extend(
                    file.get("filename", "")
                    for file in version.get("files", [])
                    if isinstance(file, dict)
                )
        if not any(isinstance(name, str) and _match_key(name.rsplit(".", 1)[0]) == target for name in names):
            continue
        images = candidate.get("preview_images", [])
        if isinstance(images, list):
            return tuple(
                image for image in images[:4]
                if isinstance(image, str) and image.startswith("https://")
            )
    return ()


@router.get("/{model_id}/preview/{image_index}")
def get_model_preview(
    model_id: int,
    image_index: int,
    manager: ModelManager = Depends(get_model_manager),
) -> FileResponse:
    if image_index < 0 or image_index >= 4:
        raise HTTPException(status_code=404, detail="Preview image not found.")
    model = manager.get_model(model_id)
    previews = model.preview_images
    provider_model_id = _civitai_model_id(model)
    if not previews and provider_model_id:
        try:
            detail = provider_detail("civitai", provider_model_id)
            raw_previews = detail.get("preview_images", [])
            previews = tuple(
                value for value in raw_previews
                if isinstance(value, str) and value.startswith("https://")
            )[:4] if isinstance(raw_previews, list) else ()
            manager.store_preview_metadata(model.id, previews)
        except Exception as error:
            # A missing provider sample must not prevent model listing/loading.
            raise HTTPException(status_code=404, detail="The provider preview is currently unavailable.") from error
    elif not previews:
        try:
            previews = _find_imported_model_previews(model)
            manager.store_preview_metadata(model.id, previews)
        except Exception as error:
            # Name matching is optional and never changes model identity.
            raise HTTPException(status_code=404, detail="No matching community preview was found.") from error
    if image_index >= len(previews):
        raise HTTPException(status_code=404, detail="Preview image not found.")
    try:
        path = cached_preview(
            manager.app_data_dir / "cache" / "model-previews",
            previews[image_index],
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return FileResponse(path, headers={"Cache-Control": "public, max-age=31536000, immutable"})


class ModelImportResponse(BaseModel):
    model: ModelSummary


@router.get("", response_model=ModelListResponse)
def list_models(
    search: Annotated[str, Query(max_length=200)] = "",
    model_type: ModelTypeFilter | None = None,
    architecture: Annotated[str | None, Query(max_length=100)] = None,
    sort: ModelSort = "recent",
    manager: ModelManager = Depends(get_model_manager),
) -> ModelListResponse:
    records = manager.list_models(
        query=search,
        model_type=model_type,
        architecture=architecture,
        sort=sort,
    )
    items = []
    for record in records:
        item = asdict(record)
        if not item["preview_images"] and (
            _civitai_model_id(record) or record.model_type in {"checkpoint", "lora"}
        ):
            item["preview_images"] = ["provider-preview"]
        items.append(ModelSummary.model_validate(item))
    return ModelListResponse(
        items=items,
        storage_directory=manager.storage_directory,
    )


@router.post("/import", response_model=ModelImportResponse, status_code=201)
def import_model(
    request: ModelImportRequest,
    manager: ModelManager = Depends(get_model_manager),
) -> ModelImportResponse:
    record = manager.import_model(request.source_path)
    return ModelImportResponse(model=ModelSummary.model_validate(asdict(record)))


@router.delete("/{model_id}", response_model=ModelRemovalResponse)
def remove_model(
    model_id: int,
    manager: ModelManager = Depends(get_model_manager),
) -> ModelRemovalResponse:
    manager.remove_model(model_id)
    return ModelRemovalResponse()


@router.delete(
    "/{model_id}/from-disk",
    response_model=ManagedModelRemovalResponse,
)
def remove_model_from_disk(
    model_id: int,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
    manager: ModelManager = Depends(get_model_manager),
) -> ManagedModelRemovalResponse:
    runtime = coordinator.model_runtime()
    if runtime["generation_status"] != "idle" or runtime["status"] in {
        "loading",
        "unloading",
    }:
        raise GenerationConflictError(
            "Wait for model loading, unloading, and generation to finish before deleting a model file."
        )
    if runtime["model_id"] == model_id:
        raise GenerationConflictError(
            "Unload this model before deleting its managed file."
        )
    managed_deleted, source_deleted, deleted_bytes = manager.remove_model_from_disk(
        model_id
    )
    return ManagedModelRemovalResponse(
        managed_file_deleted=managed_deleted,
        source_file_deleted=source_deleted,
        deleted_bytes=deleted_bytes,
    )


@router.patch("/{model_id}/architecture", response_model=ModelSummary)
def confirm_model_architecture(
    model_id: int,
    request: ModelArchitectureConfirmation,
    manager: ModelManager = Depends(get_model_manager),
) -> ModelSummary:
    record = manager.confirm_architecture(model_id, request.architecture)
    return ModelSummary.model_validate(asdict(record))


@router.post("/{model_id}/load", response_model=ModelRuntimeResponse)
def load_model(
    model_id: int,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> ModelRuntimeResponse:
    return ModelRuntimeResponse.model_validate(coordinator.load_model(model_id))


@router.get("/runtime", response_model=ModelRuntimeResponse)
def model_runtime(
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> ModelRuntimeResponse:
    return ModelRuntimeResponse.model_validate(coordinator.model_runtime())


@router.post("/{model_id}/unload", response_model=ModelRuntimeResponse)
def unload_model(
    model_id: int,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> ModelRuntimeResponse:
    return ModelRuntimeResponse.model_validate(coordinator.unload_model(model_id))
