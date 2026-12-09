from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Query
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

router = APIRouter()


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
    return ModelListResponse(
        items=[ModelSummary.model_validate(asdict(record)) for record in records],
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
