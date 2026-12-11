from pathlib import Path
import os
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from app.api.dependencies import get_generation_coordinator, get_model_manager
from app.generation.service import GenerationConflictError, GenerationCoordinator
from app.models.manager import ModelManager

router = APIRouter()
COMFYUI_VERSION = "v0.48.0"


class EnginePreferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Literal["automatic", "diffusers", "comfyui"]


def _comfyui_directory(manager: ModelManager) -> Path | None:
    data_root = Path(os.environ.get("FISALIA_DATA_DIR", manager.app_data_dir.parent))
    versions = data_root / "runtime" / "comfyui" / "versions" / COMFYUI_VERSION
    if not versions.is_dir():
        return None
    for python in versions.rglob("python_embeded/python.exe"):
        root = python.parent.parent
        if (root / "ComfyUI" / "main.py").is_file():
            return root
    return None


def _engine_response(manager: ModelManager) -> dict[str, object]:
    comfy_directory = _comfyui_directory(manager)
    return {
        "engine": manager.get_inference_engine(),
        "manual_engine": manager.get_manual_inference_engine(),
        "available_engines": ["diffusers", *(["comfyui"] if comfy_directory else [])],
        "comfyui_installed": comfy_directory is not None,
        "comfyui_version": COMFYUI_VERSION,
    }


@router.get("/preference")
def get_engine_preference(
    manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> dict[str, object]:
    return _engine_response(manager)


@router.put("/preference")
def update_engine_preference(
    request: EnginePreferenceRequest,
    manager: Annotated[ModelManager, Depends(get_model_manager)],
    coordinator: Annotated[GenerationCoordinator, Depends(get_generation_coordinator)],
) -> dict[str, object]:
    runtime = coordinator.model_runtime()
    if runtime["generation_status"] != "idle" or runtime["status"] in {"loading", "unloading"}:
        raise GenerationConflictError("Wait for the current generation and model operation to finish before switching inference engines.")
    if request.engine == "comfyui" and _comfyui_directory(manager) is None:
        raise HTTPException(
            status_code=409,
            detail="Install the optional ComfyUI runtime in Settings before selecting it.",
        )
    manager.set_inference_engine(request.engine)
    return _engine_response(manager)
