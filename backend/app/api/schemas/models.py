from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelTypeFilter = Literal["checkpoint", "lora", "vae", "embedding", "controlnet"]
ModelSort = Literal["recent", "oldest", "name", "size"]
ConfirmedArchitecture = Literal["Stable Diffusion 1.5", "Stable Diffusion XL"]
ArchitectureSource = Literal["inferred", "user_confirmed", "legacy", "unknown"]


class ModelImportRequest(BaseModel):
    source_path: str = Field(min_length=1, max_length=32767)


class ModelArchitectureConfirmation(BaseModel):
    architecture: ConfirmedArchitecture


class ModelSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_size_bytes: int
    architecture: str
    model_type: str
    imported_at: str
    source_path: str
    file_path: str
    file_exists: bool
    architecture_source: ArchitectureSource
    provider: str | None = None
    creator: str | None = None
    source_url: str | None = None
    version: str | None = None
    license_name: str | None = None
    provider_model_id: str | None = None
    sha256: str
    trigger_tokens: tuple[str, ...] = ()
    preview_images: tuple[str, ...] = ()


class ModelRuntimeResponse(BaseModel):
    model_id: int | None
    model_filename: str | None
    status: Literal[
        "unloaded",
        "loaded",
        "loading",
        "unloading",
        "error",
    ]
    generation_status: str


class ModelListResponse(BaseModel):
    items: list[ModelSummary]
    storage_directory: str


class ModelRemovalResponse(BaseModel):
    removed: Literal[True] = True
    file_preserved: Literal[True] = True


class ManagedModelRemovalResponse(BaseModel):
    removed: Literal[True] = True
    managed_file_deleted: bool
    source_file_deleted: bool
    deleted_bytes: int = Field(ge=0)
