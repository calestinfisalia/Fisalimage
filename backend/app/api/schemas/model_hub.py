from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

HubProvider = Literal["huggingface", "civitai"]
HubModelType = Literal["checkpoint", "lora", "vae", "embedding", "controlnet"]
HubArchitecture = Literal[
    "Stable Diffusion 1.5",
    "Stable Diffusion XL",
    "Flux",
    "Unknown",
    "Unknown / Unverified",
]


class HubSearchResponse(BaseModel):
    items: list[dict[str, Any]]
    provider: HubProvider


class HubDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: HubProvider
    model_id: str = Field(min_length=1, max_length=300)
    version_id: str = Field(min_length=1, max_length=300)
    file_id: str = Field(min_length=1, max_length=1000)
    filename: str = Field(min_length=1, max_length=255)
    expected_size_bytes: int | None = Field(default=None, gt=0)
    checksum: str | None = Field(default=None, min_length=16, max_length=128)
    checksum_algorithm: str | None = Field(default=None, max_length=20)


class HubDownloadResponse(BaseModel):
    id: str
    provider: HubProvider
    model_id: str
    version_id: str
    file_id: str
    filename: str
    status: Literal[
        "queued",
        "downloading",
        "paused",
        "installing",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    ]
    downloaded_bytes: int
    total_bytes: int | None
    speed_bytes_per_second: float | None
    eta_seconds: int | None
    error: str | None
    installed_model_id: int | None
    installed_file_exists: bool
    updated_at: str


class HubDownloadListResponse(BaseModel):
    items: list[HubDownloadResponse]
    temporary_download_directory: str


class CivitaiCredentialStatus(BaseModel):
    configured: bool
    source: Literal["environment", "credential_manager", "none"]
    masked: str | None


class CivitaiCredentialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    api_key: str = Field(min_length=1, max_length=4096)


class CivitaiConnectionResponse(BaseModel):
    status: Literal[
        "no_key",
        "valid",
        "invalid_key",
        "forbidden",
        "rate_limited",
        "network_error",
        "server_error",
        "unexpected",
        "provider_error",
    ]
    message: str
    authenticated: bool
    username: str | None = None


class StorageSettingsResponse(BaseModel):
    model_storage_directory: str
    temporary_download_directory: str
    model_storage_free_bytes: int | None
    temporary_download_free_bytes: int | None
    temporary_download_configured: bool


class StorageSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_storage_directory: str | None = Field(default=None, min_length=1, max_length=32767)
    temporary_download_directory: str | None = Field(default=None, min_length=1, max_length=32767)


class StorageMigrationRequest(BaseModel):
    destination: str = Field(min_length=1, max_length=32767)


class StorageMigrationPreview(BaseModel):
    destination: str
    model_count: int
    total_size_bytes: int
    free_bytes: int
    sufficient_space: bool


class StorageMigrationJobResponse(BaseModel):
    id: str
    destination: str
    model_count: int
    total_size_bytes: int
    copied_bytes: int
    status: Literal[
        "queued",
        "running",
        "cancelling",
        "completed",
        "cancelled",
        "failed",
    ]
    error: str | None
