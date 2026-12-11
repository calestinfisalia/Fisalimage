from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import (
    get_download_manager,
    get_model_manager,
    get_storage_migration_manager,
)
from app.api.schemas.model_hub import (
    HubDownloadListResponse,
    HubDownloadRequest,
    HubDownloadResponse,
    HubProvider,
    CivitaiCredentialStatus,
    CivitaiCredentialRequest,
    CivitaiConnectionResponse,
    StorageMigrationPreview,
    StorageMigrationRequest,
    StorageMigrationJobResponse,
    StorageSettingsRequest,
    StorageSettingsResponse,
)
from app.model_hub.downloads import DownloadManager
from app.model_hub.storage import StorageMigrationManager
from app.model_hub.providers import (
    ProviderValidationError,
    provider_detail,
    provider_search,
)
from app.model_hub.providers import test_civitai_connection
from app.model_hub.credentials import (
    CredentialStoreUnavailableError,
    civitai_credential_status,
    clear_civitai_key,
    set_civitai_key,
)
from app.models.manager import ModelManager

router = APIRouter()


@router.get("/search")
def search_models(
    provider: HubProvider,
    query: Annotated[str, Query(max_length=200)] = "",
    model_type: Literal["checkpoint", "lora", "vae", "embedding", "controlnet"] | None = None,
    architecture: Annotated[str | None, Query(max_length=100)] = None,
    category: Annotated[str | None, Query(max_length=60)] = None,
    include_nsfw: bool = False,
    sort: Literal["popular", "recent"] = "popular",
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> dict[str, object]:
    return {
        "provider": provider,
        "items": provider_search(
            provider,
            query,
            model_type,
            architecture,
            category,
            sort,
            limit,
            include_nsfw=include_nsfw,
        ),
    }


@router.post("/downloads", response_model=HubDownloadResponse, status_code=202)
def create_download(
    request: HubDownloadRequest,
    downloads: DownloadManager = Depends(get_download_manager),
) -> HubDownloadResponse:
    job = downloads.create(
        provider=request.provider,
        model_id=request.model_id,
        version_id=request.version_id,
        file_id=request.file_id,
        filename=request.filename,
        expected_size_bytes=request.expected_size_bytes,
        checksum=request.checksum,
        checksum_algorithm=request.checksum_algorithm,
    )
    return HubDownloadResponse.model_validate(job)


@router.get("/downloads", response_model=HubDownloadListResponse)
def list_downloads(
    downloads: DownloadManager = Depends(get_download_manager),
) -> HubDownloadListResponse:
    return HubDownloadListResponse(
        items=[HubDownloadResponse.model_validate(item) for item in downloads.list()],
        temporary_download_directory=downloads.temporary_directory,
    )


@router.delete("/downloads")
def clear_download_history(
    downloads: DownloadManager = Depends(get_download_manager),
) -> dict[str, int]:
    return {"deleted": downloads.delete_history()}


@router.delete("/downloads/{download_id}")
def delete_download_history_item(
    download_id: str,
    downloads: DownloadManager = Depends(get_download_manager),
) -> dict[str, int]:
    return {"deleted": downloads.delete_history(download_id)}


@router.get("/downloads/{download_id}", response_model=HubDownloadResponse)
def get_download(
    download_id: str,
    downloads: DownloadManager = Depends(get_download_manager),
) -> HubDownloadResponse:
    return HubDownloadResponse.model_validate(downloads.get(download_id))


@router.post(
    "/downloads/{download_id}/{action}",
    response_model=HubDownloadResponse,
)
def change_download(
    download_id: str,
    action: Literal["pause", "resume", "cancel"],
    downloads: DownloadManager = Depends(get_download_manager),
) -> HubDownloadResponse:
    updated = {
        "pause": downloads.pause,
        "resume": downloads.resume,
        "cancel": downloads.cancel,
    }[action](download_id)
    return HubDownloadResponse.model_validate(updated)


@router.get(
    "/settings/civitai",
    response_model=CivitaiCredentialStatus,
)
def get_civitai_status() -> CivitaiCredentialStatus:
    return CivitaiCredentialStatus.model_validate(civitai_credential_status())


@router.patch(
    "/settings/civitai",
    response_model=CivitaiCredentialStatus,
)
def update_civitai_key(
    request: CivitaiCredentialRequest,
) -> CivitaiCredentialStatus:
    try:
        set_civitai_key(request.api_key)
    except (CredentialStoreUnavailableError, ValueError) as error:
        raise ProviderValidationError(str(error)) from error
    return CivitaiCredentialStatus.model_validate(civitai_credential_status())


@router.delete(
    "/settings/civitai",
    response_model=CivitaiCredentialStatus,
)
def remove_civitai_key() -> CivitaiCredentialStatus:
    try:
        clear_civitai_key()
    except CredentialStoreUnavailableError as error:
        raise ProviderValidationError(str(error)) from error
    return CivitaiCredentialStatus.model_validate(civitai_credential_status())


@router.post(
    "/settings/civitai/test",
    response_model=CivitaiConnectionResponse,
)
def test_civitai() -> CivitaiConnectionResponse:
    return CivitaiConnectionResponse.model_validate(test_civitai_connection())


@router.get("/settings/storage", response_model=StorageSettingsResponse)
def get_storage_settings(
    manager: ModelManager = Depends(get_model_manager),
) -> StorageSettingsResponse:
    return StorageSettingsResponse.model_validate(manager.get_storage_settings())


@router.patch("/settings/storage", response_model=StorageSettingsResponse)
def update_storage_settings(
    request: StorageSettingsRequest,
    manager: ModelManager = Depends(get_model_manager),
) -> StorageSettingsResponse:
    return StorageSettingsResponse.model_validate(
        manager.update_storage_settings(
            model_storage_directory=request.model_storage_directory,
            temporary_download_directory=request.temporary_download_directory,
        )
    )


@router.get("/settings/storage/temporary-files")
def list_temporary_files(
    downloads: DownloadManager = Depends(get_download_manager),
) -> dict[str, object]:
    items = downloads.list_temporary_files()
    return {
        "items": items,
        "total_size_bytes": sum(item["size_bytes"] for item in items),
        "temporary_download_directory": downloads.temporary_directory,
    }


@router.post("/settings/storage/temporary-files/clear")
def clear_temporary_files(
    request: dict[str, list[str]],
    downloads: DownloadManager = Depends(get_download_manager),
) -> dict[str, int]:
    file_ids = request.get("file_ids")
    if not isinstance(file_ids, list) or any(not isinstance(item, str) for item in file_ids):
        from fastapi import HTTPException

        raise HTTPException(status_code=422, detail="file_ids must be a list of strings.")
    return downloads.clear_temporary_files(file_ids)


@router.post(
    "/settings/storage/migration-preview",
    response_model=StorageMigrationPreview,
)
def storage_migration_preview(
    request: StorageMigrationRequest,
    manager: ModelManager = Depends(get_model_manager),
) -> StorageMigrationPreview:
    return StorageMigrationPreview.model_validate(
        manager.storage_migration_preview(request.destination)
    )


@router.post(
    "/settings/storage/migrate",
    response_model=StorageMigrationJobResponse,
)
def migrate_storage(
    request: StorageMigrationRequest,
    migrations: StorageMigrationManager = Depends(get_storage_migration_manager),
) -> StorageMigrationJobResponse:
    return StorageMigrationJobResponse.model_validate(
        migrations.start(request.destination)
    )


@router.get(
    "/settings/storage/migrations/{migration_id}",
    response_model=StorageMigrationJobResponse,
)
def get_storage_migration(
    migration_id: str,
    migrations: StorageMigrationManager = Depends(get_storage_migration_manager),
) -> StorageMigrationJobResponse:
    return StorageMigrationJobResponse.model_validate(migrations.get(migration_id))


@router.post(
    "/settings/storage/migrations/{migration_id}/cancel",
    response_model=StorageMigrationJobResponse,
)
def cancel_storage_migration(
    migration_id: str,
    migrations: StorageMigrationManager = Depends(get_storage_migration_manager),
) -> StorageMigrationJobResponse:
    return StorageMigrationJobResponse.model_validate(migrations.cancel(migration_id))


@router.get("/{provider}/{model_id:path}")
def model_detail(provider: HubProvider, model_id: str) -> dict[str, object]:
    return provider_detail(provider, model_id)
