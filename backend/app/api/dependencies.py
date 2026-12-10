from functools import lru_cache

from app.generation.engine import ArchitectureInferenceEngine
from app.generation.service import GenerationCoordinator
from app.model_hub.downloads import DownloadManager
from app.model_hub.storage import StorageMigrationManager
from app.models.manager import ModelManager


@lru_cache(maxsize=1)
def get_model_manager() -> ModelManager:
    return ModelManager.from_environment()


@lru_cache(maxsize=1)
def get_generation_coordinator() -> GenerationCoordinator:
    return GenerationCoordinator.from_environment(
        get_model_manager(),
        ArchitectureInferenceEngine(get_model_manager()),
    )


@lru_cache(maxsize=1)
def get_download_manager() -> DownloadManager:
    return DownloadManager(get_model_manager())


@lru_cache(maxsize=1)
def get_storage_migration_manager() -> StorageMigrationManager:
    return StorageMigrationManager(get_model_manager())
