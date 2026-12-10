from contextlib import asynccontextmanager
import logging
import os
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.api.routes.generation import (
    get_generation_coordinator,
    router as generation_router,
)
from app.api.routes.models import router as models_router
from app.api.routes.engines import router as engines_router
from app.api.routes.model_hub import router as model_hub_router
from app.api.routes.shutdown import router as shutdown_router
from app.generation.service import GenerationServiceError
from app.api.dependencies import get_download_manager, get_storage_migration_manager
from app.model_hub.downloads import DownloadError
from app.model_hub.providers import ProviderError
from app.models.manager import ModelManagerError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    yield
    if get_generation_coordinator.cache_info().currsize:
        get_generation_coordinator().shutdown()
        get_generation_coordinator.cache_clear()
    if get_download_manager.cache_info().currsize:
        get_download_manager().shutdown()
        get_download_manager.cache_clear()
    if get_storage_migration_manager.cache_info().currsize:
        get_storage_migration_manager().shutdown()
        get_storage_migration_manager.cache_clear()


app = FastAPI(
    title="Fisalimage Local Backend",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:1420",
        "http://127.0.0.1:1420",
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api/v1")
app.include_router(models_router, prefix="/api/v1/models", tags=["models"])
app.include_router(engines_router, prefix="/api/v1/engines", tags=["engines"])
app.include_router(model_hub_router, prefix="/api/v1/hub", tags=["model-hub"])
app.include_router(
    generation_router,
    prefix="/api/v1/generation",
    tags=["generation"],
)
app.include_router(shutdown_router, prefix="/api/v1")


@app.exception_handler(ModelManagerError)
async def model_manager_error_handler(
    request: Request,
    error: ModelManagerError,
) -> JSONResponse:
    if error.status_code >= 500:
        logger.error("Model manager request failed: %s", error)
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": str(error)},
    )


@app.exception_handler(DownloadError)
async def download_error_handler(
    request: Request,
    error: DownloadError,
) -> JSONResponse:
    if error.status_code >= 500:
        logger.error("Model download request failed: %s", error)
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": str(error)},
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(
    request: Request,
    error: ProviderError,
) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": str(error)},
    )


@app.exception_handler(GenerationServiceError)
async def generation_service_error_handler(
    request: Request,
    error: GenerationServiceError,
) -> JSONResponse:
    if error.status_code >= 500:
        logger.error("Generation request failed: %s", error)
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": str(error)},
    )


def main() -> None:
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=int(os.environ["FISALIA_BACKEND_PORT"]),
            log_level="info",
            access_log=os.environ.get("FISALIA_CONSOLE_LOGS") != "1",
        )
    )
    app.state.uvicorn_server = server
    app.state.shutdown_token = os.environ["FISALIA_BACKEND_SHUTDOWN_TOKEN"]
    server.run()


if __name__ == "__main__":
    main()
