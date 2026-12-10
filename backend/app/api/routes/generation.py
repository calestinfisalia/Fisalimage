from dataclasses import asdict
import mimetypes
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.dependencies import get_generation_coordinator, get_model_manager
from app.api.schemas.generation import (
    GenerationQueueEntryResponse,
    GenerationQueueOrderRequest,
    GenerationQueueResponse,
    GenerationHistoryRemovalResponse,
    GenerationHistoryResponse,
    GenerationJobResponse,
    GenerationRequest,
    InputImageRequest,
    InputImageDataRequest,
    InputImageResponse,
    GenerationSystemResponse,
    GenerationPreviewSettings,
)
from app.generation.service import GenerationCoordinator, GenerationJob
from app.models.manager import ModelManager
from app.runtime.sd15_config import sd15_configuration_download

router = APIRouter()


@router.get("/settings/live-preview", response_model=GenerationPreviewSettings)
def get_live_preview_setting(
    manager: ModelManager = Depends(get_model_manager),
) -> GenerationPreviewSettings:
    return GenerationPreviewSettings(
        live_preview_enabled=manager.get_generation_preview_enabled()
    )


@router.patch("/settings/live-preview", response_model=GenerationPreviewSettings)
def update_live_preview_setting(
    request: GenerationPreviewSettings,
    manager: ModelManager = Depends(get_model_manager),
) -> GenerationPreviewSettings:
    return GenerationPreviewSettings(
        live_preview_enabled=manager.set_generation_preview_enabled(
            request.live_preview_enabled
        )
    )


@router.get("/sd15-configuration")
def sd15_configuration_status() -> dict[str, object]:
    return sd15_configuration_download.snapshot()


@router.post("/sd15-configuration/download", status_code=202)
def download_sd15_configuration() -> dict[str, object]:
    return sd15_configuration_download.start()


@router.get("/sd15-configuration/log")
def sd15_configuration_log() -> dict[str, str]:
    return sd15_configuration_download.log_snapshot()


def _job_response(job: GenerationJob) -> GenerationJobResponse:
    values = asdict(job)
    if values["image_filenames"]:
        values["image_url"] = f"/api/v1/generation/jobs/{values['id']}/image"
        values["image_urls"] = [
            f"/api/v1/generation/jobs/{values['id']}/images/{index}"
            for index in range(len(values["image_filenames"]))
        ]
    else:
        values["image_url"] = None
        values["image_urls"] = []
    values.pop("image_filenames")
    values.pop("image_seeds")
    return GenerationJobResponse.model_validate(values)


def _queue_response(coordinator: GenerationCoordinator) -> GenerationQueueResponse:
    queue_state = coordinator.queue_status()
    return GenerationQueueResponse(
        paused=queue_state["paused"],
        active_job_id=queue_state["active_job_id"],
        items=[
            GenerationQueueEntryResponse(
                job=_job_response(job),
                position=position,
                estimated_duration_seconds=estimate,
            )
            for job, position, estimate in queue_state["items"]
        ],
    )


@router.get("/system", response_model=GenerationSystemResponse)
def generation_system(
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationSystemResponse:
    return GenerationSystemResponse.model_validate(coordinator.system_info())


@router.get("/history", response_model=GenerationHistoryResponse)
def generation_history(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationHistoryResponse:
    return GenerationHistoryResponse(
        items=[_job_response(job) for job in coordinator.history(limit)],
        gallery_directory=coordinator.gallery_directory,
    )


@router.post("/input-image", response_model=InputImageResponse)
def register_input_image(
    request: InputImageRequest,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> InputImageResponse:
    return InputImageResponse.model_validate(
        coordinator.store_input_image(request.source_path)
    )


@router.post("/input-image/data", response_model=InputImageResponse)
def register_input_image_data(
    request: InputImageDataRequest,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> InputImageResponse:
    return InputImageResponse.model_validate(
        coordinator.store_input_image_data(request.data_url, request.filename)
    )


@router.post("/jobs/{job_id}/images/{image_index}/input", response_model=InputImageResponse)
def register_generated_image_as_input(
    job_id: str,
    image_index: int,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> InputImageResponse:
    return InputImageResponse.model_validate(
        coordinator.store_generated_image_as_input(job_id, image_index)
    )


@router.get("/input-image/{asset_id}/preview")
def input_image_preview(
    asset_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> FileResponse:
    asset = coordinator.store.get_input_image(asset_id)
    media_type, _encoding = mimetypes.guess_type(asset["path"])
    return FileResponse(asset["path"], media_type=media_type or "application/octet-stream")


@router.delete(
    "/history/{job_id}",
    response_model=GenerationHistoryRemovalResponse,
)
def remove_generation_history(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationHistoryRemovalResponse:
    coordinator.delete_history(job_id)
    return GenerationHistoryRemovalResponse()


@router.delete("/history/{job_id}/image", response_model=GenerationJobResponse)
def delete_generation_image(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.delete_image(job_id))


@router.post("/jobs", response_model=GenerationJobResponse, status_code=202)
def start_generation(
    generation_request: GenerationRequest,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.start(generation_request))


@router.get("/jobs/{job_id}", response_model=GenerationJobResponse)
def get_generation(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.get(job_id))


@router.get("/jobs/{job_id}/preview")
def generation_preview(
    job_id: str,
    image_index: Annotated[int, Query(ge=0, le=9)],
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> FileResponse:
    preview_path = coordinator.store.latest_preview_path(job_id, image_index)
    return FileResponse(
        preview_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/jobs/{job_id}/cancel", response_model=GenerationJobResponse)
def cancel_generation(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.cancel(job_id))


@router.get("/jobs/{job_id}/image")
def generation_image(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> FileResponse:
    image_path = coordinator.store.image_path(job_id)
    job = coordinator.get(job_id)
    return FileResponse(
        image_path,
        media_type="image/png",
        filename=job.output_filename,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/jobs/{job_id}/images/{image_index}")
def generation_batch_image(
    job_id: str,
    image_index: int,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> FileResponse:
    image_path = coordinator.store.image_path_for_index(job_id, image_index)
    return FileResponse(
        image_path,
        media_type="image/png",
        filename=image_path.name,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/queue", response_model=GenerationQueueResponse)
def generation_queue(
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationQueueResponse:
    return _queue_response(coordinator)


@router.post("/queue/jobs", response_model=GenerationJobResponse, status_code=202)
def enqueue_generation(
    generation_request: GenerationRequest,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.enqueue(generation_request))


@router.post("/queue/start", response_model=GenerationQueueResponse)
def start_generation_queue(
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationQueueResponse:
    coordinator.start_queue()
    return _queue_response(coordinator)


@router.post("/queue/pause", response_model=GenerationQueueResponse)
def pause_generation_queue(
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationQueueResponse:
    coordinator.pause_queue()
    return _queue_response(coordinator)


@router.patch("/queue/order", response_model=GenerationQueueResponse)
def reorder_generation_queue(
    request: GenerationQueueOrderRequest,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationQueueResponse:
    coordinator.reorder_queue(request.job_ids)
    return _queue_response(coordinator)


@router.post("/queue/jobs/{job_id}/cancel", response_model=GenerationJobResponse)
def cancel_queued_generation(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.cancel(job_id))


@router.post("/queue/jobs/{job_id}/retry", response_model=GenerationJobResponse, status_code=202)
def retry_queued_generation(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> GenerationJobResponse:
    return _job_response(coordinator.retry_queue_job(job_id))


@router.delete("/queue/jobs/{job_id}")
def remove_generation_queue_entry(
    job_id: str,
    coordinator: GenerationCoordinator = Depends(get_generation_coordinator),
) -> dict[str, bool]:
    coordinator.remove_queue_entry(job_id)
    return {"removed": True, "history_preserved": True}
