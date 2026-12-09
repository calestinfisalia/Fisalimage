from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["fisalia-image-studio"] = "fisalia-image-studio"
    api_version: Literal["v1"] = "v1"


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@router.get("/status", response_model=HealthResponse)
def status() -> HealthResponse:
    return HealthResponse()
