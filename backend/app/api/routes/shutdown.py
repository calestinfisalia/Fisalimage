import secrets
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request

router = APIRouter()


@router.post("/shutdown", status_code=202)
async def shutdown(
    request: Request,
    token: Annotated[str | None, Header(alias="X-Fisalia-Shutdown-Token")] = None,
) -> dict[str, str]:
    expected_token = getattr(request.app.state, "shutdown_token", None)
    if not expected_token or not token or not secrets.compare_digest(token, expected_token):
        raise HTTPException(status_code=403, detail="Invalid shutdown token")

    server = getattr(request.app.state, "uvicorn_server", None)
    if server is None:
        raise HTTPException(status_code=503, detail="Backend server is not ready")

    server.should_exit = True
    return {"status": "stopping"}
