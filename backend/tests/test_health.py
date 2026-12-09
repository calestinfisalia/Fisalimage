import anyio
import httpx
from app.main import app


def request(
    method: str,
    path: str,
    *,
    origin: str | None = None,
    headers: dict[str, str] | None = None,
    json_body: object | None = None,
) -> httpx.Response:
    async def request() -> httpx.Response:
        request_headers = dict(headers or {})
        if origin:
            request_headers["Origin"] = origin
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.request(
                method,
                path,
                headers=request_headers,
                json=json_body,
            )

    return anyio.run(request)


def test_health_endpoint_returns_versioned_service_status() -> None:
    response = request("GET", "/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "fisalia-image-studio",
        "api_version": "v1",
    }


def test_status_endpoint_returns_same_runtime_contract() -> None:
    response = request("GET", "/api/v1/status")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["api_version"] == "v1"


def test_api_allows_only_configured_desktop_origins() -> None:
    allowed = request("GET", "/api/v1/health", origin="tauri://localhost")
    rejected = request("GET", "/api/v1/health", origin="https://untrusted.example")

    assert allowed.headers["access-control-allow-origin"] == "tauri://localhost"
    assert "access-control-allow-origin" not in rejected.headers


def test_shutdown_requires_a_private_token(monkeypatch) -> None:
    monkeypatch.setattr(app.state, "shutdown_token", "private-test-token", raising=False)

    response = request("POST", "/api/v1/shutdown")
    authorized = request(
        "POST",
        "/api/v1/shutdown",
        headers={"X-Fisalia-Shutdown-Token": "private-test-token"},
    )

    assert response.status_code == 403
    assert authorized.status_code == 503
