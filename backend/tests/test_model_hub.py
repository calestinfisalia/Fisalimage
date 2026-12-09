import ctypes
import hashlib
import http.server
import io
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import anyio
import httpx
import pytest
from safetensors import TensorSpec, serialize

from app.api.routes import model_hub as model_hub_routes
from app.main import app
from app.model_hub import downloads as downloads_module
from app.model_hub import providers
from app.model_hub import credentials
from app.model_hub.credentials import civitai_credential_status
from app.model_hub.downloads import (
    DownloadConflictError,
    DownloadManager,
    DownloadValidationError,
)
from app.api.schemas.model_hub import CivitaiCredentialRequest
from app.models.manager import ModelManager


def create_checkpoint(path: Path) -> bytes:
    tensor_data = ctypes.create_string_buffer(4)
    content = serialize(
        {
            "model.diffusion_model.input_blocks.0.weight": TensorSpec(
                dtype="float32",
                shape=[1],
                data_ptr=ctypes.addressof(tensor_data),
                data_len=4,
            )
        },
        metadata={"ss_base_model_version": "sd_v1-5"},
    )
    path.write_bytes(content)
    return content


def wait_for_status(
    manager: DownloadManager,
    download_id: str,
    statuses: set[str],
) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = manager.get(download_id)
        if job["status"] in statuses:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Download did not reach one of {statuses}.")


def api_request(path: str) -> httpx.Response:
    async def send_request() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get(path)

    return anyio.run(send_request)


class FakeResponse(io.BytesIO):
    status = 200
    headers = {"Content-Length": "1"}

    def getcode(self) -> int:
        return self.status


class FakeOpener:
    def __init__(self, content: bytes, behavior: str = "range") -> None:
        self.content = content
        self.behavior = behavior
        self.requests = []

    def open(self, request, timeout: int) -> FakeResponse:
        assert timeout == 45
        assert request.full_url.startswith("https://civitai.com/")
        self.requests.append(request)
        range_header = request.get_header("Range")
        if range_header:
            offset = int(range_header.removeprefix("bytes=").removesuffix("-"))
            if self.behavior == "range-not-satisfiable":
                raise HTTPError(request.full_url, 416, "range", {}, io.BytesIO())
            if self.behavior == "ignore-range":
                return FakeResponse(self.content)
            response = FakeResponse(self.content[offset:])
            response.status = 206
            range_start = offset + 1 if self.behavior == "invalid-range" else offset
            response.headers = {
                "Content-Length": str(len(self.content) - offset),
                "Content-Range": f"bytes {range_start}-{len(self.content) - 1}/{len(self.content)}",
            }
        else:
            response = FakeResponse(self.content)
            response.headers = {"Content-Length": str(len(self.content))}
        return response


def setup_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
    *,
    checksum: str | None = None,
) -> tuple[ModelManager, DownloadManager, str]:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "model-storage")
    temporary_directory = tmp_path / "Temporary Downloads 空間"
    temporary_directory.mkdir()
    manager.update_storage_settings(
        temporary_download_directory=str(temporary_directory),
    )
    monkeypatch.setattr(
        downloads_module,
        "provider_detail",
        lambda _provider, _model_id: {
            "provider": "civitai",
            "provider_id": "412",
            "name": "Community model",
            "creator": "Creator",
            "description": "",
            "architecture": "Stable Diffusion 1.5",
            "model_type": "checkpoint",
            "versions": [
                {
                    "id": "1234",
                    "name": "v1",
                    "files": [
                        {
                            "id": "5678",
                            "filename": "community-checkpoint.safetensors",
                            "size_bytes": len(content),
                            "checksum": checksum,
                            "checksum_algorithm": "sha256" if checksum else None,
                        }
                    ],
                }
            ],
            "source_url": "https://civitai.com/models/412",
            "license": "See model page",
        },
    )
    monkeypatch.setattr(
        downloads_module,
        "download_url",
        lambda *_args: "https://civitai.com/api/download/models/1234?type=Model",
    )
    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        lambda *_handlers: FakeOpener(content),
    )
    downloads = DownloadManager(manager)
    job = downloads.create(
        provider="civitai",
        model_id="412",
        version_id="1234",
        file_id="5678",
        filename="community-checkpoint.safetensors",
        expected_size_bytes=len(content),
        checksum=checksum,
        checksum_algorithm="sha256" if checksum else None,
    )
    return manager, downloads, job["id"]


def test_provider_search_and_details_normalize_civitai_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_data = {
        "id": 412,
        "name": "Community checkpoint",
        "type": "Checkpoint",
        "description": "<p>Community model</p>",
        "nsfw": True,
        "creator": {"username": "Creator"},
        "tags": ["anime", "illustration"],
        "stats": {"downloadCount": 55},
        "modelVersions": [
            {
                "id": 1234,
                "name": "v1",
                "baseModel": "SD 1.5",
                "files": [
                    {
                        "id": 5678,
                        "name": "community.safetensors",
                        "sizeKB": 2.0,
                        "hashes": {"SHA256": "a" * 64},
                    }
                ],
                "images": [{"url": "https://image.civitai.com/preview.webp"}],
            }
        ],
    }
    monkeypatch.setattr(
        providers,
        "_read_json",
        lambda url, _token=None: (
            {"items": [model_data]}
            if "/models?" in url
            else model_data
        ),
    )

    search = providers.provider_search(
        "civitai",
        "",
        None,
        None,
        None,
        "popular",
        limit=5,
    )
    detail = providers.provider_detail("civitai", "412")

    assert len(search) == 1
    assert search[0]["provider_id"] == "412"
    assert detail["name"] == "Community checkpoint"
    assert detail["creator"] == "Creator"
    assert detail["provider"] == "civitai"
    assert detail["architecture"] == "Stable Diffusion 1.5"
    assert detail["model_type"] == "checkpoint"
    assert detail["versions"][0]["files"][0]["checksum"] == "a" * 64
    assert detail["source_url"] == "https://civitai.com/models/412"
    assert detail["category_source"] == "application_classification"
    assert detail["category"] == "Anime Unfiltered"
    assert detail["tags_source"] == "provider"
    assert detail["compatibility"] == "supported"


def test_civitai_download_url_selects_the_listed_file() -> None:
    assert providers.download_url("civitai", "2661", "915814", "1155723") == (
        "https://civitai.com/api/download/models/915814?fileId=1155723"
    )


def test_huggingface_pipeline_metadata_identifies_sdxl() -> None:
    model = providers.HuggingFaceProvider._model_from_api(
        {
            "id": "creator/sdxl-model",
            "author": "creator",
            "pipeline_tag": "text-to-image",
            "tags": [
                "diffusers",
                "safetensors",
                "diffusers:StableDiffusionXLPipeline",
            ],
            "cardData": {"license": "openrail++"},
            "siblings": [
                {
                    "rfilename": "model.safetensors",
                    "lfs": {
                        "size": 1024,
                        "oid": "sha256:" + "a" * 64,
                    },
                }
            ],
        }
    )

    assert model["architecture"] == "Stable Diffusion XL"
    assert model["compatibility"] == "downloadable_not_supported"
    assert model["versions"][0]["files"][0]["checksum"] == "a" * 64


def test_model_hub_search_api_returns_provider_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = {
        "provider": "civitai",
        "provider_id": "412",
        "name": "Community model",
    }
    monkeypatch.setattr(
        model_hub_routes,
        "provider_search",
        lambda *_args, **_kwargs: [model],
    )

    response = api_request(
        "/api/v1/hub/search?provider=civitai&query=community&limit=5"
    )

    assert response.status_code == 200
    assert response.json() == {"provider": "civitai", "items": [model]}


def test_model_hub_api_preserves_provider_rate_limit_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rate_limited(*_args: object, **_kwargs: object) -> None:
        raise providers.ProviderRateLimitError("Retry after 30 seconds.")

    monkeypatch.setattr(model_hub_routes, "provider_search", rate_limited)

    response = api_request("/api/v1/hub/search?provider=huggingface")

    assert response.status_code == 429
    assert response.json()["detail"] == "Retry after 30 seconds."


def test_provider_rate_limits_are_reported_without_hiding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = {"Retry-After": "30"}

    def raise_rate_limit(*_args, **_kwargs):
        raise HTTPError("https://civitai.com/api/v1/models", 429, "rate", headers, None)

    monkeypatch.setattr(providers, "urlopen", raise_rate_limit)

    with pytest.raises(providers.ProviderRateLimitError, match="Retry-After: 30"):
        providers._read_json("https://civitai.com/api/v1/models")


def test_provider_invalid_request_is_not_reported_as_server_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_bad_request(*_args, **_kwargs):
        raise HTTPError("https://civitai.com/api/v1/models/0", 400, "bad request", {}, None)

    monkeypatch.setattr(providers, "urlopen", raise_bad_request)

    with pytest.raises(providers.ProviderValidationError) as error:
        providers._read_json("https://civitai.com/api/v1/models/0")

    assert error.value.status_code == 422


def test_download_verifies_checksum_and_registers_provider_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content_path = tmp_path / "test.safetensors"
    content = create_checkpoint(content_path)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
        checksum=hashlib.sha256(content).hexdigest(),
    )
    try:
        result = wait_for_status(downloads, download_id, {"completed", "failed"})
        assert result["status"] == "completed", result["error"]
        installed = manager.get_model(result["installed_model_id"])
        assert installed.filename == "community-checkpoint.safetensors"
        assert installed.provider == "civitai"
        assert installed.creator == "Creator"
        assert installed.version == "v1"
        assert installed.source_url == "https://civitai.com/models/412"
        assert installed.license_name == "See model page"
        assert installed.architecture == "Stable Diffusion 1.5"
        assert Path(installed.file_path).is_file()
        assert list(Path(downloads.temporary_directory).iterdir()) == []
    finally:
        downloads.shutdown()


@pytest.mark.parametrize(
    "behavior",
    ["ignore-range", "invalid-range", "range-not-satisfiable"],
)
def test_resume_restarts_safely_when_provider_range_response_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    checksum = hashlib.sha256(content).hexdigest()
    original_start = DownloadManager._start
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
        checksum=checksum,
    )
    monkeypatch.setattr(DownloadManager, "_start", original_start)
    partial_path = Path(downloads._get_row(download_id)["partial_path"])
    partial_path.write_bytes(content[: len(content) // 2])
    downloads._update(
        download_id,
        status="paused",
        downloaded_bytes=partial_path.stat().st_size,
        etag='"test-version"',
    )
    opener = FakeOpener(content, behavior)
    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        lambda *_handlers: opener,
    )

    try:
        downloads.resume(download_id)
        result = wait_for_status(downloads, download_id, {"completed", "failed"})
        assert result["status"] == "completed", result["error"]
        installed = manager.get_model(result["installed_model_id"])
        assert Path(installed.file_path).read_bytes() == content
        assert opener.requests[0].get_header("Range") is not None
        assert behavior == "ignore-range" or any(
            request.get_header("Range") is None for request in opener.requests
        )
    finally:
        downloads.shutdown()


def test_partial_download_without_integrity_evidence_restarts_from_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    original_start = DownloadManager._start
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
    )
    monkeypatch.setattr(DownloadManager, "_start", original_start)
    partial_path = Path(downloads._get_row(download_id)["partial_path"])
    partial_path.write_bytes(content[: len(content) // 2])
    downloads._update(
        download_id,
        status="interrupted",
        downloaded_bytes=partial_path.stat().st_size,
    )
    opener = FakeOpener(content)
    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        lambda *_handlers: opener,
    )

    try:
        downloads.resume(download_id)
        result = wait_for_status(downloads, download_id, {"completed", "failed"})
        assert result["status"] == "completed", result["error"]
        assert opener.requests[0].get_header("Range") is None
        installed = manager.get_model(result["installed_model_id"])
        assert Path(installed.file_path).read_bytes() == content
    finally:
        downloads.shutdown()


def test_download_resume_uses_real_http_range_and_if_range_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    original_start = DownloadManager._start
    original_build_opener = downloads_module.build_opener
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
    )
    monkeypatch.setattr(DownloadManager, "_start", original_start)
    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        original_build_opener,
    )
    range_headers: list[str | None] = []
    if_range_headers: list[str | None] = []

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            range_value = self.headers.get("Range")
            range_headers.append(range_value)
            if_range_headers.append(self.headers.get("If-Range"))
            if range_value:
                offset = int(range_value.removeprefix("bytes=").removesuffix("-"))
                body = content[offset:]
                self.send_response(206)
                self.send_header(
                    "Content-Range",
                    f"bytes {offset}-{len(content) - 1}/{len(content)}",
                )
            else:
                body = content
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"local-v1"')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    local_url = f"http://127.0.0.1:{server.server_port}/model"
    monkeypatch.setattr(downloads_module, "download_url", lambda *_args: local_url)
    monkeypatch.setattr(
        DownloadManager,
        "_validate_source_url",
        staticmethod(lambda *_args: None),
    )
    try:
        partial_path = Path(downloads._get_row(download_id)["partial_path"])
        offset = len(content) // 2
        partial_path.write_bytes(content[:offset])
        with downloads._connect() as connection:
            connection.execute(
                """
                UPDATE model_downloads
                SET source_url = ?, status = 'paused', downloaded_bytes = ?, etag = ?
                WHERE id = ?
                """,
                (
                    local_url,
                    offset,
                    '"local-v1"',
                    download_id,
                ),
            )
            connection.commit()

        downloads.resume(download_id)
        result = wait_for_status(downloads, download_id, {"completed", "failed"})

        assert result["status"] == "completed", result["error"]
        installed = manager.get_model(result["installed_model_id"])
        assert Path(installed.file_path).read_bytes() == content
        assert range_headers == [f"bytes={offset}-"]
        assert if_range_headers == ['"local-v1"']
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
        downloads.shutdown()


def test_download_with_bad_checksum_fails_and_does_not_register(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
        checksum="0" * 64,
    )
    try:
        result = wait_for_status(downloads, download_id, {"completed", "failed"})
        assert result["status"] == "failed"
        assert "SHA-256 verification" in result["error"]
        assert manager.list_models() == []
    finally:
        downloads.shutdown()


def test_civitai_401_reports_authentication_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
    )

    class UnauthorizedOpener:
        def open(self, request, timeout: int) -> Any:
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO())

    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        lambda *_handlers: UnauthorizedOpener(),
    )
    try:
        downloads._run(download_id, threading.Event(), threading.Event())
        result = downloads.get(download_id)
        assert result["status"] == "failed"
        assert "saved Civitai credential" in result["error"]
        assert "account has access" in result["error"]
        assert manager.list_models() == []
    finally:
        downloads.shutdown()


def test_civitai_connection_requires_key_without_exposing_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CIVITAI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "get_civitai_key", lambda: None)

    result = providers.CivitaiProvider().test_connection()

    assert result["status"] == "no_key"
    assert result["authenticated"] is False
    assert "CIVITAI_API_KEY" not in str(result)


def test_civitai_connection_accepts_valid_authenticated_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(providers, "get_civitai_key", lambda: "secret-test-key")
    monkeypatch.setattr(
        providers,
        "_read_json",
        lambda url, token: {"username": "test-user", "id": 123},
    )

    result = providers.CivitaiProvider().test_connection()

    assert result["status"] == "valid"
    assert result["authenticated"] is True
    assert result["username"] == "test-user"
    assert "secret-test-key" not in str(result)


def test_civitai_connection_rejects_invalid_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(providers, "get_civitai_key", lambda: "invalid-test-key")

    def unauthorized(_url: str, _token: str | None) -> Any:
        raise providers.ProviderAuthenticationError("Unauthorized")

    monkeypatch.setattr(providers, "_read_json", unauthorized)

    result = providers.CivitaiProvider().test_connection()

    assert result["status"] == "invalid_key"
    assert result["authenticated"] is False
    assert "invalid-test-key" not in str(result)


def test_civitai_status_masks_environment_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIVITAI_API_KEY", "0123456789abcdef")
    monkeypatch.setattr(credentials, "_read_credential_manager_key", lambda: None)

    status = civitai_credential_status()

    assert status["configured"] is True
    assert status["source"] == "environment"
    assert status["masked"] == "••••••••••••cdef"
    assert "0123456789abcdef" not in str(status)


def test_saved_civitai_key_takes_precedence_over_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIVITAI_API_KEY", "environment-test-key")
    monkeypatch.setattr(
        credentials,
        "_read_credential_manager_key",
        lambda: "saved-test-key-5678",
    )

    assert credentials.get_civitai_key() == "saved-test-key-5678"
    status = civitai_credential_status()
    assert status["source"] == "credential_manager"
    assert status["masked"].endswith("5678")
    assert "saved-test-key-5678" not in str(status)
    assert "environment-test-key" not in str(status)


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (providers.ProviderForbiddenError("forbidden"), "forbidden"),
        (providers.ProviderRateLimitError("limited"), "rate_limited"),
        (providers.ProviderUnavailableError("offline"), "network_error"),
        (providers.ProviderServerError("server"), "server_error"),
        (providers.ProviderError("unexpected response"), "unexpected"),
    ],
)
def test_civitai_connection_reports_distinct_failures_without_secret(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: str,
) -> None:
    monkeypatch.setattr(providers, "get_civitai_key", lambda: "connection-test-secret")

    def fail(_url: str, _token: str | None) -> Any:
        raise error

    monkeypatch.setattr(providers, "_read_json", fail)
    result = providers.CivitaiProvider().test_connection()

    assert result["status"] == expected_status
    assert "connection-test-secret" not in str(result)


def test_civitai_download_headers_keep_provider_credentials_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "huggingface-test-token")
    monkeypatch.setattr(downloads_module, "get_civitai_key", lambda: "civitai-test-token")
    manager = DownloadManager.__new__(DownloadManager)

    assert manager._download_headers("civitai", 0, None, None)["Authorization"] == (
        "Bearer civitai-test-token"
    )
    assert manager._download_headers("huggingface", 0, None, None)["Authorization"] == (
        "Bearer huggingface-test-token"
    )


def test_civitai_public_metadata_does_not_receive_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str | None]] = []
    monkeypatch.setenv("CIVITAI_API_KEY", "civitai-public-test-key")
    monkeypatch.setattr(providers, "get_civitai_key", lambda: "civitai-public-test-key")
    monkeypatch.setattr(
        providers,
        "_read_json",
        lambda url, token=None: seen.append((url, token)) or {"items": []},
    )
    client = providers.CivitaiProvider()

    client.search("public", None, None, None, "popular", 5)
    client.detail("123")

    assert len(seen) == 2
    assert all(token is None for _url, token in seen)
    assert all("civitai-public-test-key" not in url for url, _token in seen)


def test_civitai_me_uses_bearer_header_and_redacts_secret_from_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "civitai-header-test-secret"
    captured: list[Any] = []

    class JsonResponse:
        def __enter__(self) -> "JsonResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _limit: int) -> bytes:
            return b'{"username":"masked-user"}'

    def fake_urlopen(request: Any, timeout: int) -> JsonResponse:
        assert timeout == 20
        captured.append(request)
        return JsonResponse()

    monkeypatch.setattr(providers, "urlopen", fake_urlopen)
    response = providers._read_json("https://civitai.com/api/v1/me", secret)

    assert response == {"username": "masked-user"}
    assert captured[0].get_header("Authorization") == f"Bearer {secret}"
    assert secret not in captured[0].full_url
    assert secret not in caplog.text


def test_provider_network_logs_do_not_include_civitai_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "civitai-network-test-secret"

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise providers.URLError("connection refused")

    monkeypatch.setattr(providers, "urlopen", fail)
    with pytest.raises(providers.ProviderUnavailableError):
        providers._read_json("https://civitai.com/api/v1/me", secret)

    assert secret not in caplog.text


def test_huggingface_requests_do_not_receive_civitai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str | None]] = []
    monkeypatch.setenv("CIVITAI_API_KEY", "civitai-hf-isolation-test-key")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(
        providers,
        "_read_json",
        lambda url, token=None: seen.append((url, token)) or [],
    )

    providers.HuggingFaceProvider().search("public", None, None, None, "popular", 5)

    assert seen
    assert all(token is None for _url, token in seen)


def test_civitai_settings_save_and_clear_never_return_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: list[str] = []
    cleared: list[bool] = []
    status = {"configured": True, "source": "credential_manager", "masked": "••••5678"}
    monkeypatch.setattr(model_hub_routes, "set_civitai_key", stored.append)
    monkeypatch.setattr(model_hub_routes, "clear_civitai_key", lambda: cleared.append(True))
    monkeypatch.setattr(model_hub_routes, "civitai_credential_status", lambda: status)

    saved = model_hub_routes.update_civitai_key(
        CivitaiCredentialRequest(api_key="lifecycle-test-secret-5678")
    )
    removed = model_hub_routes.remove_civitai_key()

    assert stored == ["lifecycle-test-secret-5678"]
    assert cleared == [True]
    assert "lifecycle-test-secret-5678" not in str(saved.model_dump())
    assert "lifecycle-test-secret-5678" not in str(removed.model_dump())


def test_civitai_download_rejects_arbitrary_host_before_authentication() -> None:
    for provider, url in (
        ("civitai", "https://attacker.example/download/model.safetensors"),
        ("civitai", "https://huggingface.co/models/private.safetensors"),
        ("huggingface", "https://civitai.com/download/private.safetensors"),
    ):
        with pytest.raises(DownloadValidationError, match="untrusted download URL"):
            DownloadManager._validate_source_url(url, provider)


def test_safe_redirect_handler_removes_authorization_on_host_change() -> None:
    handler = downloads_module._SafeRedirectHandler()
    request = providers.Request(
        "https://civitai.com/api/download/models/123",
        headers={"Authorization": "Bearer redirect-test-secret"},
    )

    redirected = handler.redirect_request(
        request,
        io.BytesIO(),
        302,
        "Found",
        {"Location": "https://cdn.example.net/model.safetensors"},
        "https://cdn.example.net/model.safetensors",
    )

    assert redirected is not None
    assert redirected.get_header("Authorization") is None


def test_retry_refreshes_provider_download_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    manager, downloads, download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
    )
    refreshed_url = "https://civitai.com/api/download/models/1234?fileId=5678"
    monkeypatch.setattr(downloads_module, "download_url", lambda *_args: refreshed_url)
    try:
        downloads._update(
            download_id,
            status="failed",
            source_url="https://civitai.com/api/download/models/1234?type=Model",
        )
        result = downloads.resume(download_id)
        assert result["status"] == "queued"
        assert downloads._get_row(download_id)["source_url"] == refreshed_url
    finally:
        downloads.shutdown()


def test_duplicate_provider_download_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    manager, downloads, _download_id = setup_download(
        tmp_path,
        monkeypatch,
        content,
    )
    try:
        with pytest.raises(DownloadConflictError, match="already have a download entry"):
            downloads.create(
                provider="civitai",
                model_id="412",
                version_id="1234",
                file_id="5678",
                filename="community-checkpoint.safetensors",
                expected_size_bytes=len(content),
                checksum=None,
                checksum_algorithm=None,
            )
    finally:
        downloads.shutdown()


def test_model_hub_download_requires_explicit_temp_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = ModelManager(tmp_path / "app-data", tmp_path / "model-storage")
    downloads = DownloadManager(manager)
    try:
        with pytest.raises(
            DownloadValidationError,
            match="Choose a temporary download directory",
        ):
            downloads.create(
                provider="civitai",
                model_id="412",
                version_id="1234",
                file_id="5678",
                filename="community-checkpoint.safetensors",
                expected_size_bytes=100,
                checksum=None,
                checksum_algorithm=None,
            )
    finally:
        downloads.shutdown()


@pytest.mark.parametrize("already_complete", [False, True])
def test_interrupted_download_resumes_or_installs_complete_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_complete: bool,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    manager = ModelManager(tmp_path / "app-data", tmp_path / "model-storage")
    temporary_directory = tmp_path / "resume-downloads"
    temporary_directory.mkdir()
    manager.update_storage_settings(temporary_download_directory=str(temporary_directory))
    monkeypatch.setattr(
        downloads_module,
        "provider_detail",
        lambda *_args: {
            "provider": "civitai",
            "provider_id": "412",
            "name": "Community model",
            "creator": "Creator",
            "description": "",
            "architecture": "Stable Diffusion 1.5",
            "model_type": "checkpoint",
            "versions": [
                {
                    "id": "1234",
                    "name": "v1",
                    "files": [
                        {
                            "id": "5678",
                            "filename": "community-checkpoint.safetensors",
                            "size_bytes": len(content),
                            "checksum": hashlib.sha256(content).hexdigest(),
                            "checksum_algorithm": "sha256",
                        }
                    ],
                }
            ],
            "source_url": "https://civitai.com/models/412",
            "license": "See model page",
        },
    )
    monkeypatch.setattr(
        downloads_module,
        "download_url",
        lambda *_args: "https://civitai.com/api/download/models/1234?type=Model",
    )
    monkeypatch.setattr(
        downloads_module,
        "build_opener",
        lambda *_handlers: FakeOpener(content),
    )
    original_start = DownloadManager._start
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    downloads = DownloadManager(manager)
    queued = downloads.create(
        provider="civitai",
        model_id="412",
        version_id="1234",
        file_id="5678",
        filename="community-checkpoint.safetensors",
        expected_size_bytes=len(content),
        checksum=hashlib.sha256(content).hexdigest(),
        checksum_algorithm="sha256",
    )
    partial_path = Path(downloads._get_row(queued["id"])["partial_path"])
    partial_path.write_bytes(
        content if already_complete else content[: len(content) // 2]
    )
    downloads._update(
        queued["id"],
        status="downloading",
        downloaded_bytes=partial_path.stat().st_size,
    )
    downloads.shutdown()
    monkeypatch.setattr(DownloadManager, "_start", original_start)
    downloads = DownloadManager(manager)
    assert downloads.get(queued["id"])["status"] == "interrupted"

    try:
        downloads.resume(queued["id"])
        completed = wait_for_status(downloads, queued["id"], {"completed", "failed"})
        assert completed["status"] == "completed", completed["error"]
        installed = manager.get_model(completed["installed_model_id"])
        assert Path(installed.file_path).is_file()
        assert not partial_path.exists()
    finally:
        downloads.shutdown()


def test_cancel_removes_paused_partial_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = create_checkpoint(tmp_path / "test.safetensors")
    manager = ModelManager(tmp_path / "app-data", tmp_path / "model-storage")
    temporary_directory = tmp_path / "cancel-downloads"
    temporary_directory.mkdir()
    manager.update_storage_settings(temporary_download_directory=str(temporary_directory))
    monkeypatch.setattr(downloads_module, "provider_detail", lambda *_args: {
        "provider": "civitai",
        "provider_id": "412",
        "name": "Community model",
        "creator": "Creator",
        "description": "",
        "architecture": "Stable Diffusion 1.5",
        "model_type": "checkpoint",
        "versions": [{"id": "1234", "name": "v1", "files": [{
            "id": "5678",
            "filename": "community-checkpoint.safetensors",
            "size_bytes": len(content),
            "checksum": None,
            "checksum_algorithm": None,
        }]}],
        "source_url": "https://civitai.com/models/412",
        "license": "See model page",
    })
    monkeypatch.setattr(
        downloads_module,
        "download_url",
        lambda *_args: "https://civitai.com/api/download/models/1234?type=Model",
    )
    monkeypatch.setattr(DownloadManager, "_start", lambda *_args: None)
    downloads = DownloadManager(manager)
    queued = downloads.create(
        provider="civitai",
        model_id="412",
        version_id="1234",
        file_id="5678",
        filename="community-checkpoint.safetensors",
        expected_size_bytes=len(content),
        checksum=None,
        checksum_algorithm=None,
    )
    partial_path = Path(downloads._get_row(queued["id"])["partial_path"])
    partial_path.write_bytes(content[:10])
    downloads._update(queued["id"], status="paused", downloaded_bytes=10)

    try:
        cancelled = downloads.cancel(queued["id"])
        assert cancelled["status"] == "cancelled"
        assert cancelled["downloaded_bytes"] == 0
        assert not partial_path.exists()
    finally:
        downloads.shutdown()
