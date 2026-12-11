import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from app.models.manager import (
    DuplicateModelError,
    ModelManager,
    ModelManagerError,
    ModelNotFoundError,
    ModelRecord,
    ModelValidationError,
)
from app.model_hub.providers import (
    ProviderError,
    download_url,
    provider_detail,
)
from app.model_hub.credentials import get_civitai_key

logger = logging.getLogger(__name__)
DOWNLOAD_CHUNK_SIZE = 2 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 100 * 1024**3
CONTENT_RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)
class DownloadError(Exception):
    status_code = 500


class DownloadNotFoundError(DownloadError):
    status_code = 404


class DownloadConflictError(DownloadError):
    status_code = 409


class DownloadValidationError(DownloadError):
    status_code = 422


class _SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        parsed = urlparse(new_url)
        hostname = (parsed.hostname or "").casefold()
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if (
            parsed.scheme != "https"
            or not hostname
            or hostname == "localhost"
            or hostname.endswith((".local", ".internal"))
            or (
                address is not None
                and (
                    address.is_private
                    or address.is_loopback
                    or address.is_link_local
                    or address.is_reserved
                )
            )
        ):
            raise DownloadValidationError(
                "The provider redirected the download to an untrusted host."
            )
        redirected = super().redirect_request(
            request, fp, code, message, headers, new_url
        )
        if redirected is None:
            return None
        source_host = (urlparse(request.full_url).hostname or "").casefold()
        if hostname != source_host:
            redirected.remove_header("Authorization")
        return redirected


class DownloadManager:
    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self.database_path = (
            model_manager.app_data_dir / "database" / "model-hub.sqlite3"
        )
        self._executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="fisalia-model-download",
        )
        self._lock = threading.RLock()
        self._controls: dict[
            str,
            tuple[threading.Event, threading.Event, threading.Event],
        ] = {}
        self._initialize()

    @property
    def temporary_directory(self) -> str:
        return self.model_manager.get_storage_settings()["temporary_download_directory"]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS model_downloads (
                        id TEXT PRIMARY KEY,
                        provider TEXT NOT NULL,
                        provider_model_id TEXT NOT NULL,
                        version_id TEXT NOT NULL,
                        file_id TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        source_url TEXT NOT NULL,
                        expected_size_bytes INTEGER,
                        checksum TEXT,
                        checksum_algorithm TEXT,
                        provider_metadata_json TEXT NOT NULL,
                        partial_path TEXT NOT NULL,
                        status TEXT NOT NULL,
                        downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                        speed_bytes_per_second REAL,
                        eta_seconds INTEGER,
                        error TEXT,
                        installed_model_id INTEGER,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(provider, provider_model_id, version_id, file_id)
                    )
                    """
                )
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(model_downloads)")
                }
                for column in ("etag", "last_modified"):
                    if column not in columns:
                        connection.execute(
                            f"ALTER TABLE model_downloads ADD COLUMN {column} TEXT"
                        )
                connection.execute(
                    """
                    UPDATE model_downloads
                    SET status = 'interrupted',
                        error = 'Application stopped before download completed.',
                        updated_at = ?
                    WHERE status IN ('queued', 'downloading', 'installing')
                    """,
                    (self._now(),),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise DownloadError(f"Could not initialize model downloads: {error}") from error

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _filename(value: str) -> str:
        filename = Path(value.replace("\\", "/")).name
        if (
            not filename
            or filename in {".", ".."}
            or len(filename) > 255
            or not filename.casefold().endswith(".safetensors")
            or any(ord(char) < 32 for char in filename)
        ):
            raise DownloadValidationError(
                "Only a valid .safetensors filename can be downloaded."
            )
        return filename

    def _to_response(self, row: sqlite3.Row) -> dict[str, Any]:
        installed_file_exists = False
        if row["installed_model_id"] is not None:
            try:
                installed_file_exists = self.model_manager.get_model(
                    row["installed_model_id"]
                ).file_exists
            except ModelNotFoundError:
                installed_file_exists = False
        return {
            "id": row["id"],
            "provider": row["provider"],
            "model_id": row["provider_model_id"],
            "version_id": row["version_id"],
            "file_id": row["file_id"],
            "filename": row["filename"],
            "status": row["status"],
            "downloaded_bytes": row["downloaded_bytes"],
            "total_bytes": row["expected_size_bytes"],
            "speed_bytes_per_second": row["speed_bytes_per_second"],
            "eta_seconds": row["eta_seconds"],
            "error": row["error"],
            "installed_model_id": row["installed_model_id"],
            "installed_file_exists": installed_file_exists,
            "updated_at": row["updated_at"],
        }

    def _get_row(self, download_id: str) -> sqlite3.Row:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_downloads WHERE id = ?", (download_id,)
            ).fetchone()
        if row is None:
            raise DownloadNotFoundError("The model download was not found.")
        return row

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM model_downloads
                ORDER BY created_at DESC, id DESC
                LIMIT 100
                """
            ).fetchall()
        return [self._to_response(row) for row in rows]

    def delete_history(self, download_id: str | None = None) -> int:
        """Remove finished download records without touching installed model files."""
        removable = ("completed", "failed", "cancelled")
        with self._lock, self._connect() as connection:
            if download_id is not None:
                row = connection.execute(
                    "SELECT status FROM model_downloads WHERE id = ?", (download_id,)
                ).fetchone()
                if row is None:
                    raise DownloadNotFoundError("The model download was not found.")
                if row["status"] not in removable:
                    raise DownloadConflictError(
                        "Active, paused, and interrupted downloads cannot be removed from history."
                    )
                cursor = connection.execute(
                    "DELETE FROM model_downloads WHERE id = ?", (download_id,)
                )
            else:
                cursor = connection.execute(
                    "DELETE FROM model_downloads WHERE status IN (?, ?, ?)", removable
                )
            connection.commit()
            return cursor.rowcount

    def list_temporary_files(self) -> list[dict[str, Any]]:
        """List download staging files, marking resumable/in-flight files protected."""
        directory = Path(self.temporary_directory).resolve()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, partial_path, status FROM model_downloads"
            ).fetchall()
        tracked = {
            str(Path(row["partial_path"]).resolve()): row
            for row in rows
        }
        protected_statuses = {"queued", "downloading", "paused", "installing"}
        result: list[dict[str, Any]] = []
        if not directory.is_dir():
            return result
        for path in directory.iterdir():
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                resolved = path.resolve(strict=True)
                if resolved.parent != directory:
                    continue
                stat = resolved.stat()
            except OSError:
                continue
            row = tracked.get(str(resolved))
            if row is None and re.fullmatch(r"[0-9a-f]{32}\.part\..+\.safetensors", resolved.name, re.IGNORECASE) is None:
                continue
            status = row["status"] if row is not None else "orphaned"
            result.append({
                "id": row["id"] if row is not None else f"orphan:{resolved.name}",
                "name": resolved.name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                "status": status,
                "protected": status in protected_statuses,
            })
        return sorted(result, key=lambda item: item["modified_at"], reverse=True)

    def clear_temporary_files(self, file_ids: list[str]) -> dict[str, Any]:
        """Delete only stale staging files explicitly selected by the user."""
        selected = set(file_ids)
        if not selected:
            return {"deleted": 0, "freed_bytes": 0}
        directory = Path(self.temporary_directory).resolve()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, partial_path, status FROM model_downloads"
            ).fetchall()
        by_id = {row["id"]: row for row in rows}
        freed = 0
        deleted = 0
        for item in self.list_temporary_files():
            if item["id"] not in selected or item["protected"]:
                continue
            row = by_id.get(item["id"])
            path = Path(row["partial_path"]) if row is not None else directory / item["name"]
            try:
                if path.is_symlink():
                    continue
                resolved = path.resolve(strict=True)
                if resolved.parent != directory or not resolved.is_file():
                    continue
                size = resolved.stat().st_size
                resolved.unlink()
            except OSError:
                continue
            freed += size
            deleted += 1
        return {"deleted": deleted, "freed_bytes": freed}

    def get(self, download_id: str) -> dict[str, Any]:
        return self._to_response(self._get_row(download_id))

    @staticmethod
    def _find_provider_file(
        detail: dict[str, Any],
        version_id: str,
        file_id: str,
    ) -> dict[str, Any]:
        for version in detail.get("versions", []):
            if str(version.get("id")) != version_id:
                continue
            for file in version.get("files", []):
                if str(file.get("id")) == file_id:
                    return {**version, **file}
        raise DownloadValidationError(
            "The selected file is not available in the provider's current model version."
        )

    @staticmethod
    def _validate_source_url(source_url: str, provider: str) -> None:
        parsed = urlparse(source_url)
        hostname = (parsed.hostname or "").casefold()
        provider_host = {
            "huggingface": "huggingface.co",
            "civitai": "civitai.com",
        }.get(provider)
        if (
            provider_host is None
            or parsed.scheme != "https"
            or not (
                hostname == provider_host
                or hostname.endswith(f".{provider_host}")
            )
        ):
            raise DownloadValidationError(
                f"The {provider} provider produced an untrusted download URL."
            )

    def create(
        self,
        *,
        provider: str,
        model_id: str,
        version_id: str,
        file_id: str,
        filename: str,
        expected_size_bytes: int | None,
        checksum: str | None,
        checksum_algorithm: str | None,
    ) -> dict[str, Any]:
        settings = self.model_manager.get_storage_settings()
        if not settings["temporary_download_configured"]:
            raise DownloadValidationError(
                "Choose a temporary download directory in Settings before downloading "
                "large model files. This avoids silently filling the system drive."
            )
        temp_dir = Path(settings["temporary_download_directory"])
        model_dir = Path(settings["model_storage_directory"])
        self.model_manager._validate_directory(str(temp_dir))
        self.model_manager._validate_directory(str(model_dir))
        if expected_size_bytes is not None and expected_size_bytes > MAX_DOWNLOAD_BYTES:
            raise DownloadValidationError("The provider file exceeds the 100 GiB size limit.")
        required_bytes = expected_size_bytes or 0
        for directory in (temp_dir, model_dir):
            if shutil.disk_usage(directory).free < required_bytes:
                raise DownloadValidationError(
                    f"Insufficient free space at {directory} for the selected file."
                )

        filename = self._filename(filename)
        detail = provider_detail(provider, model_id)
        provider_file = self._find_provider_file(detail, version_id, file_id)
        if provider_file["filename"] != filename:
            raise DownloadValidationError(
                "The selected filename does not match the provider's file listing."
            )
        if expected_size_bytes is not None and provider_file.get("size_bytes") not in {
            None,
            expected_size_bytes,
        }:
            raise DownloadValidationError(
                "The selected file size changed since it was listed; refresh model details."
            )
        expected_size_bytes = provider_file.get("size_bytes") or expected_size_bytes
        checksum = provider_file.get("checksum") or checksum
        checksum_algorithm = provider_file.get("checksum_algorithm") or checksum_algorithm
        metadata = {
            "provider": provider,
            "provider_model_id": model_id,
            "creator": detail.get("creator"),
            "source_url": detail.get("source_url"),
            "version": next(
                (
                    version.get("name")
                    for version in detail.get("versions", [])
                    if str(version.get("id")) == version_id
                ),
                version_id,
            ),
            "license": detail.get("license"),
            "architecture": detail.get("architecture"),
            "preview_images": next(
                (
                    version.get("preview_images", [])
                    for version in detail.get("versions", [])
                    if str(version.get("id")) == version_id
                    and isinstance(version.get("preview_images", []), list)
                ),
                detail.get("preview_images", []),
            ),
        }
        source_url = download_url(provider, model_id, version_id, file_id)
        self._validate_source_url(source_url, provider)
        download_id = uuid4().hex
        partial_path = temp_dir / f"{download_id}.part.{filename}"
        now = self._now()
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    """
                    SELECT * FROM model_downloads
                    WHERE provider = ? AND provider_model_id = ?
                      AND version_id = ? AND file_id = ?
                    """,
                    (provider, model_id, version_id, file_id),
                ).fetchone()
                if existing is not None:
                    if existing["status"] in {
                        "queued",
                        "downloading",
                        "paused",
                        "installing",
                    }:
                        raise DownloadConflictError(
                            "This model file already has a download in progress."
                        )
                    if (
                        existing["status"] == "completed"
                        and existing["installed_model_id"] is not None
                    ):
                        try:
                            installed_model = self.model_manager.get_model(
                                existing["installed_model_id"]
                            )
                        except ModelNotFoundError:
                            installed_model = None
                        if installed_model is not None and installed_model.file_exists:
                            connection.commit()
                            return self._to_response(existing)

                    download_id = existing["id"]
                    old_partial_path = Path(existing["partial_path"])
                    if old_partial_path.parent.resolve(strict=False) == temp_dir.resolve():
                        partial_path = old_partial_path
                    else:
                        partial_path = temp_dir / f"{download_id}.part.{filename}"
                    resumed_bytes = (
                        partial_path.stat().st_size
                        if partial_path.is_file()
                        else 0
                    )
                    connection.execute(
                        """
                        UPDATE model_downloads
                        SET filename = ?, source_url = ?, expected_size_bytes = ?,
                            checksum = ?, checksum_algorithm = ?,
                            provider_metadata_json = ?, partial_path = ?, status = 'queued',
                            downloaded_bytes = ?, speed_bytes_per_second = NULL,
                            eta_seconds = NULL, error = NULL, installed_model_id = NULL,
                            etag = CASE WHEN ? THEN etag ELSE NULL END,
                            last_modified = CASE WHEN ? THEN last_modified ELSE NULL END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            filename,
                            source_url,
                            expected_size_bytes,
                            checksum,
                            checksum_algorithm,
                            json.dumps(metadata, sort_keys=True),
                            str(partial_path),
                            resumed_bytes,
                            int(partial_path == old_partial_path),
                            int(partial_path == old_partial_path),
                            now,
                            download_id,
                        ),
                    )
                else:
                    connection.execute(
                        """
                        INSERT INTO model_downloads (
                            id, provider, provider_model_id, version_id, file_id,
                            filename, source_url, expected_size_bytes, checksum,
                            checksum_algorithm, provider_metadata_json, partial_path,
                            status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                        """,
                        (
                            download_id,
                            provider,
                            model_id,
                            version_id,
                            file_id,
                            filename,
                            source_url,
                            expected_size_bytes,
                            checksum,
                            checksum_algorithm,
                            json.dumps(metadata, sort_keys=True),
                            str(partial_path),
                            now,
                            now,
                        ),
                    )
                connection.commit()
        except DownloadConflictError:
            raise
        except sqlite3.IntegrityError as error:
            raise DownloadConflictError("This model file is already being downloaded.") from error
        except sqlite3.Error as error:
            raise DownloadError(f"Could not queue the model download: {error}") from error
        self._start(download_id)
        return self.get(download_id)

    def _start(self, download_id: str) -> None:
        with self._lock:
            if download_id in self._controls:
                raise DownloadConflictError("This download is already active.")
            cancel_event = threading.Event()
            pause_event = threading.Event()
            resume_requested = threading.Event()
            self._controls[download_id] = (
                cancel_event,
                pause_event,
                resume_requested,
            )
            try:
                self._executor.submit(
                    self._run,
                    download_id,
                    cancel_event,
                    pause_event,
                    resume_requested,
                )
            except RuntimeError as error:
                self._controls.pop(download_id, None)
                self._update(download_id, status="failed", error=str(error))
                raise DownloadError("The model download worker is shutting down.") from error

    def _update(self, download_id: str, **values: Any) -> None:
        allowed = {
            "status",
            "downloaded_bytes",
            "speed_bytes_per_second",
            "eta_seconds",
            "error",
            "installed_model_id",
            "expected_size_bytes",
            "etag",
            "last_modified",
            "source_url",
        }
        if not set(values).issubset(allowed):
            raise ValueError("Unsupported download status field.")
        assignments = [f"{key} = ?" for key in values]
        assignments.append("updated_at = ?")
        params = list(values.values()) + [self._now(), download_id]
        with self._connect() as connection:
            connection.execute(
                f"UPDATE model_downloads SET {', '.join(assignments)} WHERE id = ?",
                params,
            )
            connection.commit()

    def pause(self, download_id: str) -> dict[str, Any]:
        with self._lock:
            controls = self._controls.get(download_id)
            row = self._get_row(download_id)
            if row["status"] in {"paused", "interrupted"}:
                return self.get(download_id)
            if controls is None or row["status"] not in {"queued", "downloading"}:
                raise DownloadConflictError("Only an active download can be paused.")
            controls[1].set()
        return self.get(download_id)

    def resume(self, download_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._get_row(download_id)
            if row["status"] not in {"paused", "interrupted", "failed"}:
                raise DownloadConflictError("This download is not resumable.")
            controls = self._controls.get(download_id)
            if controls is not None and row["status"] == "paused":
                controls[2].set()
                self._update(
                    download_id,
                    status="downloading",
                    error=None,
                )
                return self.get(download_id)
            source_url = download_url(
                row["provider"],
                row["provider_model_id"],
                row["version_id"],
                row["file_id"],
            )
            self._validate_source_url(source_url, row["provider"])
            if not Path(row["partial_path"]).exists():
                Path(row["partial_path"]).parent.mkdir(parents=True, exist_ok=True)
            self._update(
                download_id,
                status="queued",
                error=None,
                source_url=source_url,
            )
            self._start(download_id)
        return self.get(download_id)

    def cancel(self, download_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._get_row(download_id)
            controls = self._controls.get(download_id)
            if row["status"] in {"completed", "cancelled"}:
                return self.get(download_id)
            if controls is None:
                if row["status"] not in {"paused", "interrupted", "failed", "queued"}:
                    raise DownloadConflictError("This download cannot be cancelled now.")
                Path(row["partial_path"]).unlink(missing_ok=True)
                self._update(
                    download_id,
                    status="cancelled",
                    downloaded_bytes=0,
                    error=None,
                )
                return self.get(download_id)
            controls[0].set()
        return self.get(download_id)

    def _download_headers(
        self,
        provider: str,
        offset: int,
        etag: str | None,
        last_modified: str | None,
    ) -> dict[str, str]:
        headers = {"User-Agent": "FisaliaImageStudio/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if etag and not etag.lstrip().casefold().startswith("w/"):
                headers["If-Range"] = etag
            elif last_modified:
                headers["If-Range"] = last_modified
        token = (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if provider == "huggingface"
            else get_civitai_key()
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    @staticmethod
    def _parse_content_range(value: str) -> tuple[int, int, int | None] | None:
        match = CONTENT_RANGE_PATTERN.fullmatch(value.strip())
        if match is None:
            return None
        start, end = int(match.group(1)), int(match.group(2))
        total = None if match.group(3) == "*" else int(match.group(3))
        if end < start or (total is not None and end >= total):
            return None
        return start, end, total

    def _run(
        self,
        download_id: str,
        cancel_event: threading.Event,
        pause_event: threading.Event,
        resume_requested: threading.Event,
    ) -> None:
        try:
            row = self._get_row(download_id)
            path = Path(row["partial_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            if not self.model_manager.get_storage_settings()["temporary_download_configured"]:
                raise DownloadValidationError(
                    "The temporary download directory is no longer configured."
                )
            opener = build_opener(_SafeRedirectHandler())
            downloaded = path.stat().st_size if path.is_file() else 0
            started = time.monotonic()
            last_update = started
            self._update(download_id, status="downloading", error=None)
            total_bytes = row["expected_size_bytes"]

            if total_bytes is not None and downloaded > total_bytes:
                path.unlink(missing_ok=True)
                downloaded = 0
            has_sha256 = (
                bool(row["checksum"])
                and (row["checksum_algorithm"] or "").casefold() == "sha256"
            )
            has_validator = bool(
                (row["etag"] and not row["etag"].lstrip().casefold().startswith("w/"))
                or row["last_modified"]
            )
            if downloaded and not (has_sha256 or has_validator):
                path.unlink(missing_ok=True)
                downloaded = 0
            last_bytes = downloaded

            digest = hashlib.sha256()
            if downloaded and path.is_file():
                with path.open("rb") as existing:
                    while chunk := existing.read(DOWNLOAD_CHUNK_SIZE):
                        digest.update(chunk)

            if total_bytes is not None and downloaded == total_bytes:
                pass
            else:
                def open_response(
                    offset: int,
                    allow_restart: bool = True,
                ) -> tuple[Any, int, tuple[int, int, int | None] | None]:
                    request = Request(
                        row["source_url"],
                        headers=self._download_headers(
                            row["provider"],
                            offset,
                            row["etag"],
                            row["last_modified"],
                        ),
                    )
                    try:
                        response = opener.open(request, timeout=45)
                    except HTTPError as error:
                        if offset and error.code == 416 and allow_restart:
                            error.close()
                            path.unlink(missing_ok=True)
                            return open_response(0, allow_restart=False)
                        raise

                    response_status = getattr(
                        response, "status", response.getcode()
                    )
                    invalid_range = False
                    content_range = None
                    if response_status == 206:
                        content_range = self._parse_content_range(
                            response.headers.get("Content-Range", "")
                        )
                        invalid_range = (
                            content_range is None or content_range[0] != offset
                        )
                        if content_range is not None:
                            start, end, range_total = content_range
                            content_length = response.headers.get("Content-Length")
                            invalid_range = invalid_range or (
                                content_length is not None
                                and content_length.isdigit()
                                and int(content_length) != end - start + 1
                            )
                            invalid_range = invalid_range or (
                                range_total is not None
                                and total_bytes is not None
                                and range_total != total_bytes
                            )
                            invalid_range = invalid_range or (
                                total_bytes is not None and end >= total_bytes
                            )
                            response_etag = response.headers.get("ETag")
                            response_modified = response.headers.get("Last-Modified")
                            if row["etag"] and response_etag:
                                invalid_range = invalid_range or (
                                    row["etag"] != response_etag
                                )
                            elif row["etag"] and not response_etag and not has_sha256:
                                invalid_range = True
                            if row["last_modified"] and response_modified:
                                invalid_range = invalid_range or (
                                    row["last_modified"] != response_modified
                                )
                            elif (
                                row["last_modified"]
                                and not response_modified
                                and not has_sha256
                            ):
                                invalid_range = True
                    elif response_status != 200:
                        response.close()
                        raise DownloadError(
                            f"The provider returned unexpected HTTP status {response_status}."
                        )

                    if invalid_range and offset and allow_restart:
                        response.close()
                        path.unlink(missing_ok=True)
                        return open_response(0, allow_restart=False)
                    if invalid_range:
                        response.close()
                        raise DownloadError(
                            "The provider returned an invalid or inconsistent Range response."
                        )
                    return response, response_status, content_range

                response, response_status, content_range = open_response(downloaded)
                with response:
                    if response_status == 206 and content_range is not None:
                        _, _, range_total = content_range
                        if range_total is not None:
                            total_bytes = range_total
                    if response_status == 200 and downloaded:
                        downloaded = 0
                        digest = hashlib.sha256()
                        last_bytes = 0
                        last_update = time.monotonic()
                    if total_bytes is None:
                        content_length = response.headers.get("Content-Length")
                        if content_length and content_length.isdigit():
                            total_bytes = downloaded + int(content_length)
                    if total_bytes is not None and total_bytes > MAX_DOWNLOAD_BYTES:
                        raise DownloadValidationError(
                            "The provider file exceeds the 100 GiB size limit."
                        )
                    if (
                        total_bytes is not None
                        and row["expected_size_bytes"] is not None
                        and total_bytes != row["expected_size_bytes"]
                    ):
                        raise DownloadValidationError(
                            "The provider file size changed since it was listed."
                        )
                    validators = {
                        "etag": response.headers.get("ETag")
                        or (row["etag"] if response_status == 206 else None),
                        "last_modified": response.headers.get("Last-Modified")
                        or (
                            row["last_modified"]
                            if response_status == 206
                            else None
                        ),
                    }
                    self._update(
                        download_id,
                        **validators,
                        **(
                            {"expected_size_bytes": total_bytes}
                            if total_bytes is not None
                            else {}
                        ),
                    )
                    mode = "ab" if downloaded and response_status == 206 else "wb"
                    if mode == "wb":
                        downloaded = 0
                        digest = hashlib.sha256()
                    with path.open(mode) as output:
                        while True:
                            if cancel_event.is_set():
                                raise InterruptedError("cancelled")
                            if pause_event.is_set():
                                output.flush()
                                os.fsync(output.fileno())
                                with self._lock:
                                    self._update(
                                        download_id,
                                        status="paused",
                                        downloaded_bytes=downloaded,
                                    )
                                    if resume_requested.is_set():
                                        resume_requested.clear()
                                        pause_event.clear()
                                        self._update(
                                            download_id,
                                            status="downloading",
                                            error=None,
                                        )
                                        continue
                                    self._controls.pop(download_id, None)
                                    return
                            chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                            if not chunk:
                                break
                            if shutil.disk_usage(path.parent).free < len(chunk):
                                raise DownloadValidationError(
                                    f"Insufficient free space at {path.parent}."
                                )
                            output.write(chunk)
                            digest.update(chunk)
                            downloaded += len(chunk)
                            if downloaded > MAX_DOWNLOAD_BYTES:
                                raise DownloadValidationError(
                                    "The provider file exceeds the 100 GiB size limit."
                                )
                            now = time.monotonic()
                            if now - last_update >= 0.5:
                                speed = (downloaded - last_bytes) / max(
                                    now - last_update, 0.001
                                )
                                eta = (
                                    int((total_bytes - downloaded) / speed)
                                    if total_bytes and speed > 0
                                    else None
                                )
                                self._update(
                                    download_id,
                                    downloaded_bytes=downloaded,
                                    speed_bytes_per_second=speed,
                                    eta_seconds=eta,
                                )
                                last_update = now
                                last_bytes = downloaded
                        output.flush()
                        os.fsync(output.fileno())

            if cancel_event.is_set():
                raise InterruptedError("cancelled")
            if total_bytes is not None and downloaded != total_bytes:
                raise DownloadError(
                    f"Downloaded size mismatch: expected {total_bytes} bytes, "
                    f"received {downloaded} bytes."
                )
            checksum = row["checksum"]
            checksum_algorithm = (row["checksum_algorithm"] or "").casefold()
            if checksum:
                if checksum_algorithm != "sha256":
                    raise DownloadValidationError(
                        f"Unsupported provider checksum algorithm {checksum_algorithm!r}."
                    )
                if digest.hexdigest().casefold() != checksum.casefold():
                    path.unlink(missing_ok=True)
                    raise DownloadError("The downloaded file failed SHA-256 verification.")

            self._update(download_id, status="installing")
            metadata = json.loads(row["provider_metadata_json"])
            metadata["filename"] = row["filename"]
            record: ModelRecord = self.model_manager.import_model(
                str(path),
                provider_metadata=metadata,
            )
            path.unlink(missing_ok=True)
            self._update(
                download_id,
                status="completed",
                downloaded_bytes=downloaded,
                installed_model_id=record.id,
                error=None,
            )
        except InterruptedError:
            row = self._get_row(download_id)
            if row["status"] == "installing":
                self._update(download_id, status="failed", error="Installation was interrupted.")
            else:
                Path(row["partial_path"]).unlink(missing_ok=True)
                self._update(
                    download_id,
                    status="cancelled",
                    downloaded_bytes=0,
                    error=None,
                )
        except (
            HTTPError,
            URLError,
            OSError,
            ProviderError,
            ModelManagerError,
            sqlite3.Error,
            ValueError,
            DownloadError,
        ) as error:
            logger.warning("Model download %s failed: %s", download_id, error)
            if isinstance(error, (DuplicateModelError, ModelValidationError)):
                try:
                    failed_row = self._get_row(download_id)
                    Path(failed_row["partial_path"]).unlink(missing_ok=True)
                except (OSError, DownloadError):
                    logger.exception("Could not clean duplicate download %s", download_id)
            failed_row = self._get_row(download_id)
            partial_path = Path(failed_row["partial_path"])
            actual_size = partial_path.stat().st_size if partial_path.is_file() else 0
            error_message = str(error)
            if isinstance(error, HTTPError) and error.code in {401, 403}:
                provider_name = {
                    "civitai": "Civitai",
                    "huggingface": "Hugging Face",
                }[failed_row["provider"]]
                error_message = (
                    f"{provider_name} denied access to this file (HTTP {error.code}). "
                    f"Check that the saved {provider_name} credential is valid and "
                    "that your account has access to this model version."
                )
            self._update(
                download_id,
                status="failed",
                downloaded_bytes=actual_size,
                error=error_message,
            )
        except Exception as error:
            logger.exception("Unexpected model download failure %s", download_id)
            self._update(
                download_id,
                status="failed",
                error=f"Unexpected download failure: {error}",
            )
        finally:
            with self._lock:
                self._controls.pop(download_id, None)

    def shutdown(self) -> None:
        with self._lock:
            controls = list(self._controls.values())
            for _cancel, pause, _resume_requested in controls:
                pause.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
