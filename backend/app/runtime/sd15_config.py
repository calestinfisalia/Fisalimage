from __future__ import annotations

import fnmatch
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.generation.engine import (
    CONFIG_FILE_PATTERNS,
    CONFIG_REPOSITORY,
    InferenceUnavailableError,
    StableDiffusion15Engine,
)

logger = logging.getLogger(__name__)


def _app_data_directory() -> Path:
    configured = os.environ.get("FISALIA_APP_DATA_DIR")
    if configured:
        return Path(configured)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Fisalia" / "ImageStudio"
    return Path.home() / "AppData" / "Local" / "Fisalia" / "ImageStudio"


class SD15ConfigurationDownload:
    """Explicit, local-cache-only-to-inference fetch for SD 1.5 support files."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sd15-config")
        self._state: dict[str, Any] = {
            "status": "missing",
            "available": False,
            "progress": 0,
            "message": "SD 1.5 support files are not installed.",
            "path": None,
            "downloads": [],
            "error": None,
        }

    def _update(self, **changes: Any) -> None:
        with self._lock:
            self._state.update(changes)
            downloads = self._state["downloads"]
            total = sum(item["totalBytes"] for item in downloads)
            downloaded = sum(item["downloadedBytes"] for item in downloads)
            if total > 0:
                self._state["progress"] = min(100, int(downloaded * 100 / total))
            elif downloads:
                complete = sum(item["status"] == "completed" for item in downloads)
                self._state["progress"] = int(complete * 100 / len(downloads))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._state)
            result["downloads"] = [dict(item) for item in self._state["downloads"]]
        result["cacheDirectory"] = str(_app_data_directory() / "huggingface")
        if result["status"] == "downloading":
            return result
        try:
            path = StableDiffusion15Engine._configuration_directory()
        except (InferenceUnavailableError, OSError, RuntimeError) as error:
            return {
                **result,
                "status": "missing" if result["status"] != "failed" else "failed",
                "available": False,
                "path": None,
                "error": result["error"] or str(error),
            }
        return {
            **result,
            "status": "available",
            "available": True,
            "progress": 100,
            "message": "SD 1.5 support files are ready.",
            "path": str(path),
            "error": None,
        }

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "downloading":
                return self.snapshot()
            self._state = {
                "status": "downloading",
                "available": False,
                "progress": 0,
                "message": "Preparing SD 1.5 support files.",
                "path": None,
                "downloads": [],
                "error": None,
            }
        try:
            self._executor.submit(self._download)
        except RuntimeError as error:
            self._update(status="failed", message="Could not start the SD 1.5 support-file download.", error=str(error))
        return self.snapshot()

    def log_snapshot(self) -> dict[str, str]:
        path = _app_data_directory() / "logs" / "sd15-config-download.log"
        try:
            contents = path.read_text(encoding="utf-8", errors="replace")[-24_000:]
        except OSError:
            contents = ""
        return {"path": str(path), "contents": contents}

    def _download(self) -> None:
        log_path = _app_data_directory() / "logs" / "sd15-config-download.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            def log(message: str) -> None:
                logger.info("SD 1.5 support files: %s", message)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(message + "\n")

            import huggingface_hub
            from huggingface_hub.utils import tqdm as hub_tqdm

            api = huggingface_hub.HfApi()
            log(f"Checking files in {CONFIG_REPOSITORY}.")
            repository = api.model_info(CONFIG_REPOSITORY, files_metadata=True)
            candidates = []
            for sibling in repository.siblings:
                filename = sibling.rfilename
                if any(fnmatch.fnmatch(filename, pattern) for pattern in CONFIG_FILE_PATTERNS):
                    size = getattr(sibling, "size", None) or 0
                    candidates.append({
                        "id": filename,
                        "fileName": filename,
                        "status": "waiting",
                        "downloadedBytes": 0,
                        "totalBytes": size,
                    })
            if not candidates:
                raise RuntimeError("The SD 1.5 configuration repository contains no matching support files.")
            self._update(
                message="Downloading SD 1.5 configuration and tokenizer files.",
                downloads=candidates,
            )
            app_data = _app_data_directory()
            cache_dir = app_data / "huggingface"
            cache_dir.mkdir(parents=True, exist_ok=True)
            for item in candidates:
                self._update(message=f"Downloading {item['fileName']}.")
                with self._lock:
                    item["status"] = "downloading"
                    item["downloadedBytes"] = 0

                manager = self
                current_item = item

                class ProgressTqdm(hub_tqdm):
                    def update(self, n: int = 1) -> Any:
                        result = super().update(n)
                        manager._update_file_progress(
                            current_item,
                            int(getattr(self, "n", 0)),
                            int(getattr(self, "total", 0) or current_item["totalBytes"]),
                        )
                        return result

                cached_path = huggingface_hub.hf_hub_download(
                    repo_id=CONFIG_REPOSITORY,
                    filename=item["fileName"],
                    cache_dir=cache_dir,
                    local_files_only=False,
                    tqdm_class=ProgressTqdm,
                )
                actual_size = Path(cached_path).stat().st_size
                with self._lock:
                    item["downloadedBytes"] = actual_size
                    item["totalBytes"] = actual_size
                    item["status"] = "completed"
                log(f"Ready: {item['fileName']} ({actual_size} bytes).")
            path = StableDiffusion15Engine._configuration_directory()
            self._update(
                status="available",
                available=True,
                progress=100,
                message="SD 1.5 support files are ready.",
                path=str(path),
                error=None,
            )
            log("All SD 1.5 support files are ready.")
        except Exception as error:
            message = f"SD 1.5 support-file download failed: {type(error).__name__}: {error}"
            logger.exception(message)
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(message + "\n")
            except OSError:
                pass
            self._update(status="failed", available=False, message="SD 1.5 support-file download failed.", error=message)

    def _update_file_progress(self, item: dict[str, Any], downloaded: int, total: int) -> None:
        with self._lock:
            item["downloadedBytes"] = downloaded
            if total > 0:
                item["totalBytes"] = total
            self._update(progress=0)


sd15_configuration_download = SD15ConfigurationDownload()
