from __future__ import annotations

import hashlib
import logging
import mimetypes
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

logger = logging.getLogger(__name__)
MAX_PREVIEW_BYTES = 12 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


def _allowed_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").casefold()
    return parsed.scheme == "https" and (
        host == "civitai.com" or host.endswith(".civitai.com")
    )


class _SafeRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        if not _allowed_url(new_url):
            return None
        return super().redirect_request(request, response, code, message, headers, new_url)


def cached_preview(cache_dir: Path, url: str) -> Path:
    """Fetch a small Civitai preview once and keep it in app data."""
    if not _allowed_url(url):
        raise ValueError("Unsupported preview image host.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    for extension in (".jpg", ".png", ".webp", ".gif"):
        candidate = cache_dir / f"{digest}{extension}"
        if candidate.is_file():
            return candidate

    request = Request(url, headers={"User-Agent": "Fisalimage/0.1", "Accept": "image/*"})
    opener = build_opener(_SafeRedirects())
    try:
        with opener.open(request, timeout=12) as response:
            content_type = response.headers.get_content_type().casefold()
            if content_type not in ALLOWED_IMAGE_TYPES:
                raise ValueError("The preview URL did not return a supported image.")
            length = response.headers.get("Content-Length")
            if length and int(length) > MAX_PREVIEW_BYTES:
                raise ValueError("The preview image exceeds the cache size limit.")
            content = response.read(MAX_PREVIEW_BYTES + 1)
            if len(content) > MAX_PREVIEW_BYTES:
                raise ValueError("The preview image exceeds the cache size limit.")
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        logger.info("Could not cache model preview: %s", error)
        raise ValueError("The model preview is currently unavailable.") from error

    extension = mimetypes.guess_extension(content_type) or ".img"
    destination = cache_dir / f"{digest}{extension}"
    temporary = cache_dir / f"{digest}.part"
    try:
        temporary.write_bytes(content)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
