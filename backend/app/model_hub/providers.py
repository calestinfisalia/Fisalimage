import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from app.model_hub.credentials import get_civitai_key

logger = logging.getLogger(__name__)

PROVIDERS = {"huggingface", "civitai"}
MODEL_TYPES = {"checkpoint", "lora", "vae", "embedding", "controlnet"}
CATEGORIES = {
    "Anime SFW",
    "Anime Unfiltered",
    "Realistic",
    "Semi-Realistic",
    "Fantasy",
    "Digital Illustration",
    "3D / CGI",
    "Photography",
    "Pixel Art",
    "Experimental",
}


class ProviderError(Exception):
    status_code = 502


class ProviderUnavailableError(ProviderError):
    status_code = 503


class ProviderServerError(ProviderError):
    status_code = 502


class ProviderResourceNotFoundError(ProviderError):
    status_code = 404


class ProviderRateLimitError(ProviderError):
    status_code = 429


class ProviderAuthenticationError(ProviderError):
    status_code = 401


class ProviderForbiddenError(ProviderError):
    status_code = 403


class ProviderValidationError(ProviderError):
    status_code = 422


@dataclass(frozen=True)
class ProviderFile:
    id: str
    filename: str
    size_bytes: int | None
    checksum: str | None
    checksum_algorithm: str | None


class ModelProvider(Protocol):
    name: str

    def search(
        self,
        query: str,
        model_type: str | None,
        architecture: str | None,
        category: str | None,
        sort: str,
        limit: int,
        include_nsfw: bool = False,
    ) -> list[dict[str, Any]]: ...

    def detail(self, model_id: str) -> dict[str, Any]: ...

    def file_download_url(self, model_id: str, version_id: str, file_id: str) -> str: ...


def _read_json(url: str, token: str | None = None) -> Any:
    headers = {
        "Accept": "application/json",
        "User-Agent": "FisaliaImageStudio/0.1 (local model discovery)",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=20) as response:
            return json.loads(response.read(12 * 1024 * 1024))
    except HTTPError as error:
        if error.code == 429:
            raise ProviderRateLimitError(
                f"The provider rate limit was reached (HTTP 429); retry later. "
                f"Retry-After: {error.headers.get('Retry-After', 'not provided')}."
            ) from error
        if error.code == 401:
            raise ProviderAuthenticationError(
                "The provider requires valid access or permission for this resource. "
                "Configure the provider token in the environment if required."
            ) from error
        if error.code == 403:
            raise ProviderForbiddenError(
                "The provider rejected this request due to insufficient permission."
            ) from error
        if error.code == 404:
            raise ProviderResourceNotFoundError("The provider resource was not found.") from error
        if error.code == 400:
            raise ProviderValidationError(
                "The provider rejected the request. Check the model ID and filters."
            ) from error
        if error.code >= 500:
            raise ProviderServerError(
                f"The provider returned HTTP {error.code}; try again later."
            ) from error
        raise ProviderError(f"The provider request failed with HTTP {error.code}.") from error
    except json.JSONDecodeError as error:
        raise ProviderError("The provider returned an unexpected response format.") from error
    except (URLError, TimeoutError, OSError) as error:
        logger.info("Model provider request failed for %s: %s", url, error)
        raise ProviderUnavailableError(
            "The model provider could not be reached. Check the connection and retry."
        ) from error


def _category(tags: list[str], description: str) -> str:
    text = " ".join(tags + [description]).casefold()
    if "anime" in text and any(term in text for term in ("nsfw", "adult", "uncensored", "explicit")):
        return "Anime Unfiltered"
    if "anime" in text:
        return "Anime SFW"
    rules = (
        ("Semi-Realistic", ("semi-realistic", "semi realistic")),
        ("Realistic", ("photoreal", "realistic", "realism")),
        ("Fantasy", ("fantasy", "mythical", "creature")),
        ("Digital Illustration", ("digital art", "illustration", "concept art")),
        ("3D / CGI", ("3d", "cgi", "render")),
        ("Photography", ("photography", "photo")),
        ("Pixel Art", ("pixel art", "pixel-art")),
        ("Experimental", ("experimental", "abstract")),
    )
    for label, terms in rules:
        if any(term in text for term in terms):
            return label
    return "Experimental"


def _architecture(*values: Any) -> str:
    text = " ".join(str(value or "") for value in values).casefold()
    if any(term in text for term in ("sd 1.5", "sd1.5", "sd_v1-5", "sd 1.4")):
        return "Stable Diffusion 1.5" if "1.5" in text or "v1-5" in text else "Stable Diffusion 1.x (version unverified)"
    compact = re.sub(r"[^a-z0-9]", "", text)
    if "sdxl" in compact or "stablediffusionxl" in compact:
        return "Stable Diffusion XL"
    if "flux" in text:
        return "Flux"
    return "Unknown"


def _compatible_architecture(requested: str | None, actual: str) -> bool:
    if not requested or requested in {"Unknown", "Unknown / Unverified"}:
        return True
    if requested == "Unknown / Unverified":
        return actual == "Unknown" or "unverified" in actual.casefold()
    return requested == actual


def _compatibility(model_type: str, architecture: str) -> str:
    if model_type == "checkpoint" and architecture == "Stable Diffusion 1.5":
        return "supported"
    if architecture == "Unknown" or "unverified" in architecture.casefold():
        return "unknown"
    return "downloadable_not_supported"


def _normalize_model(
    *,
    provider: str,
    provider_id: str,
    name: str,
    creator: str | None,
    description: str,
    architecture: str,
    model_type: str,
    tags: list[str],
    versions: list[dict[str, Any]],
    source_url: str,
    download_count: int | None,
    license_name: str | None,
    previews: list[str],
) -> dict[str, Any]:
    chosen_category = _category(tags, description)
    return {
        "provider": provider,
        "provider_id": provider_id,
        "name": name,
        "creator": creator,
        "description": description,
        "architecture": architecture,
        "model_type": model_type,
        "tags": tags,
        "tags_source": "provider",
        "category": chosen_category,
        "category_source": "application_classification",
        "versions": versions,
        "source_url": source_url,
        "download_count": download_count,
        "license": license_name,
        "preview_images": previews,
        "compatibility": _compatibility(model_type, architecture),
    }


class HuggingFaceProvider:
    name = "Hugging Face"
    base_url = "https://huggingface.co"

    def __init__(self) -> None:
        self.token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def _api(self, path: str) -> Any:
        return _read_json(f"{self.base_url}{path}", self.token)

    @staticmethod
    def _model_from_api(item: dict[str, Any]) -> dict[str, Any]:
        repo_id = str(item.get("id", ""))
        tags = [str(tag) for tag in item.get("tags", []) if isinstance(tag, str)]
        card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
        siblings = item.get("siblings") if isinstance(item.get("siblings"), list) else []
        files: list[dict[str, Any]] = []
        for sibling in siblings:
            if not isinstance(sibling, dict):
                continue
            filename = str(sibling.get("rfilename", ""))
            if not filename.casefold().endswith(".safetensors"):
                continue
            lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
            size = lfs.get("size") or sibling.get("size")
            lfs_oid = lfs.get("oid") if isinstance(lfs, dict) else None
            checksum = lfs_oid.split(":", 1)[1] if isinstance(lfs_oid, str) and lfs_oid.startswith("sha256:") else None
            files.append(
                {
                    "id": filename,
                    "filename": filename,
                    "size_bytes": size if isinstance(size, int) else None,
                    "checksum": checksum or (
                        lfs.get("sha256") if isinstance(lfs, dict) else None
                    ),
                    "checksum_algorithm": "sha256"
                    if checksum or (isinstance(lfs, dict) and lfs.get("sha256"))
                    else None,
                }
            )
        architecture = _architecture(
            card.get("base_model"),
            card.get("baseModel"),
            tags,
            item.get("pipeline_tag"),
        )
        model_type = "checkpoint"
        lowered_tags = " ".join(tags).casefold()
        if "lora" in lowered_tags:
            model_type = "lora"
        elif "controlnet" in lowered_tags:
            model_type = "controlnet"
        elif "textual-inversion" in lowered_tags or "embedding" in lowered_tags:
            model_type = "embedding"
        elif "vae" in lowered_tags:
            model_type = "vae"
        version_id = str(item.get("sha") or "main")
        versions = [
            {
                "id": version_id,
                "name": version_id[:12],
                "files": files,
            }
        ]
        license_name = card.get("license")
        return _normalize_model(
            provider="huggingface",
            provider_id=repo_id,
            name=repo_id.rsplit("/", 1)[-1],
            creator=str(item.get("author") or repo_id.split("/", 1)[0]),
            description=str(card.get("description") or ""),
            architecture=architecture,
            model_type=model_type,
            tags=tags,
            versions=versions,
            source_url=f"{HuggingFaceProvider.base_url}/{repo_id}",
            download_count=item.get("downloads") if isinstance(item.get("downloads"), int) else None,
            license_name=str(license_name) if license_name else None,
            previews=[],
        )

    def search(
        self,
        query: str,
        model_type: str | None,
        architecture: str | None,
        category: str | None,
        sort: str,
        limit: int,
        include_nsfw: bool = False,
    ) -> list[dict[str, Any]]:
        params = {
            "search": query,
            "limit": str(min(limit, 100)),
            "full": "true",
            "blobs": "true",
        }
        if model_type:
            params["filter"] = {
                "checkpoint": "diffusers",
                "lora": "lora",
                "vae": "diffusers",
                "embedding": "textual-inversion",
                "controlnet": "controlnet",
            }.get(model_type, "")
        params["sort"] = "downloads" if sort == "popular" else "lastModified"
        params["direction"] = "-1"
        payload = self._api(f"/api/models?{urlencode(params)}")
        results = []
        for item in payload if isinstance(payload, list) else []:
            if not isinstance(item, dict):
                continue
            normalized = self._model_from_api(item)
            if model_type and normalized["model_type"] != model_type:
                continue
            if not _compatible_architecture(architecture, normalized["architecture"]):
                continue
            if category and normalized["category"] != category:
                continue
            if not include_nsfw and normalized["category"] == "Anime Unfiltered":
                continue
            results.append(normalized)
        return results

    def detail(self, model_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model_id):
            raise ProviderValidationError("Invalid Hugging Face model identifier.")
        encoded = "/".join(quote(part, safe="") for part in model_id.split("/"))
        item = self._api(f"/api/models/{encoded}?blobs=true")
        if not isinstance(item, dict):
            raise ProviderError("Hugging Face returned an invalid model record.")
        return self._model_from_api(item)

    def file_download_url(self, model_id: str, version_id: str, file_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model_id):
            raise ProviderValidationError("Invalid Hugging Face model identifier.")
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", version_id) or ".." in version_id.split("/"):
            raise ProviderValidationError("Invalid Hugging Face model revision.")
        if not file_id.casefold().endswith(".safetensors") or file_id.startswith("/"):
            raise ProviderValidationError("Only Safetensors files can be installed from the Hub.")
        encoded_repo = "/".join(quote(part, safe="") for part in model_id.split("/"))
        encoded_file = "/".join(quote(part, safe="") for part in file_id.split("/"))
        return f"{self.base_url}/{encoded_repo}/resolve/{quote(version_id, safe='')}/{encoded_file}"


class CivitaiProvider:
    name = "Civitai"
    base_url = "https://civitai.com/api/v1"

    def __init__(self) -> None:
        self.token = get_civitai_key()

    def _api(self, path: str) -> Any:
        # Search and model-detail endpoints used here are public. Keep the
        # credential off these requests; /me and gated downloads are the
        # authenticated Civitai operations.
        return _read_json(f"{self.base_url}{path}")

    @staticmethod
    def _model_from_api(item: dict[str, Any]) -> dict[str, Any]:
        model_id = str(item.get("id", ""))
        raw_type = str(item.get("type", "Checkpoint")).casefold()
        model_type = {
            "checkpoint": "checkpoint",
            "lora": "lora",
            "vae": "vae",
            "textualinversion": "embedding",
            "controlnet": "controlnet",
        }.get(raw_type.replace(" ", ""), "checkpoint")
        creator_data = item.get("creator") if isinstance(item.get("creator"), dict) else {}
        versions_data = item.get("modelVersions")
        versions: list[dict[str, Any]] = []
        all_previews: list[str] = []
        architectures: list[str] = []
        for version in versions_data if isinstance(versions_data, list) else []:
            if not isinstance(version, dict):
                continue
            base_model = version.get("baseModel")
            architectures.append(str(base_model or ""))
            files: list[dict[str, Any]] = []
            for file in version.get("files", []) if isinstance(version.get("files"), list) else []:
                if not isinstance(file, dict) or not str(file.get("name", "")).casefold().endswith(".safetensors"):
                    continue
                hashes = file.get("hashes") if isinstance(file.get("hashes"), dict) else {}
                checksum = hashes.get("SHA256")
                files.append(
                    {
                        "id": str(file.get("id")),
                        "filename": str(file.get("name")),
                        "size_bytes": int(float(file["sizeKB"]) * 1024) if file.get("sizeKB") is not None else None,
                        "checksum": str(checksum) if checksum else None,
                        "checksum_algorithm": "sha256" if checksum else None,
                    }
                )
            images = version.get("images") if isinstance(version.get("images"), list) else []
            previews = [
                str(image["url"])
                for image in images
                if isinstance(image, dict) and isinstance(image.get("url"), str)
            ]
            all_previews.extend(previews)
            versions.append(
                {
                    "id": str(version.get("id", "")),
                    "name": str(version.get("name", "")),
                    "base_model": str(base_model or ""),
                    "published_at": version.get("publishedAt"),
                    "files": files,
                    "preview_images": previews,
                    "download_count": version.get("stats", {}).get("downloadCount")
                    if isinstance(version.get("stats"), dict)
                    else None,
                }
            )
        tags = [str(tag) for tag in item.get("tags", []) if isinstance(tag, str)]
        stats = item.get("stats") if isinstance(item.get("stats"), dict) else {}
        architecture = _architecture(*architectures)
        normalized = _normalize_model(
            provider="civitai",
            provider_id=model_id,
            name=str(item.get("name", "Untitled model")),
            creator=str(creator_data.get("username")) if creator_data.get("username") else None,
            description=str(item.get("description") or ""),
            architecture=architecture,
            model_type=model_type,
            tags=tags,
            versions=versions,
            source_url=f"https://civitai.com/models/{model_id}",
            download_count=stats.get("downloadCount") if isinstance(stats.get("downloadCount"), int) else None,
            license_name=str(item.get("allowCommercialUse") or "See provider model page"),
            previews=all_previews,
        )
        if item.get("nsfw") is True and "anime" in " ".join(tags).casefold():
            normalized["category"] = "Anime Unfiltered"
        return normalized

    def search(
        self,
        query: str,
        model_type: str | None,
        architecture: str | None,
        category: str | None,
        sort: str,
        limit: int,
        include_nsfw: bool = False,
    ) -> list[dict[str, Any]]:
        params: list[tuple[str, str]] = [("limit", str(min(limit, 100))), ("nsfw", "true" if include_nsfw else "false")]
        if query:
            params.append(("query", query))
        if model_type:
            params.append(
                ("types", {
                    "checkpoint": "Checkpoint",
                    "lora": "LORA",
                    "vae": "VAE",
                    "embedding": "TextualInversion",
                    "controlnet": "Controlnet",
                }[model_type])
            )
        if architecture and architecture not in {"Unknown", "Unknown / Unverified"}:
            base_model = {
                "Stable Diffusion 1.5": "SD 1.5",
                "Stable Diffusion XL": "SDXL 1.0",
                "Flux": "Flux.1 D",
            }.get(architecture)
            if base_model:
                params.append(("baseModels", base_model))
        params.extend([("sort", "Most Downloaded" if sort == "popular" else "Newest"), ("primaryFileOnly", "true")])
        payload = self._api(f"/models?{urlencode(params)}")
        items = payload.get("items", []) if isinstance(payload, dict) else []
        results = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("nsfw") is True and not include_nsfw:
                continue
            normalized = self._model_from_api(item)
            if not _compatible_architecture(architecture, normalized["architecture"]):
                continue
            if category and normalized["category"] != category:
                continue
            if not include_nsfw and normalized["category"] == "Anime Unfiltered":
                continue
            results.append(normalized)
        return results

    def detail(self, model_id: str) -> dict[str, Any]:
        if not model_id.isdigit() or int(model_id) < 1:
            raise ProviderValidationError("Invalid Civitai model identifier.")
        item = self._api(f"/models/{int(model_id)}")
        if not isinstance(item, dict):
            raise ProviderError("Civitai returned an invalid model record.")
        return self._model_from_api(item)

    def test_connection(self) -> dict[str, Any]:
        if not self.token:
            return {
                "status": "no_key",
                "message": "No Civitai API key is configured.",
                "authenticated": False,
            }
        try:
            item = _read_json(f"{self.base_url}/me", self.token)
        except ProviderAuthenticationError as error:
            return {
                "status": "invalid_key",
                "message": "Civitai rejected the API key.",
                "authenticated": False,
            }
        except ProviderForbiddenError as error:
            return {
                "status": "forbidden",
                "message": "Civitai denied the authenticated connection (HTTP 403). Check the key permissions.",
                "authenticated": False,
            }
        except ProviderRateLimitError as error:
            return {
                "status": "rate_limited",
                "message": str(error),
                "authenticated": False,
            }
        except ProviderUnavailableError as error:
            return {
                "status": "network_error",
                "message": str(error),
                "authenticated": False,
            }
        except ProviderServerError as error:
            return {
                "status": "server_error",
                "message": str(error),
                "authenticated": False,
            }
        except ProviderError as error:
            return {
                "status": "unexpected",
                "message": str(error),
                "authenticated": False,
            }
        if not isinstance(item, dict) or not item.get("username"):
            return {
                "status": "unexpected",
                "message": "Civitai returned an unexpected /me response.",
                "authenticated": False,
            }
        return {
            "status": "valid",
            "message": "Civitai authentication succeeded.",
            "authenticated": True,
            "username": item.get("username"),
        }

    def file_download_url(self, model_id: str, version_id: str, file_id: str) -> str:
        if not model_id.isdigit() or not version_id.isdigit() or not file_id.isdigit():
            raise ProviderValidationError("Invalid Civitai model, version, or file identifier.")
        return (
            f"https://civitai.com/api/download/models/{version_id}"
            f"?{urlencode({'fileId': file_id})}"
        )


def get_provider(name: str) -> ModelProvider:
    if name == "huggingface":
        return HuggingFaceProvider()
    if name == "civitai":
        return CivitaiProvider()
    raise ProviderValidationError("Choose Hugging Face or Civitai as the provider.")


def provider_search(
    provider_name: str,
    query: str,
    model_type: str | None,
    architecture: str | None,
    category: str | None,
    sort: str,
    limit: int = 20,
    include_nsfw: bool = False,
) -> list[dict[str, Any]]:
    if model_type and model_type not in MODEL_TYPES:
        raise ProviderValidationError("Unsupported model type filter.")
    if architecture and architecture not in {
        "Stable Diffusion 1.5",
        "Stable Diffusion XL",
        "Flux",
        "Unknown",
        "Unknown / Unverified",
    }:
        raise ProviderValidationError("Unsupported architecture filter.")
    if category and category not in CATEGORIES:
        raise ProviderValidationError("Unsupported discovery category.")
    if sort not in {"popular", "recent"}:
        raise ProviderValidationError("Unsupported provider sort order.")
    return get_provider(provider_name).search(
        query, model_type, architecture, category, sort, max(1, min(limit, 50)), include_nsfw
    )


def provider_detail(provider_name: str, model_id: str) -> dict[str, Any]:
    return get_provider(provider_name).detail(model_id)


def download_url(provider_name: str, model_id: str, version_id: str, file_id: str) -> str:
    return get_provider(provider_name).file_download_url(model_id, version_id, file_id)


def test_civitai_connection() -> dict[str, Any]:
    provider = get_provider("civitai")
    if not isinstance(provider, CivitaiProvider):
        raise ProviderError("Civitai provider is unavailable.")
    return provider.test_connection()
