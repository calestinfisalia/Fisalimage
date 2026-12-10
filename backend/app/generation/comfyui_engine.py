import base64
import hashlib
import json
import logging
import os
import select
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from PIL import Image, ImageOps

from app.api.schemas.generation import GenerationRequest
from app.generation.engine import (
    GenerationCancelled,
    InferenceUnavailableError,
    ProgressCallback,
)
from app.models.manager import ModelManager, ModelRecord

logger = logging.getLogger(__name__)
COMFYUI_VERSION = "v0.48.0"


class ComfyUIEngine:
    """Local, loopback-only ComfyUI API adapter for standard SD checkpoints."""

    def __init__(self, manager: ModelManager) -> None:
        self.manager = manager
        self._lock = Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._base_url: str | None = None
        self._root: Path | None = None
        self._inventory: tuple[tuple[int, str, str], ...] | None = None

    def _data_root(self) -> Path:
        configured = os.environ.get("FISALIA_DATA_DIR")
        return Path(configured) if configured else self.manager.app_data_dir.parent

    def _find_runtime(self) -> Path:
        versions = self._data_root() / "runtime" / "comfyui" / "versions" / COMFYUI_VERSION
        if versions.is_dir():
            for python in versions.rglob("python_embeded/python.exe"):
                root = python.parent.parent
                if (root / "ComfyUI" / "main.py").is_file():
                    return root
        raise InferenceUnavailableError(
            "ComfyUI is not installed. Open Settings → ComfyUI runtime and install it first."
        )

    def _models(self) -> list[ModelRecord]:
        return [model for model in self.manager.list_models() if model.file_exists]

    def _model_config(self) -> Path:
        grouped: dict[str, set[str]] = {
            "checkpoints": set(),
            "loras": set(),
            "vae": set(),
            "embeddings": set(),
            "controlnet": set(),
        }
        type_to_folder = {
            "checkpoint": "checkpoints",
            "lora": "loras",
            "vae": "vae",
            "embedding": "embeddings",
            "controlnet": "controlnet",
        }
        inventory: list[tuple[int, str, str]] = []
        for model in self._models():
            folder = type_to_folder.get(model.model_type)
            if folder:
                grouped[folder].add(str(Path(model.file_path).resolve().parent))
                inventory.append((model.id, model.sha256, model.file_path))
        config_lines = ["fisalimage:", '  base_path: "."']
        for folder, directories in grouped.items():
            config_lines.append(f"  {folder}: |")
            for directory in sorted(directories, key=str.casefold):
                config_lines.append(f"    {directory.replace(chr(92), '/')}")
        config = self._data_root() / "runtime" / "comfyui" / "model-paths.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(config_lines) + "\n"
        if not config.exists() or config.read_text("utf-8") != text:
            temporary = config.with_suffix(".yaml.tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, config)
        self._inventory = tuple(sorted(inventory))
        return config

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            return int(listener.getsockname()[1])

    def _open_progress_socket(self, client_id: str) -> tuple[socket.socket, bytearray] | None:
        if not self._base_url:
            return None
        port = int(self._base_url.rsplit(":", 1)[1])
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection.settimeout(3)
        try:
            connection.connect(("127.0.0.1", port))
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            path = "/ws?clientId=" + urllib.parse.quote(client_id)
            request = (
                f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            connection.sendall(request.encode("ascii"))
            received = bytearray()
            while b"\r\n\r\n" not in received:
                received.extend(connection.recv(4096))
                if len(received) > 16_384:
                    raise OSError("ComfyUI WebSocket handshake was too large.")
            header, _, remaining = received.partition(b"\r\n\r\n")
            if not header.split(b"\r\n", 1)[0].endswith(b"101 Switching Protocols"):
                raise OSError("ComfyUI did not accept the local progress connection.")
            accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
            )
            if b"sec-websocket-accept: " + accept.lower() not in header.lower():
                raise OSError("ComfyUI returned an invalid WebSocket handshake.")
            connection.setblocking(False)
            return connection, bytearray(remaining)
        except (OSError, TimeoutError):
            connection.close()
            logger.info("ComfyUI live progress connection is unavailable; polling generation status.")
            return None

    @staticmethod
    def _read_progress_events(
        connection: socket.socket,
        buffer: bytearray,
        timeout: float,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        readable, _, _ = select.select([connection], [], [], timeout)
        if readable:
            try:
                buffer.extend(connection.recv(65_536))
            except BlockingIOError:
                pass
        while len(buffer) >= 2:
            opcode = buffer[0] & 0x0F
            masked = bool(buffer[1] & 0x80)
            length = buffer[1] & 0x7F
            offset = 2
            if length == 126:
                if len(buffer) < 4:
                    break
                length = struct.unpack(">H", buffer[2:4])[0]
                offset = 4
            elif length == 127:
                if len(buffer) < 10:
                    break
                length = struct.unpack(">Q", buffer[2:10])[0]
                offset = 10
            if masked:
                if len(buffer) < offset + 4:
                    break
                mask = buffer[offset : offset + 4]
                offset += 4
            else:
                mask = b""
            if length > 16 * 1024 * 1024:
                raise InferenceUnavailableError("ComfyUI sent an oversized progress frame.")
            if len(buffer) < offset + length:
                break
            payload = bytes(buffer[offset : offset + length])
            del buffer[: offset + length]
            if masked:
                payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
            if opcode == 1:
                try:
                    event = json.loads(payload)
                    if isinstance(event, dict):
                        events.append(event)
                except json.JSONDecodeError:
                    continue
        return events

    def _api(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30) -> Any:
        if not self._base_url:
            raise InferenceUnavailableError("ComfyUI is not running.")
        payload = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}{path}",
            data=payload,
            method=method,
            headers={"Content-Type": "application/json"} if payload is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace").strip()
            raise InferenceUnavailableError(
                f"ComfyUI API returned HTTP {error.code}: {detail or error.reason}"
            ) from error
        except (OSError, urllib.error.URLError, TimeoutError) as error:
            raise InferenceUnavailableError(f"ComfyUI local API request failed: {error}") from error
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError as error:
            raise InferenceUnavailableError("ComfyUI returned an invalid API response.") from error

    def _ensure_started(self) -> None:
        if os.name != "nt":
            raise InferenceUnavailableError("The managed ComfyUI portable runtime currently supports Windows only.")
        root = self._find_runtime()
        previous_inventory = self._inventory
        config = self._model_config()
        if self._root == root and self._process and self._process.poll() is None:
            if previous_inventory is not None and previous_inventory != self._inventory:
                self._stop_process()
            else:
                try:
                    self._api("GET", "/system_stats", timeout=3)
                    return
                except InferenceUnavailableError:
                    self._stop_process()
        python = root / "python_embeded" / "python.exe"
        main = root / "ComfyUI" / "main.py"
        port = self._free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        log_directory = self.manager.app_data_dir / "logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        log = (log_directory / "comfyui-engine.log").open("ab")
        command = [
            str(python), "-s", str(main), "--windows-standalone-build",
            "--listen", "127.0.0.1", "--port", str(port),
            "--extra-model-paths-config", str(config),
            "--disable-auto-launch",
        ]
        logger.info("Starting local ComfyUI engine at 127.0.0.1:%d", port)
        try:
            self._process = subprocess.Popen(
                command,
                cwd=root / "ComfyUI",
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            log.close()
            self._base_url = None
            raise InferenceUnavailableError(f"Could not start ComfyUI runtime: {error}") from error
        log.close()
        self._root = root
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise InferenceUnavailableError(
                    "ComfyUI stopped during startup. See the local comfyui-engine.log for details."
                )
            try:
                self._api("GET", "/system_stats", timeout=2)
                return
            except InferenceUnavailableError:
                time.sleep(0.5)
        self._stop_process()
        raise InferenceUnavailableError(
            "ComfyUI did not become ready within 3 minutes. Check comfyui-engine.log."
        )

    def load_model(self, model: ModelRecord) -> None:
        if model.model_type != "checkpoint" or model.architecture not in {
            "Stable Diffusion 1.5", "Stable Diffusion XL"
        }:
            raise InferenceUnavailableError("ComfyUI currently supports registered SD 1.5 and SDXL checkpoints only.")
        if model.architecture_source not in {"inferred", "user_confirmed"}:
            raise InferenceUnavailableError("Confirm this checkpoint architecture in Model Library first.")
        with self._lock:
            self._ensure_started()
            object_info = self._api("GET", "/object_info/CheckpointLoaderSimple")
            choices = object_info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
            if model.filename not in choices:
                raise InferenceUnavailableError(
                    f"ComfyUI could not find checkpoint '{model.filename}' in the shared model paths. Restart the backend after importing a model."
                )

    @staticmethod
    def _sampler(name: str) -> str:
        return {
            "DPM++ 2M": "dpmpp_2m",
            "Euler": "euler",
            "Euler A": "euler_ancestral",
            "DDIM": "ddim",
        }.get(name, "dpmpp_2m")

    @staticmethod
    def _node(node_type: str, inputs: dict[str, Any]) -> dict[str, Any]:
        return {"class_type": node_type, "inputs": inputs}

    def _workflow(
        self,
        model: ModelRecord,
        request: GenerationRequest,
        loras: Sequence[tuple[ModelRecord, float]],
        vae: ModelRecord | None,
        input_image: dict[str, Any] | None,
        input_mask: dict[str, Any] | None,
        denoising_strength: float,
    ) -> tuple[dict[str, Any], list[Path]]:
        nodes: dict[str, Any] = {
            "1": self._node("CheckpointLoaderSimple", {"ckpt_name": model.filename}),
            "2": self._node("CLIPTextEncode", {"text": request.prompt, "clip": ["1", 1]}),
            "3": self._node("CLIPTextEncode", {"text": request.negative_prompt, "clip": ["1", 1]}),
        }
        model_link: Any = ["1", 0]
        clip_link: Any = ["1", 1]
        for index, (lora_model, weight) in enumerate(loras, start=10):
            node_id = str(index)
            nodes[node_id] = self._node("LoraLoader", {
                "model": model_link, "clip": clip_link,
                "lora_name": lora_model.filename,
                "strength_model": weight, "strength_clip": weight,
            })
            model_link, clip_link = [node_id, 0], [node_id, 1]
        nodes["2"]["inputs"]["clip"] = clip_link
        nodes["3"]["inputs"]["clip"] = clip_link
        vae_link: Any = ["1", 2]
        if vae is not None:
            nodes["4"] = self._node("VAELoader", {"vae_name": vae.filename})
            vae_link = ["4", 0]

        cleanup_paths: list[Path] = []
        if input_image is not None:
            input_dir = self._root / "ComfyUI" / "input"  # type: ignore[operator]
            input_dir.mkdir(parents=True, exist_ok=True)
            staged = input_dir / f"fisalimage-{uuid4().hex}.png"
            with Image.open(input_image["path"]) as image:
                ImageOps.fit(
                    image.convert("RGB"),
                    (request.width, request.height),
                    method=Image.Resampling.LANCZOS,
                ).save(staged, format="PNG")
            cleanup_paths.append(staged)
            nodes["5"] = self._node("LoadImage", {"image": staged.name})
            if request.generation_mode == "inpaint":
                if input_mask is None:
                    raise InferenceUnavailableError("The inpainting mask is missing.")
                staged_mask = input_dir / f"fisalimage-mask-{uuid4().hex}.png"
                with Image.open(input_mask["path"]) as mask:
                    mask_l = ImageOps.fit(
                        mask.convert("L"),
                        (request.width, request.height),
                        method=Image.Resampling.NEAREST,
                    )
                    # ComfyUI's LoadImage node exposes an inverted alpha
                    # channel as its MASK output. Encode the painted white
                    # area as transparent alpha so white means "inpaint".
                    alpha = ImageOps.invert(mask_l)
                    rgba_mask = Image.new("RGBA", mask_l.size, (255, 255, 255, 255))
                    rgba_mask.putalpha(alpha)
                    rgba_mask.save(staged_mask, format="PNG")
                    mask_l.close()
                    alpha.close()
                    rgba_mask.close()
                cleanup_paths.append(staged_mask)
                nodes["6"] = self._node("LoadImage", {"image": staged_mask.name})
                nodes["7"] = self._node("VAEEncodeForInpaint", {
                    "pixels": ["5", 0], "vae": vae_link,
                    "mask": ["6", 1], "grow_mask_by": 6,
                })
                latent_link: Any = ["7", 0]
            else:
                nodes["6"] = self._node("VAEEncode", {"pixels": ["5", 0], "vae": vae_link})
                latent_link = ["6", 0]
        else:
            nodes["5"] = self._node("EmptyLatentImage", {
                "width": request.width, "height": request.height, "batch_size": 1,
            })
            latent_link = ["5", 0]

        nodes["20"] = self._node("KSampler", {
            "model": model_link, "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": latent_link, "seed": request.seed,
            "steps": request.steps, "cfg": request.guidance_scale,
            "sampler_name": self._sampler(request.scheduler),
            "scheduler": "normal", "denoise": denoising_strength if input_image else 1.0,
        })
        nodes["21"] = self._node("VAEDecode", {"samples": ["20", 0], "vae": vae_link})
        nodes["22"] = self._node("SaveImage", {"images": ["21", 0], "filename_prefix": "Fisalimage"})
        return nodes, cleanup_paths

    def generate(
        self,
        model: ModelRecord,
        request: GenerationRequest,
        progress: ProgressCallback,
        cancel_event: Event,
        loras: Sequence[tuple[ModelRecord, float]] = (),
        vae: ModelRecord | None = None,
        embeddings: Sequence[tuple[ModelRecord, bool]] = (),
        input_image: dict[str, Any] | None = None,
        input_mask: dict[str, Any] | None = None,
        denoising_strength: float = 0.55,
    ) -> Image.Image:
        if embeddings:
            raise InferenceUnavailableError("Textual inversion is not yet supported by the ComfyUI adapter.")
        if cancel_event.is_set():
            raise GenerationCancelled("Generation was cancelled.")
        with self._lock:
            self._ensure_started()
            workflow, cleanup_paths = self._workflow(
                model, request, loras, vae, input_image, input_mask, denoising_strength
            )
            client_id = str(uuid4())
            progress_connection: socket.socket | None = None
            progress_buffer = bytearray()
            try:
                progress_socket = self._open_progress_socket(client_id)
                if progress_socket is not None:
                    progress_connection, progress_buffer = progress_socket
                prompt = self._api("POST", "/prompt", {"prompt": workflow, "client_id": client_id})
                if not isinstance(prompt, dict) or not prompt.get("prompt_id"):
                    issues = prompt.get("node_errors", prompt) if isinstance(prompt, dict) else prompt
                    raise InferenceUnavailableError(f"ComfyUI rejected the generation workflow: {issues}")
                prompt_id = str(prompt["prompt_id"])
                logger.info("ComfyUI accepted generation prompt %s", prompt_id)
                history_path = "/history/" + urllib.parse.quote(prompt_id)
                deadline = time.monotonic() + max(900, request.steps * 30)
                next_history_check = 0.0
                while time.monotonic() < deadline:
                    if cancel_event.is_set():
                        try:
                            self._api("POST", "/interrupt", {})
                        finally:
                            raise GenerationCancelled("Generation was cancelled.")
                    if progress_connection is not None:
                        try:
                            progress_events = self._read_progress_events(
                                progress_connection, progress_buffer, 0.1
                            )
                        except OSError:
                            progress_connection.close()
                            progress_connection = None
                            logger.info(
                                "ComfyUI progress socket closed; continuing to poll generation status."
                            )
                            progress_events = []
                        for event in progress_events:
                            if event.get("type") != "progress":
                                continue
                            data = event.get("data", {})
                            if data.get("prompt_id") not in {None, prompt_id}:
                                continue
                            current = max(0, min(request.steps, int(data.get("value", 0))))
                            total = max(1, int(data.get("max", request.steps)))
                            progress(min(current, request.steps), min(total, request.steps))
                    history = None
                    if time.monotonic() >= next_history_check:
                        history = self._api("GET", history_path)
                        next_history_check = time.monotonic() + 0.5
                    record = history.get(prompt_id) if isinstance(history, dict) else None
                    if record and record.get("status", {}).get("completed"):
                        outputs = record.get("outputs", {})
                        images = [
                            image
                            for node_output in outputs.values()
                            for image in node_output.get("images", [])
                        ]
                        if not images:
                            raise InferenceUnavailableError("ComfyUI finished without returning an image.")
                        image_info = images[0]
                        query = urllib.parse.urlencode({
                            "filename": image_info["filename"],
                            "subfolder": image_info.get("subfolder", ""),
                            "type": image_info.get("type", "output"),
                        })
                        image_request = urllib.request.Request(f"{self._base_url}/view?{query}")
                        with urllib.request.urlopen(image_request, timeout=60) as response:
                            from io import BytesIO
                            image = Image.open(BytesIO(response.read())).convert("RGB")
                        if image.size != (request.width, request.height):
                            image.close()
                            raise InferenceUnavailableError(
                                "ComfyUI returned an image with an unexpected resolution."
                            )
                        progress(request.steps, request.steps)
                        return image
                    else:
                        time.sleep(0.1)
                raise InferenceUnavailableError("ComfyUI generation timed out. Check the ComfyUI engine log.")
            finally:
                if progress_connection is not None:
                    progress_connection.close()
                for path in cleanup_paths:
                    path.unlink(missing_ok=True)

    def _stop_process(self) -> None:
        process, self._process = self._process, None
        self._base_url = None
        self._root = None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def unload_model(self) -> None:
        with self._lock:
            if self._process and self._process.poll() is None:
                try:
                    self._api("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=10)
                except InferenceUnavailableError:
                    logger.warning("ComfyUI did not acknowledge model unload.")

    def shutdown(self) -> None:
        with self._lock:
            self._stop_process()
