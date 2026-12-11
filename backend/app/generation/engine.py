import gc
import importlib
import logging
import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Event, Lock
from typing import Any, Protocol

from PIL import Image, ImageOps

from app.api.schemas.generation import GenerationRequest, SchedulerName
from app.models.manager import ModelRecord

logger = logging.getLogger(__name__)

CONFIG_REPOSITORY = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONFIG_FILE_PATTERNS = [
    "model_index.json",
    "*.json",
    "*.txt",
    "*.model",
    "**/*.json",
    "**/*.txt",
    "**/*.model",
]


class GenerationCancelled(Exception):
    pass


class InferenceOutOfMemoryError(Exception):
    pass


class InferenceUnavailableError(Exception):
    pass


class ProgressCallback(Protocol):
    def __call__(self, step: int, total_steps: int) -> None: ...


def _get_preview_callback(
    progress: ProgressCallback,
) -> Callable[[int, Image.Image], None] | None:
    candidate = getattr(progress, "on_preview", None)
    if not callable(candidate):
        return None

    def publish_preview(step: int, preview: Image.Image) -> None:
        candidate(step, preview)

    return publish_preview


def _decode_latent_preview(pipeline: Any, latents: Any, torch: Any) -> Image.Image:
    vae = pipeline.vae
    vae_dtype = vae.dtype
    force_upcast = bool(getattr(vae.config, "force_upcast", False))
    needs_upcast = force_upcast and vae_dtype == torch.float16

    if needs_upcast:
        upcast = getattr(pipeline, "upcast_vae", None)
        if not callable(upcast):
            raise RuntimeError("The VAE requires upcasting but the pipeline cannot upcast it.")
        upcast()

    try:
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))
        preview_latents = latents.detach() / scaling_factor
        if needs_upcast:
            post_quant_conv = getattr(vae, "post_quant_conv", None)
            if post_quant_conv is not None:
                preview_latents = preview_latents.to(
                    dtype=next(post_quant_conv.parameters()).dtype
                )
        decoded = vae.decode(preview_latents, return_dict=False)[0]
        preview = pipeline.image_processor.postprocess(
            decoded,
            output_type="pil",
        )[0].convert("RGB")
        preview.thumbnail((512, 512), Image.Resampling.LANCZOS)
        del decoded, preview_latents
        return preview
    finally:
        if needs_upcast:
            vae.to(dtype=vae_dtype)


class InferenceEngine(Protocol):
    def system_info(self) -> dict[str, Any]: ...
    def vae_runtime(self) -> dict[str, Any]: ...

    def load_model(self, model: ModelRecord) -> None: ...

    def unload_model(self) -> None: ...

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
    ) -> Image.Image: ...


class StableDiffusion15Engine:
    def __init__(self) -> None:
        self._lock = Lock()
        self._pipeline: Any | None = None
        self._pipeline_model_path: Path | None = None
        self._active_lora_adapters: list[str] = []
        self._checkpoint_vae: Any | None = None
        self._active_vae_path: Path | None = None
        self._active_vae_model_id: int | None = None
        self._active_vae_filename: str | None = None
        self._active_embedding_ids: list[int] = []
        self._i2i_pipeline: Any | None = None
        self._i2i_pipeline_model_path: Path | None = None
        self._i2i_pipeline_kind: str | None = None

    @staticmethod
    def _system_gpu_info() -> dict[str, int | None]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            logger.info("System-wide NVIDIA GPU metrics are unavailable: %s", error)
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        if result.returncode != 0:
            logger.info("nvidia-smi did not provide system-wide GPU metrics.")
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        try:
            used_mib, total_mib, utilization = (
                int(value.strip()) for value in result.stdout.splitlines()[0].split(",")
            )
        except (IndexError, ValueError):
            logger.warning("nvidia-smi returned an unrecognized GPU metrics response.")
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        return {
            "system_gpu_used_vram_bytes": used_mib * 1024**2,
            "system_gpu_total_vram_bytes": total_mib * 1024**2,
            "gpu_utilization_percent": utilization,
        }

    @staticmethod
    def _empty_gpu_metrics() -> dict[str, int | None]:
        return {
            "torch_allocated_vram_bytes": None,
            "torch_reserved_vram_bytes": None,
            "system_gpu_used_vram_bytes": None,
            "system_gpu_total_vram_bytes": None,
            "gpu_utilization_percent": None,
        }

    @staticmethod
    def _torch() -> Any:
        try:
            return importlib.import_module("torch")
        except (ImportError, OSError) as error:
            raise InferenceUnavailableError(
                "PyTorch could not be loaded. Install the Windows CUDA build "
                "using the setup command in README.md."
            ) from error

    def system_info(self) -> dict[str, Any]:
        try:
            torch = self._torch()
        except InferenceUnavailableError as error:
            return {
                "torch_available": False,
                "cuda_available": False,
                "device_name": None,
                "total_vram_bytes": None,
                "free_vram_bytes": None,
                **self._empty_gpu_metrics(),
                "runtime_error": str(error),
                "optimization": "Unavailable",
            }

        try:
            if not torch.cuda.is_available():
                return {
                    "torch_available": True,
                    "cuda_available": False,
                    "device_name": None,
                    "total_vram_bytes": None,
                    "free_vram_bytes": None,
                    **self._empty_gpu_metrics(),
                    "runtime_error": "CUDA is not available in this PyTorch environment.",
                    "optimization": "Unavailable",
                }

            properties = torch.cuda.get_device_properties(0)
            free_memory, total_memory = torch.cuda.mem_get_info(0)
            return {
                "torch_available": True,
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "total_vram_bytes": int(
                    getattr(properties, "total_memory", total_memory)
                ),
                "free_vram_bytes": int(free_memory),
                "torch_allocated_vram_bytes": int(torch.cuda.memory_allocated(0)),
                "torch_reserved_vram_bytes": int(torch.cuda.memory_reserved(0)),
                **self._system_gpu_info(),
                "runtime_error": None,
                "optimization": (
                    "FP16, Accelerate model CPU offload, PyTorch SDPA when "
                    "supported, and VAE slicing"
                ),
            }
        except (RuntimeError, OSError) as error:
            logger.exception("Could not inspect CUDA device status")
            return {
                "torch_available": True,
                "cuda_available": False,
                "device_name": None,
                "total_vram_bytes": None,
                "free_vram_bytes": None,
                **self._empty_gpu_metrics(),
                "runtime_error": f"Could not inspect the CUDA device: {error}",
                "optimization": "Unavailable",
            }

    @staticmethod
    def _configuration_directory() -> Path:
        configured_path = os.environ.get("FISALIA_SD15_CONFIG_DIR")
        if configured_path:
            directory = Path(configured_path)
            if not directory.is_dir():
                raise InferenceUnavailableError(
                    "FISALIA_SD15_CONFIG_DIR does not point to a local "
                    "Diffusers-compatible SD 1.5 configuration directory."
                )
            return directory

        try:
            hub = importlib.import_module("huggingface_hub")
            hub_errors = importlib.import_module("huggingface_hub.errors")
        except ImportError as error:
            raise InferenceUnavailableError(
                "Hugging Face Hub is unavailable; reinstall the inference dependencies."
            ) from error

        try:
            app_data_path = Path(
                os.environ.get(
                    "FISALIA_APP_DATA_DIR",
                    Path.home() / "AppData" / "Local" / "Fisalia" / "ImageStudio",
                )
            )
            return Path(
                hub.snapshot_download(
                    repo_id=CONFIG_REPOSITORY,
                    cache_dir=app_data_path / "huggingface",
                    allow_patterns=CONFIG_FILE_PATTERNS,
                    local_files_only=True,
                )
            )
        except (
            OSError,
            RuntimeError,
            hub_errors.LocalEntryNotFoundError,
        ) as error:
            raise InferenceUnavailableError(
                "Local SD 1.5 pipeline configuration/tokenizer files are missing. "
                "Accept the SD 1.5 support-file download prompt in Fisalimage, or set "
                "FISALIA_SD15_CONFIG_DIR to a local Diffusers SD 1.5 configuration directory."
            ) from error

    def _load_pipeline(self, model_path: Path) -> Any:
        torch = self._torch()
        try:
            diffusers = importlib.import_module("diffusers")
        except (ImportError, OSError) as error:
            raise InferenceUnavailableError(
                "Diffusers could not be loaded. Install the inference dependencies "
                "listed in backend/requirements.txt."
            ) from error

        if not torch.cuda.is_available():
            raise InferenceUnavailableError(
                "CUDA is required for Stable Diffusion 1.5 generation."
            )

        config_directory = self._configuration_directory()
        try:
            pipeline = diffusers.StableDiffusionPipeline.from_single_file(
                str(model_path),
                config=str(config_directory),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            pipeline.vae.enable_slicing()
            pipeline.enable_model_cpu_offload()
            pipeline.set_progress_bar_config(disable=True)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "Could not load this checkpoint as a local Stable Diffusion 1.5 "
                f"pipeline: {error}"
            ) from error

    def _load_img2img_pipeline(self, model_path: Path) -> Any:
        torch = self._torch()
        diffusers = importlib.import_module("diffusers")
        if not torch.cuda.is_available():
            raise InferenceUnavailableError(
                "CUDA is required for Stable Diffusion 1.5 image-to-image generation."
            )
        config_directory = self._configuration_directory()
        try:
            pipeline = diffusers.StableDiffusionImg2ImgPipeline.from_single_file(
                str(model_path),
                config=str(config_directory),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            pipeline.vae.enable_slicing()
            pipeline.enable_model_cpu_offload()
            pipeline.set_progress_bar_config(disable=True)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "Could not load this checkpoint as a local Stable Diffusion 1.5 "
                f"image-to-image pipeline: {error}"
            ) from error

    def _load_inpaint_pipeline(self, model_path: Path) -> Any:
        torch = self._torch()
        diffusers = importlib.import_module("diffusers")
        if not torch.cuda.is_available():
            raise InferenceUnavailableError("CUDA is required for inpainting.")
        try:
            pipeline = diffusers.StableDiffusionInpaintPipeline.from_single_file(
                str(model_path), config=str(self._configuration_directory()),
                torch_dtype=torch.float16, use_safetensors=True, local_files_only=True,
            )
            pipeline.vae.enable_slicing()
            pipeline.enable_model_cpu_offload()
            pipeline.set_progress_bar_config(disable=True)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "This checkpoint cannot be used for SD 1.5 inpainting. Choose a dedicated "
                "Stable Diffusion 1.5 inpainting checkpoint (with a 9-channel inpainting UNet). "
                f"Details: {error}"
            ) from error

    def _get_inpaint_pipeline(self, model_path: Path) -> Any:
        if self._i2i_pipeline is not None and self._i2i_pipeline_model_path == model_path and self._i2i_pipeline_kind == "inpaint":
            return self._i2i_pipeline
        self._pipeline = None
        self._pipeline_model_path = None
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_embedding_ids = []
        self._active_lora_adapters.clear()
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        self._i2i_pipeline = self._load_inpaint_pipeline(model_path)
        self._i2i_pipeline_model_path = model_path
        self._i2i_pipeline_kind = "inpaint"
        return self._i2i_pipeline

    def _get_i2i_pipeline(self, model_path: Path) -> Any:
        if (
            self._i2i_pipeline is not None
            and self._i2i_pipeline_model_path == model_path
            and self._i2i_pipeline_kind == "img2img"
        ):
            return self._i2i_pipeline
        # Text-to-image and image-to-image pipelines maintain separate VAE
        # instances. Keep one alive at a time because VAE/LoRA state is shared.
        self._pipeline = None
        self._pipeline_model_path = None
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_embedding_ids = []
        self._active_lora_adapters.clear()
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._i2i_pipeline = self._load_img2img_pipeline(model_path)
        self._i2i_pipeline_model_path = model_path
        self._i2i_pipeline_kind = "img2img"
        return self._i2i_pipeline

    def _get_pipeline(self, model_path: Path) -> Any:
        if self._pipeline is not None and self._pipeline_model_path == model_path:
            return self._pipeline

        self._pipeline = None
        self._pipeline_model_path = None
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_embedding_ids = []
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._pipeline = self._load_pipeline(model_path)
        self._pipeline_model_path = model_path
        return self._pipeline

    def load_model(self, model: ModelRecord) -> None:
        with self._lock:
            self._get_pipeline(Path(model.file_path))

    def unload_model(self) -> None:
        with self._lock:
            self._pipeline = None
            self._pipeline_model_path = None
            self._i2i_pipeline = None
            self._i2i_pipeline_model_path = None
            self._i2i_pipeline_kind = None
            self._checkpoint_vae = None
            self._active_vae_path = None
            self._active_vae_model_id = None
            self._active_vae_filename = None
            gc.collect()
            try:
                torch = self._torch()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except InferenceUnavailableError:
                raise
            except (RuntimeError, OSError):
                logger.exception("Could not clear CUDA cache while unloading the model")

    def vae_runtime(self) -> dict[str, Any]:
        if self._active_vae_path is None:
            return {
                "vae_status": "automatic",
                "vae_model_id": None,
                "vae_filename": None,
            }
        return {
            "vae_status": "loaded",
            "vae_model_id": getattr(self, "_active_vae_model_id", None),
            "vae_filename": getattr(self, "_active_vae_filename", None),
        }

    @staticmethod
    def _set_scheduler(pipeline: Any, scheduler: SchedulerName) -> None:
        diffusers = importlib.import_module("diffusers")
        scheduler_types = {
            "DPM++ 2M": diffusers.DPMSolverMultistepScheduler,
            "Euler": diffusers.EulerDiscreteScheduler,
            "Euler A": diffusers.EulerAncestralDiscreteScheduler,
            "DDIM": diffusers.DDIMScheduler,
        }
        pipeline.scheduler = scheduler_types[scheduler].from_config(
            pipeline.scheduler.config
        )

    def _apply_vae(self, pipeline: Any, vae: ModelRecord | None) -> None:
        torch = self._torch()
        if vae is None:
            if self._checkpoint_vae is not None:
                pipeline.vae = self._checkpoint_vae
            pipeline.vae.enable_slicing()
            self._active_vae_path = None
            self._active_vae_model_id = None
            self._active_vae_filename = None
            return

        vae_path = Path(vae.file_path)
        if not vae_path.is_file():
            raise InferenceUnavailableError(
                f"The selected VAE '{vae.filename}' is missing."
            )
        if self._active_vae_path == vae_path:
            pipeline.vae.enable_slicing()
            return
        try:
            diffusers = importlib.import_module("diffusers")
            candidate = diffusers.AutoencoderKL.from_single_file(
                str(vae_path),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            candidate.enable_slicing()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                f"Could not load requested VAE '{vae.filename}': {error}"
            ) from error
        pipeline.vae = candidate
        pipeline.vae.enable_slicing()
        self._active_vae_path = vae_path
        self._active_vae_model_id = vae.id
        self._active_vae_filename = vae.filename

    def _apply_embeddings(
        self,
        pipeline: Any,
        embeddings: Sequence[tuple[ModelRecord, bool]],
    ) -> None:
        active_ids = [
            embedding.id
            for embedding, enabled in embeddings
            if enabled
        ]
        if set(active_ids) == set(self._active_embedding_ids):
            return
        try:
            pipeline.unload_textual_inversion()
        except Exception as error:
            raise InferenceUnavailableError(
                "Could not unload the previous textual inversion state."
            ) from error
        self._active_embedding_ids = []

        loaded_ids: list[int] = []
        try:
            for embedding, enabled in embeddings:
                if not enabled:
                    continue
                embedding_path = Path(embedding.file_path)
                if not embedding_path.is_file():
                    raise InferenceUnavailableError(
                        f"The selected embedding '{embedding.filename}' is missing."
                    )
                if not embedding.trigger_tokens:
                    raise InferenceUnavailableError(
                        f"Embedding '{embedding.filename}' has no verified trigger token "
                        "and cannot be loaded safely."
                    )
                token = embedding.trigger_tokens[0]
                if not token or token.isspace():
                    raise InferenceUnavailableError(
                        f"Embedding '{embedding.filename}' has an invalid trigger token."
                    )
                pipeline.load_textual_inversion(
                    str(embedding_path),
                    token=token,
                )
                loaded_ids.append(embedding.id)
        except InferenceUnavailableError:
            try:
                pipeline.unload_textual_inversion()
            except Exception:
                pass
            self._active_embedding_ids = []
            raise
        except Exception as error:
            try:
                pipeline.unload_textual_inversion()
            except Exception:
                pass
            self._active_embedding_ids = []
            raise InferenceUnavailableError(
                "Could not load requested textual inversion embeddings: "
                f"{type(error).__name__}"
            ) from error
        self._active_embedding_ids = loaded_ids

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
        with self._lock:
            if cancel_event.is_set():
                raise GenerationCancelled("Generation was cancelled.")

            torch = self._torch()
            pipeline: Any | None = None
            try:
                if request.generation_mode == "inpaint":
                    pipeline = self._get_inpaint_pipeline(Path(model.file_path))
                elif request.generation_mode == "img2img":
                    pipeline = self._get_i2i_pipeline(Path(model.file_path))
                else:
                    pipeline = self._get_pipeline(Path(model.file_path))
                if pipeline is None:
                    raise InferenceUnavailableError("The inference pipeline could not be initialized.")
                self._apply_vae(pipeline, vae)
                self._apply_embeddings(pipeline, embeddings)
                if self._active_lora_adapters:
                    pipeline.unload_lora_weights()
                    self._active_lora_adapters.clear()
                adapter_names: list[str] = []
                adapter_weights: list[float] = []
                for lora_model, weight in loras:
                    adapter_name = f"fisalia_lora_{lora_model.id}"
                    try:
                        pipeline.load_lora_weights(
                            lora_model.file_path,
                            adapter_name=adapter_name,
                        )
                    except RuntimeError as error:
                        if "out of memory" in str(error).casefold():
                            raise
                        raise InferenceUnavailableError(
                            f"Could not load requested LoRA "
                            f"'{lora_model.filename}': {error}"
                        ) from error
                    except Exception as error:
                        raise InferenceUnavailableError(
                            f"Could not load requested LoRA "
                            f"'{lora_model.filename}': {error}"
                        ) from error
                    self._active_lora_adapters.append(adapter_name)
                    adapter_names.append(adapter_name)
                    adapter_weights.append(weight)
                if adapter_names:
                    try:
                        pipeline.set_adapters(
                            adapter_names,
                            adapter_weights=adapter_weights,
                        )
                    except RuntimeError as error:
                        if "out of memory" in str(error).casefold():
                            raise
                        filenames = ", ".join(
                            lora_model.filename for lora_model, _weight in loras
                        )
                        raise InferenceUnavailableError(
                            f"Could not apply the requested LoRAs ({filenames}): "
                            f"{error}"
                        ) from error
                    except Exception as error:
                        filenames = ", ".join(
                            lora_model.filename for lora_model, _weight in loras
                        )
                        raise InferenceUnavailableError(
                            f"Could not apply the requested LoRAs ({filenames}): "
                            f"{error}"
                        ) from error
                self._set_scheduler(pipeline, request.scheduler)
                if max(request.width, request.height) >= 768:
                    pipeline.vae.enable_tiling()

                generator = torch.Generator(device="cuda").manual_seed(request.seed)
                preview_interval = max(1, (request.steps + 5) // 6)
                preview_enabled = True
                preview_callback = _get_preview_callback(progress)

                def on_step_end(
                    _pipeline: Any,
                    step_index: int,
                    _timestep: Any,
                    callback_kwargs: dict[str, Any],
                ) -> dict[str, Any]:
                    nonlocal preview_enabled
                    if cancel_event.is_set():
                        raise GenerationCancelled("Generation was cancelled.")
                    step = step_index + 1
                    preview = None
                    if preview_callback is not None and preview_enabled and (
                        step == 1
                        or step % preview_interval == 0
                        or step == request.steps
                    ):
                        try:
                            preview = _decode_latent_preview(
                                _pipeline,
                                callback_kwargs["latents"],
                                torch,
                            )
                        except Exception as error:
                            preview_enabled = False
                            if "out of memory" in str(error).casefold():
                                torch.cuda.empty_cache()
                            logger.warning(
                                "Live generation preview is unavailable for this job: %s",
                                error,
                            )
                    if preview is not None:
                        try:
                            if preview_callback is not None:
                                preview_callback(step, preview)
                        except Exception as error:
                            logger.warning("Could not publish live generation preview: %s", error)
                        finally:
                            preview.close()
                    progress(step, request.steps)
                    return callback_kwargs

                with torch.inference_mode():
                    if input_image is not None:
                        with Image.open(input_image["path"]) as source_image:
                            initial_image = ImageOps.fit(
                                source_image.convert("RGB"),
                                (request.width, request.height),
                                method=Image.Resampling.LANCZOS,
                            )
                        if request.generation_mode == "inpaint":
                            if input_mask is None:
                                raise InferenceUnavailableError("The inpainting mask is missing.")
                            with Image.open(input_mask["path"]) as source_mask:
                                mask_image = ImageOps.fit(
                                    source_mask.convert("L"),
                                    (request.width, request.height),
                                    method=Image.Resampling.NEAREST,
                                )
                            result = pipeline(
                                prompt=request.prompt, negative_prompt=request.negative_prompt,
                                image=initial_image, mask_image=mask_image,
                                width=request.width, height=request.height,
                                strength=denoising_strength, num_inference_steps=request.steps,
                                guidance_scale=request.guidance_scale, generator=generator,
                                callback_on_step_end=on_step_end,
                            )
                        else:
                            result = pipeline(
                                prompt=request.prompt,
                                negative_prompt=request.negative_prompt,
                                image=initial_image,
                                strength=denoising_strength,
                                num_inference_steps=request.steps,
                                guidance_scale=request.guidance_scale,
                                generator=generator,
                                callback_on_step_end=on_step_end,
                            )
                    else:
                        result = pipeline(
                            prompt=request.prompt,
                            negative_prompt=request.negative_prompt,
                            width=request.width,
                            height=request.height,
                            num_inference_steps=request.steps,
                            guidance_scale=request.guidance_scale,
                            generator=generator,
                            callback_on_step_end=on_step_end,
                        )
                if cancel_event.is_set():
                    raise GenerationCancelled("Generation was cancelled.")
                if not result.images:
                    raise RuntimeError(
                        "Diffusers completed without returning an image."
                    )
                return result.images[0].convert("RGB")
            except RuntimeError as error:
                if "out of memory" in str(error).casefold():
                    torch.cuda.empty_cache()
                    raise InferenceOutOfMemoryError(
                        "CUDA ran out of memory. Try a smaller resolution or fewer "
                        "steps, or close other GPU applications."
                    ) from error
                raise
            finally:
                if pipeline is not None and hasattr(pipeline, "unload_textual_inversion") and self._active_embedding_ids:
                    try:
                        pipeline.unload_textual_inversion()
                        self._active_embedding_ids = []
                    except Exception as error:
                        self._pipeline = None
                        self._pipeline_model_path = None
                        self._active_embedding_ids = []
                        gc.collect()
                        raise InferenceUnavailableError(
                            "Could not unload textual inversion embeddings after generation."
                        ) from error
                if pipeline is not None:
                    try:
                        self._apply_vae(pipeline, None)
                    except Exception as error:
                        self._pipeline = None
                        self._pipeline_model_path = None
                        self._checkpoint_vae = None
                        self._active_vae_path = None
                        gc.collect()
                        raise InferenceUnavailableError(
                            "Could not restore the checkpoint VAE after generation."
                        ) from error
                if pipeline is not None and self._active_lora_adapters:
                    try:
                        pipeline.unload_lora_weights()
                    except Exception as error:
                        self._pipeline = None
                        self._pipeline_model_path = None
                        self._active_lora_adapters.clear()
                        gc.collect()
                        raise InferenceUnavailableError(
                            "Could not unload LoRA adapters after generation; "
                            "the inference pipeline was discarded."
                        ) from error
                    self._active_lora_adapters.clear()


class ArchitectureInferenceEngine:
    def __init__(self, model_manager: Any | None = None) -> None:
        self.sd15 = StableDiffusion15Engine()
        self.sdxl = StableDiffusionXLEngine()
        self.comfyui = None
        self.model_manager = model_manager
        self._active_architecture: str | None = None
        self._active_engine = "diffusers"

    def _selected_engine(self, model: ModelRecord | None = None) -> str:
        if self.model_manager is None:
            return "diffusers"
        preference = self.model_manager.get_inference_engine()
        if preference != "automatic":
            return preference
        # Automatic routing favors Diffusers for SDXL and uses the optional
        # ComfyUI runtime for SD 1.5 when it is installed.
        if model is not None and model.architecture == "Stable Diffusion 1.5":
            comfyui = self._get_comfyui_engine()
            try:
                comfyui._find_runtime()
            except InferenceUnavailableError:
                return "diffusers"
            return "comfyui"
        return "diffusers"

    def _get_comfyui_engine(self) -> Any:
        if self.model_manager is None:
            raise InferenceUnavailableError(
                "ComfyUI requires the local model manager to be initialized."
            )
        if self.comfyui is None:
            from app.generation.comfyui_engine import ComfyUIEngine

            self.comfyui = ComfyUIEngine(self.model_manager)
        return self.comfyui

    def system_info(self) -> dict[str, Any]:
        if self._active_architecture == "Stable Diffusion XL":
            return self.sdxl.system_info()
        return self.sd15.system_info()

    def vae_runtime(self) -> dict[str, Any]:
        if self._active_architecture == "Stable Diffusion XL":
            return self.sdxl.vae_runtime()
        return self.sd15.vae_runtime()

    def load_model(self, model: ModelRecord) -> None:
        if self._selected_engine(model) == "comfyui":
            comfyui = self._get_comfyui_engine()
            self.sd15.unload_model()
            self.sdxl.unload_model()
            comfyui.load_model(model)
            self._active_architecture = model.architecture
            self._active_engine = "comfyui"
            return
        if self._active_engine == "comfyui" and self.comfyui is not None:
            self.comfyui.unload_model()
            self._active_engine = "diffusers"
        self._active_engine = "diffusers"
        if model.architecture == "Stable Diffusion XL":
            self.sd15.unload_model()
            self.sdxl.load_model(model)
            self._active_architecture = "Stable Diffusion XL"
            return
        if model.architecture == "Stable Diffusion 1.5":
            self.sdxl.unload_model()
            self.sd15.load_model(model)
            self._active_architecture = "Stable Diffusion 1.5"
            return
        raise InferenceUnavailableError(
            f"Unsupported checkpoint architecture: {model.architecture}"
        )

    def unload_model(self) -> None:
        if self.comfyui is not None:
            self.comfyui.unload_model()
        self.sd15.unload_model()
        self.sdxl.unload_model()
        self._active_architecture = None
        self._active_engine = "diffusers"

    def shutdown(self) -> None:
        if self.comfyui is not None:
            self.comfyui.shutdown()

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
        if self._selected_engine(model) == "comfyui":
            comfyui = self._get_comfyui_engine()
            if embeddings:
                logger.info(
                    "Routing generation through Diffusers because ComfyUI textual-inversion support is not configured."
                )
                comfyui.unload_model()
                self._active_engine = "diffusers"
                if model.architecture == "Stable Diffusion XL":
                    self.sdxl.load_model(model)
                    self._active_architecture = model.architecture
                    return self.sdxl.generate(
                        model, request, progress, cancel_event,
                        loras=loras, vae=vae, embeddings=embeddings,
                        input_image=input_image, input_mask=input_mask,
                        denoising_strength=denoising_strength,
                    )
                if model.architecture == "Stable Diffusion 1.5":
                    self.sd15.load_model(model)
                    self._active_architecture = model.architecture
                    return self.sd15.generate(
                        model, request, progress, cancel_event,
                        loras=loras, vae=vae, embeddings=embeddings,
                        input_image=input_image, input_mask=input_mask,
                        denoising_strength=denoising_strength,
                    )
                raise InferenceUnavailableError(
                    f"Unsupported checkpoint architecture: {model.architecture}"
                )
            self._active_architecture = model.architecture
            self._active_engine = "comfyui"
            return comfyui.generate(
                model,
                request,
                progress,
                cancel_event,
                loras=loras,
                vae=vae,
                embeddings=embeddings,
                input_image=input_image,
                input_mask=input_mask,
                denoising_strength=denoising_strength,
            )
        if model.architecture == "Stable Diffusion XL":
            self._active_engine = "diffusers"
            self._active_architecture = "Stable Diffusion XL"
            return self.sdxl.generate(
                model,
                request,
                progress,
                cancel_event,
                loras=loras,
                vae=vae,
                embeddings=embeddings,
                input_image=input_image,
                input_mask=input_mask,
                denoising_strength=denoising_strength,
            )
        if model.architecture == "Stable Diffusion 1.5":
            self._active_engine = "diffusers"
            self._active_architecture = "Stable Diffusion 1.5"
            return self.sd15.generate(
                model,
                request,
                progress,
                cancel_event,
                loras=loras,
                vae=vae,
                embeddings=embeddings,
                input_image=input_image,
                input_mask=input_mask,
                denoising_strength=denoising_strength,
            )
        raise InferenceUnavailableError(
            f"Unsupported checkpoint architecture: {model.architecture}"
        )


class StableDiffusionXLEngine:
    def __init__(self) -> None:
        self._lock = Lock()
        self._pipeline: Any | None = None
        self._pipeline_model_path: Path | None = None
        self._pipeline_memory_profile: str | None = None
        self._checkpoint_vae: Any | None = None
        self._active_vae_path: Path | None = None
        self._active_vae_model_id: int | None = None
        self._active_vae_filename: str | None = None
        self._active_lora_adapters: list[str] = []
        self._i2i_pipeline: Any | None = None
        self._i2i_pipeline_model_path: Path | None = None
        self._i2i_pipeline_kind: str | None = None

    @staticmethod
    def _torch() -> Any:
        try:
            return importlib.import_module("torch")
        except (ImportError, OSError) as error:
            raise InferenceUnavailableError(
                "PyTorch could not be loaded. Install the managed CUDA environment."
            ) from error

    @staticmethod
    def _system_gpu_info() -> dict[str, int | None]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired):
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        if result.returncode != 0:
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        try:
            used_mib, total_mib, utilization = (
                int(value.strip()) for value in result.stdout.splitlines()[0].split(",")
            )
        except (IndexError, ValueError):
            return {
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
            }
        return {
            "system_gpu_used_vram_bytes": used_mib * 1024**2,
            "system_gpu_total_vram_bytes": total_mib * 1024**2,
            "gpu_utilization_percent": utilization,
        }

    def system_info(self) -> dict[str, Any]:
        torch = self._torch()
        try:
            if not torch.cuda.is_available():
                return {
                    "torch_available": True,
                    "cuda_available": False,
                    "device_name": None,
                    "total_vram_bytes": None,
                    "free_vram_bytes": None,
                    "torch_allocated_vram_bytes": None,
                    "torch_reserved_vram_bytes": None,
                    "system_gpu_used_vram_bytes": None,
                    "system_gpu_total_vram_bytes": None,
                    "gpu_utilization_percent": None,
                    "runtime_error": "CUDA is not available in this PyTorch environment.",
                    "optimization": "Unavailable",
                }
            properties = torch.cuda.get_device_properties(0)
            free_memory, total_memory = torch.cuda.mem_get_info(0)
            return {
                "torch_available": True,
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "total_vram_bytes": int(
                    getattr(properties, "total_memory", total_memory)
                ),
                "free_vram_bytes": int(free_memory),
                "torch_allocated_vram_bytes": int(torch.cuda.memory_allocated(0)),
                "torch_reserved_vram_bytes": int(torch.cuda.memory_reserved(0)),
                **self._system_gpu_info(),
                "runtime_error": None,
                "optimization": (
                    "FP16, model CPU offload, attention slicing, VAE slicing, "
                    "and VAE tiling"
                ),
            }
        except (RuntimeError, OSError) as error:
            return {
                "torch_available": True,
                "cuda_available": False,
                "device_name": None,
                "total_vram_bytes": None,
                "free_vram_bytes": None,
                "torch_allocated_vram_bytes": None,
                "torch_reserved_vram_bytes": None,
                "system_gpu_used_vram_bytes": None,
                "system_gpu_total_vram_bytes": None,
                "gpu_utilization_percent": None,
                "runtime_error": f"Could not inspect the CUDA device: {error}",
                "optimization": "Unavailable",
            }

    def vae_runtime(self) -> dict[str, Any]:
        if self._active_vae_path is None:
            return {
                "vae_status": "automatic",
                "vae_model_id": None,
                "vae_filename": None,
            }
        return {
            "vae_status": "loaded",
            "vae_model_id": self._active_vae_model_id,
            "vae_filename": self._active_vae_filename,
        }

    def _configure_memory_profile(
        self,
        pipeline: Any,
        memory_profile: str,
    ) -> None:
        torch = self._torch()
        pipeline.vae.enable_slicing()
        pipeline.vae.enable_tiling()
        try:
            pipeline.enable_attention_slicing("auto")
        except Exception:
            logger.info("Attention slicing is unavailable for this SDXL pipeline.")
        if memory_profile == "low_vram":
            pipeline.enable_sequential_cpu_offload()
        else:
            pipeline.enable_model_cpu_offload()
        pipeline.set_progress_bar_config(disable=True)
        if hasattr(torch, "set_grad_enabled"):
            torch.set_grad_enabled(False)

    def _load_pipeline(self, model_path: Path, memory_profile: str) -> Any:
        torch = self._torch()
        diffusers = importlib.import_module("diffusers")
        if not torch.cuda.is_available():
            raise InferenceUnavailableError(
                "CUDA is required for Stable Diffusion XL generation."
            )
        try:
            pipeline = diffusers.StableDiffusionXLPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            self._configure_memory_profile(pipeline, memory_profile)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "Could not load this checkpoint as a local Stable Diffusion XL "
                f"pipeline: {error}"
            ) from error

    def _get_pipeline(
        self,
        model_path: Path,
        memory_profile: str,
    ) -> Any:
        if (
            self._pipeline is not None
            and self._pipeline_model_path == model_path
            and self._pipeline_memory_profile == memory_profile
            and self._i2i_pipeline_kind == "img2img"
        ):
            return self._pipeline
        # SDXL text-to-image and image-to-image pipelines share VAE and LoRA
        # bookkeeping. Keep only one pipeline alive so the bookkeeping always
        # refers to the pipeline currently being used and stale weights do not
        # remain resident after switching modes.
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._pipeline = None
        self._pipeline_model_path = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_lora_adapters.clear()
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._pipeline = self._load_pipeline(model_path, memory_profile)
        self._pipeline_model_path = model_path
        self._pipeline_memory_profile = memory_profile
        return self._pipeline

    def _load_i2i_pipeline(self, model_path: Path, memory_profile: str) -> Any:
        torch = self._torch()
        diffusers = importlib.import_module("diffusers")
        if not torch.cuda.is_available():
            raise InferenceUnavailableError(
                "CUDA is required for Stable Diffusion XL image-to-image generation."
            )
        try:
            pipeline = diffusers.StableDiffusionXLImg2ImgPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            self._configure_memory_profile(pipeline, memory_profile)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "Could not load this checkpoint as a local Stable Diffusion XL "
                f"image-to-image pipeline: {error}"
            ) from error

    def _load_inpaint_pipeline(self, model_path: Path, memory_profile: str) -> Any:
        torch = self._torch()
        diffusers = importlib.import_module("diffusers")
        if not torch.cuda.is_available():
            raise InferenceUnavailableError("CUDA is required for SDXL inpainting.")
        try:
            pipeline = diffusers.StableDiffusionXLInpaintPipeline.from_single_file(
                str(model_path), torch_dtype=torch.float16, use_safetensors=True,
                local_files_only=True,
            )
            self._configure_memory_profile(pipeline, memory_profile)
            self._checkpoint_vae = pipeline.vae
            return pipeline
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                "This checkpoint cannot be used for SDXL inpainting. Choose a dedicated "
                "SDXL inpainting checkpoint (with an inpainting UNet). "
                f"Details: {error}"
            ) from error

    def _get_i2i_pipeline(
        self,
        model_path: Path,
        memory_profile: str,
    ) -> Any:
        if (
            self._i2i_pipeline is not None
            and self._i2i_pipeline_model_path == model_path
            and self._pipeline_memory_profile == memory_profile
        ):
            return self._i2i_pipeline
        self._pipeline = None
        self._pipeline_model_path = None
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_lora_adapters.clear()
        self._pipeline_memory_profile = None
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._i2i_pipeline = self._load_i2i_pipeline(model_path, memory_profile)
        self._i2i_pipeline_model_path = model_path
        self._i2i_pipeline_kind = "img2img"
        self._pipeline_memory_profile = memory_profile
        return self._i2i_pipeline

    def _get_inpaint_pipeline(self, model_path: Path, memory_profile: str) -> Any:
        if (
            self._i2i_pipeline is not None
            and self._i2i_pipeline_model_path == model_path
            and self._pipeline_memory_profile == memory_profile
            and self._i2i_pipeline_kind == "inpaint"
        ):
            return self._i2i_pipeline
        self._pipeline = None
        self._pipeline_model_path = None
        self._i2i_pipeline = None
        self._i2i_pipeline_model_path = None
        self._i2i_pipeline_kind = None
        self._checkpoint_vae = None
        self._active_vae_path = None
        self._active_vae_model_id = None
        self._active_vae_filename = None
        self._active_lora_adapters.clear()
        self._pipeline_memory_profile = None
        gc.collect()
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._i2i_pipeline = self._load_inpaint_pipeline(model_path, memory_profile)
        self._i2i_pipeline_model_path = model_path
        self._i2i_pipeline_kind = "inpaint"
        self._pipeline_memory_profile = memory_profile
        return self._i2i_pipeline

    def load_model(self, model: ModelRecord) -> None:
        with self._lock:
            self._get_pipeline(Path(model.file_path), "balanced")

    def unload_model(self) -> None:
        with self._lock:
            self._pipeline = None
            self._pipeline_model_path = None
            self._i2i_pipeline = None
            self._i2i_pipeline_model_path = None
            self._i2i_pipeline_kind = None
            self._checkpoint_vae = None
            self._active_vae_path = None
            self._active_vae_model_id = None
            self._active_vae_filename = None
            self._active_lora_adapters.clear()
            self._pipeline_memory_profile = None
            gc.collect()
            torch = self._torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _apply_vae(self, pipeline: Any, vae: ModelRecord | None) -> None:
        torch = self._torch()
        if vae is None:
            if self._checkpoint_vae is not None:
                pipeline.vae = self._checkpoint_vae
            pipeline.vae.enable_slicing()
            pipeline.vae.enable_tiling()
            self._active_vae_path = None
            self._active_vae_model_id = None
            self._active_vae_filename = None
            return
        vae_path = Path(vae.file_path)
        if not vae_path.is_file():
            raise InferenceUnavailableError(
                f"The selected SDXL VAE '{vae.filename}' is missing."
            )
        if self._active_vae_path == vae_path:
            pipeline.vae.enable_slicing()
            pipeline.vae.enable_tiling()
            return
        try:
            diffusers = importlib.import_module("diffusers")
            candidate = diffusers.AutoencoderKL.from_single_file(
                str(vae_path),
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            candidate.enable_slicing()
            candidate.enable_tiling()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise InferenceUnavailableError(
                f"Could not load requested SDXL VAE '{vae.filename}': {error}"
            ) from error
        pipeline.vae = candidate
        self._active_vae_path = vae_path
        self._active_vae_model_id = vae.id
        self._active_vae_filename = vae.filename

    @staticmethod
    def _set_scheduler(pipeline: Any, scheduler: SchedulerName) -> None:
        diffusers = importlib.import_module("diffusers")
        scheduler_types = {
            "DPM++ 2M": diffusers.DPMSolverMultistepScheduler,
            "Euler": diffusers.EulerDiscreteScheduler,
            "Euler A": diffusers.EulerAncestralDiscreteScheduler,
            "DDIM": diffusers.DDIMScheduler,
        }
        pipeline.scheduler = scheduler_types[scheduler].from_config(
            pipeline.scheduler.config
        )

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
            raise InferenceUnavailableError(
                "SDXL textual inversion embeddings are not supported in this milestone."
            )
        with self._lock:
            if cancel_event.is_set():
                raise GenerationCancelled("Generation was cancelled.")
            torch = self._torch()
            pipeline: Any | None = None
            try:
                if request.generation_mode == "inpaint":
                    pipeline = self._get_inpaint_pipeline(
                        Path(model.file_path), request.memory_profile
                    )
                elif input_image is not None:
                    pipeline = self._get_i2i_pipeline(
                        Path(model.file_path),
                        request.memory_profile,
                    )
                else:
                    pipeline = self._get_pipeline(
                        Path(model.file_path),
                        request.memory_profile,
                    )
                if pipeline is None:
                    raise InferenceUnavailableError("The inference pipeline could not be initialized.")
                self._apply_vae(pipeline, vae)
                if self._active_lora_adapters:
                    pipeline.unload_lora_weights()
                    self._active_lora_adapters.clear()
                adapter_names: list[str] = []
                adapter_weights: list[float] = []
                for lora_model, weight in loras:
                    adapter_name = f"fisalia_sdxl_lora_{lora_model.id}"
                    try:
                        pipeline.load_lora_weights(
                            lora_model.file_path,
                            adapter_name=adapter_name,
                        )
                    except RuntimeError as error:
                        if "out of memory" in str(error).casefold():
                            raise
                        raise InferenceUnavailableError(
                            f"Could not load requested SDXL LoRA "
                            f"'{lora_model.filename}': {error}"
                        ) from error
                    except Exception as error:
                        raise InferenceUnavailableError(
                            f"Could not load requested SDXL LoRA "
                            f"'{lora_model.filename}': {error}"
                        ) from error
                    self._active_lora_adapters.append(adapter_name)
                    adapter_names.append(adapter_name)
                    adapter_weights.append(weight)
                if adapter_names:
                    try:
                        pipeline.set_adapters(
                            adapter_names,
                            adapter_weights=adapter_weights,
                        )
                    except Exception as error:
                        raise InferenceUnavailableError(
                            "Could not apply the requested SDXL LoRAs: "
                            f"{type(error).__name__}"
                        ) from error
                self._set_scheduler(pipeline, request.scheduler)
                generator = torch.Generator(device="cuda").manual_seed(request.seed)
                preview_interval = max(1, (request.steps + 5) // 6)
                preview_enabled = True
                preview_callback = _get_preview_callback(progress)

                def on_step_end(
                    _pipeline: Any,
                    step_index: int,
                    _timestep: Any,
                    callback_kwargs: dict[str, Any],
                ) -> dict[str, Any]:
                    nonlocal preview_enabled
                    if cancel_event.is_set():
                        raise GenerationCancelled("Generation was cancelled.")
                    step = step_index + 1
                    preview = None
                    if preview_callback is not None and preview_enabled and (
                        step == 1
                        or step % preview_interval == 0
                        or step == request.steps
                    ):
                        try:
                            preview = _decode_latent_preview(
                                _pipeline,
                                callback_kwargs["latents"],
                                torch,
                            )
                        except Exception as error:
                            preview_enabled = False
                            if "out of memory" in str(error).casefold():
                                torch.cuda.empty_cache()
                            logger.warning(
                                "Live generation preview is unavailable for this job: %s",
                                error,
                            )
                    if preview is not None:
                        try:
                            if preview_callback is not None:
                                preview_callback(step, preview)
                        except Exception as error:
                            logger.warning("Could not publish live generation preview: %s", error)
                        finally:
                            preview.close()
                    progress(step, request.steps)
                    return callback_kwargs

                with torch.inference_mode():
                    if input_image is not None:
                        with Image.open(input_image["path"]) as source_image:
                            initial_image = ImageOps.fit(
                                source_image.convert("RGB"),
                                (request.width, request.height),
                                method=Image.Resampling.LANCZOS,
                            )
                        if request.generation_mode == "inpaint":
                            if input_mask is None:
                                raise InferenceUnavailableError("The inpainting mask is missing.")
                            with Image.open(input_mask["path"]) as source_mask:
                                mask_image = ImageOps.fit(
                                    source_mask.convert("L"), (request.width, request.height),
                                    method=Image.Resampling.NEAREST,
                                )
                            result = pipeline(
                                prompt=request.prompt, negative_prompt=request.negative_prompt,
                                image=initial_image, mask_image=mask_image,
                                width=request.width,
                                height=request.height,
                                original_size=(request.height, request.width),
                                target_size=(request.height, request.width),
                                strength=denoising_strength, num_inference_steps=request.steps,
                                guidance_scale=request.guidance_scale, generator=generator,
                                callback_on_step_end=on_step_end,
                            )
                        else:
                            result = pipeline(
                                prompt=request.prompt, negative_prompt=request.negative_prompt,
                                image=initial_image, strength=denoising_strength,
                                num_inference_steps=request.steps, guidance_scale=request.guidance_scale,
                                generator=generator, callback_on_step_end=on_step_end,
                            )
                    else:
                        result = pipeline(
                            prompt=request.prompt,
                            negative_prompt=request.negative_prompt,
                            width=request.width,
                            height=request.height,
                            num_inference_steps=request.steps,
                            guidance_scale=request.guidance_scale,
                            generator=generator,
                            callback_on_step_end=on_step_end,
                        )
                if cancel_event.is_set():
                    raise GenerationCancelled("Generation was cancelled.")
                if not result.images:
                    raise RuntimeError(
                        "Diffusers completed without returning an image."
                    )
                return result.images[0].convert("RGB")
            except RuntimeError as error:
                if "out of memory" in str(error).casefold():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    raise InferenceOutOfMemoryError(
                        "CUDA ran out of memory during SDXL generation. "
                        "Try 1024 or lower resolution, reduce steps, or use "
                        "the low-VRAM memory profile."
                    ) from error
                raise
            finally:
                if pipeline is not None:
                    try:
                        self._apply_vae(pipeline, None)
                    except Exception as error:
                        self._pipeline = None
                        self._pipeline_model_path = None
                        gc.collect()
                        raise InferenceUnavailableError(
                            "Could not restore the checkpoint VAE after SDXL generation."
                        ) from error
                if pipeline is not None and self._active_lora_adapters:
                    try:
                        pipeline.unload_lora_weights()
                    except Exception as error:
                        self._pipeline = None
                        self._pipeline_model_path = None
                        gc.collect()
                        raise InferenceUnavailableError(
                            "Could not unload SDXL LoRA adapters after generation."
                        ) from error
                    self._active_lora_adapters.clear()
