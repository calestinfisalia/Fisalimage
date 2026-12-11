from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SchedulerName = Literal["DPM++ 2M", "Euler", "Euler A", "DDIM"]
ArchitectureName = Literal["Stable Diffusion 1.5", "Stable Diffusion XL"]
MemoryProfile = Literal["balanced", "low_vram"]
GenerationMode = Literal["text2img", "img2img", "inpaint"]
GenerationStatus = Literal[
    "queued",
    "loading_model",
    "running",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
]


class LoRASelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    weight: float = Field(default=0.8, ge=0.0, le=2.0)


class EmbeddingSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    enabled: bool = True


class GenerationLoRA(BaseModel):
    model_id: int
    filename: str
    weight: float
    sha256: str


class GenerationEmbedding(BaseModel):
    model_id: int
    filename: str
    sha256: str
    trigger_tokens: list[str] = Field(default_factory=list)
    enabled: bool = True


class GenerationVAE(BaseModel):
    mode: Literal["automatic", "external"]
    model_id: int | None = None
    filename: str | None = None
    sha256: str | None = None


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    prompt: str = Field(min_length=1, max_length=10_000)
    negative_prompt: str = Field(default="", max_length=10_000)
    width: int = Field(default=512, ge=256, le=1920, multiple_of=8)
    height: int = Field(default=512, ge=256, le=1920, multiple_of=8)
    steps: int = Field(default=25, ge=1, le=120)
    guidance_scale: float = Field(default=7.0, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
    batch_size: int = Field(default=1, ge=1, le=10)
    scheduler: SchedulerName = "DPM++ 2M"
    loras: list[LoRASelection] = Field(default_factory=list)
    vae_id: int | None = Field(default=None, gt=0)
    embeddings: list[EmbeddingSelection] = Field(default_factory=list)
    architecture: ArchitectureName | None = None
    memory_profile: MemoryProfile = "balanced"
    generation_mode: GenerationMode = "text2img"
    denoising_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    input_image_asset_id: str | None = Field(default=None, max_length=64)
    mask_image_asset_id: str | None = Field(default=None, max_length=64)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must contain at least one non-whitespace character.")
        return value

    @field_validator("loras")
    @classmethod
    def lora_ids_must_be_unique(
        cls,
        value: list[LoRASelection],
    ) -> list[LoRASelection]:
        model_ids = [selection.model_id for selection in value]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("A LoRA can only be selected once per generation.")
        return value

    @field_validator("embeddings")
    @classmethod
    def embedding_ids_must_be_unique(
        cls,
        value: list[EmbeddingSelection],
    ) -> list[EmbeddingSelection]:
        model_ids = [selection.model_id for selection in value]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("An embedding can only be selected once per generation.")
        return value


class GenerationPreviewSettings(BaseModel):
    live_preview_enabled: bool


class GenerationJobResponse(BaseModel):
    id: str
    model_id: int
    model_filename: str
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    seed: int
    batch_size: int
    scheduler: SchedulerName
    loras: list[GenerationLoRA] = Field(default_factory=list)
    vae: GenerationVAE = Field(
        default_factory=lambda: GenerationVAE(mode="automatic")
    )
    embeddings: list[GenerationEmbedding] = Field(default_factory=list)
    architecture: ArchitectureName = "Stable Diffusion 1.5"
    memory_profile: MemoryProfile = "balanced"
    generation_mode: GenerationMode = "text2img"
    denoising_strength: float = 0.55
    input_image_asset_id: str | None = None
    input_image_filename: str | None = None
    input_image_width: int | None = None
    input_image_height: int | None = None
    input_image_sha256: str | None = None
    mask_image_asset_id: str | None = None
    status: GenerationStatus
    progress: float
    current_step: int
    total_steps: int
    output_filename: str | None
    image_url: str | None
    image_urls: list[str]
    error: str | None
    duration_seconds: float | None
    created_at: str
    updated_at: str


class GenerationHistoryResponse(BaseModel):
    items: list[GenerationJobResponse]
    gallery_directory: str


class InputImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(min_length=1, max_length=32767)


class InputImageDataRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_url: str = Field(min_length=1, max_length=20_000_000)
    filename: str = Field(default="inpainting-mask.png", max_length=128)


class InputImageResponse(BaseModel):
    asset_id: str
    filename: str
    width: int
    height: int
    sha256: str
    path: str


class GenerationSystemResponse(BaseModel):
    torch_available: bool
    cuda_available: bool
    device_name: str | None
    total_vram_bytes: int | None
    free_vram_bytes: int | None
    torch_allocated_vram_bytes: int | None
    torch_reserved_vram_bytes: int | None
    system_gpu_used_vram_bytes: int | None
    system_gpu_total_vram_bytes: int | None
    gpu_utilization_percent: int | None
    current_generation_status: str
    pipeline_status: str
    pipeline_loaded: bool
    loaded_model_id: int | None
    loaded_model_filename: str | None
    runtime_error: str | None
    optimization: str
    vae_status: Literal["automatic", "loaded", "loading", "error", "missing"] = "automatic"
    vae_model_id: int | None = None
    vae_filename: str | None = None


class GenerationHistoryRemovalResponse(BaseModel):
    removed: Literal[True] = True
    image_preserved: Literal[True] = True


class GenerationQueueEntryResponse(BaseModel):
    job: GenerationJobResponse
    position: int
    estimated_duration_seconds: float | None


class GenerationQueueResponse(BaseModel):
    paused: bool
    active_job_id: str | None
    items: list[GenerationQueueEntryResponse]


class GenerationQueueOrderRequest(BaseModel):
    job_ids: list[str] = Field(max_length=1000)
