export type JobStatus =
  | "queued"
  | "loading_model"
  | "running"
  | "cancelling"
  | "completed"
  | "failed"
  | "cancelled";

export type SchedulerName = "DPM++ 2M" | "Euler" | "Euler A" | "DDIM";
export type ArchitectureName =
  | "Stable Diffusion 1.5"
  | "Stable Diffusion XL";
export type MemoryProfile = "balanced" | "low_vram";

export interface GenerationLoRA {
  model_id: number;
  filename: string;
  weight: number;
  sha256: string;
}

export interface GenerationVAE {
  mode: "automatic" | "external";
  model_id: number | null;
  filename: string | null;
  sha256: string | null;
}

export interface GenerationEmbedding {
  model_id: number;
  filename: string;
  sha256: string;
  trigger_tokens: string[];
  enabled: boolean;
}

export interface GenerationJob {
  id: string;
  model_id: number;
  model_filename: string;
  prompt: string;
  negative_prompt: string;
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  seed: number;
  batch_size: number;
  scheduler: SchedulerName;
  loras: GenerationLoRA[];
  vae: GenerationVAE;
  embeddings: GenerationEmbedding[];
  architecture: ArchitectureName;
  memory_profile: MemoryProfile;
  generation_mode: "text2img" | "img2img" | "inpaint";
  denoising_strength: number;
  input_image_asset_id: string | null;
  input_image_filename: string | null;
  input_image_width: number | null;
  input_image_height: number | null;
  input_image_sha256: string | null;
  mask_image_asset_id: string | null;
  status: JobStatus;
  progress: number;
  current_step: number;
  total_steps: number;
  output_filename: string | null;
  image_url: string | null;
  image_urls: string[];
  error: string | null;
  duration_seconds: number | null;
  created_at: string;
  updated_at: string;
}

export interface GenerationQueueEntry {
  job: GenerationJob;
  position: number;
  estimated_duration_seconds: number | null;
}

export interface GenerationQueue {
  paused: boolean;
  active_job_id: string | null;
  items: GenerationQueueEntry[];
}

export interface GenerationHistory {
  items: GenerationJob[];
  gallery_directory: string;
}

const schedulers: SchedulerName[] = ["DPM++ 2M", "Euler", "Euler A", "DDIM"];
const statuses: JobStatus[] = [
  "queued",
  "loading_model",
  "running",
  "cancelling",
  "completed",
  "failed",
  "cancelled",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function isSchedulerName(value: string): value is SchedulerName {
  return schedulers.some((scheduler) => scheduler === value);
}

export function isGenerationJob(value: unknown): value is GenerationJob {
  if (!isRecord(value)) return false;
  return (
    typeof value.id === "string" &&
    typeof value.model_id === "number" &&
    typeof value.model_filename === "string" &&
    typeof value.prompt === "string" &&
    typeof value.negative_prompt === "string" &&
    typeof value.width === "number" &&
    typeof value.height === "number" &&
    typeof value.steps === "number" &&
    typeof value.guidance_scale === "number" &&
    typeof value.seed === "number" &&
    typeof value.batch_size === "number" &&
    typeof value.scheduler === "string" &&
    isSchedulerName(value.scheduler) &&
    Array.isArray(value.loras) &&
    value.loras.every(
      (lora) =>
        isRecord(lora) &&
        typeof lora.model_id === "number" &&
        typeof lora.filename === "string" &&
        typeof lora.weight === "number" &&
        typeof lora.sha256 === "string",
    ) &&
    isRecord(value.vae) &&
    (value.vae.mode === "automatic" || value.vae.mode === "external") &&
    (typeof value.vae.model_id === "number" || value.vae.model_id === null) &&
    (typeof value.vae.filename === "string" || value.vae.filename === null) &&
    (typeof value.vae.sha256 === "string" || value.vae.sha256 === null) &&
    Array.isArray(value.embeddings) &&
    value.embeddings.every(
      (embedding) =>
        isRecord(embedding) &&
        typeof embedding.model_id === "number" &&
        typeof embedding.filename === "string" &&
        typeof embedding.sha256 === "string" &&
        Array.isArray(embedding.trigger_tokens) &&
        embedding.trigger_tokens.every((token) => typeof token === "string") &&
        typeof embedding.enabled === "boolean",
    ) &&
    (value.architecture === undefined ||
      value.architecture === "Stable Diffusion 1.5" ||
      value.architecture === "Stable Diffusion XL") &&
    (value.memory_profile === undefined ||
      value.memory_profile === "balanced" ||
      value.memory_profile === "low_vram") &&
    (value.generation_mode === undefined ||
      value.generation_mode === "text2img" ||
      value.generation_mode === "img2img" ||
      value.generation_mode === "inpaint") &&
    (value.denoising_strength === undefined ||
      typeof value.denoising_strength === "number") &&
    (value.input_image_asset_id === undefined ||
      typeof value.input_image_asset_id === "string" ||
      value.input_image_asset_id === null) &&
    (value.mask_image_asset_id === undefined || typeof value.mask_image_asset_id === "string" || value.mask_image_asset_id === null) &&
    typeof value.status === "string" &&
    statuses.some((status) => status === value.status) &&
    typeof value.progress === "number" &&
    typeof value.current_step === "number" &&
    typeof value.total_steps === "number" &&
    (typeof value.output_filename === "string" || value.output_filename === null) &&
    (typeof value.image_url === "string" || value.image_url === null) &&
    Array.isArray(value.image_urls) &&
    value.image_urls.every((imageUrl) => typeof imageUrl === "string") &&
    (typeof value.error === "string" || value.error === null) &&
    (typeof value.duration_seconds === "number" ||
      value.duration_seconds === null) &&
    typeof value.created_at === "string" &&
    typeof value.updated_at === "string"
  );
}

export function isGenerationQueue(value: unknown): value is GenerationQueue {
  return (
    isRecord(value) &&
    typeof value.paused === "boolean" &&
    (typeof value.active_job_id === "string" || value.active_job_id === null) &&
    Array.isArray(value.items) &&
    value.items.every(
      (item) =>
        isRecord(item) &&
        isGenerationJob(item.job) &&
        typeof item.position === "number" &&
        (typeof item.estimated_duration_seconds === "number" ||
          item.estimated_duration_seconds === null),
    )
  );
}

export function isGenerationHistory(value: unknown): value is GenerationHistory {
  return (
    isRecord(value) &&
    Array.isArray(value.items) &&
    value.items.every(isGenerationJob) &&
    typeof value.gallery_directory === "string"
  );
}

export async function jsonResponse(response: Response): Promise<unknown> {
  const body: unknown = await response.json();
  if (!response.ok) {
    const detail =
      isRecord(body) && typeof body.detail === "string"
        ? body.detail
        : `Request failed with HTTP ${response.status}.`;
    throw new Error(detail);
  }
  return body;
}

export function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
