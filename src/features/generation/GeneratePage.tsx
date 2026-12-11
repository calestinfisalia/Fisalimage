import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent, PointerEvent } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  describeError,
  isGenerationJob,
  isSchedulerName,
  jsonResponse,
} from "./generationTypes";
import type {
  ArchitectureName,
  GenerationJob,
  JobStatus,
  MemoryProfile,
  SchedulerName,
} from "./generationTypes";
import type { ModelSummary, ModelType } from "../models/modelTypes";
import { notify } from "../../notifications";
import { useGenerationSettingsStore } from "../../stores/generationSettingsStore";
import "./GeneratePage.css";

export interface GenerationSystem {
  torch_available: boolean;
  cuda_available: boolean;
  device_name: string | null;
  total_vram_bytes: number | null;
  free_vram_bytes: number | null;
  torch_allocated_vram_bytes: number | null;
  torch_reserved_vram_bytes: number | null;
  system_gpu_used_vram_bytes: number | null;
  system_gpu_total_vram_bytes: number | null;
  gpu_utilization_percent: number | null;
  current_generation_status: string;
  pipeline_status: string;
  pipeline_loaded: boolean;
  loaded_model_id: number | null;
  loaded_model_filename: string | null;
  runtime_error: string | null;
  optimization: string;
  vae_status: "automatic" | "loaded" | "loading" | "error" | "missing";
  vae_model_id: number | null;
  vae_filename: string | null;
}

export interface SelectedLoRA {
  model_id: number;
  weight: number;
}

export interface SelectedEmbedding {
  model_id: number;
  enabled: boolean;
}

export interface InputImageAsset {
  asset_id: string;
  filename: string;
  width: number;
  height: number;
  sha256: string;
  path: string;
}

export interface GenerationDraftSettings {
  modelId: string;
  width: string;
  height: string;
  memoryProfile: MemoryProfile;
  steps: string;
  batchSize: string;
  guidanceScale: string;
  randomSeed: boolean;
  seed: string;
  scheduler: SchedulerName;
  selectedVaeId: string;
  selectedLoras: SelectedLoRA[];
  selectedEmbeddings: SelectedEmbedding[];
  generationMode: "text2img" | "img2img" | "inpaint";
  denoisingStrength: string;
  imageAspectRatio: ImageAspectRatio;
  imageLongEdge: string;
  maskImageAssetId: string | null;
}

export interface GenerationPromptDraft {
  prompt: string;
  negativePrompt: string;
  inputImage?: InputImageAsset;
  settings?: GenerationDraftSettings;
}

type ImageAspectRatio =
  | "source"
  | "1:1"
  | "3:2"
  | "2:3"
  | "4:3"
  | "3:4"
  | "16:9"
  | "9:16";

interface GeneratePageProps {
  baseUrl: string;
  backendReady: boolean;
  modelsRevision: number;
  onOpenModelLibrary: () => void;
  onOpenQueue: () => void;
  onSystemStatusChange: (status: GenerationSystem | null) => void;
  promptDraft: GenerationPromptDraft | null;
  onPromptDraftApplied: () => void;
}

const terminalStatuses: JobStatus[] = ["completed", "failed", "cancelled"];
const GENERATION_PREFERENCES_KEY = "fisalia.generation-preferences.v1";

interface GenerationPreferences {
  modelId: string;
  prompt: string;
  negativePrompt: string;
  width: string;
  height: string;
  memoryProfile: MemoryProfile;
  steps: string;
  batchSize: string;
  guidanceScale: string;
  randomSeed: boolean;
  seed: string;
  scheduler: SchedulerName;
  selectedVaeId: string;
  selectedLoras: SelectedLoRA[];
  selectedEmbeddings: SelectedEmbedding[];
  generationMode: "text2img" | "img2img" | "inpaint";
  denoisingStrength: string;
  imageAspectRatio: ImageAspectRatio;
  imageLongEdge: string;
}

function readGenerationPreferences(): Partial<GenerationPreferences> {
  try {
    const raw = window.localStorage.getItem(GENERATION_PREFERENCES_KEY);
    if (!raw) return {};
    const value: unknown = JSON.parse(raw);
    if (typeof value !== "object" || value === null) return {};
    const saved = value as Partial<GenerationPreferences>;
    return {
      ...saved,
      // Input images are temporary app assets and aren't persisted with preferences.
      generationMode: saved.generationMode === "img2img" || saved.generationMode === "inpaint" ? "text2img" : saved.generationMode,
      selectedLoras: Array.isArray(saved.selectedLoras) ? saved.selectedLoras : [],
      selectedEmbeddings: Array.isArray(saved.selectedEmbeddings) ? saved.selectedEmbeddings : [],
    };
  } catch {
    return {};
  }
}

const schedulers: SchedulerName[] = ["DPM++ 2M", "Euler", "Euler A", "DDIM"];
const imageAspectRatios: { value: ImageAspectRatio; label: string }[] = [
  { value: "source", label: "Match input" },
  { value: "1:1", label: "Square · 1:1" },
  { value: "3:2", label: "Landscape · 3:2" },
  { value: "2:3", label: "Portrait · 2:3" },
  { value: "4:3", label: "Landscape · 4:3" },
  { value: "3:4", label: "Portrait · 3:4" },
  { value: "16:9", label: "Wide · 16:9" },
  { value: "9:16", label: "Tall · 9:16" },
];
const imageLongEdges = [512, 640, 768, 896, 1024, 1152, 1280, 1536, 1920];
const promptPresets = [
  {
    id: "anime",
    name: "Anime",
    description: "Clean line art, expressive colors",
    prompt:
      "anime illustration of [subject], expressive eyes, clean line art, vibrant color palette, detailed background",
    negativePrompt:
      "photorealistic, blurry, low quality, bad anatomy, extra fingers, text, watermark",
    steps: "28",
    guidanceScale: "7",
  },
  {
    id: "fantasy-rpg",
    name: "Fantasy RPG",
    description: "Genshin-inspired fantasy art",
    prompt:
      "fantasy RPG character illustration of [subject], anime-inspired cel shading, ornate costume design, luminous magical effects, polished open-world game concept art",
    negativePrompt:
      "photorealistic, blurry, low quality, bad anatomy, extra fingers, text, watermark, oversaturated",
    steps: "30",
    guidanceScale: "6.5",
  },
  {
    id: "photorealistic",
    name: "Photorealistic",
    description: "Natural detail and lighting",
    prompt:
      "photorealistic image of [subject], natural textures, realistic lighting, detailed photography, balanced composition, subtle depth of field",
    negativePrompt:
      "anime, illustration, painting, CGI, plastic skin, blurry, low quality, bad anatomy, text, watermark",
    steps: "30",
    guidanceScale: "6.5",
  },
];
const modelTypes: ModelType[] = [
  "checkpoint",
  "lora",
  "vae",
  "embedding",
  "controlnet",
];

function isModelType(value: string): value is ModelType {
  return modelTypes.some((type) => type === value);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isInputImageAsset(value: unknown): value is InputImageAsset {
  if (!isRecord(value)) return false;
  return (
    typeof value.asset_id === "string" &&
    typeof value.filename === "string" &&
    typeof value.width === "number" &&
    typeof value.height === "number" &&
    typeof value.sha256 === "string" &&
    typeof value.path === "string"
  );
}

function imageToImageDimensions(
  imageWidth: number,
  imageHeight: number,
  _architecture: ArchitectureName | null,
): { width: number; height: number } {
  return calculateImageDimensions(
    imageWidth,
    imageHeight,
    "source",
    Math.max(imageWidth, imageHeight),
  );
}

function calculateImageDimensions(
  imageWidth: number,
  imageHeight: number,
  aspectRatio: ImageAspectRatio,
  longEdge: number,
): { width: number; height: number } {
  const fixedRatios: Partial<Record<ImageAspectRatio, number>> = {
    "1:1": 1,
    "3:2": 3 / 2,
    "2:3": 2 / 3,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "16:9": 16 / 9,
    "9:16": 9 / 16,
  };
  const ratio = fixedRatios[aspectRatio] ?? imageWidth / imageHeight;
  const rawWidth = ratio >= 1 ? longEdge : longEdge * ratio;
  const rawHeight = ratio >= 1 ? longEdge / ratio : longEdge;
  const toMultipleOfEight = (value: number) =>
    Math.max(256, Math.round(value / 8) * 8);
  return { width: toMultipleOfEight(rawWidth), height: toMultipleOfEight(rawHeight) };
}

function appendPromptText(current: string, addition: string): string {
  if (current.toLowerCase().includes(addition.toLowerCase())) return current;
  return current.trim() ? `${current.trim()}, ${addition}` : addition;
}

function removePromptText(current: string, addition: string): string {
  const start = current.toLowerCase().indexOf(addition.toLowerCase());
  if (start < 0) return current;
  return `${current.slice(0, start)}${current.slice(start + addition.length)}`
    .replace(/\s*,\s*,\s*/g, ", ")
    .replace(/^\s*,\s*|\s*,\s*$/g, "")
    .trim();
}

function isModel(value: unknown): value is ModelSummary {
  if (!isRecord(value)) return false;
  return (
    typeof value.id === "number" &&
    typeof value.filename === "string" &&
    typeof value.file_size_bytes === "number" &&
    typeof value.architecture === "string" &&
    typeof value.model_type === "string" &&
    isModelType(value.model_type) &&
    typeof value.imported_at === "string" &&
    typeof value.file_path === "string" &&
    typeof value.file_exists === "boolean" &&
    ["inferred", "user_confirmed", "legacy", "unknown"].includes(
      String(value.architecture_source),
    ) &&
    (typeof value.provider === "string" || value.provider === null) &&
    (typeof value.creator === "string" || value.creator === null) &&
    (typeof value.source_url === "string" || value.source_url === null) &&
    (typeof value.version === "string" || value.version === null) &&
    (typeof value.license_name === "string" || value.license_name === null) &&
    (typeof value.provider_model_id === "string" ||
      value.provider_model_id === null) &&
    typeof value.sha256 === "string" &&
    (value.trigger_tokens === undefined ||
      (Array.isArray(value.trigger_tokens) &&
        value.trigger_tokens.every((token) => typeof token === "string"))) &&
    ["inferred", "user_confirmed", "legacy", "unknown"].includes(
      String(value.architecture_source),
    )
  );
}

function isGenerationSystem(value: unknown): value is GenerationSystem {
  return (
    isRecord(value) &&
    typeof value.torch_available === "boolean" &&
    typeof value.cuda_available === "boolean" &&
    (typeof value.device_name === "string" || value.device_name === null) &&
    (typeof value.total_vram_bytes === "number" || value.total_vram_bytes === null) &&
    (typeof value.free_vram_bytes === "number" || value.free_vram_bytes === null) &&
    (typeof value.torch_allocated_vram_bytes === "number" ||
      value.torch_allocated_vram_bytes === null) &&
    (typeof value.torch_reserved_vram_bytes === "number" ||
      value.torch_reserved_vram_bytes === null) &&
    (typeof value.system_gpu_used_vram_bytes === "number" ||
      value.system_gpu_used_vram_bytes === null) &&
    (typeof value.system_gpu_total_vram_bytes === "number" ||
      value.system_gpu_total_vram_bytes === null) &&
    (typeof value.gpu_utilization_percent === "number" ||
      value.gpu_utilization_percent === null) &&
    typeof value.current_generation_status === "string" &&
    typeof value.pipeline_status === "string" &&
    typeof value.pipeline_loaded === "boolean" &&
    (typeof value.loaded_model_id === "number" || value.loaded_model_id === null) &&
    (typeof value.loaded_model_filename === "string" ||
      value.loaded_model_filename === null) &&
    (typeof value.runtime_error === "string" || value.runtime_error === null) &&
    typeof value.optimization === "string" &&
    ["automatic", "loaded", "loading", "error", "missing"].includes(
      String(value.vae_status),
    ) &&
    (typeof value.vae_model_id === "number" || value.vae_model_id === null) &&
    (typeof value.vae_filename === "string" || value.vae_filename === null)
  );
}

function formatDuration(seconds: number | null, status?: JobStatus): string {
  if (seconds === null) {
    return status && isActive(status) ? "In progress" : "Not recorded";
  }
  return seconds < 60
    ? `${seconds.toFixed(1)} sec`
    : `${Math.floor(seconds / 60)} min ${(seconds % 60).toFixed(0)} sec`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unknown date" : date.toLocaleString();
}

function isActive(status: JobStatus): boolean {
  return !terminalStatuses.includes(status);
}

function LiveGenerationPreview({
  src,
  blur,
  label,
  tileAspectRatio,
  ambientAnimation,
  onOpen,
}: {
  src: string;
  blur: number;
  label: string;
  tileAspectRatio: string;
  ambientAnimation: boolean;
  onOpen?: () => void;
}) {
  const [displayedSource, setDisplayedSource] = useState("");

  useEffect(() => {
    if (!src) {
      setDisplayedSource("");
      return;
    }
    let current = true;
    const pendingImage = new window.Image();
    pendingImage.onload = () => {
      if (current) setDisplayedSource(src);
    };
    pendingImage.src = src;
    return () => {
      current = false;
      pendingImage.onload = null;
    };
  }, [src]);

  return (
    <div
      className="generation-live-preview-tile"
      style={{
        aspectRatio: tileAspectRatio,
        width: "100%",
      }}
    >
      {src && displayedSource === src ? (
        onOpen ? (
          <button
            aria-label="Open completed generated image"
            className="generation-live-preview-open"
            onClick={onOpen}
            type="button"
          >
            <img alt="Completed generated image" src={displayedSource} />
          </button>
        ) : (
          <img
            alt="Live preview of the image currently being generated"
            src={displayedSource}
            style={{ filter: `blur(${blur.toFixed(1)}px)` }}
          />
        )
      ) : (
        <div className="generation-live-preview-placeholder">
          <strong>{label}</strong>
        </div>
      )}
      {ambientAnimation && (
        <div aria-hidden="true" className="generation-ambient-particles">
          {Array.from({ length: 12 }, (_, particleIndex) => (
            <i key={particleIndex} />
          ))}
        </div>
      )}
    </div>
  );
}

function BatchGenerationProgress({
  baseUrl,
  job,
  cancelling,
  onCancel,
  onOpenImage,
}: {
  baseUrl: string;
  job: GenerationJob;
  cancelling: boolean;
  onCancel: () => void;
  onOpenImage: (imageIndex: number) => void;
}) {
  const livePreviewEnabled = useGenerationSettingsStore((state) => state.livePreviewEnabled);
  const generationAnimationEnabled = useGenerationSettingsStore((state) => state.generationAnimationEnabled);
  const batchSize = Math.max(1, job.batch_size);
  const stepsPerImage = Math.max(1, job.steps);
  const totalStepsDone = Math.min(
    batchSize * stepsPerImage,
    Math.max(0, job.current_step),
  );
  const completedImages = Math.min(
    batchSize,
    Math.floor(totalStepsDone / stepsPerImage),
  );
  const activeImageIndex = Math.min(batchSize - 1, completedImages);
  const currentImageStep = completedImages === batchSize
    ? stepsPerImage
    : Math.max(0, totalStepsDone - completedImages * stepsPerImage);
  const previewInterval = Math.max(1, Math.ceil(stepsPerImage / 6));
  const revisionForStep = (step: number) => step === 0
    ? -1
    : Math.floor(step / previewInterval) +
      (step === stepsPerImage && step % previewInterval !== 0 ? 1 : 0);
  const isGenerating = job.status === "running";
  const isLoadingModel = job.status === "loading_model";
  const previewTileAspectRatio = batchSize === 1
    ? `${job.width} / ${job.height}`
    : "1 / 1";
  const heading = job.status === "cancelling"
    ? "Cancelling generation safely..."
    : job.status === "queued"
      ? "Waiting for the generation worker"
      : job.status === "loading_model"
        ? "Loading the local model"
        : completedImages === batchSize
          ? "Saving the generated images"
          : completedImages > 0 && currentImageStep === 0
            ? `Image ${completedImages} complete · preparing image ${activeImageIndex + 1}`
            : `Generating image ${activeImageIndex + 1} of ${batchSize}`;

  useEffect(() => {
    notify(heading, "info");
  }, [heading]);

  return (
    <>
      <div className={`generation-live-preview-grid count-${batchSize}`}>
        {Array.from({ length: batchSize }, (_, imageIndex) => {
          const imageStep = imageIndex < completedImages
            ? stepsPerImage
            : imageIndex === activeImageIndex
              ? currentImageStep
              : 0;
          const imageState = imageIndex < completedImages
            ? "complete"
            : isLoadingModel
              ? "preparing"
            : imageStep > 0 && isGenerating && imageIndex === activeImageIndex
              ? "building"
              : "waiting";
          const imageProgress = imageState === "complete"
            ? 100
            : imageState === "building"
              ? Math.min(99, Math.round((imageStep / stepsPerImage) * 100))
              : 0;
          const revision = revisionForStep(imageStep);
          const completedImageUrl = job.image_urls[imageIndex]
            ? `${baseUrl}${job.image_urls[imageIndex]}`
            : null;
          const canShowLivePreview = livePreviewEnabled && imageState === "building";
          const src = completedImageUrl ?? (canShowLivePreview
            ? `${baseUrl}/api/v1/generation/jobs/${job.id}/preview?image_index=${imageIndex}&revision=${revision}`
            : "");
          const blur = imageState === "complete"
            ? 0
            : Math.max(0, (1 - imageStep / stepsPerImage) * 6);
          const label = imageState === "complete"
            ? completedImageUrl ? "Image complete" : "Saving image..."
            : imageState === "preparing"
              ? "Loading model..."
              : imageState === "building"
                ? "Generating image..."
                : "Waiting to start";
          const cardStatus = imageState === "complete"
            ? "Complete"
            : imageState === "preparing"
              ? "Loading model"
              : imageState === "building"
                ? "Generating"
                : "Waiting";
          const showAmbientAnimation = generationAnimationEnabled && imageState === "building";

          return (
            <div
              className={`generation-live-preview-card ${imageState}${showAmbientAnimation ? " ambient" : ""}`}
              key={imageIndex}
            >
              <LiveGenerationPreview
                ambientAnimation={showAmbientAnimation}
                blur={blur}
                label={label}
                onOpen={completedImageUrl ? () => onOpenImage(imageIndex) : undefined}
                src={src}
                tileAspectRatio={previewTileAspectRatio}
              />
              <div
                aria-label={`Image ${imageIndex + 1}: ${imageProgress}%`}
                aria-valuemax={100}
                aria-valuemin={0}
                aria-valuenow={imageProgress}
                className={`generation-card-progress ${imageState}`}
                role="progressbar"
              >
                <svg aria-hidden="true" viewBox="0 0 48 48">
                  <circle className="generation-card-progress-track" cx="24" cy="24" r="20" />
                  <circle
                    className="generation-card-progress-value"
                    cx="24"
                    cy="24"
                    r="20"
                    strokeDasharray={`${2 * Math.PI * 20}`}
                    strokeDashoffset={`${2 * Math.PI * 20 * (1 - imageProgress / 100)}`}
                  />
                </svg>
                <strong>{imageProgress}%</strong>
              </div>
              <span>Image {imageIndex + 1} · {cardStatus}</span>
            </div>
          );
        })}
      </div>
      {job.status !== "cancelling" && (
        <button
          className="cancel-generation-button"
          disabled={cancelling}
          onClick={onCancel}
          type="button"
        >
          {cancelling ? "Cancelling..." : "Cancel generation"}
        </button>
      )}
    </>
  );
}

export function GeneratePage({
  baseUrl,
  backendReady,
  modelsRevision,
  onOpenModelLibrary,
  onOpenQueue,
  onSystemStatusChange,
  promptDraft,
  onPromptDraftApplied,
}: GeneratePageProps) {
  const setLivePreviewEnabled = useGenerationSettingsStore((state) => state.setLivePreviewEnabled);
  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    void fetch(`${baseUrl}/api/v1/generation/settings/live-preview`)
      .then((response) => jsonResponse(response))
      .then((value: unknown) => {
        if (active && typeof value === "object" && value !== null &&
          typeof (value as Record<string, unknown>).live_preview_enabled === "boolean") {
          setLivePreviewEnabled((value as { live_preview_enabled: boolean }).live_preview_enabled);
        }
      })
      .catch(() => undefined);
    return () => { active = false; };
  }, [backendReady, baseUrl, setLivePreviewEnabled]);

  const [savedPreferences] = useState(readGenerationPreferences);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [loras, setLoras] = useState<ModelSummary[]>([]);
  const [embeddings, setEmbeddings] = useState<ModelSummary[]>([]);
  const [vaes, setVaes] = useState<ModelSummary[]>([]);
  const [selectedLoras, setSelectedLoras] = useState<SelectedLoRA[]>(savedPreferences.selectedLoras ?? []);
  const [selectedEmbeddings, setSelectedEmbeddings] =
    useState<SelectedEmbedding[]>(savedPreferences.selectedEmbeddings ?? []);
  const [selectedVaeId, setSelectedVaeId] = useState(savedPreferences.selectedVaeId ?? "");
  const [system, setSystem] = useState<GenerationSystem | null>(null);
  const [selectedModelId, setSelectedModelId] = useState(savedPreferences.modelId ?? "");
  const [prompt, setPrompt] = useState(savedPreferences.prompt ?? "");
  const [negativePrompt, setNegativePrompt] = useState(savedPreferences.negativePrompt ?? "");
  const [width, setWidth] = useState(savedPreferences.width ?? "512");
  const [height, setHeight] = useState(savedPreferences.height ?? "512");
  const [memoryProfile, setMemoryProfile] =
    useState<MemoryProfile>(savedPreferences.memoryProfile ?? "balanced");
  const [steps, setSteps] = useState(savedPreferences.steps ?? "25");
  const [batchSize, setBatchSize] = useState(savedPreferences.batchSize ?? "1");
  const [guidanceScale, setGuidanceScale] = useState(savedPreferences.guidanceScale ?? "7");
  const [randomSeed, setRandomSeed] = useState(savedPreferences.randomSeed ?? true);
  const [seed, setSeed] = useState(savedPreferences.seed ?? "0");
  const [scheduler, setScheduler] = useState<SchedulerName>(savedPreferences.scheduler ?? "DPM++ 2M");
  const [selectedPromptPreset, setSelectedPromptPreset] = useState<string | null>(null);
  const [generationMode, setGenerationMode] =
    useState<"text2img" | "img2img" | "inpaint">(savedPreferences.generationMode ?? "text2img");
  const [denoisingStrength, setDenoisingStrength] = useState(savedPreferences.denoisingStrength ?? "0.55");
  const [inputImage, setInputImage] = useState<InputImageAsset | null>(null);
  const [reusableMaskImageAssetId, setReusableMaskImageAssetId] = useState<string | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskPaintedRef = useRef(false);
  const drawingMaskRef = useRef(false);
  const [maskBrushSize, setMaskBrushSize] = useState(40);
  const [maskRevision, setMaskRevision] = useState(0);
  const [isDraggingInput, setIsDraggingInput] = useState(false);
  const [selectedImagePreset, setSelectedImagePreset] = useState<string | null>(null);
  const [imageAspectRatio, setImageAspectRatio] = useState<ImageAspectRatio>(savedPreferences.imageAspectRatio ?? "source");
  const [imageLongEdge, setImageLongEdge] = useState(savedPreferences.imageLongEdge ?? "512");
  const [activeJob, setActiveJob] = useState<GenerationJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [imageViewJob, setImageViewJob] = useState<GenerationJob | null>(null);
  const [imageViewIndex, setImageViewIndex] = useState(0);
  const [imageZoom, setImageZoom] = useState(1);
  const [error, setError] = useState<string | null>(null);

  const compatibleModels = useMemo(
    () =>
      models.filter(
        (model) =>
          model.model_type === "checkpoint" &&
          ["Stable Diffusion 1.5", "Stable Diffusion XL"].includes(
            model.architecture,
          ) &&
          model.architecture_source !== "legacy" &&
          model.architecture_source !== "unknown" &&
          model.file_exists,
      ),
    [models],
  );
  const imageToImageModels = useMemo(
    () =>
      [...compatibleModels].sort((left, right) => {
        const architectureOrder = (model: ModelSummary) =>
          model.architecture === "Stable Diffusion 1.5" ? 0 : 1;
        return architectureOrder(left) - architectureOrder(right) ||
          left.filename.localeCompare(right.filename);
      }),
    [compatibleModels],
  );
  const selectedModel = models.find(
    (model) => String(model.id) === selectedModelId,
  );
  const selectedArchitecture: ArchitectureName | null =
    selectedModel?.architecture === "Stable Diffusion XL"
      ? "Stable Diffusion XL"
      : selectedModel?.architecture === "Stable Diffusion 1.5"
        ? "Stable Diffusion 1.5"
        : null;
  const displayedAspectRatio =
    generationMode === "text2img" && imageAspectRatio === "source"
      ? "1:1"
      : imageAspectRatio;

  useEffect(() => {
    const preferences: GenerationPreferences = {
      modelId: selectedModelId,
      prompt,
      negativePrompt,
      width,
      height,
      memoryProfile,
      steps,
      batchSize,
      guidanceScale,
      randomSeed,
      seed,
      scheduler,
      selectedVaeId,
      selectedLoras,
      selectedEmbeddings,
      generationMode,
      denoisingStrength,
      imageAspectRatio,
      imageLongEdge,
    };
    try {
      window.localStorage.setItem(GENERATION_PREFERENCES_KEY, JSON.stringify(preferences));
    } catch {
      // Keep generation usable when browser storage is unavailable or full.
    }
  }, [selectedModelId, prompt, negativePrompt, width, height, memoryProfile, steps, batchSize, guidanceScale, randomSeed, seed, scheduler, selectedVaeId, selectedLoras, selectedEmbeddings, generationMode, denoisingStrength, imageAspectRatio, imageLongEdge]);

  const applyImagePreset = (presetId: "preserve" | "subtle" | "major") => {
    if (!inputImage) return;
    setDenoisingStrength(
      presetId === "preserve" ? "0.22" : presetId === "subtle" ? "0.35" : "0.8",
    );
    if (presetId === "major") {
      setPrompt((current) =>
        removePromptText(
          current,
          "preserve the original subject, composition, pose, color palette, art style, and texture",
        ),
      );
      setNegativePrompt((current) =>
        removePromptText(
          current,
          "different subject, changed composition, altered pose, different colors, different art style, replaced texture",
        ),
      );
    } else {
      setPrompt((current) =>
        appendPromptText(
          current,
          "preserve the original subject, composition, pose, color palette, art style, and texture",
        ),
      );
      setNegativePrompt((current) =>
        appendPromptText(
          current,
          "different subject, changed composition, altered pose, different colors, different art style, replaced texture",
        ),
      );
    }
    setSelectedImagePreset(presetId);
  };

  const applyInpaintPreset = (presetId: "preserve" | "repair" | "replace") => {
    const strength = presetId === "preserve" ? "0.45" : presetId === "repair" ? "0.65" : "0.8";
    setDenoisingStrength(strength);
    setSelectedImagePreset(`inpaint-${presetId}`);
  };

  const applyImageSize = (
    aspectRatio: ImageAspectRatio,
    longEdge: number,
    mode: "text2img" | "img2img" | "inpaint" = generationMode,
  ) => {
    const resolvedAspectRatio =
      aspectRatio === "source" && mode === "text2img"
        ? "1:1"
        : aspectRatio;
    setImageAspectRatio(resolvedAspectRatio);
    setImageLongEdge(String(longEdge));
    const sourceImage = mode !== "text2img" ? inputImage : null;
    if (mode !== "text2img" && !sourceImage) return;
    const dimensions = calculateImageDimensions(
      sourceImage?.width ?? 1,
      sourceImage?.height ?? 1,
      resolvedAspectRatio,
      longEdge,
    );
    setWidth(String(dimensions.width));
    setHeight(String(dimensions.height));
  };

  const applyPromptPreset = (presetId: string) => {
    const preset = promptPresets.find((item) => item.id === presetId);
    if (!preset) return;
    setSelectedPromptPreset(preset.id);
    setPrompt(preset.prompt);
    setNegativePrompt(preset.negativePrompt);
    setSteps(preset.steps);
    setGuidanceScale(preset.guidanceScale);
    setScheduler("DPM++ 2M");
  };
  const compatibleLoras = useMemo(
    () =>
      loras.filter(
        (model) =>
          model.model_type === "lora" &&
          model.architecture === selectedArchitecture &&
          ["inferred", "user_confirmed"].includes(model.architecture_source) &&
          model.file_exists,
      ),
    [loras, selectedArchitecture],
  );
  const compatibleVaes = useMemo(
    () =>
      vaes.filter(
        (model) =>
          model.model_type === "vae" &&
          model.architecture === selectedArchitecture &&
          ["inferred", "user_confirmed"].includes(model.architecture_source) &&
          model.file_exists,
      ),
    [vaes, selectedArchitecture],
  );
  const selectedLorasAreValid = selectedLoras.every((selection) =>
    compatibleLoras.some((model) => model.id === selection.model_id),
  );
  const compatibleEmbeddings = useMemo(
    () =>
      embeddings.filter(
        (model) =>
          model.model_type === "embedding" &&
          model.architecture === "Stable Diffusion 1.5" &&
          selectedArchitecture === "Stable Diffusion 1.5" &&
          ["inferred", "user_confirmed"].includes(model.architecture_source) &&
          model.file_exists &&
          (model.trigger_tokens?.length ?? 0) > 0,
      ),
    [embeddings],
  );
  const selectedEmbeddingsAreValid = selectedEmbeddings.every((selection) =>
    compatibleEmbeddings.some((model) => model.id === selection.model_id),
  );
  const selectedVaeIsValid =
    selectedVaeId === "" ||
    compatibleVaes.some((model) => String(model.id) === selectedVaeId);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    const controller = new AbortController();
    setError(null);

    const loadPage = async () => {
      try {
        const [systemResponse, modelsResponse, lorasResponse, vaesResponse, embeddingsResponse] =
          await Promise.all([
            fetch(`${baseUrl}/api/v1/generation/system`, {
              signal: controller.signal,
            }),
            fetch(
              `${baseUrl}/api/v1/models?model_type=checkpoint`,
              { signal: controller.signal },
            ),
            fetch(`${baseUrl}/api/v1/models?model_type=lora`, {
              signal: controller.signal,
            }),
            fetch(`${baseUrl}/api/v1/models?model_type=vae`, {
              signal: controller.signal,
            }),
            fetch(`${baseUrl}/api/v1/models?model_type=embedding`, {
              signal: controller.signal,
            }),
          ]);
        const [systemBody, modelsBody, lorasBody, vaesBody, embeddingsBody] = await Promise.all([
          jsonResponse(systemResponse),
          jsonResponse(modelsResponse),
          jsonResponse(lorasResponse),
          jsonResponse(vaesResponse),
          jsonResponse(embeddingsResponse),
        ]);
        if (!isGenerationSystem(systemBody)) {
          throw new Error("The inference status returned an unexpected response.");
        }
        if (
          !isRecord(modelsBody) ||
          !Array.isArray(modelsBody.items) ||
          !modelsBody.items.every(isModel) ||
          !isRecord(lorasBody) ||
          !Array.isArray(lorasBody.items) ||
          !lorasBody.items.every(isModel) ||
          !isRecord(vaesBody) ||
          !Array.isArray(vaesBody.items) ||
          !vaesBody.items.every(isModel) ||
          !isRecord(embeddingsBody) ||
          !Array.isArray(embeddingsBody.items) ||
          !embeddingsBody.items.every(isModel)
        ) {
          throw new Error("The backend returned an unexpected library response.");
        }

        const availableModels = modelsBody.items.filter(
          (model) =>
            model.model_type === "checkpoint" &&
            ["Stable Diffusion 1.5", "Stable Diffusion XL"].includes(
              model.architecture,
            ) &&
            model.architecture_source !== "legacy" &&
            model.architecture_source !== "unknown" &&
            model.file_exists,
        );
        setSystem(systemBody);
        setModels(availableModels);
        setLoras(
          lorasBody.items.filter(
            (model): model is ModelSummary => model.model_type === "lora",
          ),
        );
        setVaes(
          vaesBody.items.filter(
            (model): model is ModelSummary => model.model_type === "vae",
          ),
        );
        setEmbeddings(
          embeddingsBody.items.filter(
            (model): model is ModelSummary => model.model_type === "embedding",
          ),
        );
        setSelectedModelId((current) =>
          availableModels.some((model) => String(model.id) === current)
            ? current
            : String(availableModels[0]?.id ?? ""),
        );
      } catch (loadError) {
        if (!controller.signal.aborted) setError(describeError(loadError));
      }
    };

    void loadPage();
    return () => controller.abort();
  }, [backendReady, baseUrl, modelsRevision]);

  useEffect(() => {
    if (!backendReady || !baseUrl) {
      setSystem(null);
      return;
    }

    const controller = new AbortController();
    const refreshSystem = async () => {
      try {
        const response = await fetch(`${baseUrl}/api/v1/generation/system`, {
          signal: controller.signal,
        });
        const body = await jsonResponse(response);
        if (!isGenerationSystem(body)) {
          throw new Error("The inference status returned an unexpected response.");
        }
        setSystem(body);
      } catch (statusError) {
        if (!controller.signal.aborted) {
          setError((current) => current ?? describeError(statusError));
        }
      }
    };

    const timer = window.setInterval(() => void refreshSystem(), 1000);
    void refreshSystem();
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [backendReady, baseUrl]);

  useEffect(() => {
    if (!activeJob || !isActive(activeJob.status) || !backendReady) return;
    const controller = new AbortController();
    const poll = async () => {
      try {
        const response = await fetch(
          `${baseUrl}/api/v1/generation/jobs/${activeJob.id}`,
          { signal: controller.signal },
        );
        const body = await jsonResponse(response);
        if (!isGenerationJob(body)) {
          throw new Error("The generation job returned an unexpected response.");
        }
        setActiveJob(body);
        if (!isActive(body.status)) {
          setCancelling(false);
        }
      } catch (pollError) {
        if (!controller.signal.aborted) setError(describeError(pollError));
      }
    };

    const timer = window.setInterval(() => void poll(), 500);
    void poll();
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [activeJob?.id, activeJob?.status, backendReady, baseUrl]);

  const registerInputImage = useCallback(async (sourcePath: string) => {
    setError(null);
    try {
      if (!backendReady || !baseUrl) {
        throw new Error("Connect the local backend before adding an input image.");
      }
      const extension = sourcePath.split(".").pop()?.toLowerCase();
      if (!extension || !["png", "jpg", "jpeg", "webp"].includes(extension)) {
        throw new Error("Choose a PNG, JPEG, or WebP image.");
      }
      const response = await fetch(`${baseUrl}/api/v1/generation/input-image`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_path: sourcePath }),
      });
      const body = await jsonResponse(response);
      if (!isInputImageAsset(body)) {
        throw new Error("The backend returned invalid input-image metadata.");
      }
      setInputImage(body);
      setReusableMaskImageAssetId(null);
      setSelectedImagePreset(null);
      const longEdge = Math.max(body.width, body.height);
      const dimensions = imageToImageDimensions(body.width, body.height, selectedArchitecture);
      setImageAspectRatio("source");
      setImageLongEdge(String(longEdge));
      setWidth(String(dimensions.width));
      setHeight(String(dimensions.height));
    } catch (inputError) {
      setError(describeError(inputError));
    }
  }, [backendReady, baseUrl, selectedArchitecture]);

  const chooseInputImage = async () => {
    let selected: string | string[] | null;
    try {
      selected = await open({
        title: "Choose an input image",
        multiple: false,
        directory: false,
        filters: [
          {
            name: "Images",
            extensions: ["png", "jpg", "jpeg", "webp"],
          },
        ],
      });
      if (typeof selected !== "string") return;
    } catch (inputError) {
      setError(describeError(inputError));
      return;
    }
    if (typeof selected === "string") await registerInputImage(selected);
  };

  useEffect(() => {
    maskPaintedRef.current = false;
    setMaskRevision((revision) => revision + 1);
    const canvas = maskCanvasRef.current;
    if (canvas && inputImage) {
      canvas.width = inputImage.width;
      canvas.height = inputImage.height;
      const context = canvas.getContext("2d");
      context?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, [inputImage, generationMode]);

  useEffect(() => {
    if (
      generationMode !== "inpaint" ||
      !inputImage ||
      !reusableMaskImageAssetId ||
      !baseUrl
    ) {
      return;
    }
    let current = true;
    const maskImage = new window.Image();
    maskImage.onload = () => {
      if (!current) return;
      const canvas = maskCanvasRef.current;
      const context = canvas?.getContext("2d", { willReadFrequently: true });
      if (!canvas || !context) return;
      canvas.width = inputImage.width;
      canvas.height = inputImage.height;
      context.drawImage(maskImage, 0, 0, canvas.width, canvas.height);
      const maskPixels = context.getImageData(0, 0, canvas.width, canvas.height);
      for (let pixel = 0; pixel < maskPixels.data.length; pixel += 4) {
        const maskValue = Math.max(
          maskPixels.data[pixel],
          maskPixels.data[pixel + 1],
          maskPixels.data[pixel + 2],
        );
        maskPixels.data[pixel] = 255;
        maskPixels.data[pixel + 1] = 255;
        maskPixels.data[pixel + 2] = 255;
        maskPixels.data[pixel + 3] = maskValue;
      }
      context.putImageData(maskPixels, 0, 0);
      maskPaintedRef.current = true;
      setMaskRevision((revision) => revision + 1);
    };
    maskImage.onerror = () => {
      if (current) setError("The saved inpainting mask could not be restored.");
    };
    maskImage.src = `${baseUrl}/api/v1/generation/input-image/${reusableMaskImageAssetId}/preview`;
    return () => {
      current = false;
      maskImage.onload = null;
      maskImage.onerror = null;
    };
  }, [baseUrl, generationMode, inputImage, reusableMaskImageAssetId]);

  const paintMaskAtPointer = (event: PointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const context = canvas.getContext("2d");
    if (!context || !rect.width || !rect.height) return;
    const x = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((event.clientY - rect.top) / rect.height) * canvas.height;
    context.fillStyle = "#fff";
    context.beginPath();
    context.arc(x, y, (maskBrushSize * canvas.width) / rect.width / 2, 0, Math.PI * 2);
    context.fill();
    maskPaintedRef.current = true;
    setMaskRevision((revision) => revision + 1);
  };

  const uploadInpaintingMask = async (): Promise<string | null> => {
    const canvas = maskCanvasRef.current;
    if (!inputImage || !canvas) {
      throw new Error("Upload an image and paint over the area you want to repair.");
    }
    if (!maskPaintedRef.current) {
      if (reusableMaskImageAssetId) return reusableMaskImageAssetId;
      throw new Error("Upload an image and paint over the area you want to repair.");
    }
    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = canvas.width;
    exportCanvas.height = canvas.height;
    const exportContext = exportCanvas.getContext("2d");
    if (!exportContext) throw new Error("Could not prepare the inpainting mask.");
    exportContext.fillStyle = "#000";
    exportContext.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
    exportContext.drawImage(canvas, 0, 0);
    const response = await fetch(`${baseUrl}/api/v1/generation/input-image/data`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data_url: exportCanvas.toDataURL("image/png"), filename: `mask-${inputImage.filename}.png` }),
    });
    const body = await jsonResponse(response);
    if (!isInputImageAsset(body)) throw new Error("The backend returned invalid mask metadata.");
    return body.asset_id;
  };

  const submitGeneration = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError(null);
    if (!selectedLorasAreValid) {
      setError(
        "A selected LoRA is no longer available or verified for SD 1.5. Remove it or confirm it in Model Library.",
      );
      return;
    }
    if (!selectedVaeIsValid) {
      setError("The selected VAE is unavailable or unverified. Choose Automatic or confirm it in Model Library.");
      return;
    }
    if (!selectedEmbeddingsAreValid) {
      setError("A selected embedding is unavailable or missing a verified trigger token.");
      return;
    }
    if (generationMode !== "text2img" && !inputImage) {
      setError("Choose a source image before generating.");
      return;
    }
    setSubmitting(true);
    try {
      const maskImageAssetId = generationMode === "inpaint" ? await uploadInpaintingMask() : null;
      const response = await fetch(`${baseUrl}/api/v1/generation/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: Number(selectedModelId),
          prompt,
          negative_prompt: negativePrompt,
          width: Number(width),
          height: Number(height),
          steps: Number(steps),
          guidance_scale: Number(guidanceScale),
          batch_size: Number(batchSize),
          seed: randomSeed ? null : Number(seed),
          scheduler,
          loras: selectedLoras,
          vae_id: selectedVaeId ? Number(selectedVaeId) : null,
          embeddings: selectedEmbeddings,
          generation_mode: generationMode,
          denoising_strength: Number(denoisingStrength),
          input_image_asset_id:
            generationMode !== "text2img" ? inputImage?.asset_id ?? null : null,
          mask_image_asset_id: maskImageAssetId,
          architecture: selectedArchitecture,
          memory_profile: memoryProfile,
        }),
      });
      const body = await jsonResponse(response);
      if (!isGenerationJob(body)) {
        throw new Error("The generation request returned an unexpected response.");
      }
      setActiveJob(body);
    } catch (submitError) {
      setError(describeError(submitError));
    } finally {
      setSubmitting(false);
    }
  };

  const enqueueGeneration = async () => {
    setError(null);
    if (!selectedModelId || !prompt.trim()) {
      setError("Select a model and enter a prompt before adding a queue job.");
      return;
    }
    if (generationMode !== "text2img" && !inputImage) {
      setError("Choose a source image before adding this job to the queue.");
      return;
    }
    if (!selectedLorasAreValid) {
      setError(
        "A selected LoRA is no longer available or verified for SD 1.5. Remove it or confirm it in Model Library.",
      );
      return;
    }
    setSubmitting(true);
    try {
      const maskImageAssetId = generationMode === "inpaint" ? await uploadInpaintingMask() : null;
      const response = await fetch(`${baseUrl}/api/v1/generation/queue/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: Number(selectedModelId),
          prompt,
          negative_prompt: negativePrompt,
          width: Number(width),
          height: Number(height),
          steps: Number(steps),
          guidance_scale: Number(guidanceScale),
          batch_size: Number(batchSize),
          seed: randomSeed ? null : Number(seed),
          scheduler,
          loras: selectedLoras,
          vae_id: selectedVaeId ? Number(selectedVaeId) : null,
          embeddings: selectedEmbeddings,
          generation_mode: generationMode,
          denoising_strength: Number(denoisingStrength),
          input_image_asset_id:
            generationMode !== "text2img" ? inputImage?.asset_id ?? null : null,
          mask_image_asset_id: maskImageAssetId,
          architecture: selectedArchitecture,
          memory_profile: memoryProfile,
        }),
      });
      const body = await jsonResponse(response);
      if (!isGenerationJob(body)) {
        throw new Error("The queue returned an unexpected generation job.");
      }
      onOpenQueue();
    } catch (queueError) {
      setError(describeError(queueError));
    } finally {
      setSubmitting(false);
    }
  };

  const cancelGeneration = async () => {
    if (!activeJob) return;
    setCancelling(true);
    setError(null);
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/generation/jobs/${activeJob.id}/cancel`,
        { method: "POST" },
      );
      const body = await jsonResponse(response);
      if (!isGenerationJob(body)) {
        throw new Error("The cancellation request returned an unexpected response.");
      }
      setActiveJob(body);
    } catch (cancelError) {
      setError(describeError(cancelError));
      setCancelling(false);
    }
  };

  const previewJob = activeJob;
  const previewUrls = previewJob && baseUrl
    ? (previewJob.image_urls.length > 0 ? previewJob.image_urls : previewJob.image_url ? [previewJob.image_url] : [])
        .map((imageUrl) => `${baseUrl}${imageUrl}`)
    : [];

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  useEffect(() => {
    if (activeJob && previewUrls.length > 0) {
      notify(`${previewUrls.length} of ${activeJob.batch_size} images saved`, "success");
    }
  }, [activeJob?.id, activeJob?.batch_size, previewUrls.length]);

  const canGenerate =
    backendReady &&
    system?.cuda_available === true &&
    compatibleModels.length > 0 &&
    selectedModelId !== "" &&
    prompt.trim().length > 0 &&
    selectedLorasAreValid &&
    selectedVaeIsValid &&
    selectedEmbeddingsAreValid &&
    !submitting &&
    system?.current_generation_status === "idle" &&
    (generationMode !== "inpaint" || reusableMaskImageAssetId !== null || (maskRevision >= 0 && maskPaintedRef.current)) &&
    !(activeJob && isActive(activeJob.status));
  const canQueue =
    backendReady &&
    compatibleModels.length > 0 &&
    selectedModelId !== "" &&
    prompt.trim().length > 0 &&
    selectedLorasAreValid &&
    selectedVaeIsValid &&
    selectedEmbeddingsAreValid &&
    !submitting &&
    (generationMode !== "inpaint" || reusableMaskImageAssetId !== null || (maskRevision >= 0 && maskPaintedRef.current)) &&
    !(activeJob && isActive(activeJob.status));
  const controlsLocked =
    submitting ||
    (system !== null && system.current_generation_status !== "idle") ||
    Boolean(activeJob && isActive(activeJob.status));
  useEffect(() => {
    if (generationMode === "text2img" || controlsLocked) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void getCurrentWebview().onDragDropEvent((event) => {
      const payload = event.payload;
      if (payload.type === "enter") {
        setIsDraggingInput(true);
      } else if (payload.type === "leave") {
        setIsDraggingInput(false);
      } else if (payload.type === "drop") {
        setIsDraggingInput(false);
        const droppedPath = payload.paths[0];
        if (droppedPath) void registerInputImage(droppedPath);
      }
    }).then((stopListening) => {
      if (disposed) stopListening();
      else unlisten = stopListening;
    }).catch((listenError: unknown) => {
      if (!disposed) setError(describeError(listenError));
    });
    return () => {
      disposed = true;
      unlisten?.();
      setIsDraggingInput(false);
    };
  }, [controlsLocked, generationMode, registerInputImage]);
  const selectedDetails = activeJob;
  const toggleLora = (modelId: number, selected: boolean) => {
    setSelectedLoras((current) =>
      selected
        ? current.some((item) => item.model_id === modelId)
          ? current
          : [...current, { model_id: modelId, weight: 0.8 }]
        : current.filter((item) => item.model_id !== modelId),
    );
  };
  const toggleEmbedding = (modelId: number, enabled: boolean) => {
    setSelectedEmbeddings((current) =>
      enabled
        ? current.some((item) => item.model_id === modelId)
          ? current.map((item) =>
              item.model_id === modelId ? { ...item, enabled: true } : item,
            )
          : [...current, { model_id: modelId, enabled: true }]
        : current.filter((item) => item.model_id !== modelId),
    );
  };

  useEffect(() => {
    onSystemStatusChange(system);
  }, [onSystemStatusChange, system]);

  useEffect(() => {
    if (!promptDraft) return;
    setPrompt(promptDraft.prompt);
    setNegativePrompt(promptDraft.negativePrompt);
    setSelectedPromptPreset(null);
    if (promptDraft.settings) {
      const settings = promptDraft.settings;
      setSelectedModelId(settings.modelId);
      setWidth(settings.width);
      setHeight(settings.height);
      setMemoryProfile(settings.memoryProfile);
      setSteps(settings.steps);
      setBatchSize(settings.batchSize);
      setGuidanceScale(settings.guidanceScale);
      setRandomSeed(settings.randomSeed);
      setSeed(settings.seed);
      setScheduler(settings.scheduler);
      setSelectedVaeId(settings.selectedVaeId);
      setSelectedLoras(settings.selectedLoras);
      setSelectedEmbeddings(settings.selectedEmbeddings);
      setDenoisingStrength(settings.denoisingStrength);
      setImageAspectRatio(settings.imageAspectRatio);
      setImageLongEdge(settings.imageLongEdge);
      setInputImage(promptDraft.inputImage ?? null);
      setGenerationMode(
        promptDraft.inputImage ? settings.generationMode : "text2img",
      );
      setReusableMaskImageAssetId(
        promptDraft.inputImage && settings.generationMode === "inpaint"
          ? settings.maskImageAssetId
          : null,
      );
      setSelectedImagePreset(null);
    } else if (promptDraft.inputImage) {
      setInputImage(promptDraft.inputImage);
      setGenerationMode("inpaint");
      setDenoisingStrength("0.45");
      setSelectedImagePreset("inpaint-preserve");
      setReusableMaskImageAssetId(null);
      setImageAspectRatio("source");
      setImageLongEdge(String(Math.max(promptDraft.inputImage.width, promptDraft.inputImage.height)));
      const dimensions = imageToImageDimensions(promptDraft.inputImage.width, promptDraft.inputImage.height, selectedArchitecture);
      setWidth(String(dimensions.width));
      setHeight(String(dimensions.height));
      maskPaintedRef.current = false;
    }
    onPromptDraftApplied();
  }, [onPromptDraftApplied, promptDraft, selectedArchitecture]);

  return (
    <section className="generate-page" aria-label="Generate">

      {!backendReady && (
        <div className="generate-message error" role="alert">
          <strong>Local backend unavailable</strong>
          <span>Connect the backend to load models and generation status.</span>
        </div>
      )}
      {system && !system.cuda_available && (
        <div className="generate-message warning" role="status">
          <strong>CUDA generation is not ready</strong>
          <span>{system.runtime_error ?? "Install a compatible CUDA-enabled PyTorch build."}</span>
        </div>
      )}
      <div className="generate-layout">
        <form className="generation-form" onSubmit={(event) => void submitGeneration(event)}>
          <fieldset className="generation-controls" disabled={controlsLocked}>
          <label className="generation-field">
            <span>MODEL</span>
            <select
              onChange={(event) => {
                const nextId = event.currentTarget.value;
                setSelectedModelId(nextId);
                const nextModel = models.find(
                  (model) => String(model.id) === nextId,
                );
                const isSdxl = nextModel?.architecture === "Stable Diffusion XL";
                if (isSdxl) {
                  setMemoryProfile("balanced");
                }
                applyImageSize(
                  displayedAspectRatio as ImageAspectRatio,
                  Number(imageLongEdge),
                  generationMode,
                );
              }}
              value={selectedModelId}
            >
              <option value="">
                {compatibleModels.length
                  ? "Select a checkpoint"
                  : "No compatible checkpoint found"}
              </option>
              {compatibleModels.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.filename}
                </option>
              ))}
            </select>
            {compatibleModels.length === 0 && (
              <small>
                Import a verified Stable Diffusion 1.5 checkpoint in Model Library.
              </small>
            )}
          </label>
          {compatibleModels.length === 0 && (
            <div className="no-compatible-model">
              <strong>No compatible checkpoint is installed</strong>
              <span>
                Import a local Safetensors checkpoint and confirm its SD 1.5
                architecture in Model Library.
              </span>
              <button onClick={onOpenModelLibrary} type="button">
                Open Model Library
              </button>
            </div>
          )}
          {selectedModel && (
            <div className="selected-model-info">
              <strong>Selected · {selectedModel.filename}</strong>
              <span>
                {selectedModel.architecture} ·{" "}
                {selectedModel.architecture_source === "user_confirmed"
                  ? "user-confirmed"
                  : "inferred from metadata"}
              </span>
              {selectedModel.architecture === "Stable Diffusion XL" && (
                <span>
                  SDXL recommended preset · 1024×1024 · balanced model CPU offload
                </span>
              )}
              <code title={selectedModel.file_path}>{selectedModel.file_path}</code>
            </div>
          )}

          <section className="lora-selector" aria-label="Generation mode">
            <div className="lora-selector-heading">
              <div>
                <strong>Generation mode</strong>
                <span>Text-to-Image, Image-to-Image, or Inpainting</span>
              </div>
            </div>
            <div className="lora-options">
              <label className="lora-option">
                <input
                  checked={generationMode === "text2img"}
                  disabled={controlsLocked}
                  onChange={() => {
                    setGenerationMode("text2img");
                    applyImageSize(displayedAspectRatio as ImageAspectRatio, Number(imageLongEdge), "text2img");
                  }}
                  type="radio"
                  name="generation-mode"
                />
                <span><strong>Text-to-Image</strong><small>Generate from a prompt only</small></span>
              </label>
              <label className="lora-option">
                <input
                  checked={generationMode === "img2img"}
                  disabled={controlsLocked}
                  onChange={() => {
                    setGenerationMode("img2img");
                  setSelectedImagePreset(null);
                    if (inputImage) {
                      applyImageSize(imageAspectRatio, Number(imageLongEdge), "img2img");
                    }
                  }}
                  type="radio"
                  name="generation-mode"
                />
                <span><strong>Image-to-Image</strong><small>Transform a PNG, JPEG, or WebP reference</small></span>
              </label>
              <label className="lora-option">
                <input checked={generationMode === "inpaint"} disabled={controlsLocked}
                  onChange={() => {
                    setGenerationMode("inpaint");
                    setDenoisingStrength("0.45");
                    setSelectedImagePreset("inpaint-preserve");
                    if (inputImage) applyImageSize("source", Number(imageLongEdge), "inpaint");
                  }} type="radio" name="generation-mode" />
                <span><strong>Fix details (Inpainting)</strong><small>Paint over an area to regenerate only that part</small></span>
              </label>
            </div>
            {generationMode === "inpaint" && (
              <p className="inpaint-compat-note">
                Inpainting needs a checkpoint trained for inpainting. Most regular SD 1.5 and SDXL checkpoints do not include the required inpainting model; the app will explain if the selected checkpoint is incompatible.
              </p>
            )}

            {generationMode === "img2img" && (
              <section className="i2i-model-recommendation" aria-label="Image-to-Image model recommendations">
                <div>
                  <strong>Recommended checkpoints</strong>
                  <p>
                    For an easier start on 8 GB VRAM, try Stable Diffusion 1.5. Choose SDXL when your image style or add-ons require it; SDXL uses more memory.
                  </p>
                </div>
                {imageToImageModels.length > 0 ? (
                  <div className="i2i-model-options">
                    {imageToImageModels.slice(0, 4).map((model) => (
                      <button
                        aria-pressed={String(model.id) === selectedModelId}
                        className={String(model.id) === selectedModelId ? "selected" : ""}
                        key={model.id}
                        onClick={() => setSelectedModelId(String(model.id))}
                        title={`${model.filename} · ${model.architecture}`}
                        type="button"
                      >
                        <strong>{model.filename}</strong>
                        <small>{model.architecture}</small>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="i2i-model-empty">
                    <span>Import a supported SD 1.5 or SDXL checkpoint to see recommendations.</span>
                    <button onClick={onOpenModelLibrary} type="button">Open Model Library</button>
                  </div>
                )}
              </section>
            )}

            {generationMode !== "text2img" && (
              <div className="lora-strength-list">
                <button
                  className={`input-image-dropzone${isDraggingInput ? " dragging" : ""}`}
                  disabled={controlsLocked}
                  onClick={() => void chooseInputImage()}
                  type="button"
                >
                  <span className="input-image-drop-icon" aria-hidden="true">↑</span>
                  <strong>{inputImage ? "Replace input image" : "Choose or drop an image"}</strong>
                  <small>PNG, JPEG, or WebP · Drop a file anywhere in this window</small>
                </button>
                {inputImage && (
                  <div className="lora-strength">
                    <div>
                      <strong>{inputImage.filename}</strong>
                      <button
                        disabled={controlsLocked}
                        onClick={() => {
                          setInputImage(null);
                          setReusableMaskImageAssetId(null);
                          setSelectedImagePreset(null);
                        }}
                        type="button"
                      >
                        Clear
                      </button>
                    </div>
                    <small>
                      {inputImage.width}×{inputImage.height} · SHA-256 {inputImage.sha256.slice(0, 12)}
                    </small>
                    {generationMode === "img2img" ? (
                      <img className="input-image-preview" alt="Selected image-to-image input"
                        src={`${baseUrl}/api/v1/generation/input-image/${inputImage.asset_id}/preview`} />
                    ) : (
                      <div className="inpaint-canvas-wrap">
                        <img alt="Image to repair" src={`${baseUrl}/api/v1/generation/input-image/${inputImage.asset_id}/preview`} />
                        <canvas ref={maskCanvasRef} aria-label="Paint over the area to repair"
                          onPointerDown={(event) => { drawingMaskRef.current = true; event.currentTarget.setPointerCapture(event.pointerId); paintMaskAtPointer(event); }}
                          onPointerMove={(event) => { if (drawingMaskRef.current) paintMaskAtPointer(event); }}
                          onPointerUp={() => { drawingMaskRef.current = false; }}
                          onPointerCancel={() => { drawingMaskRef.current = false; }} />
                      </div>
                    )}
                    {generationMode === "inpaint" && (
                      <div className="inpaint-tools">
                        <label>Brush size · {maskBrushSize}px
                          <input type="range" min="8" max="160" step="4" value={maskBrushSize}
                            disabled={controlsLocked} onChange={(event) => setMaskBrushSize(Number(event.currentTarget.value))} />
                        </label>
                        <button type="button" disabled={controlsLocked} onClick={() => {
                          const canvas = maskCanvasRef.current;
                          const context = canvas?.getContext("2d");
                          if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height);
                          setReusableMaskImageAssetId(null);
                          maskPaintedRef.current = false;
                          setMaskRevision((revision) => revision + 1);
                        }}>Clear mask</button>
                        <small>Paint the entire area to change. The rest of the image stays protected.</small>
                      </div>
                    )}
                  </div>
                )}
                {generationMode === "inpaint" && inputImage && (
                  <div className="image-similarity-presets">
                    <div>
                      <strong>How much should the masked area change?</strong>
                      <span>For an outfit change, mask the whole garment and choose Replace area.</span>
                    </div>
                    <div className="image-similarity-options">
                      <button
                        aria-pressed={selectedImagePreset === "inpaint-preserve"}
                        className={selectedImagePreset === "inpaint-preserve" ? "selected" : ""}
                        disabled={controlsLocked}
                        onClick={() => applyInpaintPreset("preserve")}
                        type="button"
                      >
                        Keep close <small>Strength 0.45</small>
                      </button>
                      <button
                        aria-pressed={selectedImagePreset === "inpaint-repair"}
                        className={selectedImagePreset === "inpaint-repair" ? "selected" : ""}
                        disabled={controlsLocked}
                        onClick={() => applyInpaintPreset("repair")}
                        type="button"
                      >
                        Repair details <small>Strength 0.65</small>
                      </button>
                      <button
                        aria-pressed={selectedImagePreset === "inpaint-replace"}
                        className={selectedImagePreset === "inpaint-replace" ? "selected" : ""}
                        disabled={controlsLocked}
                        onClick={() => applyInpaintPreset("replace")}
                        type="button"
                      >
                        Replace area <small>Strength 0.80</small>
                      </button>
                    </div>
                  </div>
                )}
                {generationMode === "img2img" && <div className="image-similarity-presets">
                  <div>
                    <strong>How much should change?</strong>
                    <span>Choose how strongly the prompt can change the input image.</span>
                  </div>
                  <div className="image-similarity-options">
                    <button
                      aria-pressed={selectedImagePreset === "preserve"}
                      className={selectedImagePreset === "preserve" ? "selected" : ""}
                      disabled={!inputImage || controlsLocked}
                      onClick={() => applyImagePreset("preserve")}
                      type="button"
                    >
                      Keep very close <small>Strength 0.22</small>
                    </button>
                    <button
                      aria-pressed={selectedImagePreset === "subtle"}
                      className={selectedImagePreset === "subtle" ? "selected" : ""}
                      disabled={!inputImage || controlsLocked}
                      onClick={() => applyImagePreset("subtle")}
                      type="button"
                    >
                      Subtle changes <small>Strength 0.35</small>
                    </button>
                    <button
                      aria-pressed={selectedImagePreset === "major"}
                      className={selectedImagePreset === "major" ? "selected" : ""}
                      disabled={!inputImage || controlsLocked}
                      onClick={() => applyImagePreset("major")}
                      type="button"
                    >
                      Major changes <small>Strength 0.80</small>
                    </button>
                  </div>
                </div>}
                <label>
                  <span>Denoising strength · {Number(denoisingStrength).toFixed(2)}</span>
                  <input
                    disabled={controlsLocked}
                    max="1"
                    min="0"
                    onChange={(event) => {
                      setDenoisingStrength(event.currentTarget.value);
                      setSelectedImagePreset(null);
                    }}
                    step="0.05"
                    type="range"
                    value={denoisingStrength}
                  />
                  <small>Lower preserves more detail; higher permits larger visual changes.</small>
                </label>
              </div>
            )}
          </section>

          <div className="image-size-presets">
            <label>
              <span>Aspect ratio</span>
              <select
                disabled={controlsLocked || (generationMode !== "text2img" && !inputImage)}
                onChange={(event) =>
                  applyImageSize(
                    event.currentTarget.value as ImageAspectRatio,
                    Number(imageLongEdge),
                  )
                }
                value={displayedAspectRatio}
              >
                {generationMode !== "text2img" && (
                  <option value="source">{inputImage ? "Match input" : "Match input (upload first)"}</option>
                )}
                {imageAspectRatios.filter((ratio) => ratio.value !== "source").map((ratio) => (
                  <option key={ratio.value} value={ratio.value}>{ratio.label}</option>
                ))}
              </select>
            </label>
            <label>
              <span>Long edge resolution</span>
              <select
                disabled={controlsLocked || (generationMode !== "text2img" && !inputImage)}
                onChange={(event) =>
                  (() => {
                    const edge = Number(event.currentTarget.value);
                    applyImageSize(displayedAspectRatio as ImageAspectRatio, edge);
                    if (edge >= 1536) setMemoryProfile("low_vram");
                  })()
                }
                value={imageLongEdge}
              >
                {!imageLongEdges.includes(Number(imageLongEdge)) && (
                  <option key="custom-resolution" value={imageLongEdge}>
                    {imageLongEdge}px{inputImage ? " · Match input resolution" : " · Saved resolution"}
                  </option>
                )}
                {imageLongEdges.map((edge) => (
                  <option key={edge} value={edge}>{edge === 1920 ? "1920px · Full HD long edge" : `${edge}px`}</option>
                ))}
              </select>
            </label>
            <small>Output: {width} × {height} px · multiples of 8 · high resolutions use more VRAM and RAM{Math.max(Number(width), Number(height)) >= 1536 ? " · Low VRAM sequential CPU offload selected; generation may be much slower or still run out of memory" : Math.max(Number(width), Number(height)) > 1024 ? " · above 1024 px may exceed 8 GB VRAM" : ""}{generationMode === "img2img" ? " · ratio changes center-crop the input" : ""}</small>
          </div>

          <section className="prompt-presets" aria-label="Prompt templates">
            <div className="prompt-presets-heading">
              <div>
                <strong>Prompt templates</strong>
                <span>Apply a style, then replace [subject] and edit any setting.</span>
              </div>
              {selectedPromptPreset && <small>Template applied</small>}
            </div>
            <div className="prompt-preset-list">
              {promptPresets.map((preset) => (
                <button
                  aria-pressed={selectedPromptPreset === preset.id}
                  className={`prompt-preset${selectedPromptPreset === preset.id ? " selected" : ""}`}
                  key={preset.id}
                  onClick={() => applyPromptPreset(preset.id)}
                  type="button"
                >
                  <strong>{preset.name}</strong>
                  <span>{preset.description}</span>
                </button>
              ))}
            </div>
          </section>

          <label className="generation-field">
            <span>POSITIVE PROMPT</span>
            <textarea
              autoComplete="off"
              className="prompt-textarea"
              onChange={(event) => setPrompt(event.currentTarget.value)}
              placeholder="Describe the image you want to create..."
              required
              rows={8}
              value={prompt}
            />
          </label>
          <label className="generation-field">
            <span>NEGATIVE PROMPT</span>
            <textarea
              autoComplete="off"
              onChange={(event) => setNegativePrompt(event.currentTarget.value)}
              placeholder="Optional details to avoid..."
              rows={3}
              value={negativePrompt}
            />
          </label>

          <section className="generation-batch-control" aria-label="Images per prompt">
            <div className="generation-batch-heading">
              <span>IMAGES PER PROMPT</span>
              <small>{batchSize} {batchSize === "1" ? "image" : "images"}</small>
            </div>
            <div className="generation-batch-options" role="group" aria-label="Choose number of images">
              {Array.from({ length: 10 }, (_, index) => index + 1).map((count) => (
                <button
                  aria-pressed={batchSize === String(count)}
                  className={batchSize === String(count) ? "selected" : ""}
                  disabled={controlsLocked}
                  key={count}
                  onClick={() => setBatchSize(String(count))}
                  type="button"
                >
                  {count}
                </button>
              ))}
            </div>
            <small className="generation-batch-note">Generated one at a time; more images take longer.</small>
          </section>
          <section className="generation-detail-control" aria-label="Generation detail">
            <div>
              <strong>DETAIL</strong>
              <small>Higher steps take longer; above 40, results may improve only slightly.</small>
            </div>
            <div className="generation-detail-options" role="group" aria-label="Choose detail level">
              {[
                { label: "Fast", steps: 20 },
                { label: "Balanced", steps: 30 },
                { label: "Detailed", steps: 40 },
                { label: "Super Detail", steps: 80 },
                { label: "Extreme Detail", steps: 120 },
              ].map((option) => (
                <button
                  aria-pressed={Number(steps) === option.steps}
                  className={Number(steps) === option.steps ? "selected" : ""}
                  disabled={controlsLocked}
                  key={option.label}
                  onClick={() => setSteps(String(option.steps))}
                  type="button"
                >
                  {option.label}<small>{option.steps} steps</small>
                </button>
              ))}
            </div>
          </section>
          <details className="advanced-settings generation-advanced">
            <summary>
              <span>Advanced options</span>
              <small>VAE · LoRA · Embeddings · steps · scheduler</small>
            </summary>
            <div className="generation-advanced-content">
          <label className="generation-field">
            <span>VAE</span>
            <select
              value={selectedVaeId}
              onChange={(event) => setSelectedVaeId(event.currentTarget.value)}
              disabled={controlsLocked}
            >
              <option value="">Automatic · checkpoint default</option>
              {compatibleVaes.map((vae) => (
                <option key={vae.id} value={vae.id}>
                  {vae.filename}
                </option>
              ))}
            </select>
            {selectedVaeId ? (
              <small>
                External VAE ·{" "}
                {compatibleVaes.find((vae) => String(vae.id) === selectedVaeId)?.filename ??
                  "Unavailable"}
              </small>
            ) : (
              <small>
                Automatic · the checkpoint's original VAE remains active
              </small>
            )}
            {system && system.vae_status !== "automatic" && (
              <small>
                Loaded VAE · {system.vae_filename ?? `VAE #${system.vae_model_id ?? ""}`}
              </small>
            )}
            {!selectedVaeIsValid && (
              <small className="lora-selection-error" role="alert">
                The selected VAE is unavailable or unverified.
              </small>
            )}
          </label>

          <section className="lora-selector" aria-label="Embedding selection">
            <div className="lora-selector-heading">
              <div>
                <strong>Embeddings</strong>
                <span>
                  Optional ·{" "}
                  {selectedArchitecture === "Stable Diffusion XL"
                    ? "SDXL embeddings unsupported"
                    : "SD 1.5 textual inversion"}
                </span>
              </div>
              {selectedEmbeddings.length > 0 && (
                <button
                  disabled={controlsLocked}
                  onClick={() => setSelectedEmbeddings([])}
                  type="button"
                >
                  Reset
                </button>
              )}
            </div>
            {embeddings.length === 0 ? (
              <div className="lora-empty">
                <span>No embeddings registered yet.</span>
                <button onClick={onOpenModelLibrary} type="button">
                  Open Model Library
                </button>
              </div>
            ) : (
              <div className="lora-options">
                {embeddings.map((model) => {
                  const compatible = compatibleEmbeddings.some((item) => item.id === model.id);
                  const checked = selectedEmbeddings.some(
                    (item) => item.model_id === model.id && item.enabled,
                  );
                  return (
                    <label
                      className={`lora-option ${compatible ? "" : "unverified"}`}
                      key={model.id}
                    >
                      <input
                        checked={checked}
                        disabled={!compatible || controlsLocked}
                        onChange={(event) =>
                          toggleEmbedding(model.id, event.currentTarget.checked)
                        }
                        type="checkbox"
                      />
                      <span>
                        <strong>{model.filename}</strong>
                        <small>
                          Trigger:{" "}
                          {model.trigger_tokens?.length
                            ? model.trigger_tokens.join(", ")
                            : "Not verified"}
                        </small>
                        <small>
                          {compatible
                            ? `${model.architecture} · ${model.architecture_source === "user_confirmed" ? "user-confirmed" : "inferred"}`
                            : model.file_exists
                              ? "Unknown or unverified · confirm in Model Library"
                              : "Missing file"}
                        </small>
                      </span>
                    </label>
                  );
                })}
              </div>
            )}
            {!selectedEmbeddingsAreValid && (
              <small className="lora-selection-error" role="alert">
                A selected embedding is unavailable or missing a verified trigger token.
              </small>
            )}
          </section>

          <section className="lora-selector" aria-label="LoRA selection">
            <div className="lora-selector-heading">
              <div>
                <strong>LoRAs</strong>
                <span>
                  Optional · {selectedArchitecture ?? "select an architecture"}
                </span>
              </div>
              <button
                disabled={selectedLoras.length === 0}
                onClick={() => setSelectedLoras([])}
                type="button"
              >
                Reset
              </button>
            </div>
            {loras.length === 0 ? (
              <div className="lora-empty">
                <span>No LoRAs registered yet.</span>
                <button onClick={onOpenModelLibrary} type="button">
                  Open Model Library
                </button>
              </div>
            ) : (
              <div className="lora-options">
                {loras.map((model) => {
                  const compatible = compatibleLoras.some(
                    (item) => item.id === model.id,
                  );
                  const checked = selectedLoras.some(
                    (item) => item.model_id === model.id,
                  );
                  return (
                    <label
                      className={`lora-option ${compatible ? "" : "unverified"}`}
                      key={model.id}
                    >
                      <input
                        checked={checked}
                        disabled={!compatible}
                        onChange={(event) =>
                          toggleLora(model.id, event.currentTarget.checked)
                        }
                        type="checkbox"
                      />
                      <span>
                        <strong>{model.filename}</strong>
                        <small>
                          {compatible
                            ? `${model.architecture} · ${model.architecture_source === "user_confirmed" ? "user-confirmed" : "inferred"}`
                            : `${model.architecture} · verify in Model Library`}
                        </small>
                      </span>
                    </label>
                  );
                })}
              </div>
            )}
            {selectedLoras.length > 0 && (
              <div className="lora-strength-list">
                {selectedLoras.map((selection) => {
                  const model = loras.find(
                    (item) => item.id === selection.model_id,
                  );
                  return (
                    <div className="lora-strength" key={selection.model_id}>
                      <div>
                        <strong>{model?.filename ?? `Missing LoRA #${selection.model_id}`}</strong>
                        <button
                          aria-label={`Remove ${model?.filename ?? "missing LoRA"}`}
                          onClick={() => toggleLora(selection.model_id, false)}
                          type="button"
                        >
                          Remove
                        </button>
                      </div>
                      <label>
                        <span>Strength · {selection.weight.toFixed(2)}</span>
                        <input
                          max="2"
                          min="0"
                          onChange={(event) => {
                            const weight = Number(event.currentTarget.value);
                            setSelectedLoras((current) =>
                              current.map((item) =>
                                item.model_id === selection.model_id
                                  ? { ...item, weight }
                                  : item,
                              ),
                            );
                          }}
                          step="0.05"
                          type="range"
                          value={selection.weight}
                        />
                      </label>
                    </div>
                  );
                })}
              </div>
            )}
            {!selectedLorasAreValid && (
              <small className="lora-selection-error" role="alert">
                A selected LoRA is unavailable or unverified. Remove it or confirm
                Stable Diffusion 1.5 in Model Library.
              </small>
            )}
          </section>

          <section className="generation-settings">
            <h3>Generation settings</h3>
            <div className="settings-grid">
              <label className="generation-field compact">
                <span>WIDTH</span>
                <input
                  max="1920"
                  min="256"
                  onChange={(event) => {
                    setWidth(event.currentTarget.value);
                    if (Number(event.currentTarget.value) >= 1536 || Number(height) >= 1536) setMemoryProfile("low_vram");
                  }}
                  step="8"
                  type="number"
                  value={width}
                />
              </label>
              <label className="generation-field compact">
                <span>HEIGHT</span>
                <input
                  max="1920"
                  min="256"
                  onChange={(event) => {
                    setHeight(event.currentTarget.value);
                    if (Number(event.currentTarget.value) >= 1536 || Number(width) >= 1536) setMemoryProfile("low_vram");
                  }}
                  step="8"
                  type="number"
                  value={height}
                />
              </label>
              <label className="generation-field compact">
                <span>STEPS</span>
                <input
                  max="100"
                  min="1"
                  onChange={(event) => setSteps(event.currentTarget.value)}
                  type="number"
                  value={steps}
                />
              </label>
              <label className="generation-field compact">
                <span>CFG SCALE</span>
                <input
                  max="30"
                  min="0"
                  onChange={(event) => setGuidanceScale(event.currentTarget.value)}
                  step="0.5"
                  type="number"
                  value={guidanceScale}
                />
              </label>
              <label className="generation-field compact">
                <span>SCHEDULER</span>
                <select
                  onChange={(event) =>
                    isSchedulerName(event.currentTarget.value) &&
                    setScheduler(event.currentTarget.value)
                  }
                  value={scheduler}
                >
                  {schedulers.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>
              {selectedArchitecture === "Stable Diffusion XL" && (
                <label className="generation-field compact">
                  <span>MEMORY PROFILE</span>
                  <select
                    onChange={(event) =>
                      setMemoryProfile(
                        event.currentTarget.value === "low_vram"
                          ? "low_vram"
                          : "balanced",
                      )
                    }
                    value={memoryProfile}
                  >
                    <option value="balanced">Balanced · model CPU offload</option>
                    <option value="low_vram">Low VRAM · sequential CPU offload</option>
                  </select>
                </label>
              )}
              <div className="generation-field compact seed-field">
                <span>SEED</span>
                <label className="random-seed">
                  <input
                    checked={randomSeed}
                    onChange={(event) => setRandomSeed(event.currentTarget.checked)}
                    type="checkbox"
                  />
                  Random seed
                </label>
                <input
                  disabled={randomSeed}
                  max="4294967295"
                  min="0"
                  onChange={(event) => setSeed(event.currentTarget.value)}
                  type="number"
                  value={seed}
                />
              </div>
            </div>
          </section>
            </div>
          </details>
          </fieldset>
          <div className="generation-action-bar">
            <button className="generate-button" disabled={!canGenerate} type="submit">
              {submitting ? "Starting generation..." : `Generate ${batchSize === "1" ? "image" : `${batchSize} images`}`}
            </button>
            <button
              className="queue-generation-button"
              disabled={!canQueue}
              onClick={() => void enqueueGeneration()}
              type="button"
            >
              Add to generation queue
            </button>
            {!system?.cuda_available && (
              <p className="generate-blocked-note">
                Generation is disabled until a CUDA-enabled PyTorch runtime is detected.
              </p>
            )}
          </div>
        </form>

        <div className="generation-output">
          <div className="output-panel">
            <div className="output-panel-heading">
              <span>PREVIEW</span>
              {previewJob && (
                <span className={`job-status status-${previewJob.status}`}>
                  {previewJob.status}
                </span>
              )}
            </div>
            {activeJob && isActive(activeJob.status) ? (
              <div className="generation-progress" aria-live="polite">
                <BatchGenerationProgress
                  baseUrl={baseUrl}
                  cancelling={cancelling}
                  job={activeJob}
                  key={activeJob.id}
                  onCancel={() => void cancelGeneration()}
                  onOpenImage={(imageIndex) => {
                    setImageViewIndex(imageIndex);
                    setImageZoom(1);
                    setImageViewJob(activeJob);
                  }}
                />
              </div>
            ) : previewUrls.length > 0 ? (
              <div className={`generated-image-grid count-${Math.min(previewUrls.length, 4)}`}>
                {previewUrls.map((url, index) => (
                  <button
                    aria-label={`Open generated image ${index + 1} of ${previewUrls.length}`}
                    className="generated-image-open"
                    key={url}
                    onClick={() => {
                      setImageViewIndex(index);
                      setImageZoom(1);
                      setImageViewJob(previewJob);
                    }}
                    type="button"
                  >
                    <img
                      alt={`Generated image ${index + 1} for prompt: ${previewJob?.prompt ?? ""}`}
                      className="generated-image"
                      src={url}
                    />
                    <span className="generated-image-number">{index + 1}</span>
                  </button>
                ))}
              </div>
            ) : previewJob?.status === "failed" ? (
              <div className="output-empty error">
                <h2>Generation failed</h2>
                <p>{previewJob.error ?? "The inference runtime reported an error."}</p>
              </div>
            ) : previewJob?.status === "cancelled" ? (
              <div className="output-empty">
                <h2>Generation cancelled</h2>
                <p>No image was saved for this job.</p>
              </div>
            ) : (
              <div className="output-empty">
                <span className="empty-orbit" aria-hidden="true" />
                <h2>Your result appears here</h2>
                <p>Generated PNG files are saved in the local gallery.</p>
              </div>
            )}
            {activeJob?.status === "completed" && (
              <div className="generation-result-meta">
                <span>SEED {activeJob.seed}</span>
                <span>{activeJob.width} × {activeJob.height}</span>
                <span>
                  {formatDuration(activeJob.duration_seconds, activeJob.status)}
                </span>
              </div>
            )}
          </div>

          {selectedDetails && (
            <div className="selected-generation-details">
              <div>
                <span>MODEL</span>
                <strong>{selectedDetails.model_filename}</strong>
              </div>
              <div>
                <span>GENERATION</span>
                <strong>
                  {(selectedDetails.architecture ?? "Stable Diffusion 1.5")} · {selectedDetails.memory_profile === "low_vram" ? "low VRAM" : "balanced"}
                </strong>
              </div>
              <div>
                <span>GENERATION</span>
                <strong>
                  Seed {selectedDetails.seed} · {selectedDetails.width}×
                  {selectedDetails.height} · {selectedDetails.steps} steps · CFG{" "}
                  {selectedDetails.guidance_scale} · Batch{" "}
                  {selectedDetails.batch_size}
                </strong>
              </div>
              <div>
                <span>LORAS</span>
                <strong>
                  {selectedDetails.loras.length
                    ? selectedDetails.loras
                        .map(
                          (lora) =>
                            `${lora.filename} · ${lora.weight.toFixed(2)}`,
                        )
                        .join(", ")
                    : "None"}
                </strong>
              </div>
              <div>
                <span>EMBEDDINGS</span>
                <strong>
                  {selectedDetails.embeddings?.length
                    ? selectedDetails.embeddings
                        .filter((embedding) => embedding.enabled)
                        .map(
                          (embedding) =>
                            `${embedding.filename} · ${embedding.trigger_tokens.join(", ")}`,
                        )
                        .join(", ") || "None"
                    : "None"}
                </strong>
              </div>
              <div>
                <span>VAE</span>
                <strong>
                  {selectedDetails.vae.mode === "external"
                    ? `${selectedDetails.vae.filename ?? "Missing VAE"}${selectedDetails.vae.sha256 ? ` · ${selectedDetails.vae.sha256.slice(0, 12)}` : ""}`
                    : "Automatic · checkpoint default"}
                </strong>
              </div>
              <div>
                <span>DATE · DURATION</span>
                <strong>
                  {formatDate(selectedDetails.created_at)} ·{" "}
                  {formatDuration(
                    selectedDetails.duration_seconds,
                    selectedDetails.status,
                  )}
                </strong>
              </div>
              <div>
                <span>PROMPT</span>
                <p>{selectedDetails.prompt}</p>
              </div>
              <div>
                <span>NEGATIVE PROMPT</span>
                <p>{selectedDetails.negative_prompt || "None"}</p>
              </div>
            </div>
          )}

        </div>
      </div>
      {imageViewJob?.image_url && (
        <div
          aria-label="Full-size generated image"
          aria-modal="true"
          className="image-lightbox"
          role="dialog"
        >
          <div className="image-lightbox-panel">
            <div className="image-lightbox-heading">
              <strong>{imageViewJob.model_filename}</strong>
              <div className="image-viewer-controls">
                <button aria-label="Zoom out" disabled={imageZoom <= 0.5} onClick={() => setImageZoom((zoom) => Math.max(0.5, Number((zoom - 0.25).toFixed(2))))} type="button">−</button>
                <span>{Math.round(imageZoom * 100)}%</span>
                <button aria-label="Zoom in" disabled={imageZoom >= 4} onClick={() => setImageZoom((zoom) => Math.min(4, Number((zoom + 0.25).toFixed(2))))} type="button">+</button>
                <button className="image-viewer-reset" onClick={() => setImageZoom(1)} type="button">Reset</button>
              </div>
              <button
                aria-label="Close image preview"
                className="image-viewer-close"
                onClick={() => setImageViewJob(null)}
                type="button"
              >
                ×
              </button>
            </div>
            <div className="image-lightbox-image-viewport">
              <img
                alt={`Generated image for prompt: ${imageViewJob.prompt}`}
                src={`${baseUrl}${imageViewJob.image_urls[imageViewIndex] ?? imageViewJob.image_url}`}
                style={{ transform: `scale(${imageZoom})` }}
              />
            </div>
            <p>{imageViewJob.prompt}</p>
          </div>
        </div>
      )}
    </section>
  );
}
