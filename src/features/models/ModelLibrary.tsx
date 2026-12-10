import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { notify } from "../../notifications";
import type { ModelListResponse, ModelSummary, ModelType } from "./modelTypes";
import "./ModelLibrary.css";

interface ModelLibraryProps {
  baseUrl: string;
  backendReady: boolean;
  onModelsChanged: () => void;
  onOpenRuntimeSettings: () => void;
}

type ModelSort = "recent" | "oldest" | "name" | "size";

interface ModelRuntime {
  model_id: number | null;
  model_filename: string | null;
  status:
    | "unloaded"
    | "loaded"
    | "loading"
    | "unloading"
    | "error";
  generation_status: string;
}

const modelTypeLabels: Record<ModelType, string> = {
  checkpoint: "Checkpoint",
  lora: "LoRA",
  vae: "VAE",
  embedding: "Embedding",
  controlnet: "ControlNet",
};

const modelTypes = Object.keys(modelTypeLabels) as ModelType[];
const architectures = [
  "Stable Diffusion 1.5",
  "Stable Diffusion 1.x (version unverified)",
  "Stable Diffusion XL",
  "Flux",
  "Unknown",
];
const modelSorts: ModelSort[] = ["recent", "oldest", "name", "size"];

function isModelType(value: string): value is ModelType {
  return Object.prototype.hasOwnProperty.call(modelTypeLabels, value);
}

function isModelSort(value: string): value is ModelSort {
  return modelSorts.some((sort) => sort === value);
}

function isModelSummary(value: unknown): value is ModelSummary {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const model = value as Record<string, unknown>;
  return (
    typeof model.id === "number" &&
    typeof model.filename === "string" &&
    typeof model.file_size_bytes === "number" &&
    typeof model.architecture === "string" &&
    ["inferred", "user_confirmed", "legacy", "unknown"].includes(
      String(model.architecture_source),
    ) &&
    typeof model.model_type === "string" &&
    isModelType(model.model_type) &&
    typeof model.imported_at === "string" &&
    typeof model.file_path === "string" &&
    typeof model.file_exists === "boolean" &&
    (typeof model.provider === "string" || model.provider === null) &&
    (typeof model.creator === "string" || model.creator === null) &&
    (typeof model.source_url === "string" || model.source_url === null) &&
    (typeof model.version === "string" || model.version === null) &&
    (typeof model.license_name === "string" || model.license_name === null) &&
    (typeof model.provider_model_id === "string" ||
      model.provider_model_id === null) &&
    typeof model.sha256 === "string" &&
    (model.preview_images === undefined ||
      (Array.isArray(model.preview_images) &&
        model.preview_images.every((image) => typeof image === "string"))) &&
    (model.trigger_tokens === undefined ||
      (Array.isArray(model.trigger_tokens) &&
        model.trigger_tokens.every((token) => typeof token === "string")))
  );
}

function isModelRuntime(value: unknown): value is ModelRuntime {
  if (typeof value !== "object" || value === null) return false;
  const runtime = value as Record<string, unknown>;
  return (
    (typeof runtime.model_id === "number" || runtime.model_id === null) &&
    (typeof runtime.model_filename === "string" ||
      runtime.model_filename === null) &&
    [
      "unloaded",
      "loaded",
      "loading",
      "unloading",
      "error",
    ].includes(String(runtime.status)) &&
    typeof runtime.generation_status === "string"
  );
}

function isModelListResponse(value: unknown): value is ModelListResponse {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const response = value as Record<string, unknown>;
  return (
    Array.isArray(response.items) &&
    response.items.every(isModelSummary) &&
    typeof response.storage_directory === "string"
  );
}

function isModelImportResponse(
  value: unknown,
): value is { model: ModelSummary } {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  return isModelSummary((value as Record<string, unknown>).model);
}

async function responseError(response: Response): Promise<string> {
  const payload: unknown = await response.json();
  if (
    typeof payload === "object" &&
    payload !== null &&
    "detail" in payload &&
    typeof payload.detail === "string"
  ) {
    return payload.detail;
  }
  return `Request failed with HTTP ${response.status}.`;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function formatFileSize(size: number): string {
  if (size < 1024) {
    return `${size} B`;
  }
  const units = ["KB", "MB", "GB", "TB"];
  let unitIndex = -1;
  let displaySize = size;
  do {
    displaySize /= 1024;
    unitIndex += 1;
  } while (displaySize >= 1024 && unitIndex < units.length - 1);
  return `${displaySize.toFixed(displaySize < 10 ? 1 : 0)} ${units[unitIndex]}`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unknown date" : date.toLocaleString();
}

function ModelCard({
  model,
  baseUrl,
  runtime,
  confirming,
  confirmingArchitecture,
  removing,
  runtimeBusy,
  onRemove,
  onCancelRemove,
  onConfirmRemove,
  onConfirmRemoveFromDisk,
  onAskConfirmArchitecture,
  onCancelConfirmArchitecture,
  onConfirmArchitecture,
  onLoad,
  onUnload,
}: {
  model: ModelSummary;
  baseUrl: string;
  runtime: ModelRuntime;
  confirming: boolean;
  confirmingArchitecture: boolean;
  removing: boolean;
  runtimeBusy: boolean;
  onRemove: () => void;
  onCancelRemove: () => void;
  onConfirmRemove: () => void;
  onConfirmRemoveFromDisk: () => void;
  onAskConfirmArchitecture: () => void;
  onCancelConfirmArchitecture: () => void;
  onConfirmArchitecture: () => void;
  onLoad: () => void;
  onUnload: () => void;
}) {
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [previewFailed, setPreviewFailed] = useState(false);
  const previews = (model.preview_images ?? []).map(
    (_preview, index) => `${baseUrl}/api/v1/models/${model.id}/preview/${index}`,
  );
  const hasPreview = previews.length > 0 && !previewFailed;
  useEffect(() => {
    if (previewIndex === null) return;
    const handlePreviewKeys = (event: KeyboardEvent) => {
      if (event.key === "Escape") setPreviewIndex(null);
      if (event.key === "ArrowRight") {
        setPreviewIndex((current) => current === null
          ? null
          : (current + 1) % previews.length);
      }
      if (event.key === "ArrowLeft") {
        setPreviewIndex((current) => current === null
          ? null
          : (current - 1 + previews.length) % previews.length);
      }
    };
    window.addEventListener("keydown", handlePreviewKeys);
    return () => window.removeEventListener("keydown", handlePreviewKeys);
  }, [previewIndex, previews.length]);
  const canLoad =
    model.file_exists &&
    model.model_type === "checkpoint" &&
    ["Stable Diffusion 1.5", "Stable Diffusion XL"].includes(
      model.architecture,
    ) &&
    model.architecture_source !== "legacy" &&
    model.architecture_source !== "unknown";
  const needsArchitectureConfirmation =
    model.file_exists &&
    ["checkpoint", "lora", "vae"].includes(model.model_type) &&
    model.architecture_source !== "user_confirmed" &&
    model.architecture !== "Stable Diffusion XL" &&
    model.architecture !== "Flux";
  const isLoaded = runtime.model_id === model.id && runtime.status === "loaded";
  const compatibility = !model.file_exists
    ? "Unavailable · file missing"
    : model.model_type === "lora"
      ? model.architecture === "Stable Diffusion 1.5" &&
        ["inferred", "user_confirmed"].includes(model.architecture_source)
        ? `Usable · SD 1.5 LoRA · ${model.architecture_source.replace("_", " ")}`
        : model.architecture === "Stable Diffusion 1.x (version unverified)"
          ? "Unverified · confirm SD 1.5 before use"
          : "Unverified · confirm SD 1.5 before use"
      : model.model_type === "vae"
        ? model.architecture === "Stable Diffusion 1.5" &&
          ["inferred", "user_confirmed"].includes(model.architecture_source)
          ? `Compatible · SD 1.5 VAE · ${model.architecture_source.replace("_", " ")}`
          : model.architecture === "Stable Diffusion XL" || model.architecture === "Flux"
            ? "Incompatible · not an SD 1.5 VAE"
            : "Unknown · confirm SD 1.5 before use"
      : model.model_type === "embedding"
        ? model.architecture === "Stable Diffusion 1.5" &&
          ["inferred", "user_confirmed"].includes(model.architecture_source)
          ? (model.trigger_tokens?.length ?? 0) > 0
            ? `Compatible · SD 1.5 embedding · trigger ${model.trigger_tokens.join(", ")}`
            : "Unknown · trigger token metadata missing"
          : model.architecture === "Stable Diffusion XL" || model.architecture === "Flux"
            ? "Incompatible · not an SD 1.5 embedding"
            : "Unknown · confirm SD 1.5 before use"
      : model.model_type !== "checkpoint"
        ? "Not used by the current inference engine"
        : ["Stable Diffusion 1.5", "Stable Diffusion XL"].includes(model.architecture)
          ? model.architecture_source === "user_confirmed"
            ? "Compatible · user-confirmed architecture"
            : model.architecture_source === "inferred"
              ? "Compatible · architecture inferred from metadata"
              : "Review required · confirm this legacy classification"
          : model.architecture === "Stable Diffusion 1.x (version unverified)"
            ? "Review required · SD 1.x version unknown"
            : "Not identified as SD 1.5";

  return (
    <article className="model-card">
      <div className="model-card-hero">
        <button
          aria-label={hasPreview ? `Open sample image for ${model.filename}` : "No sample image available"}
          className={`model-card-preview${hasPreview ? " has-preview" : ""}`}
          disabled={!hasPreview}
          onClick={() => setPreviewIndex(0)}
          type="button"
        >
          {hasPreview ? (
            <img alt={`Sample image for ${model.filename}`} loading="lazy" onError={() => setPreviewFailed(true)} src={previews[0]} />
          ) : (
            <span className={`model-preview-placeholder type-${model.model_type}`}>
              <strong aria-hidden="true">{model.model_type === "checkpoint" ? "✦" : model.model_type === "lora" ? "◈" : model.model_type === "vae" ? "◉" : model.model_type === "embedding" ? "Aa" : "⌘"}</strong>
              <small>Sample image unavailable</small>
            </span>
          )}
          {previews.length > 0 && previews.length > 1 && <i>{previews.length} samples</i>}
        </button>
        <div className="model-card-identity">
          <div className="model-card-top">
            <span className={`model-type-tag type-${model.model_type}`}>
              {modelTypeLabels[model.model_type]}
            </span>
            <span className="model-architecture">{model.architecture}</span>
          </div>
          <h3 title={model.filename}>{model.filename}</h3>
          <div className="model-facts">
            <div><span>FILE SIZE</span><strong>{formatFileSize(model.file_size_bytes)}</strong></div>
            <div><span>IMPORTED</span><strong>{formatDate(model.imported_at)}</strong></div>
          </div>
          <div className={`model-file-status ${model.file_exists ? "present" : "missing"}`}>
            <span className="status-dot" />
            {model.file_exists ? "File available" : "File missing from storage"}
          </div>
        </div>
      </div>
      <div className="model-location">
        <span>STORED FILE</span>
        <code title={model.file_path}>{model.file_path}</code>
        <code title={model.sha256}>SHA-256 · {model.sha256}</code>
      </div>
      {model.provider && (
        <div className="model-location">
          <span>PROVIDER ATTRIBUTION</span>
          <code>
            {model.provider} · {model.creator || "Creator not listed"}
            {model.version ? ` · ${model.version}` : ""}
          </code>
          {model.license_name && <code title={model.license_name}>License · {model.license_name}</code>}
          {model.source_url && (
            <a href={model.source_url} rel="noreferrer" target="_blank">
              Open original model page
            </a>
          )}
        </div>
      )}
      <div
        className={`model-compatibility ${canLoad ? "compatible" : "incompatible"}`}
      >
        <span>INFERENCE COMPATIBILITY</span>
        <strong>{compatibility}</strong>
      </div>
      {confirmingArchitecture ? (
        <div className="model-confirm-architecture">
          <p>
            {model.model_type === "lora"
              ? "Confirm SD 1.5 only if you trust the LoRA source or have verified its base architecture. Unverified LoRAs are not applied."
              : "Confirm SD 1.5 only if you recognize this checkpoint. Safetensors tensor shapes cannot distinguish every SD 1.x version."}
          </p>
          <div>
            <button
              className="model-button subtle"
              onClick={onCancelConfirmArchitecture}
              type="button"
            >
              Cancel
            </button>
            <button
              className="model-button"
              onClick={onConfirmArchitecture}
              type="button"
            >
              Confirm SD 1.5
            </button>
          </div>
        </div>
      ) : needsArchitectureConfirmation ? (
        <button
          className="model-confirm-button"
          disabled={runtimeBusy}
          onClick={onAskConfirmArchitecture}
          type="button"
        >
          Confirm architecture
        </button>
      ) : null}
      <div className="model-runtime-actions">
        <span className={`runtime-state ${runtime.model_id === model.id ? runtime.status : "unloaded"}`}>
          {runtime.model_id === model.id
            ? `Runtime · ${runtime.status}`
            : "Runtime · not loaded"}
        </span>
        {isLoaded ? (
          <button
            className="model-button subtle"
            disabled={runtimeBusy}
            onClick={onUnload}
            type="button"
          >
            {runtimeBusy ? "Unloading..." : "Unload"}
          </button>
        ) : (
          <button
            className="model-button subtle"
            disabled={!canLoad || runtimeBusy}
            onClick={onLoad}
            type="button"
          >
            {runtimeBusy && runtime.status === "loading" && runtime.model_id === model.id
              ? "Loading..."
              : "Load"}
          </button>
        )}
      </div>
      {confirming ? (
        <div className="model-remove-confirm">
          <p>
            Choose how to remove this model. “Delete model files from disk” permanently
            deletes the original source and the library copy when those files still exist.
            Pending jobs that use this model may fail.
          </p>
          <div className="model-remove-targets">
            <code className="model-remove-target" title={model.source_path}>
              Original source · {model.source_path}
            </code>
            <code className="model-remove-target" title={model.file_path}>
              Library copy · {model.file_path}
            </code>
            <span>{formatFileSize(model.file_size_bytes)} per file when both copies exist.</span>
          </div>
          <div className="model-remove-actions">
            <button
              className="model-button subtle"
              onClick={onCancelRemove}
              type="button"
            >
              Keep in library
            </button>
            <button
              className="model-button subtle"
              disabled={removing || isLoaded || runtimeBusy}
              onClick={onConfirmRemove}
              type="button"
            >
              Remove entry only
            </button>
            <button
              className="model-button danger"
              disabled={removing || isLoaded || runtimeBusy}
              onClick={onConfirmRemoveFromDisk}
              type="button"
            >
              {removing ? "Deleting files..." : "Delete model files from disk"}
            </button>
          </div>
        </div>
      ) : (
        <button
          className="model-remove-button"
          disabled={removing || isLoaded || runtimeBusy}
          onClick={onRemove}
          type="button"
        >
          Remove from library
        </button>
      )}
      {previewIndex !== null && previews[previewIndex] && (
        <div className="model-image-viewer" onClick={() => setPreviewIndex(null)} role="presentation">
          <div
            aria-label={`Sample images for ${model.filename}`}
            aria-modal="true"
            className="model-image-viewer-dialog"
            onClick={(event) => event.stopPropagation()}
            role="dialog"
          >
            <button aria-label="Close sample image" className="model-image-viewer-close" onClick={() => setPreviewIndex(null)} type="button">×</button>
            {previews.length > 1 && (
              <button aria-label="Previous sample" className="model-image-viewer-nav previous" onClick={() => setPreviewIndex((previewIndex - 1 + previews.length) % previews.length)} type="button">‹</button>
            )}
            <img src={previews[previewIndex]} alt={`Sample ${previewIndex + 1} for ${model.filename}`} />
            {previews.length > 1 && (
              <button aria-label="Next sample" className="model-image-viewer-nav next" onClick={() => setPreviewIndex((previewIndex + 1) % previews.length)} type="button">›</button>
            )}
            <span>{model.filename} · Sample {previewIndex + 1} of {previews.length}</span>
          </div>
        </div>
      )}
    </article>
  );
}

export function ModelLibrary({
  baseUrl,
  backendReady,
  onModelsChanged,
  onOpenRuntimeSettings,
}: ModelLibraryProps) {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [runtime, setRuntime] = useState<ModelRuntime>({
    model_id: null,
    model_filename: null,
    status: "unloaded",
    generation_status: "idle",
  });
  const [storageDirectory, setStorageDirectory] = useState("");
  const [search, setSearch] = useState("");
  const [modelType, setModelType] = useState("");
  const [architecture, setArchitecture] = useState("");
  const [sort, setSort] = useState<ModelSort>("recent");
  const [loading, setLoading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importProgress, setImportProgress] = useState<{ index: number; total: number; filename: string } | null>(null);
  const [removingId, setRemovingId] = useState<number | null>(null);
  const [confirmingId, setConfirmingId] = useState<number | null>(null);
  const [confirmingArchitectureId, setConfirmingArchitectureId] =
    useState<number | null>(null);
  const [runtimeBusyId, setRuntimeBusyId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runtimeHelp, setRuntimeHelp] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  useEffect(() => {
    if (notice) notify(notice, "success");
  }, [notice]);

  useEffect(() => {
    if (!backendReady || !baseUrl) {
      setLoading(false);
      setError("Connect the local backend to browse the model library.");
      return;
    }

    const controller = new AbortController();
    const params = new URLSearchParams({ sort });
    if (search.trim()) params.set("search", search.trim());
    if (modelType) params.set("model_type", modelType);
    if (architecture) params.set("architecture", architecture);
    setLoading(true);
    setError(null);

    const loadModels = async () => {
      try {
        const response = await fetch(
          `${baseUrl}/api/v1/models?${params.toString()}`,
          { signal: controller.signal },
        );
        if (!response.ok) {
          throw new Error(await responseError(response));
        }
        const payload: unknown = await response.json();
        if (!isModelListResponse(payload)) {
          throw new Error("The model library returned an unexpected response.");
        }
        setModels(payload.items);
        setStorageDirectory(payload.storage_directory);
      } catch (loadError) {
        if (!controller.signal.aborted) {
          setError(describeError(loadError));
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    };

    void loadModels();
    return () => controller.abort();
  }, [architecture, backendReady, baseUrl, modelType, refreshKey, search, sort]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    const refreshRuntime = async () => {
      try {
        const response = await fetch(`${baseUrl}/api/v1/models/runtime`);
        if (!response.ok) throw new Error(await responseError(response));
        const payload: unknown = await response.json();
        if (!isModelRuntime(payload)) {
          throw new Error("The model runtime returned an unexpected response.");
        }
        if (active) setRuntime(payload);
      } catch (runtimeError) {
        if (active) setError(describeError(runtimeError));
      }
    };
    void refreshRuntime();
    const timer = window.setInterval(() => void refreshRuntime(), 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [backendReady, baseUrl]);

  const importModel = async () => {
    setError(null);
    setNotice(null);
    setImporting(true);
    try {
      const selected = await open({
        title: "Choose a Safetensors model",
        multiple: true,
        directory: false,
        filters: [{ name: "Safetensors models", extensions: ["safetensors"] }],
      });
      const selectedPaths =
        typeof selected === "string"
          ? [selected]
          : Array.isArray(selected)
            ? selected
            : [];
      if (selectedPaths.length === 0) return;

      const imported: string[] = [];
      const failures: string[] = [];
      for (const [index, selectedPath] of selectedPaths.entries()) {
        const fileName =
          selectedPath.split(/[\\/]/).pop() || selectedPath;
        setImportProgress({ index: index + 1, total: selectedPaths.length, filename: fileName });
        try {
          const response = await fetch(`${baseUrl}/api/v1/models/import`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_path: selectedPath }),
          });
          if (!response.ok) {
            throw new Error(await responseError(response));
          }
          const payload: unknown = await response.json();
          if (!isModelImportResponse(payload)) {
            throw new Error("The model import returned an unexpected response.");
          }
          imported.push(payload.model.filename);
        } catch (importError) {
          failures.push(`${fileName}: ${describeError(importError)}`);
        }
      }

      if (imported.length > 0) {
        setNotice(
          `Imported ${imported.length} ${
            imported.length === 1 ? "model" : "models"
          }. Original files were left untouched.`,
        );
        setRefreshKey((current) => current + 1);
        onModelsChanged();
      }
      if (failures.length > 0) {
        setError(`Some selected files could not be imported:\n${failures.join("\n")}`);
      }
    } catch (importError) {
      setError(describeError(importError));
    } finally {
      setImporting(false);
      setImportProgress(null);
    }
  };

  const removeModel = async (
    model: ModelSummary,
    fromDisk: boolean = false,
  ) => {
    setError(null);
    setNotice(null);
    setRemovingId(model.id);
    try {
      const endpoint = fromDisk
        ? `${baseUrl}/api/v1/models/${model.id}/from-disk`
        : `${baseUrl}/api/v1/models/${model.id}`;
      const response = await fetch(endpoint, {
        method: "DELETE",
      });
      if (!response.ok) {
        throw new Error(await responseError(response));
      }
      const removal = fromDisk
        ? await response.json() as {
            managed_file_deleted?: unknown;
            source_file_deleted?: unknown;
            deleted_bytes?: unknown;
          }
        : null;
      setModels((current) => current.filter((item) => item.id !== model.id));
      setConfirmingId(null);
      setNotice(
        fromDisk
          ? `${model.filename} removed from the library. Deleted ${formatFileSize(
              typeof removal?.deleted_bytes === "number" ? removal.deleted_bytes : 0,
            )} from disk (${removal?.source_file_deleted === true ? "source" : "no source file"}; ${removal?.managed_file_deleted === true ? "library copy" : "no library copy"}).`
          : `${model.filename} was removed from the library. Its files remain on disk.`,
      );
      onModelsChanged();
    } catch (removeError) {
      setError(describeError(removeError));
    } finally {
      setRemovingId(null);
    }
  };

  const confirmArchitecture = async (model: ModelSummary) => {
    setError(null);
    setNotice(null);
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/models/${model.id}/architecture`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            architecture:
              model.architecture === "Stable Diffusion XL"
                ? "Stable Diffusion XL"
                : "Stable Diffusion 1.5",
          }),
        },
      );
      if (!response.ok) throw new Error(await responseError(response));
      setConfirmingArchitectureId(null);
      setNotice(`Confirmed ${model.architecture} for ${model.filename}.`);
      setRefreshKey((current) => current + 1);
      onModelsChanged();
    } catch (confirmationError) {
      setError(describeError(confirmationError));
    }
  };

  const changeRuntime = async (model: ModelSummary, action: "load" | "unload") => {
    setError(null);
    setNotice(null);
    setRuntimeBusyId(model.id);
    if (action === "load") {
      setRuntime({
        model_id: model.id,
        model_filename: model.filename,
        status: "loading",
        generation_status: "idle",
      });
    } else {
      setRuntime((current) => ({ ...current, status: "unloading" }));
    }
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/models/${model.id}/${action}`,
        { method: "POST" },
      );
      if (!response.ok) throw new Error(await responseError(response));
      const payload: unknown = await response.json();
      if (!isModelRuntime(payload)) {
        throw new Error("The model runtime returned an unexpected response.");
      }
      setRuntime(payload);
      setRuntimeHelp(null);
      setNotice(
        action === "load"
          ? `${model.filename} is loaded and ready.`
          : `${model.filename} was unloaded.`,
      );
    } catch (runtimeError) {
      const message = describeError(runtimeError);
      setError(message);
      const normalized = message.toLocaleLowerCase();
      setRuntimeHelp(
        ["modulenotfounderror", "no module named", "cannot import name", "inference runtime dependency", "inference dependencies", "runtime dependencies"].some((hint) => normalized.includes(hint))
          ? message
          : null,
      );
      setRuntime({
        model_id: null,
        model_filename: null,
        status: "error",
        generation_status: "idle",
      });
    } finally {
      setRuntimeBusyId(null);
    }
  };

  return (
    <section className="model-library" aria-label="Model Library">
      <div className="model-library-heading">
        <button
          className="import-model-button"
          disabled={!backendReady || importing}
          onClick={() => void importModel()}
          type="button"
        >
          <span aria-hidden="true">＋</span>
          {importing ? "Importing models..." : "Import model"}
        </button>
      </div>

      <div className="model-storage-note">
        <span className="storage-icon" aria-hidden="true">
          ◈
        </span>
        <div>
          <span>MODEL STORAGE</span>
          <code>{storageDirectory || "Waiting for local backend"}</code>
        </div>
        <span className="storage-safety">
          Remove entries or explicitly delete their managed copies; source files are preserved.
        </span>
      </div>

      {importing && importProgress && (
        <div className="model-import-progress" role="status">
          <div>
            <strong>Importing model {importProgress.index} of {importProgress.total}</strong>
            <span>{importProgress.filename}</span>
          </div>
          <div aria-label={`Importing model ${importProgress.index} of ${importProgress.total}`} className="model-import-progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={importProgress.total} aria-valuenow={importProgress.index - 1}>
            <span style={{ width: `${((importProgress.index - 1) / importProgress.total) * 100}%` }} />
            <i />
          </div>
        </div>
      )}

      <div className="model-toolbar">
        <label className="model-search">
          <span aria-hidden="true">⌕</span>
          <input
            onChange={(event) => setSearch(event.currentTarget.value)}
            placeholder="Search model filenames..."
            type="search"
            value={search}
          />
        </label>
        <label className="model-select-label">
          <span>TYPE</span>
          <select
            onChange={(event) => {
              const value = event.currentTarget.value;
              setModelType(value === "" || isModelType(value) ? value : "");
            }}
            value={modelType}
          >
            <option value="">All types</option>
            {modelTypes.map((type) => (
              <option key={type} value={type}>
                {modelTypeLabels[type]}
              </option>
            ))}
          </select>
        </label>
        <label className="model-select-label">
          <span>ARCHITECTURE</span>
          <select
            onChange={(event) => setArchitecture(event.currentTarget.value)}
            value={architecture}
          >
            <option value="">All architectures</option>
            {architectures.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <label className="model-select-label">
          <span>SORT</span>
          <select
            onChange={(event) => {
              const value = event.currentTarget.value;
              if (isModelSort(value)) setSort(value);
            }}
            value={sort}
          >
            <option value="recent">Recently imported</option>
            <option value="oldest">Oldest imported</option>
            <option value="name">Name</option>
            <option value="size">Largest file</option>
          </select>
        </label>
        <button
          aria-label="Refresh model library"
          className="model-refresh-button"
          disabled={loading || !backendReady}
          onClick={() => setRefreshKey((current) => current + 1)}
          type="button"
        >
          ↻
        </button>
      </div>

      <div className="model-result-heading">
        <span>
          {loading
            ? "Loading library..."
            : `${models.length} ${models.length === 1 ? "model" : "models"}`}
        </span>
        <span>FILES ARE STORED LOCALLY</span>
      </div>

      {runtimeHelp && (
        <aside className="model-runtime-help" role="status">
          <div>
            <strong>An inference runtime component may be missing.</strong>
            <p>{runtimeHelp}</p>
            <span>Open Runtime settings to review or install the managed inference runtime. This does not download another copy of the model.</span>
          </div>
          <button className="model-button" onClick={onOpenRuntimeSettings} type="button">Open Runtime settings</button>
        </aside>
      )}

      {loading && models.length === 0 ? (
        <div className="model-empty-state">
          <span className="empty-orbit" aria-hidden="true" />
          <h2>Reading your library</h2>
          <p>Checking local model metadata...</p>
        </div>
      ) : !loading && models.length === 0 && !error ? (
        <div className="model-empty-state">
          <span className="empty-orbit" aria-hidden="true" />
          <h2>Your library is ready</h2>
          <p>Import a Safetensors file to start building your local collection.</p>
          <button
            className="model-button subtle"
            disabled={!backendReady || importing}
            onClick={() => void importModel()}
            type="button"
          >
            Import your first model
          </button>
        </div>
      ) : (
        <div className="model-grid">
          {models.map((model) => (
            <ModelCard
              confirming={confirmingId === model.id}
              confirmingArchitecture={confirmingArchitectureId === model.id}
              key={model.id}
              model={model}
              baseUrl={baseUrl}
              onAskConfirmArchitecture={() =>
                setConfirmingArchitectureId(model.id)
              }
              onCancelConfirmArchitecture={() =>
                setConfirmingArchitectureId(null)
              }
              onConfirmArchitecture={() => void confirmArchitecture(model)}
              onCancelRemove={() => setConfirmingId(null)}
              onConfirmRemove={() => void removeModel(model)}
              onConfirmRemoveFromDisk={() => void removeModel(model, true)}
              onRemove={() => setConfirmingId(model.id)}
              onLoad={() => void changeRuntime(model, "load")}
              onUnload={() => void changeRuntime(model, "unload")}
              runtime={runtime}
              runtimeBusy={
                runtimeBusyId !== null ||
                ["loading", "unloading"].includes(runtime.status) ||
                runtime.generation_status !== "idle"
              }
              removing={removingId === model.id}
            />
          ))}
        </div>
      )}

      <p className="model-library-disclaimer">
        Safetensors headers are inspected without loading tensor data. Unknown
        model types are rejected; an unknown architecture is labeled honestly.
      </p>
    </section>
  );
}
