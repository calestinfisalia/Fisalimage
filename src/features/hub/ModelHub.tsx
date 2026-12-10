import { useCallback, useEffect, useMemo, useState } from "react";
import { notify } from "../../notifications";
import "./ModelHub.css";

type ProviderName = "huggingface" | "civitai";
type ModelType = "checkpoint" | "lora" | "vae" | "embedding" | "controlnet";
type Architecture =
  | "Stable Diffusion 1.5"
  | "Stable Diffusion XL"
  | "Flux"
  | "Unknown"
  | "Unknown / Unverified";
type DownloadStatus =
  | "queued"
  | "downloading"
  | "paused"
  | "installing"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

interface HubFile {
  id: string;
  filename: string;
  size_bytes: number | null;
  checksum: string | null;
  checksum_algorithm: string | null;
}

interface HubVersion {
  id: string;
  name: string;
  base_model?: string;
  published_at?: string | null;
  download_count?: number | null;
  files: HubFile[];
  preview_images?: string[];
}

interface HubModel {
  provider: ProviderName;
  provider_id: string;
  name: string;
  creator: string | null;
  description: string;
  architecture: string;
  model_type: ModelType;
  tags: string[];
  tags_source: "provider";
  category: string;
  category_source: "application_classification";
  versions: HubVersion[];
  source_url: string;
  download_count: number | null;
  license: string | null;
  preview_images: string[];
  compatibility: "supported" | "downloadable_not_supported" | "unknown";
}

interface DownloadJob {
  id: string;
  provider: ProviderName;
  model_id: string;
  version_id: string;
  file_id: string;
  filename: string;
  status: DownloadStatus;
  downloaded_bytes: number;
  total_bytes: number | null;
  speed_bytes_per_second: number | null;
  eta_seconds: number | null;
  error: string | null;
  installed_model_id: number | null;
  installed_file_exists: boolean;
  updated_at: string;
}

interface InstalledModelFile {
  filename: string;
  file_size_bytes: number;
  sha256: string;
  file_exists: boolean;
}

interface StorageSettings {
  temporary_download_configured: boolean;
}

const categories = [
  "Anime SFW",
  "Realistic",
  "Semi-Realistic",
  "Fantasy",
  "Digital Illustration",
  "3D / CGI",
  "Photography",
  "Pixel Art",
  "Experimental",
];
const modelTypes: ModelType[] = [
  "checkpoint",
  "lora",
  "vae",
  "embedding",
  "controlnet",
];
const architectures: Architecture[] = [
  "Stable Diffusion 1.5",
  "Stable Diffusion XL",
  "Flux",
  "Unknown / Unverified",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isHubFile(value: unknown): value is HubFile {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.filename === "string" &&
    (typeof value.size_bytes === "number" || value.size_bytes === null) &&
    (typeof value.checksum === "string" || value.checksum === null) &&
    (typeof value.checksum_algorithm === "string" ||
      value.checksum_algorithm === null)
  );
}

function isHubVersion(value: unknown): value is HubVersion {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.name === "string" &&
    Array.isArray(value.files) &&
    value.files.every(isHubFile)
  );
}

function isHubModel(value: unknown): value is HubModel {
  return (
    isRecord(value) &&
    (value.provider === "huggingface" || value.provider === "civitai") &&
    typeof value.provider_id === "string" &&
    typeof value.name === "string" &&
    (typeof value.creator === "string" || value.creator === null) &&
    typeof value.description === "string" &&
    typeof value.architecture === "string" &&
    modelTypes.includes(value.model_type as ModelType) &&
    typeof value.category === "string" &&
    value.tags_source === "provider" &&
    Array.isArray(value.versions) &&
    value.versions.every(isHubVersion) &&
    typeof value.source_url === "string" &&
    (typeof value.download_count === "number" || value.download_count === null) &&
    (typeof value.license === "string" || value.license === null) &&
    Array.isArray(value.preview_images) &&
    (value.compatibility === "supported" ||
      value.compatibility === "downloadable_not_supported" ||
      value.compatibility === "unknown")
  );
}

function isHubModelArray(value: unknown): value is HubModel[] {
  return Array.isArray(value) && value.every(isHubModel);
}

function isInstalledModelArray(value: unknown): value is InstalledModelFile[] {
  return (
    Array.isArray(value) &&
    value.every(
      (item) =>
        isRecord(item) &&
        typeof item.filename === "string" &&
        typeof item.file_size_bytes === "number" &&
        typeof item.sha256 === "string" &&
        typeof item.file_exists === "boolean",
    )
  );
}

function isFileInstalled(
  file: HubFile,
  installedModels: InstalledModelFile[],
): boolean {
  return installedModels.some((installed) => {
    if (!installed.file_exists || installed.filename.toLocaleLowerCase() !== file.filename.toLocaleLowerCase()) {
      return false;
    }
    if (
      file.size_bytes !== null &&
      installed.file_size_bytes !== file.size_bytes
    ) {
      return false;
    }
    if (
      file.checksum &&
      file.checksum_algorithm?.toLocaleLowerCase() === "sha256" &&
      installed.sha256.toLocaleLowerCase() !== file.checksum.toLocaleLowerCase()
    ) {
      return false;
    }
    return true;
  });
}

function isModelInstalled(
  model: HubModel,
  installedModels: InstalledModelFile[],
): boolean {
  return model.versions.some((version) =>
    version.files.some((file) => isFileInstalled(file, installedModels)),
  );
}

function isDownload(value: unknown): value is DownloadJob {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    (value.provider === "huggingface" || value.provider === "civitai") &&
    typeof value.model_id === "string" &&
    typeof value.version_id === "string" &&
    typeof value.file_id === "string" &&
    typeof value.filename === "string" &&
    typeof value.status === "string" &&
    typeof value.downloaded_bytes === "number" &&
    (typeof value.total_bytes === "number" || value.total_bytes === null) &&
    (typeof value.speed_bytes_per_second === "number" ||
      value.speed_bytes_per_second === null) &&
    (typeof value.eta_seconds === "number" || value.eta_seconds === null) &&
    (typeof value.error === "string" || value.error === null) &&
    (typeof value.installed_model_id === "number" ||
      value.installed_model_id === null) &&
    typeof value.installed_file_exists === "boolean" &&
    typeof value.updated_at === "string"
  );
}

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "Size not provided";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes;
  let index = -1;
  do {
    value /= 1024;
    index += 1;
  } while (value >= 1024 && index < units.length - 1);
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[index]}`;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function jsonResponse(response: Response): Promise<unknown> {
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`The local service returned HTTP ${response.status}.`);
  }
  if (!response.ok) {
    if (isRecord(payload) && typeof payload.detail === "string") {
      throw new Error(payload.detail);
    }
    throw new Error(`The local service returned HTTP ${response.status}.`);
  }
  return payload;
}

export function ModelHub({
  baseUrl,
  backendReady,
  favoriteStyle,
  onOpenSettings,
}: {
  baseUrl: string;
  backendReady: boolean;
  favoriteStyle: string | null;
  onOpenSettings: () => void;
}) {
  const [hubPreferences, setHubPreferences] = useState(() => {
    const defaults = {
      provider: "civitai" as ProviderName,
      query: "",
      category: favoriteStyle === "anime" ? "Anime SFW" : favoriteStyle === "fantasy" ? "Fantasy" : favoriteStyle === "realistic" ? "Realistic" : favoriteStyle === "3d" ? "3D / CGI" : "",
      modelType: favoriteStyle && favoriteStyle !== "none" ? "checkpoint" : "",
      architecture: favoriteStyle && favoriteStyle !== "none" ? "Stable Diffusion 1.5" : "",
      includeNsfw: false,
      sort: "popular",
    };
    try {
      const saved = window.localStorage.getItem("fisalimage.model-hub-settings");
      if (!saved) return defaults;
      const value: unknown = JSON.parse(saved);
      if (!isRecord(value)) return defaults;
      return {
        provider: value.provider === "huggingface" ? "huggingface" as ProviderName : "civitai" as ProviderName,
        query: typeof value.query === "string" ? value.query : defaults.query,
        category: typeof value.category === "string" ? value.category : defaults.category,
        modelType: typeof value.modelType === "string" ? value.modelType : defaults.modelType,
        architecture: typeof value.architecture === "string" ? value.architecture : defaults.architecture,
        includeNsfw: typeof value.includeNsfw === "boolean" ? value.includeNsfw : defaults.includeNsfw,
        sort: value.sort === "recent" ? "recent" : "popular",
      };
    } catch {
      return defaults;
    }
  });
  const { provider, query, category, modelType, architecture, includeNsfw, sort } = hubPreferences;
  const updateHubPreference = <K extends keyof typeof hubPreferences>(key: K, value: (typeof hubPreferences)[K]) => {
    setHubPreferences((current) => ({ ...current, [key]: value }));
  };
  useEffect(() => {
    try {
      window.localStorage.setItem("fisalimage.model-hub-settings", JSON.stringify(hubPreferences));
    } catch {
      // Keep the Model Hub usable when browser storage is unavailable.
    }
  }, [hubPreferences]);
  const [models, setModels] = useState<HubModel[]>([]);
  const [selected, setSelected] = useState<HubModel | null>(null);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [versionId, setVersionId] = useState("");
  const [fileId, setFileId] = useState("");
  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [installedModels, setInstalledModels] = useState<InstalledModelFile[]>([]);
  const [storage, setStorage] = useState<StorageSettings | null>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [startingDownload, setStartingDownload] = useState(false);

  useEffect(() => {
    if (previewIndex === null) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setPreviewIndex(null);
      if (event.key === "ArrowRight" && selected?.preview_images.length) {
        setPreviewIndex((current) => current === null
          ? null
          : (current + 1) % selected.preview_images.length);
      }
      if (event.key === "ArrowLeft" && selected?.preview_images.length) {
        setPreviewIndex((current) => current === null
          ? null
          : (current - 1 + selected.preview_images.length) % selected.preview_images.length);
      }
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [previewIndex, selected]);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  useEffect(() => {
    if (notice) notify(notice, "success");
  }, [notice]);

  useEffect(() => {
    if (!favoriteStyle || favoriteStyle === "none") return;
    const style = favoriteStyle === "3d" ? "3D / CGI" : favoriteStyle;
    notify(`Model suggestions are filtered for ${style}. Categories are discovery hints; review model details before downloading.`, "info");
  }, [favoriteStyle]);

  const refreshDownloads = useCallback(async () => {
    const [downloadResponse, storageResponse] = await Promise.all([
      fetch(`${baseUrl}/api/v1/hub/downloads`),
      fetch(`${baseUrl}/api/v1/hub/settings/storage`),
    ]);
    const [downloadBody, storageBody] = await Promise.all([
      jsonResponse(downloadResponse),
      jsonResponse(storageResponse),
    ]);
    if (
      !isRecord(downloadBody) ||
      !Array.isArray(downloadBody.items) ||
      !downloadBody.items.every(isDownload)
    ) {
      throw new Error("The model download manager returned an invalid response.");
    }
    if (
      !isRecord(storageBody) ||
      typeof storageBody.temporary_download_configured !== "boolean"
    ) {
      throw new Error("Storage settings returned an invalid response.");
    }
    setDownloads(downloadBody.items);
    setStorage({
      temporary_download_configured: storageBody.temporary_download_configured,
    });
  }, [baseUrl]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    const loadDownloads = async () => {
      try {
        await refreshDownloads();
      } catch (loadError) {
        if (active) setError(describeError(loadError));
      }
    };
    void loadDownloads();
    const timer = window.setInterval(() => void loadDownloads(), 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [backendReady, baseUrl, refreshDownloads]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    const loadInstalledModels = async () => {
      try {
        const response = await fetch(`${baseUrl}/api/v1/models`);
        const body: unknown = await jsonResponse(response);
        if (!isRecord(body) || !isInstalledModelArray(body.items)) {
          throw new Error("The local model library returned an invalid response.");
        }
        if (active) setInstalledModels(body.items);
      } catch {
        if (active) setInstalledModels([]);
      }
    };
    void loadInstalledModels();
    const timer = window.setInterval(() => void loadInstalledModels(), 4000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [backendReady, baseUrl]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    const controller = new AbortController();
    const params = new URLSearchParams({
      provider,
      query: query.trim(),
      sort,
      limit: "30",
      include_nsfw: String(includeNsfw),
    });
    if (category) params.set("category", category);
    if (modelType) params.set("model_type", modelType);
    if (architecture) params.set("architecture", architecture);
    setSearching(true);
    setError(null);
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const response = await fetch(
            `${baseUrl}/api/v1/hub/search?${params.toString()}`,
            { signal: controller.signal },
          );
          const body: unknown = await jsonResponse(response);
          if (!isRecord(body) || !isHubModelArray(body.items)) {
            throw new Error("The model provider returned an invalid search response.");
          }
          const items = body.items;
          if (!controller.signal.aborted) {
            setModels(items);
            setSelected((current) =>
              current &&
              items.some(
                (item) =>
                  item.provider === current.provider &&
                  item.provider_id === current.provider_id,
              )
                ? current
                : null,
            );
          }
        } catch (searchError) {
          if (!controller.signal.aborted) setError(describeError(searchError));
        } finally {
          if (!controller.signal.aborted) setSearching(false);
        }
      })();
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [architecture, backendReady, baseUrl, category, includeNsfw, modelType, provider, query, refresh, sort]);

  const selectedVersion = useMemo(
    () => selected?.versions.find((item) => item.id === versionId) ?? selected?.versions[0],
    [selected, versionId],
  );
  const selectedFile = useMemo(
    () => selectedVersion?.files.find((item) => item.id === fileId) ?? selectedVersion?.files[0],
    [fileId, selectedVersion],
  );
  const selectedDownload = useMemo(
    () => downloads.find((job) =>
      job.provider === selected?.provider &&
      job.model_id === selected?.provider_id &&
      job.version_id === selectedVersion?.id &&
      job.file_id === selectedFile?.id,
    ),
    [downloads, selected, selectedFile, selectedVersion],
  );
  const selectedFileInstalled = Boolean(
    selected && selectedFile && isFileInstalled(selectedFile, installedModels),
  );

  const selectModel = async (model: HubModel) => {
    setSelected(model);
    setVersionId(model.versions[0]?.id ?? "");
    setFileId(model.versions[0]?.files[0]?.id ?? "");
    setError(null);
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/hub/${model.provider}/${encodeURIComponent(model.provider_id)}`,
      );
      const body: unknown = await jsonResponse(response);
      if (!isHubModel(body)) {
        throw new Error("The provider returned invalid model details.");
      }
      setSelected(body);
      setVersionId(body.versions[0]?.id ?? "");
      setFileId(body.versions[0]?.files[0]?.id ?? "");
    } catch (detailError) {
      setError(describeError(detailError));
    }
  };

  const startDownload = async () => {
    if (!selected || !selectedVersion || !selectedFile) return;
    if (!storage?.temporary_download_configured) {
      setError("Configure a temporary download folder in Settings before downloading.");
      return;
    }
    setError(null);
    setNotice(null);
    setStartingDownload(true);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/downloads`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: selected.provider,
          model_id: selected.provider_id,
          version_id: selectedVersion.id,
          file_id: selectedFile.id,
          filename: selectedFile.filename,
          expected_size_bytes: selectedFile.size_bytes,
          checksum: selectedFile.checksum,
          checksum_algorithm: selectedFile.checksum_algorithm,
        }),
      });
      const body: unknown = await jsonResponse(response);
      if (!isDownload(body)) throw new Error("The download manager returned an invalid job.");
      setDownloads((current) => [
        body,
        ...current.filter((job) => job.id !== body.id),
      ]);
      setNotice(`Queued ${body.filename} for download and installation.`);
      await refreshDownloads();
    } catch (downloadError) {
      setError(describeError(downloadError));
    } finally {
      setStartingDownload(false);
    }
  };

  const changeDownload = async (
    job: DownloadJob,
    action: "pause" | "resume" | "cancel",
  ) => {
    setError(null);
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/hub/downloads/${job.id}/${action}`,
        { method: "POST" },
      );
      await jsonResponse(response);
      await refreshDownloads();
      if (action === "resume") setRefresh((value) => value + 1);
    } catch (downloadError) {
      setError(describeError(downloadError));
    }
  };

  const selectedDownloadTotalBytes = selectedDownload?.total_bytes ?? selectedFile?.size_bytes ?? null;
  const selectedDownloadPercent = selectedDownload && selectedDownloadTotalBytes
    ? Math.min(100, (selectedDownload.downloaded_bytes / selectedDownloadTotalBytes) * 100)
    : null;
  const selectedDownloadActive = selectedDownload !== undefined &&
    ["queued", "downloading", "installing"].includes(selectedDownload.status);
  const downloadButtonLabel = selectedFileInstalled
    ? "Already installed"
    : startingDownload
    ? "Starting download..."
    : selectedDownload?.status === "downloading"
      ? `Downloading${selectedDownloadPercent === null ? "" : ` · ${selectedDownloadPercent.toFixed(1)}%`}`
      : selectedDownload?.status === "installing"
        ? "Installing model..."
        : selectedDownload?.status === "queued"
          ? "Queued for download..."
          : selectedDownload?.status === "paused"
            ? `Resume download${selectedDownloadPercent === null ? "" : ` · ${selectedDownloadPercent.toFixed(1)}%`}`
            : selectedDownload?.status === "completed" && selectedDownload.installed_file_exists
              ? "Already installed"
              : selectedDownload && ["failed", "interrupted"].includes(selectedDownload.status)
                ? `Resume download${selectedDownloadPercent === null ? "" : ` · ${selectedDownloadPercent.toFixed(1)}%`}`
                : selectedDownload?.status === "completed"
                  ? "Download again"
                  : "Download & install";
  const handleSelectedDownload = () => {
    if (
      selectedDownload &&
      ["paused", "failed", "interrupted"].includes(selectedDownload.status)
    ) {
      void changeDownload(selectedDownload, "resume");
    } else {
      void startDownload();
    }
  };

  const activeFilterCount = [modelType !== "", architecture !== "", sort !== "popular", includeNsfw].filter(Boolean).length;
  const loraBaseModel = selected?.model_type === "lora"
    ? selectedVersion?.base_model?.trim() || (
      selected.architecture === "Stable Diffusion 1.5" ||
      selected.architecture === "Stable Diffusion XL"
        ? selected.architecture
        : ""
    )
    : "";
  const loraBaseArchitecture = selected?.model_type === "lora" &&
    (selected.architecture === "Stable Diffusion 1.5" || selected.architecture === "Stable Diffusion XL")
    ? selected.architecture
    : "";

  const findLoraBaseCheckpoint = () => {
    if (!selected || !loraBaseModel || !loraBaseArchitecture) return;
    setSelected(null);
    updateHubPreference("modelType", "checkpoint");
    updateHubPreference("architecture", loraBaseArchitecture);
    updateHubPreference("category", "");
    updateHubPreference("query", loraBaseModel);
    setRefresh((value) => value + 1);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <section className="model-hub" aria-label="Model Hub">
      <header className="hub-heading">
        <span className="hub-heading-copy">Browse community models. Downloads stay on your device.</span>
        <label className="hub-provider-picker">
          <span>PROVIDER</span>
          <select
            value={provider}
            onChange={(event) => {
              updateHubPreference("provider", event.currentTarget.value as ProviderName);
              setSelected(null);
            }}
          >
            <option value="civitai">Civitai</option>
            <option value="huggingface">Hugging Face</option>
          </select>
        </label>
      </header>

      <nav className="hub-categories" aria-label="Model categories">
        <button className={!category ? "selected" : ""} onClick={() => updateHubPreference("category", "")} type="button">Featured</button>
        {categories.map((item) => (
          <button
            className={category === item ? "selected" : ""}
            key={item}
            onClick={() => {
              updateHubPreference("category", category === item ? "" : item);
              notify("Categories are community discovery labels, not compatibility or safety guarantees. Review details and license before downloading.", "info");
            }}
            type="button"
          >
            {item}
          </button>
        ))}
      </nav>

      <div className="hub-filter-bar">
        <label className="hub-search">
          <svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="10.8" cy="10.8" r="6.4" /><path d="m16 16 4.2 4.2" /></svg>
          <input
            onChange={(event) => updateHubPreference("query", event.currentTarget.value)}
            placeholder="Search models by name, creator, or tag"
            value={query}
          />
          {query && <button aria-label="Clear search" className="hub-search-clear" onClick={() => updateHubPreference("query", "")} type="button">&#x00D7;</button>}
        </label>
        <details className="hub-filter-menu">
          <summary>
            <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M4 5h16l-6.3 7.1v5.4l-3.4 1.8v-7.2L4 5Z" /></svg>
            <span>Filters</span>
            {activeFilterCount > 0 && <strong>{activeFilterCount}</strong>}
          </summary>
          <div className="hub-filter-popover">
            <div className="hub-filter-popover-heading">
              <strong>Refine results</strong>
              <button disabled={activeFilterCount === 0} onClick={() => { updateHubPreference("modelType", ""); updateHubPreference("architecture", ""); updateHubPreference("sort", "popular"); updateHubPreference("includeNsfw", false); }} type="button">Clear</button>
            </div>
            <label className="hub-nsfw-filter">
              <input checked={includeNsfw} onChange={(event) => {
                const enabled = event.currentTarget.checked;
                updateHubPreference("includeNsfw", enabled);
                if (enabled) notify("Unfiltered results may include adult-tagged models. Provider labels may not catch every item.", "info");
              }} type="checkbox" />
              <span><strong>Include Unfiltered / NSFW</strong></span>
            </label>
            <label><span>Type</span><select value={modelType} onChange={(event) => updateHubPreference("modelType", event.currentTarget.value)}>
              <option value="">All types</option>
              {modelTypes.map((item) => <option key={item} value={item}>{item}</option>)}
            </select></label>
            <label><span>Architecture</span><select value={architecture} onChange={(event) => updateHubPreference("architecture", event.currentTarget.value)}>
              <option value="">All architectures</option>
              {architectures.map((item) => <option key={item} value={item}>{item}</option>)}
            </select></label>
            <label><span>Sort</span><select value={sort} onChange={(event) => updateHubPreference("sort", event.currentTarget.value)}>
              <option value="popular">Popularity</option>
              <option value="recent">Recently updated</option>
            </select></label>
            <button className="hub-filter-refresh" disabled={searching} onClick={() => setRefresh((value) => value + 1)} type="button">
              {searching ? "Updating results..." : "Refresh results"}
            </button>
          </div>
        </details>
      </div>

      <div className="hub-browser">
        <div className="hub-results">
          <div className="hub-result-heading">
            <strong>{category || "Featured models"}</strong>
            <span>{searching ? "Searching provider..." : `${models.length} results · ${provider === "civitai" ? "Civitai" : "Hugging Face"}`}</span>
          </div>
          <div className="hub-model-scroll">
          {models.length === 0 && !searching ? (
            <div className="hub-empty">
              <h2>No models found</h2>
              <p>Try another search or clear some filters. Provider availability and regional restrictions can affect results.</p>
            </div>
          ) : (
            <div className="hub-model-grid">
              {models.map((model) => {
                const installed = isModelInstalled(model, installedModels);
                return (
                <button
                  aria-pressed={selected?.provider_id === model.provider_id}
                  className={`hub-model-card${selected?.provider_id === model.provider_id ? " active" : ""}`}
                  key={`${model.provider}:${model.provider_id}`}
                  onClick={() => void selectModel(model)}
                  type="button"
                >
                  {model.preview_images[0] ? (
                    <img alt="" loading="lazy" referrerPolicy="no-referrer" src={model.preview_images[0]} />
                  ) : <div className="hub-no-preview">LOCAL MODEL<br />DISCOVERY</div>}
                  <span className="hub-card-type">{model.model_type}</span>
                  {installed && <span className="hub-installed-badge">Already installed</span>}
                  <strong title={model.name}>{model.name}</strong>
                  <span>{model.creator || "Creator not listed"} · {model.architecture}</span>
                  <small>{model.download_count === null ? "Popularity unavailable" : `${model.download_count.toLocaleString()} downloads`}</small>
                </button>
                );
              })}
            </div>
          )}
          </div>
        </div>

        <aside className="hub-details">
          {selected ? (
            <>
              <div className="hub-detail-scroll">
              <div className="hub-detail-title">
                <span>{selected.provider === "civitai" ? "CIVITAI" : "HUGGING FACE"} · {selected.category}</span>
                <h2>{selected.name}</h2>
                <p>by {selected.creator || "Unknown creator"}</p>
              </div>
              {selected.preview_images.length > 0 && (
                <div className="hub-preview-strip">
                  {selected.preview_images.slice(0, 4).map((image, index) => (
                    <button
                      aria-label={`Open preview ${index + 1} of ${selected.preview_images.length} for ${selected.name}`}
                      className="hub-preview-button"
                      key={image}
                      onClick={() => setPreviewIndex(index)}
                      type="button"
                    >
                      <img alt={`Preview ${index + 1} for ${selected.name}`} loading="lazy" referrerPolicy="no-referrer" src={image} />
                      <span>View larger</span>
                    </button>
                  ))}
                </div>
              )}
              <div className={"hub-compatibility " + selected.compatibility}>
                {selected.compatibility === "supported"
                  ? "Ready to use with FisaImage"
                  : selected.compatibility === "unknown"
                    ? "We could not confirm that this model will work"
                    : selected.model_type === "lora" && loraBaseArchitecture
                      ? "Needs a matching " + loraBaseArchitecture + " model"
                      : "Can be downloaded, but cannot be used in FisaImage yet"}
              </div>
              {selected.model_type === "lora" && (
                <div className={"hub-base-model-action" + (loraBaseArchitecture ? " supported" : " unsupported")}>
                  <div>
                    <strong>
                      {loraBaseArchitecture
                        ? "Made for " + (loraBaseModel || loraBaseArchitecture)
                        : loraBaseModel
                          ? "Not usable in FisaImage yet"
                          : "Required model not listed"}
                    </strong>
                    <span>
                      {loraBaseArchitecture
                        ? "This add-on needs a matching model. Find one below, then review and download it."
                        : loraBaseModel
                          ? "This add-on was made for " + loraBaseModel + ". FisaImage currently works with Stable Diffusion 1.5 and SDXL, so this add-on cannot be used here. Downloading " + loraBaseModel + " will not change that."
                          : "The creator did not list the model this add-on needs. Check the original model page before downloading."}
                    </span>
                  </div>
                  {loraBaseArchitecture && (
                    <button onClick={findLoraBaseCheckpoint} type="button">
                      Find matching model
                    </button>
                  )}
                </div>
              )}
              <dl className="hub-metadata">
                <div><dt>Architecture</dt><dd>{selected.architecture}</dd></div>
                <div><dt>Model type</dt><dd>{selected.model_type}</dd></div>
                {selectedVersion?.base_model && <div><dt>Made for</dt><dd>{selectedVersion.base_model}</dd></div>}
                <div><dt>Provider</dt><dd>{selected.provider === "civitai" ? "Civitai" : "Hugging Face"}</dd></div>
                <div><dt>License / usage</dt><dd>{selected.license || "See original model page"}</dd></div>
                <div><dt>Downloads</dt><dd>{selected.download_count?.toLocaleString() ?? "Not provided"}</dd></div>
                <div><dt>Category label</dt><dd>{selected.category} · app classified</dd></div>
              </dl>
              {selected.tags.length > 0 && (
                <div className="hub-tags">
                  <span>PROVIDER-SUPPLIED TAGS</span>
                  <div>{selected.tags.slice(0, 16).map((tag) => <i key={tag}>{tag}</i>)}</div>
                </div>
              )}
              {selected.description && (
                <div className="hub-description">
                  <h3>Provider description</h3>
                  <p>{selected.description.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").slice(0, 2000)}</p>
                </div>
              )}
              <a className="hub-source-link" href={selected.source_url} rel="noreferrer" target="_blank">
                View original {selected.provider === "civitai" ? "Civitai" : "Hugging Face"} page ↗
              </a>
              </div>
              <div className="hub-download-dock">
              <label className="hub-select">
                <span>VERSION</span>
                <select
                  value={selectedVersion?.id ?? ""}
                  onChange={(event) => {
                    setVersionId(event.currentTarget.value);
                    setFileId("");
                  }}
                >
                  {selected.versions.map((version) => (
                    <option key={version.id} value={version.id}>{version.name || version.id}</option>
                  ))}
                </select>
              </label>
              <label className="hub-select">
                <span>SAFE TENSORS FILE</span>
                <select
                  value={selectedFile?.id ?? ""}
                  onChange={(event) => setFileId(event.currentTarget.value)}
                >
                  {(selectedVersion?.files ?? []).map((file) => (
                    <option key={file.id} value={file.id}>{file.filename} · {formatBytes(file.size_bytes)}</option>
                  ))}
                </select>
              </label>
              {selectedFile && (
                <div className="hub-file-facts">
                  <span>{formatBytes(selectedFile.size_bytes)}</span>
                  <span>{selectedFile.checksum ? `Provider ${selectedFile.checksum_algorithm?.toUpperCase()} checksum available` : "No provider checksum listed"}</span>
                </div>
              )}
              {!storage?.temporary_download_configured && (
                <p className="hub-storage-warning">
                  Set a temporary download directory before downloading large files.{" "}
                  <button onClick={onOpenSettings} type="button">Open Settings</button>
                </p>
              )}
              <button
                className={`hub-download-button${selectedDownloadActive ? " downloading" : ""}`}
                aria-live="polite"
                disabled={
                  !selectedFile ||
                  selectedFileInstalled ||
                  !storage?.temporary_download_configured ||
                  !backendReady ||
                  startingDownload ||
                  selectedDownloadActive ||
                  (selectedDownload?.status === "completed" && selectedDownload.installed_file_exists)
                }
                style={selectedDownloadActive && selectedDownloadPercent !== null
                  ? { background: `linear-gradient(90deg, #7562c8 ${selectedDownloadPercent}%, #24232d ${selectedDownloadPercent}%)` }
                  : undefined}
                onClick={handleSelectedDownload}
                type="button"
              >
                {downloadButtonLabel}
              </button>
              </div>
            </>
          ) : (
            <div className="hub-detail-scroll hub-detail-empty-wrap">
              <div className="hub-detail-empty">
              <span>MODEL DETAILS</span>
              <h2>Select a model</h2>
              <p>Review provider attribution, files, compatibility, and license details before installing.</p>
              </div>
            </div>
          )}
        </aside>
      </div>

      {previewIndex !== null && selected?.preview_images[previewIndex] && (
        <div
          className="hub-image-viewer"
          onClick={() => setPreviewIndex(null)}
          role="presentation"
        >
          <div
            aria-label={`Image preview for ${selected.name}`}
            aria-modal="true"
            className="hub-image-viewer-dialog"
            onClick={(event) => event.stopPropagation()}
            role="dialog"
          >
            <button className="hub-image-viewer-close" onClick={() => setPreviewIndex(null)} type="button" aria-label="Close preview">×</button>
            {selected.preview_images.length > 1 && (
              <button
                className="hub-image-viewer-nav previous"
                onClick={() => setPreviewIndex((previewIndex - 1 + selected.preview_images.length) % selected.preview_images.length)}
                type="button"
                aria-label="Previous preview"
              >‹</button>
            )}
            <img src={selected.preview_images[previewIndex]} alt={`Preview ${previewIndex + 1} for ${selected.name}`} referrerPolicy="no-referrer" />
            {selected.preview_images.length > 1 && (
              <button
                className="hub-image-viewer-nav next"
                onClick={() => setPreviewIndex((previewIndex + 1) % selected.preview_images.length)}
                type="button"
                aria-label="Next preview"
              >›</button>
            )}
            <span>{selected.name} · {previewIndex + 1} / {selected.preview_images.length}</span>
          </div>
        </div>
      )}

    </section>
  );
}
