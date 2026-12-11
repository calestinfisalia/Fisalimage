import { useCallback, useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { invoke } from "@tauri-apps/api/core";
import { notify } from "../../notifications";
import { useGenerationSettingsStore } from "../../stores/generationSettingsStore";
import "./SettingsPage.css";

interface StorageSettings {
  model_storage_directory: string;
  temporary_download_directory: string;
  model_storage_free_bytes: number | null;
  temporary_download_free_bytes: number | null;
  temporary_download_configured: boolean;
}

interface MigrationPreview {
  destination: string;
  model_count: number;
  total_size_bytes: number;
  free_bytes: number;
  sufficient_space: boolean;
}

interface MigrationJob {
  id: string;
  destination: string;
  model_count: number;
  total_size_bytes: number;
  copied_bytes: number;
  status: "queued" | "running" | "cancelling" | "completed" | "cancelled" | "failed";
  error: string | null;
}

interface CivitaiCredentialStatus {
  configured: boolean;
  source: "environment" | "credential_manager" | "none";
  masked: string | null;
}

interface CivitaiConnectionStatus {
  status:
    | "no_key"
    | "valid"
    | "invalid_key"
    | "forbidden"
    | "rate_limited"
    | "network_error"
    | "server_error"
    | "unexpected"
    | "provider_error";
  message: string;
  authenticated: boolean;
  username: string | null;
}

interface RuntimeDiagnostics {
  mode: "development" | "installed";
  status: string;
  runtime_id: string | null;
  runtime_integrity: string;
  manifest_schema_version: number | null;
  python: {
    executable: string | null;
    version: string | null;
    architecture: string | null;
    bits: number;
  };
  dependencies: {
    status: string;
    missing: string[];
    mismatched: Record<string, string>;
  };
  pytorch: {
    version: string | null;
    cuda_version: string | null;
  };
  gpu: {
    detected: boolean;
    driver_version: string | null;
    devices: { name: string }[];
    total_vram_bytes: number | null;
    available_vram_bytes: number | null;
  };
  cuda: {
    initialization: string;
    allocation_test: string;
    available_vram_bytes: number | null;
  };
  system_memory: {
    total_bytes: number | null;
    available_bytes: number | null;
  };
  errors: { code: string; message: string }[];
}

interface RuntimeProvisionStatus {
  jobId: string;
  status: string;
  phase: string;
  step: string;
  message: string;
  runtimeId: string;
  downloadedBytes: number;
  totalBytes: number;
  downloads: { id: string; fileName: string; status: string; downloadedBytes: number; totalBytes: number }[];
  availableDiskBytes: number | null;
  estimatedDiskBytes: number;
  cancelRequested: boolean;
  errorCode: string | null;
}

interface ComfyUiInstallStatus {
  status: string;
  phase: string;
  message: string;
  version: string;
  installedPath: string | null;
  downloadedBytes: number;
  totalBytes: number;
  availableDiskBytes: number | null;
  estimatedDiskBytes: number;
  cancelRequested: boolean;
}

interface EnginePreference {
  engine: "automatic" | "diffusers" | "comfyui";
  manual_engine: "diffusers" | "comfyui";
  available_engines: string[];
  comfyui_installed: boolean;
  comfyui_version: string;
}

interface TemporaryFile {
  id: string;
  name: string;
  size_bytes: number;
  modified_at: string;
  status: string;
  protected: boolean;
}

type SettingsTab = "General" | "Inference & Engines" | "Storage" | "Providers & System" | "Help & FAQ";

interface HelpFaqItem {
  category: string;
  question: string;
  steps: string[];
}

const HELP_FAQ_ITEMS: HelpFaqItem[] = [
  {
    category: "Prompts and LoRAs",
    question: "Why does the image ignore part of my prompt?",
    steps: [
      "Positive Prompt describes what you want to see. Negative Prompt describes what you want to avoid.",
      "Some combinations are intentional: asking for no clothes in Positive Prompt and placing clothing terms in Negative Prompt both point in the same direction.",
      "A checkpoint or LoRA may strongly favor a learned look. Lower the LoRA strength, then compare with the LoRA disabled. Change one setting at a time.",
      "Check the model page or its notes for a required trigger word. Prompts guide the model; they cannot guarantee an exact result.",
    ],
  },
  {
    category: "Image-to-Image",
    question: "Why does Image-to-Image barely change my image?",
    steps: [
      "Increase Denoising strength in small increments. Lower values preserve the source more; higher values allow larger changes and may alter identity or composition.",
      "For a small, local edit, use Inpainting and mask the area to change when available.",
      "Try a prompt that names the desired change clearly, and avoid changing several unrelated details at once.",
    ],
  },
  {
    category: "Image-to-Image",
    question: "Why does the character keep the same outfit?",
    steps: [
      "Character and style LoRAs can strongly reproduce the outfit they learned. Reduce their strength or temporarily disable them to compare.",
      "Describe the new outfit in Positive Prompt and the old outfit in Negative Prompt.",
      "For a clothing-only edit, use Inpainting and mask the clothing area when available. A standard Image-to-Image pass may change the whole image.",
    ],
  },
  {
    category: "Image size and quality",
    question: "Why is the result cropped or the proportions look wrong?",
    steps: [
      "For Image-to-Image, choose Match input for Aspect ratio to preserve the source proportions.",
      "If you select another aspect ratio, the image may be cropped to fit it. Choose a Long edge resolution that suits your available VRAM.",
      "Change aspect ratio and resolution separately so you can identify which setting caused the difference.",
    ],
  },
  {
    category: "Performance",
    question: "Why is GPU usage or VRAM usage low or inconsistent?",
    steps: [
      "Usage can fluctuate while the app loads a model, transfers data, decodes a preview, or saves a result.",
      "On an 8 GB GPU, memory-saving options may offload work to system RAM. The app does not need to fill all VRAM to generate an image.",
      "Check the Hardware panel and Runtime diagnostics. If generation is progressing and completes, a low momentary reading alone does not mean the GPU failed.",
    ],
  },
  {
    category: "Runtime and models",
    question: "Why is the backend unavailable or a model will not load?",
    steps: [
      "Open Settings > Providers & System > Runtime diagnostics and review Runtime integrity, Python version, and Dependencies.",
      "Open Settings > Inference & Engines to check whether the required runtime is installed. Automatic mode selects only supported routes; it does not add support for every model family.",
      "Check Model Library for the model architecture and compatibility status. SD 1.5 support files are managed separately from model weights.",
    ],
  },
  {
    category: "Downloads",
    question: "Why did a model download stop or fail verification?",
    steps: [
      "Open Downloads and use Resume if the entry is resumable.",
      "If verification reports a checksum mismatch, cancel that entry and retry the download from the model page. Do not import an incomplete file.",
      "Check that the temporary download folder has enough free space in Settings > Storage.",
    ],
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isOptionalString(value: unknown): value is string | null {
  return typeof value === "string" || value === null;
}

function isOptionalNumber(value: unknown): value is number | null {
  return typeof value === "number" || value === null;
}

function isCivitaiCredentialStatus(
  value: unknown,
): value is CivitaiCredentialStatus {
  return (
    isRecord(value) &&
    typeof value.configured === "boolean" &&
    ["environment", "credential_manager", "none"].includes(
      String(value.source),
    ) &&
    isOptionalString(value.masked)
  );
}

function isCivitaiConnectionStatus(
  value: unknown,
): value is CivitaiConnectionStatus {
  return (
    isRecord(value) &&
    [
      "no_key",
      "valid",
      "invalid_key",
      "forbidden",
      "rate_limited",
      "network_error",
      "server_error",
      "unexpected",
      "provider_error",
    ].includes(String(value.status)) &&
    typeof value.message === "string" &&
    typeof value.authenticated === "boolean" &&
    isOptionalString(value.username)
  );
}

function isRuntimeProvisionStatus(value: unknown): value is RuntimeProvisionStatus {
  if (!isRecord(value)) return false;
  return (
    typeof value.jobId === "string" &&
    typeof value.status === "string" &&
    typeof value.phase === "string" &&
    typeof value.step === "string" &&
    typeof value.message === "string" &&
    typeof value.runtimeId === "string" &&
    typeof value.downloadedBytes === "number" &&
    typeof value.totalBytes === "number" &&
    Array.isArray(value.downloads) &&
    value.downloads.every((file) => isRecord(file) && typeof file.id === "string" &&
      typeof file.fileName === "string" && typeof file.status === "string" &&
      typeof file.downloadedBytes === "number" && typeof file.totalBytes === "number") &&
    isOptionalNumber(value.availableDiskBytes) &&
    typeof value.estimatedDiskBytes === "number" &&
    typeof value.cancelRequested === "boolean" &&
    isOptionalString(value.errorCode)
  );
}

function isComfyUiInstallStatus(value: unknown): value is ComfyUiInstallStatus {
  return (
    isRecord(value) &&
    typeof value.status === "string" &&
    typeof value.phase === "string" &&
    typeof value.message === "string" &&
    typeof value.version === "string" &&
    (typeof value.installedPath === "string" || value.installedPath === null) &&
    typeof value.downloadedBytes === "number" &&
    typeof value.totalBytes === "number" &&
    (typeof value.availableDiskBytes === "number" || value.availableDiskBytes === null) &&
    typeof value.estimatedDiskBytes === "number" &&
    typeof value.cancelRequested === "boolean"
  );
}

function isEnginePreference(value: unknown): value is EnginePreference {
  return (
    isRecord(value) &&
    ["automatic", "diffusers", "comfyui"].includes(String(value.engine)) &&
    ["diffusers", "comfyui"].includes(String(value.manual_engine)) &&
    Array.isArray(value.available_engines) &&
    value.available_engines.every((engine) => typeof engine === "string") &&
    typeof value.comfyui_installed === "boolean" &&
    typeof value.comfyui_version === "string"
  );
}

function isRuntimeDiagnostics(value: unknown): value is RuntimeDiagnostics {
  if (!isRecord(value)) return false;
  const python = value.python;
  const dependencies = value.dependencies;
  const pytorch = value.pytorch;
  const gpu = value.gpu;
  const cuda = value.cuda;
  const systemMemory = value.system_memory;
  return (
    (value.mode === "development" || value.mode === "installed") &&
    typeof value.status === "string" &&
    isOptionalString(value.runtime_id) &&
    typeof value.runtime_integrity === "string" &&
    isOptionalNumber(value.manifest_schema_version) &&
    isRecord(python) &&
    isOptionalString(python.executable) &&
    isOptionalString(python.version) &&
    isOptionalString(python.architecture) &&
    typeof python.bits === "number" &&
    isRecord(dependencies) &&
    typeof dependencies.status === "string" &&
    Array.isArray(dependencies.missing) &&
    dependencies.missing.every((entry) => typeof entry === "string") &&
    isRecord(dependencies.mismatched) &&
    Object.values(dependencies.mismatched).every((entry) => typeof entry === "string") &&
    isRecord(pytorch) &&
    isOptionalString(pytorch.version) &&
    isOptionalString(pytorch.cuda_version) &&
    isRecord(gpu) &&
    typeof gpu.detected === "boolean" &&
    isOptionalString(gpu.driver_version) &&
    Array.isArray(gpu.devices) &&
    gpu.devices.every((device) => isRecord(device) && typeof device.name === "string") &&
    isOptionalNumber(gpu.total_vram_bytes) &&
    isOptionalNumber(gpu.available_vram_bytes) &&
    isRecord(cuda) &&
    typeof cuda.initialization === "string" &&
    typeof cuda.allocation_test === "string" &&
    isOptionalNumber(cuda.available_vram_bytes) &&
    isRecord(systemMemory) &&
    isOptionalNumber(systemMemory.total_bytes) &&
    isOptionalNumber(systemMemory.available_bytes) &&
    Array.isArray(value.errors) &&
    value.errors.every(
      (error) =>
        isRecord(error) &&
        typeof error.code === "string" &&
        typeof error.message === "string",
    )
  );
}

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "Unavailable";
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

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function readResponse(response: Response): Promise<unknown> {
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`Storage service returned HTTP ${response.status}.`);
  }
  if (!response.ok) {
    if (isRecord(payload) && typeof payload.detail === "string") {
      throw new Error(payload.detail);
    }
    throw new Error(`Storage service returned HTTP ${response.status}.`);
  }
  return payload;
}

function isStorageSettings(value: unknown): value is StorageSettings {
  return (
    isRecord(value) &&
    typeof value.model_storage_directory === "string" &&
    typeof value.temporary_download_directory === "string" &&
    (typeof value.model_storage_free_bytes === "number" ||
      value.model_storage_free_bytes === null) &&
    (typeof value.temporary_download_free_bytes === "number" ||
      value.temporary_download_free_bytes === null) &&
    typeof value.temporary_download_configured === "boolean"
  );
}

function isMigrationPreview(value: unknown): value is MigrationPreview {
  return (
    isRecord(value) &&
    typeof value.destination === "string" &&
    typeof value.model_count === "number" &&
    typeof value.total_size_bytes === "number" &&
    typeof value.free_bytes === "number" &&
    typeof value.sufficient_space === "boolean"
  );
}

function isMigrationJob(value: unknown): value is MigrationJob {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.destination === "string" &&
    typeof value.model_count === "number" &&
    typeof value.total_size_bytes === "number" &&
    typeof value.copied_bytes === "number" &&
    ["queued", "running", "cancelling", "completed", "cancelled", "failed"].includes(
      String(value.status),
    ) &&
    (typeof value.error === "string" || value.error === null)
  );
}

export function SettingsPage({
  baseUrl,
  backendReady,
  onOpenSD15ConfigSetup,
}: {
  baseUrl: string;
  backendReady: boolean;
  onOpenSD15ConfigSetup: () => void;
}) {
  const livePreviewEnabled = useGenerationSettingsStore((state) => state.livePreviewEnabled);
  const setLivePreviewEnabled = useGenerationSettingsStore((state) => state.setLivePreviewEnabled);
  const generationAnimationEnabled = useGenerationSettingsStore((state) => state.generationAnimationEnabled);
  const setGenerationAnimationEnabled = useGenerationSettingsStore((state) => state.setGenerationAnimationEnabled);
  const [livePreviewSaving, setLivePreviewSaving] = useState(false);
  const [settings, setSettings] = useState<StorageSettings | null>(null);
  const [preview, setPreview] = useState<MigrationPreview | null>(null);
  const [migration, setMigration] = useState<MigrationJob | null>(null);
  const [migrationDestination, setMigrationDestination] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [runtimeDiagnostics, setRuntimeDiagnostics] =
    useState<RuntimeDiagnostics | null>(null);
  const [runtimeDiagnosticsError, setRuntimeDiagnosticsError] =
    useState<string | null>(null);
  const [runtimeProvision, setRuntimeProvision] =
    useState<RuntimeProvisionStatus | null>(null);
  const [runtimeProvisionError, setRuntimeProvisionError] =
    useState<string | null>(null);
  const [comfyUiInstall, setComfyUiInstall] =
    useState<ComfyUiInstallStatus | null>(null);
  const [comfyUiInstallError, setComfyUiInstallError] = useState<string | null>(null);
  const [enginePreference, setEnginePreference] = useState<EnginePreference | null>(null);
  const [enginePreferenceSaving, setEnginePreferenceSaving] = useState(false);
  const [civitaiStatus, setCivitaiStatus] =
    useState<CivitaiCredentialStatus | null>(null);
  const [civitaiConnection, setCivitaiConnection] =
    useState<CivitaiConnectionStatus | null>(null);
  const [civitaiKey, setCivitaiKey] = useState("");
  const [civitaiError, setCivitaiError] = useState<string | null>(null);
  const [temporaryFiles, setTemporaryFiles] = useState<TemporaryFile[]>([]);
  const [selectedTemporaryFiles, setSelectedTemporaryFiles] = useState<string[]>([]);
  const [temporaryFilesLoading, setTemporaryFilesLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<SettingsTab>("General");
  const [faqSearch, setFaqSearch] = useState("");

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);
  useEffect(() => {
    if (notice) notify(notice, "success");
  }, [notice]);
  useEffect(() => {
    if (runtimeDiagnosticsError) notify(runtimeDiagnosticsError, "error");
  }, [runtimeDiagnosticsError]);
  useEffect(() => {
    if (runtimeProvisionError) notify(runtimeProvisionError, "error");
  }, [runtimeProvisionError]);
  useEffect(() => {
    if (comfyUiInstallError) notify(comfyUiInstallError, "error");
  }, [comfyUiInstallError]);
  useEffect(() => {
    if (civitaiError) notify(civitaiError, "error");
  }, [civitaiError]);
  useEffect(() => {
    if (migration?.error) notify(migration.error, "error");
  }, [migration?.error]);

  useEffect(() => {
    let active = true;
    void invoke<unknown>("runtime_diagnostics")
      .then((value) => {
        if (!isRuntimeDiagnostics(value)) {
          throw new Error("The desktop host returned invalid runtime diagnostics.");
        }
        if (active) setRuntimeDiagnostics(value);
      })
      .catch((diagnosticError: unknown) => {
        if (active) setRuntimeDiagnosticsError(errorText(diagnosticError));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    void fetch(`${baseUrl}/api/v1/engines/preference`)
      .then((response) => readResponse(response))
      .then((value) => {
        if (!isEnginePreference(value)) {
          throw new Error("The backend returned invalid inference engine settings.");
        }
        if (active) setEnginePreference(value);
      })
      .catch((engineError: unknown) => {
        if (active) setComfyUiInstallError(errorText(engineError));
      });
    return () => { active = false; };
  }, [backendReady, baseUrl, comfyUiInstall?.status]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    void fetch(`${baseUrl}/api/v1/generation/settings/live-preview`)
      .then((response) => readResponse(response))
      .then((value) => {
        if (!isRecord(value) || typeof value.live_preview_enabled !== "boolean") {
          throw new Error("The backend returned invalid generation preview settings.");
        }
        if (active) setLivePreviewEnabled(value.live_preview_enabled);
      })
      .catch((settingError: unknown) => {
        if (active) setError(errorText(settingError));
      });
    return () => { active = false; };
  }, [backendReady, baseUrl, setLivePreviewEnabled]);

  const updateLivePreviewSetting = async (enabled: boolean) => {
    setLivePreviewSaving(true);
    setError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/generation/settings/live-preview`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ live_preview_enabled: enabled }),
      });
      const value: unknown = await readResponse(response);
      if (!isRecord(value) || typeof value.live_preview_enabled !== "boolean") {
        throw new Error("The backend returned invalid generation preview settings.");
      }
      setLivePreviewEnabled(value.live_preview_enabled);
      setNotice(value.live_preview_enabled ? "Live generation previews enabled." : "Live generation previews disabled.");
    } catch (settingError) {
      setError(errorText(settingError));
    } finally {
      setLivePreviewSaving(false);
    }
  };

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    void fetch(`${baseUrl}/api/v1/hub/settings/civitai`)
      .then((response) => readResponse(response))
      .then((value) => {
        if (!isCivitaiCredentialStatus(value)) {
          throw new Error("The backend returned invalid Civitai credential status.");
        }
        if (active) setCivitaiStatus(value);
      })
      .catch((statusError: unknown) => {
        if (active) setCivitaiError(errorText(statusError));
      });
    return () => {
      active = false;
    };
  }, [backendReady, baseUrl]);

  useEffect(() => {
    let active = true;
    void invoke<unknown>("runtime_provision_status")
      .then((value) => {
        if (!isRuntimeProvisionStatus(value)) {
          throw new Error("The desktop host returned invalid runtime provisioning status.");
        }
        if (active) setRuntimeProvision(value);
      })
      .catch((statusError: unknown) => {
        if (active) setRuntimeProvisionError(errorText(statusError));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!runtimeProvision || !["running", "cancelling"].includes(runtimeProvision.status)) {
      return;
    }
    const timer = window.setInterval(() => {
      void invoke<unknown>("runtime_provision_status")
        .then((value) => {
          if (isRuntimeProvisionStatus(value)) setRuntimeProvision(value);
        })
        .catch((statusError: unknown) => {
          setRuntimeProvisionError(errorText(statusError));
        });
    }, 500);
    return () => window.clearInterval(timer);
  }, [runtimeProvision?.status]);

  useEffect(() => {
    let active = true;
    void invoke<unknown>("comfyui_install_status")
      .then((value) => {
        if (!isComfyUiInstallStatus(value)) throw new Error("The desktop host returned invalid ComfyUI status.");
        if (active) setComfyUiInstall(value);
      })
      .catch((statusError: unknown) => {
        if (active) setComfyUiInstallError(errorText(statusError));
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!comfyUiInstall || !["running", "cancelling"].includes(comfyUiInstall.status)) return;
    const timer = window.setInterval(() => {
      void invoke<unknown>("comfyui_install_status")
        .then((value) => {
          if (isComfyUiInstallStatus(value)) setComfyUiInstall(value);
        })
        .catch((statusError: unknown) => setComfyUiInstallError(errorText(statusError)));
    }, 500);
    return () => window.clearInterval(timer);
  }, [comfyUiInstall?.status]);

  const startComfyUiInstall = async () => {
    setComfyUiInstallError(null);
    try {
      const value = await invoke<unknown>("comfyui_install_start");
      if (!isComfyUiInstallStatus(value)) throw new Error("The desktop host returned invalid ComfyUI status.");
      setComfyUiInstall(value);
    } catch (startError) {
      setComfyUiInstallError(errorText(startError));
    }
  };

  const cancelComfyUiInstall = async () => {
    setComfyUiInstallError(null);
    try {
      const value = await invoke<unknown>("comfyui_install_cancel");
      if (!isComfyUiInstallStatus(value)) throw new Error("The desktop host returned invalid ComfyUI status.");
      setComfyUiInstall(value);
    } catch (cancelError) {
      setComfyUiInstallError(errorText(cancelError));
    }
  };

  const updateEnginePreference = async (engine: EnginePreference["engine"]) => {
    if (!enginePreference || enginePreferenceSaving || !backendReady) return;
    setEnginePreferenceSaving(true);
    setComfyUiInstallError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/engines/preference`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine }),
      });
      const value = await readResponse(response);
      if (!isEnginePreference(value)) {
        throw new Error("The backend returned invalid inference engine settings.");
      }
      setEnginePreference(value);
      setNotice("Inference engine preference saved.");
    } catch (engineError) {
      setComfyUiInstallError(errorText(engineError));
    } finally {
      setEnginePreferenceSaving(false);
    }
  };

  const startRuntimeProvision = async () => {
    setRuntimeProvisionError(null);
    try {
      const value = await invoke<unknown>("runtime_provision_start");
      if (!isRuntimeProvisionStatus(value)) {
        throw new Error("The desktop host returned invalid runtime provisioning status.");
      }
      setRuntimeProvision(value);
    } catch (startError) {
      setRuntimeProvisionError(errorText(startError));
    }
  };

  const cancelRuntimeProvision = async () => {
    setRuntimeProvisionError(null);
    try {
      const value = await invoke<unknown>("runtime_provision_cancel");
      if (!isRuntimeProvisionStatus(value)) {
        throw new Error("The desktop host returned invalid runtime provisioning status.");
      }
      setRuntimeProvision(value);
    } catch (cancelError) {
      setRuntimeProvisionError(errorText(cancelError));
    }
  };

  const saveCivitaiKey = async () => {
    setCivitaiError(null);
    setCivitaiConnection(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/civitai`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: civitaiKey }),
      });
      const body = await readResponse(response);
      if (!isCivitaiCredentialStatus(body)) {
        throw new Error("The backend returned invalid Civitai credential status.");
      }
      setCivitaiStatus(body);
      setCivitaiKey("");
    } catch (saveError) {
      setCivitaiError(errorText(saveError));
    }
  };

  const clearCivitaiKey = async () => {
    setCivitaiError(null);
    setCivitaiConnection(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/civitai`, {
        method: "DELETE",
      });
      const body = await readResponse(response);
      if (!isCivitaiCredentialStatus(body)) {
        throw new Error("The backend returned invalid Civitai credential status.");
      }
      setCivitaiStatus(body);
      setCivitaiKey("");
    } catch (clearError) {
      setCivitaiError(errorText(clearError));
    }
  };

  const testCivitaiConnection = async () => {
    setCivitaiError(null);
    setCivitaiConnection(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/civitai/test`, {
        method: "POST",
      });
      const body = await readResponse(response);
      if (!isCivitaiConnectionStatus(body)) {
        throw new Error("The backend returned invalid Civitai connection status.");
      }
      setCivitaiConnection(body);
    } catch (testError) {
      setCivitaiError(errorText(testError));
    }
  };

  const loadSettings = useCallback(async () => {
    const response = await fetch(`${baseUrl}/api/v1/hub/settings/storage`);
    const body: unknown = await readResponse(response);
    if (!isStorageSettings(body)) {
      throw new Error("The backend returned invalid storage settings.");
    }
    setSettings(body);
  }, [baseUrl]);

  const loadTemporaryFiles = useCallback(async () => {
    const response = await fetch(`${baseUrl}/api/v1/hub/settings/storage/temporary-files`);
    const body = await readResponse(response);
    if (!isRecord(body) || !Array.isArray(body.items) || !body.items.every((item) =>
      isRecord(item) && typeof item.id === "string" && typeof item.name === "string" &&
      typeof item.size_bytes === "number" && typeof item.modified_at === "string" &&
      typeof item.status === "string" && typeof item.protected === "boolean")) {
      throw new Error("The backend returned an invalid temporary-file list.");
    }
    setTemporaryFiles(body.items as unknown as TemporaryFile[]);
    setSelectedTemporaryFiles([]);
  }, [baseUrl]);

  const clearSelectedTemporaryFiles = async () => {
    if (!selectedTemporaryFiles.length) return;
    const selected = new Set(selectedTemporaryFiles);
    const selectedItems = temporaryFiles.filter((item) => selected.has(item.id) && !item.protected);
    const total = selectedItems.reduce((size, item) => size + item.size_bytes, 0);
    if (!selectedItems.length || !window.confirm(`Permanently delete ${selectedItems.length} stale temporary file(s) (${formatBytes(total)})? Active and resumable downloads are protected.`)) return;
    setSaving(true);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/storage/temporary-files/clear`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_ids: selectedItems.map((item) => item.id) }),
      });
      const result = await readResponse(response);
      if (!isRecord(result) || typeof result.deleted !== "number" || typeof result.freed_bytes !== "number") {
        throw new Error("The backend returned an invalid cleanup result.");
      }
      setNotice(`Removed ${result.deleted} temporary file(s), freeing ${formatBytes(result.freed_bytes)}.`);
      await loadTemporaryFiles();
    } catch (cleanupError) {
      setError(errorText(cleanupError));
    } finally {
      setSaving(false);
    }
  };

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    let active = true;
    setLoading(true);
    setTemporaryFilesLoading(true);
    void loadSettings()
      .catch((loadError: unknown) => {
        if (active) setError(errorText(loadError));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    void loadTemporaryFiles()
      .catch((loadError: unknown) => { if (active) setError(errorText(loadError)); })
      .finally(() => { if (active) setTemporaryFilesLoading(false); });
    return () => {
      active = false;
    };
  }, [backendReady, baseUrl, loadSettings, loadTemporaryFiles]);

  useEffect(() => {
    if (!migration || !["queued", "running", "cancelling"].includes(migration.status)) return;
    let active = true;
    const poll = async () => {
      try {
        const response = await fetch(
          `${baseUrl}/api/v1/hub/settings/storage/migrations/${migration.id}`,
        );
        const body: unknown = await readResponse(response);
        if (!isMigrationJob(body)) throw new Error("Invalid migration status response.");
        if (!active) return;
        setMigration(body);
        if (body.status === "completed") {
          setNotice("Model files were copied and verified. The library now uses the new directory.");
          await loadSettings();
        }
      } catch (pollError) {
        if (active) setError(errorText(pollError));
      }
    };
    const timer = window.setInterval(() => void poll(), 1000);
    void poll();
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [baseUrl, loadSettings, migration]);

  const chooseDirectory = async (): Promise<string | null> => {
    const selected = await open({
      title: "Choose a local folder",
      directory: true,
      multiple: false,
      recursive: true,
    });
    return typeof selected === "string" ? selected : null;
  };

  const updateDirectory = async (field: "model_storage_directory" | "temporary_download_directory") => {
    setError(null);
    setNotice(null);
    try {
      const path = await chooseDirectory();
      if (!path) return;
      setSaving(true);
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/storage`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [field]: path }),
      });
      const body: unknown = await readResponse(response);
      if (!isStorageSettings(body)) throw new Error("Invalid storage settings response.");
      setSettings(body);
      if (field === "temporary_download_directory") await loadTemporaryFiles();
      setNotice(
        field === "model_storage_directory"
          ? "New imports and installations will use this directory. Existing files were not moved."
          : "Temporary download staging will use this directory.",
      );
    } catch (saveError) {
      setError(errorText(saveError));
    } finally {
      setSaving(false);
    }
  };

  const previewMigration = async () => {
    setError(null);
    setPreview(null);
    try {
      const destination = await chooseDirectory();
      if (!destination) return;
      setMigrationDestination(destination);
      const response = await fetch(
        `${baseUrl}/api/v1/hub/settings/storage/migration-preview`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ destination }),
        },
      );
      const body: unknown = await readResponse(response);
      if (!isMigrationPreview(body)) throw new Error("Invalid migration preview response.");
      setPreview(body);
    } catch (previewError) {
      setError(errorText(previewError));
    }
  };

  const startMigration = async () => {
    if (!preview?.sufficient_space) return;
    setError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/settings/storage/migrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ destination: migrationDestination }),
      });
      const body: unknown = await readResponse(response);
      if (!isMigrationJob(body)) throw new Error("Invalid storage migration response.");
      setMigration(body);
      setPreview(null);
    } catch (migrationError) {
      setError(errorText(migrationError));
    }
  };

  const cancelMigration = async () => {
    if (!migration) return;
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/hub/settings/storage/migrations/${migration.id}/cancel`,
        { method: "POST" },
      );
      const body: unknown = await readResponse(response);
      if (!isMigrationJob(body)) throw new Error("Invalid migration cancellation response.");
      setMigration(body);
    } catch (cancelError) {
      setError(errorText(cancelError));
    }
  };

  const migrationProgress =
    migration && migration.total_size_bytes > 0
      ? Math.min(100, (migration.copied_bytes / migration.total_size_bytes) * 100)
      : migration?.status === "completed"
        ? 100
        : 0;
  const normalizedFaqSearch = faqSearch.trim().toLowerCase();
  const filteredFaqItems = HELP_FAQ_ITEMS.filter((item) =>
    `${item.category} ${item.question} ${item.steps.join(" ")}`
      .toLowerCase()
      .includes(normalizedFaqSearch),
  );

  return (
    <section className="settings-page" aria-label="Settings">
      {!backendReady && <div className="settings-message error">Connect the local backend to manage settings.</div>}
      <nav className="settings-tabs" aria-label="Settings categories" role="tablist">{(["General", "Inference & Engines", "Storage", "Providers & System", "Help & FAQ"] as const).map((tab) => <button aria-controls={`settings-panel-${tab.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}`} aria-selected={activeTab === tab} className={activeTab === tab ? "active" : ""} id={`settings-tab-${tab.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}`} key={tab} onClick={() => setActiveTab(tab)} role="tab" type="button">{tab}</button>)}</nav>
      <div className="settings-content">
        <div id="settings-panel-general" aria-labelledby="settings-tab-general" hidden={activeTab !== "General"} role="tabpanel"><section className="settings-panel" aria-labelledby="generation-preview-title">
        <div className="settings-panel-heading">
          <div><span>GENERATION</span><h2 id="generation-preview-title">Generation visuals</h2></div>
          <span className={`settings-status-pill ${livePreviewEnabled ? "is-enabled" : "is-muted"}`}>{livePreviewEnabled ? "Enabled" : "Disabled"}</span>
        </div>
        <p>Choose how active generation appears. Turning live previews off skips preview decoding; ambient animation is a visual-only effect.</p>
        <div className="settings-preview-control">
          <div>
            <strong>Live generation preview</strong>
            <span>Completed results still appear in Generate and Gallery.</span>
          </div>
          <button
            aria-pressed={livePreviewEnabled}
            aria-label="Live generation preview" className={`settings-preview-switch${livePreviewEnabled ? " enabled" : ""}`}
            disabled={!backendReady || livePreviewSaving}
            onClick={() => void updateLivePreviewSetting(!livePreviewEnabled)}
            type="button"
          >
            <span />
            {livePreviewSaving ? "Saving…" : livePreviewEnabled ? "On" : "Off"}
          </button>
        </div>
        <div className="settings-preview-control">
          <div>
            <strong>Ambient UI animation</strong>
            <span>Disable floating particles and glow effects for a lighter visual experience.</span>
          </div>
          <button
            aria-pressed={generationAnimationEnabled}
            aria-label="Ambient UI animation" className={`settings-preview-switch${generationAnimationEnabled ? " enabled" : ""}`}
            onClick={() => setGenerationAnimationEnabled(!generationAnimationEnabled)}
            type="button"
          >
            <span />
            {generationAnimationEnabled ? "On" : "Off"}
          </button>
        </div>
      </section></div>
        <div id="settings-panel-inference-engines" aria-labelledby="settings-tab-inference-engines" hidden={activeTab !== "Inference & Engines"} role="tabpanel"><section className="settings-panel" aria-labelledby="comfyui-runtime-title">
        <div className="settings-panel-heading">
          <div><span>OPTIONAL INFERENCE ENGINE</span><h2 id="comfyui-runtime-title">ComfyUI runtime</h2></div>
          <span className={`settings-status-pill ${comfyUiInstall?.status === "installed" ? "is-enabled" : "is-muted"}`}>{comfyUiInstall?.status === "installed" ? "Installed" : comfyUiInstall?.status ?? "Checking..."}</span>
        </div>
        <p className="settings-explanation">
          Install the NVIDIA portable runtime separately from Diffusers. It uses the same registered model files; checkpoints are not copied. The download is about {formatBytes(comfyUiInstall?.totalBytes ?? 2_049_102_226)} and installation needs approximately {formatBytes(comfyUiInstall?.estimatedDiskBytes ?? 8 * 1024 * 1024 * 1024)} of free space.
        </p>
        <div className="storage-setting-row">
          <div className="storage-setting-info">
            <strong>ComfyUI {comfyUiInstall?.version ?? "v0.48.0"}</strong>
            <span>{comfyUiInstall?.message ?? "Optional runtime is not installed."}</span>
            {comfyUiInstall?.availableDiskBytes !== null && comfyUiInstall?.availableDiskBytes !== undefined && (
              <span>Available space · {formatBytes(comfyUiInstall.availableDiskBytes)}</span>
            )}
            {comfyUiInstall?.installedPath && <details><summary>View install location</summary><code>{comfyUiInstall.installedPath}</code></details>}
            {comfyUiInstall && ["running", "cancelling"].includes(comfyUiInstall.status) && (
              <>
                <span>Phase · {comfyUiInstall.phase}</span>
                <span>Download · {formatBytes(comfyUiInstall.downloadedBytes)} / {formatBytes(comfyUiInstall.totalBytes)}</span>
                <div className="settings-progress-track" aria-label="ComfyUI runtime download progress">
                  <span style={{ width: `${comfyUiInstall.totalBytes > 0 ? Math.min(100, comfyUiInstall.downloadedBytes / comfyUiInstall.totalBytes * 100) : 0}%` }} />
                </div>
              </>
            )}
          </div>
          {comfyUiInstall && ["running", "cancelling"].includes(comfyUiInstall.status) ? (
            <button disabled={comfyUiInstall.status === "cancelling"} onClick={() => void cancelComfyUiInstall()} type="button">Cancel</button>
          ) : (
            <button disabled={!backendReady || comfyUiInstall?.status === "installed"} onClick={() => void startComfyUiInstall()} type="button">
              {comfyUiInstall?.status === "installed" ? "Installed" : comfyUiInstall?.status === "failed" ? "Retry installation" : "Install ComfyUI"}
            </button>
          )}
        </div>
        <div className="engine-preference">
          <div className="settings-panel-heading"><div><span>ROUTING</span><h3>Inference engine</h3></div><span className={`settings-status-pill ${enginePreference?.engine === "automatic" ? "is-enabled" : "is-muted"}`}>{enginePreference?.engine === "automatic" ? "Automatic" : "Manual"}</span></div>
          <p className="settings-explanation">Automatic routing uses Diffusers for SDXL and ComfyUI for SD 1.5 when installed; otherwise it uses Diffusers. Textual inversion uses Diffusers.</p>
          <div className="settings-preview-control"><div><strong>Auto-select inference engine</strong><span>Choose the best available engine for the loaded model.</span></div><button aria-label="Auto-select inference engine" aria-pressed={enginePreference?.engine === "automatic"} className={`settings-preview-switch${enginePreference?.engine === "automatic" ? " enabled" : ""}`} disabled={!enginePreference || enginePreferenceSaving || !backendReady} onClick={() => void updateEnginePreference(enginePreference?.engine === "automatic" ? (enginePreference.manual_engine === "comfyui" && enginePreference.comfyui_installed ? "comfyui" : "diffusers") : "automatic")} type="button"><span />{enginePreferenceSaving ? "Saving..." : enginePreference?.engine === "automatic" ? "On" : "Off"}</button></div>
          {enginePreference?.engine === "automatic" ? <div className="active-engine-status"><span className="settings-status-pill is-enabled">Active Mode: Automatic (Smart Routing)</span></div> : <div className="engine-preference-options"><button className={enginePreference?.manual_engine === "diffusers" ? "selected" : ""} disabled={!enginePreference || enginePreferenceSaving || !backendReady} onClick={() => void updateEnginePreference("diffusers")} type="button"><strong>Diffusers</strong><span>Uses the managed Python runtime.</span></button><button className={enginePreference?.manual_engine === "comfyui" ? "selected" : ""} disabled={!enginePreference?.comfyui_installed || enginePreferenceSaving || !backendReady} onClick={() => void updateEnginePreference("comfyui")} type="button"><strong>ComfyUI</strong><span>{enginePreference?.comfyui_installed ? "Optional local workflow engine." : "Install ComfyUI above to enable this choice."}</span></button></div>}
        </div>
      </section><section className="settings-panel" aria-labelledby="sd15-support-title"><div className="settings-panel-heading"><div><span>LOCAL INFERENCE</span><h2 id="sd15-support-title">SD 1.5 support files</h2></div><span className={`settings-status-pill ${backendReady ? "is-enabled" : "is-muted"}`}>{backendReady ? "Managed locally" : "Unavailable"}</span></div><p>Configuration and tokenizer files required by SD 1.5 checkpoints. This does not download model weights.</p><button disabled={!backendReady} onClick={onOpenSD15ConfigSetup} type="button">Check / Download Support Files</button></section></div>
        <div id="settings-panel-storage" aria-labelledby="settings-tab-storage" hidden={activeTab !== "Storage"} role="tabpanel"><section className="settings-panel" aria-labelledby="storage-title">
        <div className="settings-panel-heading">
          <div><span>FILESYSTEM</span><h2 id="storage-title">Model storage</h2></div>
          <span className="settings-status-pill is-enabled">{loading ? "Loading..." : "Managed locally"}</span>
        </div>
        <p className="settings-explanation">
          Changing a directory affects new imports/downloads only. Existing model paths remain valid until you explicitly migrate them.
        </p>

        <div className="storage-setting-row">
          <div className="storage-setting-icon">▣</div>
          <div className="storage-setting-info">
            <strong>Model Storage Directory</strong>
            <code>{settings?.model_storage_directory ?? "Unavailable"}</code>
            <span>Available space · {formatBytes(settings?.model_storage_free_bytes ?? null)}</span>
          </div>
          <button disabled={!backendReady || saving} onClick={() => void updateDirectory("model_storage_directory")} type="button">Change folder</button>
        </div>
        <div className="storage-setting-row">
          <div className="storage-setting-icon">↓</div>
          <div className="storage-setting-info">
            <strong>Temporary Download Directory</strong>
            <code>{settings?.temporary_download_directory ?? "Unavailable"}</code>
            <span>Available space · {formatBytes(settings?.temporary_download_free_bytes ?? null)}</span>
          </div>
          <button disabled={!backendReady || saving} onClick={() => void updateDirectory("temporary_download_directory")} type="button">Choose folder</button>
        </div>
        <div className="temporary-files-heading">
          <div>
            <strong>Temporary download files</strong>
            <span>{temporaryFilesLoading ? "Scanning…" : `${temporaryFiles.length} file(s) · ${formatBytes(temporaryFiles.reduce((sum, file) => sum + file.size_bytes, 0))}`}</span>
          </div>
          <div className="temporary-files-actions">
            <button disabled={!temporaryFiles.some((file) => !file.protected)} onClick={() => setSelectedTemporaryFiles(temporaryFiles.filter((file) => !file.protected).map((file) => file.id))} type="button">Select removable</button>
            <button disabled={!backendReady || saving || !selectedTemporaryFiles.length} onClick={() => void clearSelectedTemporaryFiles()} type="button">Clear selected</button>
          </div>
        </div>
        <div className="temporary-files-list">
          {temporaryFiles.length === 0 ? (
            <span>{temporaryFilesLoading ? "Loading temporary files…" : "No temporary download files found."}</span>
          ) : temporaryFiles.map((file) => (
            <label className={`temporary-file-row${file.protected ? " protected" : ""}`} key={file.id}>
              <input checked={selectedTemporaryFiles.includes(file.id)} disabled={file.protected || saving}
                onChange={(event) => setSelectedTemporaryFiles((current) => event.currentTarget.checked
                  ? [...current, file.id] : current.filter((id) => id !== file.id))} type="checkbox" />
              <span className="temporary-file-main"><strong>{file.name}</strong><small>{file.status}{file.protected ? " · protected (active/resumable)" : " · safe to remove"}</small></span>
              <span>{formatBytes(file.size_bytes)}</span>
            </label>
          ))}
        </div>
        {!settings?.temporary_download_configured && (
          <div className="settings-warning">
            Downloads stay disabled until you explicitly choose a temporary folder. This prevents large files from silently staging on the system drive.
          </div>
        )}
      </section><details className="settings-migration-disclosure"><summary>Advanced: Migrate existing models</summary><section className="settings-panel migration-panel" aria-labelledby="migration-title">
        <div className="settings-panel-heading">
          <div><span>EXPLICIT COPY · ORIGINALS PRESERVED</span><h2 id="migration-title">Migrate existing models</h2></div>
          <span className="settings-status-pill is-muted">Optional</span>
        </div>
        <p className="settings-explanation">
          Preview total size and destination space first. Files are copied in chunks and verified before the database paths change. Original files remain in place.
        </p>
        <button className="settings-primary-button" disabled={!backendReady || saving || ["queued", "running", "cancelling"].includes(migration?.status ?? "")} onClick={() => void previewMigration()} type="button">
          Preview migration destination
        </button>
        {preview && (
          <div className="migration-preview">
            <strong>Destination: <code>{preview.destination}</code></strong>
            <span>{preview.model_count} models · {formatBytes(preview.total_size_bytes)} to copy</span>
            <span>{formatBytes(preview.free_bytes)} available · {preview.sufficient_space ? "sufficient space" : "not enough space"}</span>
            <div>
              <button onClick={() => setPreview(null)} type="button">Cancel</button>
              <button disabled={!preview.sufficient_space} onClick={() => void startMigration()} type="button">Copy and verify models</button>
            </div>
          </div>
        )}
        {migration && (
          <div className="migration-progress">
            <div className="migration-progress-top">
              <strong>Migration · {migration.status}</strong>
              {["queued", "running", "cancelling"].includes(migration.status) && (
                <button onClick={() => void cancelMigration()} type="button">Cancel migration</button>
              )}
            </div>
            <code>{migration.destination}</code>
            <div className="settings-progress-track"><span style={{ width: `${migrationProgress}%` }} /></div>
            <span>{formatBytes(migration.copied_bytes)} / {formatBytes(migration.total_size_bytes)}</span>
          </div>
        )}
      </section></details></div>
        <div id="settings-panel-providers-system" aria-labelledby="settings-tab-providers-system" hidden={activeTab !== "Providers & System"} role="tabpanel"><section className="settings-panel" aria-labelledby="civitai-title">
        <div className="settings-panel-heading">
          <div><span>MODEL HUB</span><h2 id="civitai-title">Civitai authentication</h2></div>
          <span className={`settings-status-pill ${civitaiStatus?.configured ? "is-enabled" : "is-muted"}`}>{civitaiStatus === null ? "Checking..." : civitaiStatus.configured ? "Connected" : "Not connected"}</span>
        </div>
        <p className="settings-explanation">
          Save a Civitai key to access account restricted models. The key stays in Windows Credential Manager.
        </p>
        {civitaiStatus === null ? (
          <div className="civitai-auth-card"><div className="storage-setting-info"><strong>Checking saved connection</strong><span>Loading authentication status from the local backend.</span></div></div>
        ) : civitaiStatus.configured ? (
          <div className="civitai-auth-card">
            <div className="storage-setting-info">
              <strong>{civitaiStatus.source === "environment" ? "Connected with environment key" : "Connected to Civitai"}</strong>
              <span>{civitaiStatus.source === "environment" ? "This key is supplied by the launcher and must be removed from its environment to sign out." : `Saved key · ${civitaiStatus.masked ?? "••••••"}`}</span>
            </div>
            {civitaiStatus.source !== "environment" && (
              <button className="settings-secondary-button" onClick={() => void clearCivitaiKey()} type="button">Log out</button>
            )}
          </div>
        ) : (
          <div className="civitai-key-form">
            <label htmlFor="civitai-key-input">API key</label>
            <div>
              <input
                id="civitai-key-input"
                autoComplete="off"
                onChange={(event) => setCivitaiKey(event.currentTarget.value)}
                placeholder="Paste your Civitai API key"
                type="password"
                value={civitaiKey}
              />
              <button disabled={!civitaiKey.trim()} onClick={() => void saveCivitaiKey()} type="button">Connect</button>
            </div>
          </div>
        )}
        <div className="storage-setting-row civitai-connection-row">
          <div className="storage-setting-info">
            <strong>Authenticated connection</strong>
            <span>
              {civitaiConnection
                ? `${civitaiConnection.message}${civitaiConnection.username ? ` · ${civitaiConnection.username}` : ""}`
                : "Test the API key against Civitai /me"}
            </span>
          </div>
          <button
            disabled={!civitaiStatus?.configured}
            onClick={() => void testCivitaiConnection()}
            type="button"
          >
            Test connection
          </button>
        </div>
      </section><section className="settings-panel" aria-labelledby="runtime-title"><div className="settings-panel-heading"><div><span>LOCAL RUNTIME</span><h2 id="runtime-title">Runtime diagnostics</h2></div><span className={`settings-status-pill ${runtimeDiagnostics?.status === "healthy" ? "is-enabled" : "is-muted"}`}>{runtimeDiagnostics?.status ?? "Checking..."}</span></div>
        <div className="storage-setting-row runtime-provision-row"><div className="storage-setting-info"><strong>Managed runtime provisioning</strong><span>{runtimeProvision?.message ?? "The managed runtime is not provisioned yet."}</span></div>{runtimeProvision?.status === "running" || runtimeProvision?.status === "cancelling" ? <button disabled={runtimeProvision.status === "cancelling"} onClick={() => void cancelRuntimeProvision()} type="button">Cancel</button> : <button onClick={() => void startRuntimeProvision()} type="button">{runtimeProvision?.status === "failed" || runtimeProvision?.status === "interrupted" ? "Retry runtime" : "Install runtime"}</button>}</div>
        {runtimeProvision && runtimeProvision.status !== "idle" && <div className="runtime-job-summary"><span>{runtimeProvision.phase} - {runtimeProvision.step}</span>{runtimeProvision.totalBytes > 0 && <span>Download: {formatBytes(runtimeProvision.downloadedBytes)} / {formatBytes(runtimeProvision.totalBytes)}</span>}{runtimeProvision.availableDiskBytes !== null && <span>Available disk: {formatBytes(runtimeProvision.availableDiskBytes)}; estimated need: {formatBytes(runtimeProvision.estimatedDiskBytes)}</span>}{runtimeProvision.errorCode && <span>Error: {runtimeProvision.errorCode}</span>}</div>}
        {runtimeDiagnostics && <><div className="runtime-metric-grid"><div className="runtime-metric"><span>Runtime integrity</span><strong>{runtimeDiagnostics.runtime_integrity}</strong><small>{runtimeDiagnostics.mode} mode</small></div><div className="runtime-metric"><span>Python version</span><strong>{runtimeDiagnostics.python.version ?? "Unavailable"}</strong><small>{runtimeDiagnostics.python.architecture ?? "Unknown"} - {runtimeDiagnostics.python.bits}-bit</small></div><div className="runtime-metric"><span>Dependencies</span><strong>{runtimeDiagnostics.dependencies.status}</strong><small>{runtimeDiagnostics.dependencies.missing.length + Object.keys(runtimeDiagnostics.dependencies.mismatched).length} issues</small></div></div>
        <details className="runtime-technical-details"><summary>View Technical Details</summary><div className="runtime-technical-grid"><div><span>Runtime ID</span><code>{runtimeDiagnostics.runtime_id ?? "Not installed"}</code></div><div><span>Manifest schema</span><code>{runtimeDiagnostics.manifest_schema_version ?? "Unavailable"}</code></div><div><span>Python executable</span><code>{runtimeDiagnostics.python.executable ?? "Not found"}</code></div><div><span>Dependencies missing</span><code>{runtimeDiagnostics.dependencies.missing.join(", ") || "None"}</code></div><div><span>Dependencies mismatched</span><code>{Object.entries(runtimeDiagnostics.dependencies.mismatched).map(([name, version]) => `${name}: ${version}`).join(", ") || "None"}</code></div><div><span>PyTorch / CUDA</span><code>{runtimeDiagnostics.pytorch.version ?? "Unavailable"} / {runtimeDiagnostics.pytorch.cuda_version ?? "CPU-only"}</code></div><div><span>GPU / driver</span><code>{runtimeDiagnostics.gpu.devices.map((device) => device.name).join(", ") || "Not detected"} / {runtimeDiagnostics.gpu.driver_version ?? "Unavailable"}</code></div><div><span>CUDA status</span><code>{runtimeDiagnostics.cuda.initialization}; allocation {runtimeDiagnostics.cuda.allocation_test}</code></div><div><span>VRAM</span><code>{formatBytes(runtimeDiagnostics.gpu.available_vram_bytes)} free / {formatBytes(runtimeDiagnostics.gpu.total_vram_bytes)}</code></div><div><span>System memory</span><code>{formatBytes(runtimeDiagnostics.system_memory.available_bytes)} free / {formatBytes(runtimeDiagnostics.system_memory.total_bytes)}</code></div></div>{runtimeDiagnostics.errors.length > 0 && <div className="settings-warning" role="status">{runtimeDiagnostics.errors.map((diagnostic) => <div key={diagnostic.code}>{diagnostic.message}</div>)}</div>}</details></>}</section><section className="settings-panel provider-settings">
        <div className="settings-panel-heading">
          <div><span>PROVIDER ACCESS</span><h2>Optional authentication</h2></div>
        </div>
        <p>
          Public provider listings work without credentials. For gated Hugging Face files or Civitai access that requires a key, set <code>HF_TOKEN</code> or <code>CIVITAI_API_KEY</code> in the environment before launching the desktop app. Tokens are not stored by FisaImage.
        </p>
      </section></div>
        <div id="settings-panel-help-faq" aria-labelledby="settings-tab-help-faq" hidden={activeTab !== "Help & FAQ"} role="tabpanel">
          <section className="settings-panel help-faq-panel" aria-labelledby="help-faq-title">
            <div className="settings-panel-heading">
              <div><span>QUICK TROUBLESHOOTING</span><h2 id="help-faq-title">Help &amp; FAQ</h2></div>
              <span className="settings-status-pill is-muted">{filteredFaqItems.length} topics</span>
            </div>
            <p>Find a common issue and try these checks before changing your setup.</p>
            <label className="help-faq-search">
              <span className="sr-only">Search help topics</span>
              <input onChange={(event) => setFaqSearch(event.currentTarget.value)} placeholder="Search prompts, models, GPU, downloads..." type="search" value={faqSearch} />
            </label>
            <div className="help-faq-list">
              {filteredFaqItems.map((item) => (
                <details className="help-faq-item" key={item.question}>
                  <summary><span className="help-faq-category">{item.category}</span><strong>{item.question}</strong></summary>
                  <ol>{item.steps.map((step) => <li key={step}>{step}</li>)}</ol>
                </details>
              ))}
              {filteredFaqItems.length === 0 && <p className="help-faq-empty">No matching help topics. Try a shorter search.</p>}
            </div>
          </section>
        </div>
      </div>
    </section>
  );
}
