import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { getVersion } from "@tauri-apps/api/app";
import appIcon from "../src-tauri/icons/icon.png";
import { GeneratePage } from "./features/generation/GeneratePage";
import type {
  GenerationPromptDraft,
  GenerationSystem,
} from "./features/generation/GeneratePage";
import { ModelLibrary } from "./features/models/ModelLibrary";
import { ModelHub } from "./features/hub/ModelHub";
import { SettingsPage } from "./features/settings/SettingsPage";
import { GalleryPage } from "./features/gallery/GalleryPage";
import { QueuePage } from "./features/queue/QueuePage";
import { ImageToolsPage } from "./features/image-tools/ImageToolsPage";
import { PromptHistory } from "./features/history/PromptHistory";
import { DownloadsPage } from "./features/downloads/DownloadsPage";
import { useBackendStore } from "./stores/backendStore";
import { NotificationViewport } from "./notifications";
import "./App.css";
import "./StartupSplash.css";

interface BackendConnection {
  baseUrl: string;
  status: "starting" | "error";
  message: string | null;
  logPath: string | null;
}

interface SD15ConfigDownloadFile {
  id: string;
  fileName: string;
  status: "waiting" | "downloading" | "completed" | "failed";
  downloadedBytes: number;
  totalBytes: number;
}

interface SD15ConfigStatus {
  status: "missing" | "downloading" | "available" | "failed";
  available: boolean;
  progress: number;
  message: string;
  cacheDirectory: string;
  downloads: SD15ConfigDownloadFile[];
  error: string | null;
}

function isSD15ConfigStatus(value: unknown): value is SD15ConfigStatus {
  if (typeof value !== "object" || value === null) return false;
  const status = value as Partial<SD15ConfigStatus>;
  return typeof status.status === "string" && typeof status.available === "boolean" &&
    typeof status.progress === "number" && typeof status.message === "string" &&
    typeof status.cacheDirectory === "string" && Array.isArray(status.downloads) &&
    (typeof status.error === "string" || status.error === null);
}

interface HealthResponse {
  status: "ok";
  service: "fisalia-image-studio";
  api_version: "v1";
}

interface RuntimeProvisionStatus {
  jobId: string;
  status: string;
  phase: string;
  step: string;
  message: string;
  downloadedBytes: number;
  totalBytes: number;
  downloads: RuntimeDownloadProgress[];
}

interface RuntimeDownloadProgress {
  id: string;
  fileName: string;
  status: string;
  downloadedBytes: number;
  totalBytes: number;
}

interface RuntimeLogSnapshot {
  path: string;
  contents: string;
}

type FavoriteStyle = "anime" | "fantasy" | "realistic" | "3d" | "none" | null;

const favoriteStyleOptions: { value: Exclude<FavoriteStyle, "none" | null>; label: string; description: string }[] = [
  { value: "anime", label: "Anime", description: "Anime illustration and character art" },
  { value: "fantasy", label: "Fantasy / RPG", description: "Fantasy characters and game art" },
  { value: "realistic", label: "Realistic", description: "Natural light, people, and scenes" },
  { value: "3d", label: "3D / CGI", description: "Rendered objects and 3D characters" },
];

function readFavoriteStyle(): FavoriteStyle {
  try {
    const value = window.localStorage.getItem("fisalia.favorite-style");
    return value === "anime" || value === "fantasy" || value === "realistic" || value === "3d" || value === "none"
      ? value
      : null;
  } catch {
    return null;
  }
}

function isRuntimeProvisionStatus(value: unknown): value is RuntimeProvisionStatus {
  if (typeof value !== "object" || value === null) return false;
  const status = value as Record<string, unknown>;
  return (
    typeof status.jobId === "string" &&
    typeof status.status === "string" &&
    typeof status.phase === "string" &&
    typeof status.step === "string" &&
    typeof status.message === "string" &&
    typeof status.downloadedBytes === "number" &&
    typeof status.totalBytes === "number" &&
    Array.isArray(status.downloads) &&
    status.downloads.every((file) => typeof file === "object" && file !== null &&
      typeof (file as Record<string, unknown>).id === "string" &&
      typeof (file as Record<string, unknown>).fileName === "string" &&
      typeof (file as Record<string, unknown>).status === "string" &&
      typeof (file as Record<string, unknown>).downloadedBytes === "number" &&
      typeof (file as Record<string, unknown>).totalBytes === "number")
  );
}

function downloadPercent(file: RuntimeDownloadProgress): number {
  return file.totalBytes > 0 ? Math.min(100, Math.round((file.downloadedBytes / file.totalBytes) * 100)) : 0;
}

function overallRuntimePercent(runtime: RuntimeProvisionStatus): number {
  if (runtime.status === "complete" || runtime.status === "completed") return 100;
  const filePercent = (id: string) => downloadPercent(runtime.downloads.find((file) => file.id === id) ?? {
    id, fileName: "", status: "pending", downloadedBytes: 0, totalBytes: 0,
  });
  const milestones: Record<string, number> = {
    disk_space: 1, cpython: 2, torch_wheel: 14, extract_cpython: 72,
    virtual_environment: 76, ensurepip: 80, torch: 84, dependencies: 90,
    hashes: 95, validation: 98, atomic_pointer: 99,
  };
  if (runtime.step === "cpython") return Math.round(2 + filePercent("cpython") * 0.12);
  if (runtime.step === "torch_wheel") return Math.round(14 + filePercent("torch") * 0.58);
  return milestones[runtime.step] ?? 0;
}

function formatRuntimeBytes(bytes: number): string {
  return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GB` : `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function isHealthResponse(value: unknown): value is HealthResponse {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const response = value as Record<string, unknown>;
  return (
    response.status === "ok" &&
    response.service === "fisalia-image-studio" &&
    response.api_version === "v1"
  );
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function formatVram(bytes: number | null): string {
  return bytes === null ? "—" : `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

type StudioPage =
  | "Generate"
  | "Model Library"
  | "Model Hub"
  | "Downloads"
  | "Gallery"
  | "History"
  | "Queue"
  | "Image Tools"
  | "Settings";

const navigation: {
  label: string;
  icon: string;
  page: StudioPage | null;
}[] = [
  { label: "Generate", icon: "generate", page: "Generate" },
  { label: "Model Library", icon: "library", page: "Model Library" },
  { label: "Model Hub", icon: "hub", page: "Model Hub" },
  { label: "Downloads", icon: "downloads", page: "Downloads" },
  { label: "Gallery", icon: "gallery", page: "Gallery" },
  { label: "History", icon: "history", page: "History" },
  { label: "Image Tools", icon: "tools", page: "Image Tools" },
  { label: "Queue", icon: "queue", page: "Queue" },
  { label: "Settings", icon: "settings", page: "Settings" },
];

function NavigationIcon({ name }: { name: string }) {
  const common = { fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" {...common}>
      {name === "generate" && <><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" /><path d="m19 15 .9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z" /></>}
      {name === "library" && <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21V5.5Z" /><path d="M4 6h13M8 7v8M11 7v8" /></>}
      {name === "hub" && <><circle cx="12" cy="5" r="2.5" /><circle cx="6" cy="18" r="2.5" /><circle cx="18" cy="18" r="2.5" /><path d="m10.8 7.3-3.6 8.4m6-8.4 3.6 8.4M8.5 18h7" /></>}
      {name === "downloads" && <><path d="M12 3v12m-4-4 4 4 4-4" /><path d="M5 15v5h14v-5" /></>}
      {name === "gallery" && <><rect x="3" y="4" width="18" height="16" rx="2.5" /><circle cx="8.5" cy="9" r="1.5" /><path d="m4 17 5-5 3 3 3-4 5 6" /></>}
      {name === "history" && <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3.5 2" /></>}
      {name === "tools" && <><path d="M14 6a5 5 0 0 0-6.6 6.6L3 17l4 4 4.4-4.4A5 5 0 0 0 18 10l-3 3-4-4 3-3Z" /><path d="m16 4 4 4" /></>}
      {name === "queue" && <><path d="M8 6h12M8 12h12M8 18h12" /><circle cx="4" cy="6" r=".7" /><circle cx="4" cy="12" r=".7" /><circle cx="4" cy="18" r=".7" /></>}
      {name === "settings" && <><path d="M4 6h16M4 12h16M4 18h16" /><circle cx="9" cy="6" r="2" fill="#111117" /><circle cx="15" cy="12" r="2" fill="#111117" /><circle cx="8" cy="18" r="2" fill="#111117" /></>}
    </svg>
  );
}

function StartupSplash() {
  const [message, setMessage] = useState("Starting the local backend");
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    document.body.classList.add("startup-splash-mode");
    const elapsedTimer = window.setInterval(() => setElapsed((value) => value + 1), 1000);
    let active = true;
    let checking = false;
    let revealed = false;
    const revealMain = async () => {
      if (revealed) return;
      revealed = true;
      try {
        await invoke("open_main_after_startup");
      } catch {
        revealed = false;
      }
    };
    const checkBackend = async () => {
      if (!active || checking || revealed) return;
      checking = true;
      try {
        const connection = await invoke<BackendConnection>("backend_connection");
        if (!active) return;
        if (connection.status === "error") {
          setMessage("Opening the app to show backend diagnostics");
          await revealMain();
          return;
        }
        if (!connection.baseUrl) {
          setMessage("Starting the local backend");
          return;
        }
        setMessage("Checking the local API connection");
        const response = await fetch(`${connection.baseUrl}/api/v1/health`, {
          signal: AbortSignal.timeout(1400),
        });
        if (!response.ok) throw new Error("The local API is still starting.");
        const body: unknown = await response.json();
        if (!isHealthResponse(body)) throw new Error("The local API is still starting.");
        if (!active) return;
        setMessage("Backend ready");
        window.setTimeout(() => void revealMain(), 450);
      } catch {
        if (active) setMessage("Preparing local services");
      } finally {
        checking = false;
      }
    };
    void checkBackend();
    const checkTimer = window.setInterval(() => void checkBackend(), 900);
    return () => {
      active = false;
      window.clearInterval(checkTimer);
      window.clearInterval(elapsedTimer);
      document.body.classList.remove("startup-splash-mode");
    };
  }, []);

  return (
    <main className="startup-splash" data-tauri-drag-region>
      <div className="startup-splash-brand">
        <img src={appIcon} alt="" />
        <div><strong>Fisalimage</strong><span>AI IMAGE GENERATOR</span></div>
      </div>
      <div className="startup-splash-content">
        <span className="startup-splash-orbit" aria-hidden="true"><i /></span>
        <div>
          <strong>{message}</strong>
          <p>Getting your local workspace ready…</p>
        </div>
      </div>
      <div className="startup-splash-progress" aria-hidden="true"><span /></div>
      <div className="startup-splash-footer">
        <span>Local models and settings stay on this device</span>
        {elapsed >= 12 && (
          <button onClick={() => void invoke("open_main_after_startup")} type="button">
            Open app
          </button>
        )}
      </div>
    </main>
  );
}

function StudioApp() {
  const phase = useBackendStore((state) => state.phase);
  const baseUrl = useBackendStore((state) => state.baseUrl);
  const setConnection = useBackendStore((state) => state.setConnection);
  const [activePage, setActivePage] = useState<StudioPage>("Generate");
  const [systemStatus, setSystemStatus] = useState<GenerationSystem | null>(null);
  const [promptDraft, setPromptDraft] = useState<GenerationPromptDraft | null>(null);
  const [hardwareExpanded, setHardwareExpanded] = useState(false);
  const [modelLibraryRevision, setModelLibraryRevision] = useState(0);
  const [showRuntimePrompt, setShowRuntimePrompt] = useState(false);
  const [showSD15ConfigSetup, setShowSD15ConfigSetup] = useState(false);
  const [sd15ConfigStatus, setSD15ConfigStatus] = useState<SD15ConfigStatus | null>(null);
  const [sd15ConfigActionError, setSD15ConfigActionError] = useState<string | null>(null);
  const [sd15ConfigPromptVersion, setSD15ConfigPromptVersion] = useState("");
  const [sd15ConfigLog, setSD15ConfigLog] = useState<RuntimeLogSnapshot | null>(null);
  const [sd15ConfigLogOpen, setSD15ConfigLogOpen] = useState(false);
  const sd15ConfigCheckAttempted = useRef(false);
  const [runtimeSetupStep, setRuntimeSetupStep] = useState<"intro" | "components" | "progress">("intro");
  const [runtimeDataDirectory, setRuntimeDataDirectory] = useState("");
  const [runtimeLog, setRuntimeLog] = useState<RuntimeLogSnapshot | null>(null);
  const [runtimeLogOpen, setRuntimeLogOpen] = useState(false);
  const [favoriteStyle, setFavoriteStyle] = useState<FavoriteStyle>(readFavoriteStyle);
  const [styleChoice, setStyleChoice] = useState<Exclude<FavoriteStyle, "none" | null> | "">("");
  const [showStyleSetup, setShowStyleSetup] = useState(false);
  const [runtimeProvision, setRuntimeProvision] = useState<RuntimeProvisionStatus | null>(null);
  const [runtimeActionError, setRuntimeActionError] = useState<string | null>(null);
  const [runtimeStarting, setRuntimeStarting] = useState(false);
  const [compactPageHeader, setCompactPageHeader] = useState(false);
  const compactPageHeaderRef = useRef(false);
  const runtimeDetectionAttempted = useRef(false);
  const backendRestartRequested = useRef(false);

  const markPromptDraftApplied = useCallback(() => setPromptDraft(null), []);

  useEffect(() => {
    if (phase === "connected" && !showRuntimePrompt && !showSD15ConfigSetup && favoriteStyle === null) {
      setShowStyleSetup(true);
    }
  }, [favoriteStyle, phase, showRuntimePrompt, showSD15ConfigSetup]);

  useEffect(() => {
    if (phase !== "connected" || !baseUrl || sd15ConfigCheckAttempted.current) return;
    sd15ConfigCheckAttempted.current = true;
    void (async () => {
      try {
        const response = await fetch(`${baseUrl}/api/v1/generation/sd15-configuration`);
        if (!response.ok) return;
        const body: unknown = await response.json();
        if (!isSD15ConfigStatus(body)) return;
        setSD15ConfigStatus(body);
        if (body.available) return;
        const version = await getVersion().catch(() => "current");
        const promptedVersion = window.localStorage.getItem("fisalimage.sd15-config-prompt-version");
        if (promptedVersion !== version) {
          setShowStyleSetup(false);
          setSD15ConfigPromptVersion(version);
          setShowSD15ConfigSetup(true);
        }
      } catch {
        // Keep startup quiet if the optional SD 1.5 support check is unavailable.
      }
    })();
  }, [baseUrl, phase]);

  useEffect(() => {
    if (!showSD15ConfigSetup || sd15ConfigStatus?.status !== "downloading") return;
    const refresh = () => {
      void fetch(`${baseUrl}/api/v1/generation/sd15-configuration`)
        .then(async (response) => {
          if (!response.ok) throw new Error(`Configuration status returned HTTP ${response.status}.`);
          const body: unknown = await response.json();
          if (isSD15ConfigStatus(body)) setSD15ConfigStatus(body);
        })
        .catch((error: unknown) => setSD15ConfigActionError(describeError(error)));
    };
    refresh();
    const timer = window.setInterval(refresh, 700);
    return () => window.clearInterval(timer);
  }, [baseUrl, showSD15ConfigSetup, sd15ConfigStatus?.status]);

  const saveFavoriteStyle = (style: FavoriteStyle) => {
    try {
      window.localStorage.setItem("fisalia.favorite-style", style ?? "none");
    } catch {
      // Keep the selected preference for this session if local storage is unavailable.
    }
    setFavoriteStyle(style ?? "none");
    setShowStyleSetup(false);
    if (style && style !== "none") setActivePage("Model Hub");
  };

  useEffect(() => {
    compactPageHeaderRef.current = false;
    setCompactPageHeader(false);
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [activePage]);

  useEffect(() => {
    let frame = 0;
    const onScroll = () => {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        // Hysteresis prevents the header toggling around a single threshold
        // while sticky content changes its height during scroll.
        const nextCompact = compactPageHeaderRef.current
          ? window.scrollY > 52
          : window.scrollY > 120;
        if (nextCompact !== compactPageHeaderRef.current) {
          compactPageHeaderRef.current = nextCompact;
          setCompactPageHeader(nextCompact);
        }
      });
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    let mounted = true;

    const checkBackend = async () => {
      let connection: BackendConnection;
      try {
        connection = await invoke<BackendConnection>("backend_connection");
      } catch {
        if (mounted) {
          setConnection({
            phase: "error",
            message:
              "Open Fisalimage in its desktop app to start the local runtime.",
          });
        }
        return;
      }

      if (!mounted) {
        return;
      }

      if (connection.status === "error") {
        setConnection({
          phase: "error",
          message: connection.message ?? "The local backend could not start.",
          baseUrl: connection.baseUrl,
          logPath: connection.logPath,
        });
        if (!runtimeDetectionAttempted.current) {
          runtimeDetectionAttempted.current = true;
          void invoke<unknown>("runtime_diagnostics")
            .then((value) => {
              if (typeof value !== "object" || value === null) return;
              const diagnostics = value as Record<string, unknown>;
              if (diagnostics.mode === "installed" && ["runtime_missing", "runtime_corrupted", "dependency_mismatch"].includes(String(diagnostics.status))) {
                setRuntimeSetupStep("intro");
                setShowRuntimePrompt(true);
              }
            })
            .catch(() => undefined);
        }
        return;
      }

      try {
        const response = await fetch(`${connection.baseUrl}/api/v1/health`);
        if (!response.ok) {
          throw new Error(`Backend health check returned HTTP ${response.status}.`);
        }

        const body: unknown = await response.json();
        if (!isHealthResponse(body)) {
          throw new Error("The local backend returned an unexpected health response.");
        }

        if (mounted) {
          setConnection({
            phase: "connected",
            message: "Local API connected",
            baseUrl: connection.baseUrl,
            logPath: connection.logPath,
          });
        }
      } catch (error) {
        if (mounted) {
          setConnection({
            phase: "starting",
            message: `Waiting for the local API to become ready: ${describeError(error)}`,
          });
        }
      }
    };

    void checkBackend();
    const timer = window.setInterval(() => void checkBackend(), 2000);

    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, [setConnection]);

  useEffect(() => {
    if (!showRuntimePrompt) return;
    void invoke<string>("runtime_data_directory")
      .then(setRuntimeDataDirectory)
      .catch(() => setRuntimeDataDirectory("Application installation folder\\data"));
  }, [showRuntimePrompt]);

  useEffect(() => {
    if (!runtimeProvision || !["running", "cancelling"].includes(runtimeProvision.status)) return;
    const timer = window.setInterval(() => {
      void invoke<unknown>("runtime_provision_status")
        .then((value) => {
          if (isRuntimeProvisionStatus(value)) setRuntimeProvision(value);
        })
        .catch((error: unknown) => setRuntimeActionError(describeError(error)));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [runtimeProvision?.status]);

  useEffect(() => {
    if (!runtimeLogOpen || runtimeSetupStep !== "progress") return;
    const refresh = () => {
      void invoke<unknown>("runtime_provision_log").then((value) => {
        if (typeof value === "object" && value !== null &&
          typeof (value as Record<string, unknown>).path === "string" &&
          typeof (value as Record<string, unknown>).contents === "string") {
          setRuntimeLog(value as RuntimeLogSnapshot);
        }
      }).catch(() => undefined);
    };
    refresh();
    const timer = window.setInterval(refresh, 1500);
    return () => window.clearInterval(timer);
  }, [runtimeLogOpen, runtimeSetupStep]);

  const startBackendAfterProvision = useCallback(async () => {
    if (backendRestartRequested.current) return;
    backendRestartRequested.current = true;
    setRuntimeStarting(true);
    setRuntimeActionError(null);
    try {
      await invoke("backend_retry_startup");
      setShowRuntimePrompt(false);
      setConnection({ phase: "starting", message: "Managed runtime installed; starting the local backend." });
    } catch (error) {
      backendRestartRequested.current = false;
      setRuntimeActionError(describeError(error));
    } finally {
      setRuntimeStarting(false);
    }
  }, [setConnection]);

  useEffect(() => {
    if (!(["completed", "complete"].includes(runtimeProvision?.status ?? "")) || backendRestartRequested.current) return;
    void startBackendAfterProvision();
  }, [runtimeProvision?.status, startBackendAfterProvision]);

  const installRuntime = async () => {
    setRuntimeSetupStep("progress");
    setRuntimeActionError(null);
    backendRestartRequested.current = false;
    try {
      const value = await invoke<unknown>("runtime_provision_start");
      if (!isRuntimeProvisionStatus(value)) {
        throw new Error("The desktop host returned an invalid runtime setup status.");
      }
      setRuntimeProvision(value);
    } catch (error) {
      setRuntimeActionError(describeError(error));
    }
  };

  const rememberSD15ConfigPrompt = () => {
    try {
      window.localStorage.setItem("fisalimage.sd15-config-prompt-version", sd15ConfigPromptVersion);
    } catch {
      // The prompt can still be dismissed for this app session.
    }
  };

  const dismissSD15ConfigSetup = () => {
    rememberSD15ConfigPrompt();
    setShowSD15ConfigSetup(false);
  };

  const startSD15ConfigDownload = async () => {
    setSD15ConfigActionError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/generation/sd15-configuration/download`, { method: "POST" });
      if (!response.ok) throw new Error(`Could not start the download (HTTP ${response.status}).`);
      const body: unknown = await response.json();
      if (!isSD15ConfigStatus(body)) throw new Error("The backend returned an invalid SD 1.5 setup status.");
      setSD15ConfigStatus(body);
    } catch (error) {
      setSD15ConfigActionError(describeError(error));
    }
  };

  const openSD15ConfigSetup = async () => {
    setSD15ConfigActionError(null);
    setSD15ConfigPromptVersion(await getVersion().catch(() => "current"));
    setShowSD15ConfigSetup(true);
  };

  const loadSD15ConfigLog = async () => {
    try {
      const response = await fetch(`${baseUrl}/api/v1/generation/sd15-configuration/log`);
      if (!response.ok) throw new Error(`Log request returned HTTP ${response.status}.`);
      const body: unknown = await response.json();
      if (typeof body !== "object" || body === null || typeof (body as Record<string, unknown>).path !== "string" || typeof (body as Record<string, unknown>).contents !== "string") {
        throw new Error("The backend returned an invalid setup log.");
      }
      setSD15ConfigLog(body as RuntimeLogSnapshot);
      setSD15ConfigLogOpen(true);
    } catch (error) {
      setSD15ConfigActionError(describeError(error));
    }
  };

  const loadRuntimeLog = async () => {
    try {
      const value = await invoke<unknown>("runtime_provision_log");
      if (typeof value !== "object" || value === null ||
        typeof (value as Record<string, unknown>).path !== "string" ||
        typeof (value as Record<string, unknown>).contents !== "string") {
        throw new Error("The desktop host returned an invalid runtime log.");
      }
      setRuntimeLog(value as RuntimeLogSnapshot);
      setRuntimeLogOpen(true);
    } catch (error) {
      setRuntimeActionError(describeError(error));
    }
  };

  const cancelRuntimeInstall = async () => {
    setRuntimeActionError(null);
    try {
      const value = await invoke<unknown>("runtime_provision_cancel");
      if (isRuntimeProvisionStatus(value)) setRuntimeProvision(value);
    } catch (error) {
      setRuntimeActionError(describeError(error));
    }
  };

  return (
    <div className={`app-shell min-h-screen${compactPageHeader ? " is-scrolled" : ""}`}>
      <aside className="sidebar">
        <div className="brand">
          <img className="brand-mark" src={appIcon} alt="Fisalimage" />
          <div className="brand-copy">
            <span className="brand-name">Fisalimage</span>
            <span className="brand-caption">AI IMAGE GENERATOR</span>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Main navigation">
          {navigation.map((item) => (
            <button
              aria-current={item.page === activePage ? "page" : undefined}
              className={`nav-item${item.page === activePage ? " active" : ""}`}
              key={item.label}
              onClick={() => item.page && setActivePage(item.page)}
              title={item.label}
              type="button"
            >
              <span className="nav-icon">
                <NavigationIcon name={item.icon} />
              </span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <section className={`sidebar-hardware${hardwareExpanded ? " expanded" : ""}`}>
          <button
            aria-expanded={hardwareExpanded}
            className="hardware-summary"
            onClick={() => setHardwareExpanded((expanded) => !expanded)}
            type="button"
          >
            <span className={`hardware-indicator${systemStatus?.cuda_available ? " ready" : ""}`} />
            <span className="hardware-summary-copy">
              <strong>Hardware</strong>
              <small>{systemStatus?.device_name ?? "GPU status unavailable"}</small>
            </span>
            <span className="hardware-chevron" aria-hidden="true">{hardwareExpanded ? "⌄" : "›"}</span>
          </button>
          {hardwareExpanded && (
            <div className="hardware-details">
              <div><span>VRAM free</span><strong>{systemStatus?.cuda_available ? `${formatVram(systemStatus.free_vram_bytes)} / ${formatVram(systemStatus.total_vram_bytes)}` : "Unavailable"}</strong></div>
              <div><span>GPU usage</span><strong>{systemStatus?.gpu_utilization_percent == null ? "—" : `${systemStatus.gpu_utilization_percent}%`}</strong></div>
              <div><span>PyTorch</span><strong>{systemStatus ? `${formatVram(systemStatus.torch_allocated_vram_bytes)} used` : "—"}</strong></div>
              <div><span>Generation</span><strong>{systemStatus?.current_generation_status ?? "Unknown"}</strong></div>
              <div><span>Pipeline</span><strong>{systemStatus?.pipeline_loaded ? "Loaded" : systemStatus?.pipeline_status ?? "Unknown"}</strong></div>
            </div>
          )}
        </section>

        <div className="sidebar-bottom">
          <div className="local-badge">
            <span className="local-indicator" />
            <span>LOCAL WORKSPACE</span>
          </div>
          <p>Model files, generation, and history stay on this device.</p>
          <div className="sidebar-version">LOCAL INFERENCE</div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-drag-region" data-tauri-drag-region />
          <div
            className="topbar-page-title visible"
            role="heading"
            aria-level={1}
          >
            {activePage}
          </div>
          <div className="topbar-actions">
            <div className={`connection-pill ${phase}`}>
              <span className="status-dot" />
              <span>
                {phase === "connected"
                  ? "Backend connected"
                  : phase === "error"
                    ? "Backend unavailable"
                    : phase === "starting"
                      ? "Starting backend"
                      : "Checking backend"}
              </span>
            </div>
          </div>
          <div className="titlebar-window-controls">
            <button aria-label="Minimize window" onClick={() => void getCurrentWindow().minimize()} type="button">&#x2212;</button>
            <button aria-label="Maximize window" onClick={() => void getCurrentWindow().toggleMaximize()} type="button">&#x25A1;</button>
            <button aria-label="Close window" className="window-close" onClick={() => void getCurrentWindow().close()} type="button">&#x00D7;</button>
          </div>
        </header>

        <div className={`page-content${activePage === "Generate" ? " generate-page-content" : ""}`}>
          <div hidden={activePage !== "Generate"}>
            <GeneratePage
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              modelsRevision={modelLibraryRevision}
              onOpenModelLibrary={() => setActivePage("Model Library")}
              onOpenQueue={() => setActivePage("Queue")}
              onSystemStatusChange={setSystemStatus}
              promptDraft={promptDraft}
              onPromptDraftApplied={markPromptDraftApplied}
            />
          </div>
          <div hidden={activePage !== "Model Library"}>
            <ModelLibrary
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              onOpenRuntimeSettings={() => setActivePage("Settings")}
              onModelsChanged={() =>
                setModelLibraryRevision((revision) => revision + 1)
              }
            />
          </div>
          <div hidden={activePage !== "Gallery"}>
            <GalleryPage
              active={activePage === "Gallery"}
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              onUsePrompt={(job) => {
                const inputImage = job.input_image_asset_id
                  ? {
                      asset_id: job.input_image_asset_id,
                      filename: job.input_image_filename ?? "generation-input.png",
                      width: job.input_image_width ?? job.width,
                      height: job.input_image_height ?? job.height,
                      sha256: job.input_image_sha256 ?? "",
                      path: "",
                    }
                  : undefined;
                setPromptDraft({
                  prompt: job.prompt,
                  negativePrompt: job.negative_prompt,
                  inputImage,
                  settings: {
                    modelId: String(job.model_id),
                    width: String(job.width),
                    height: String(job.height),
                    memoryProfile: job.memory_profile,
                    steps: String(job.steps),
                    batchSize: String(job.batch_size),
                    guidanceScale: String(job.guidance_scale),
                    randomSeed: false,
                    seed: String(job.seed),
                    scheduler: job.scheduler,
                    selectedVaeId:
                      job.vae.mode === "external" && job.vae.model_id !== null
                        ? String(job.vae.model_id)
                        : "",
                    selectedLoras: job.loras.map(({ model_id, weight }) => ({ model_id, weight })),
                    selectedEmbeddings: job.embeddings.map(({ model_id, enabled }) => ({ model_id, enabled })),
                    generationMode: job.generation_mode,
                    denoisingStrength: String(job.denoising_strength),
                    imageAspectRatio: "source",
                    imageLongEdge: String(Math.max(job.width, job.height)),
                    maskImageAssetId: job.mask_image_asset_id ?? null,
                  },
                });
                setActivePage("Generate");
              }}
              onRefineImage={(inputImage, prompt, negativePrompt) => {
                setPromptDraft({ prompt, negativePrompt, inputImage });
                setActivePage("Generate");
              }}
            />
          </div>
          {activePage === "History" && (
            <PromptHistory
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              onUsePrompt={(prompt, negativePrompt) => {
                setPromptDraft({ prompt, negativePrompt });
                setActivePage("Generate");
              }}
            />
          )}
          {activePage === "Queue" && (
            <QueuePage
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
            />
          )}
          {activePage === "Image Tools" && <ImageToolsPage />}
          {activePage === "Model Hub" && (
            <ModelHub
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              favoriteStyle={favoriteStyle}
              onOpenSettings={() => setActivePage("Settings")}
            />
          )}
          {activePage === "Downloads" && (
            <DownloadsPage baseUrl={baseUrl} backendReady={phase === "connected"} />
          )}
          {activePage === "Settings" && (
            <SettingsPage
              baseUrl={baseUrl}
              backendReady={phase === "connected"}
              onOpenSD15ConfigSetup={() => void openSD15ConfigSetup()}
            />
          )}
        </div>
      </main>
      <NotificationViewport />
      {showRuntimePrompt && (
        <div className="runtime-setup-backdrop" role="presentation">
          <section
            aria-labelledby="runtime-setup-title"
            aria-modal="true"
            className="runtime-setup-dialog"
            role="dialog"
          >
            <div className="runtime-setup-eyebrow">FIRST RUN SETUP</div>
            <div className="runtime-setup-steps" aria-label="Runtime setup steps">
              <span className={runtimeSetupStep === "intro" ? "active" : "complete"}>1 <span>Runtime</span></span>
              <i />
              <span className={runtimeSetupStep === "components" ? "active" : runtimeSetupStep === "progress" ? "complete" : ""}>2 <span>Components</span></span>
              <i />
              <span className={runtimeSetupStep === "progress" ? "active" : ""}>3 <span>Install</span></span>
            </div>
            {runtimeSetupStep === "intro" ? (
              <>
                <h1 id="runtime-setup-title">Runtime is not installed</h1>
                <p>Fisalimage needs a local Python runtime and inference packages to run image generation. Setup downloads these files to the application data folder on the same drive as the installation when that folder is writable.</p>
                <div className="runtime-setup-list">
                  <strong>Setup overview</strong>
                  <span>About 12 GB of free disk space is required. You can review the components before starting.</span>
                  <code>{runtimeDataDirectory || "Checking application data folder?"}</code>
                </div>
                {runtimeActionError && <div className="runtime-setup-error" role="alert">{runtimeActionError}</div>}
                <div className="runtime-setup-actions">
                  <button className="runtime-setup-secondary" onClick={() => setShowRuntimePrompt(false)} type="button">Not now</button>
                  <button className="runtime-setup-primary" onClick={() => setRuntimeSetupStep("components")} type="button">Next</button>
                </div>
              </>
            ) : runtimeSetupStep === "components" ? (
              <>
                <h1 id="runtime-setup-title">Review runtime components</h1>
                <p>These pinned components provide the local image generation backend.</p>
                <div className="runtime-setup-list">
                  <strong>Components to be installed</strong>
                  <ul>
                    <li>CPython 3.14.10 x64</li>
                    <li>PyTorch 2.11.0 with CUDA 12.8</li>
                    <li>Diffusers 0.43.0 and Transformers 5.26.0</li>
                    <li>Accelerate 1.16.0, PEFT 0.22.0, and pinned backend packages</li>
                  </ul>
                  <span>About 12 GB of free disk space is required.</span>
                  <code>{runtimeDataDirectory || "Checking application data folder?"}</code>
                </div>
                {runtimeActionError && <div className="runtime-setup-error" role="alert">{runtimeActionError}</div>}
                <div className="runtime-setup-actions">
                  <button className="runtime-setup-secondary" onClick={() => setRuntimeSetupStep("intro")} type="button">Back</button>
                  <button className="runtime-setup-primary" onClick={() => void installRuntime()} type="button">Download and install</button>
                </div>
              </>
            ) : (
              <>
                <h1 id="runtime-setup-title">Downloading and installing</h1>
                <p>Setup runs in the background. Download and installation details are shown below.</p>
                {runtimeProvision && (
                  <div className="runtime-setup-progress" role="status" aria-live="polite">
                    <strong>{runtimeProvision.message}</strong>
                    <div className="runtime-download-list">
                      {runtimeProvision.downloads.map((file) => {
                        const percent = downloadPercent(file);
                        const label = file.id === "cpython" ? "CPython 3.14.10 (Windows x64)" : file.id === "torch" ? "PyTorch 2.11.0 + CUDA 12.8" : file.fileName;
                        const stateLabel = file.status === "completed" ? "Downloaded" : file.status === "downloading" ? "Downloading" : file.status === "failed" ? "Failed" : file.status === "cancelled" ? "Cancelled" : "Waiting";
                        return (
                          <div className="runtime-download-item" key={file.id}>
                            <div className="runtime-download-heading"><span>{label}</span><span>{file.totalBytes > 0 ? `${percent}%` : stateLabel}</span></div>
                            <div className={`runtime-download-track${file.totalBytes === 0 && file.status === "downloading" ? " indeterminate" : ""}`} role="progressbar" aria-label={`${label} download progress`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={file.totalBytes > 0 ? percent : undefined}>
                              <span style={{ width: `${file.totalBytes > 0 ? percent : file.status === "downloading" ? 35 : 0}%` }} />
                            </div>
                            <span className="runtime-download-detail">{stateLabel}{file.totalBytes > 0 ? ` ? ${formatRuntimeBytes(file.downloadedBytes)} / ${formatRuntimeBytes(file.totalBytes)}` : ` ? ${file.fileName}`}</span>
                          </div>
                        );
                      })}
                    </div>
                    <div className="runtime-total-progress">
                      <div className="runtime-download-heading"><strong>Overall setup progress</strong><span>{overallRuntimePercent(runtimeProvision)}%</span></div>
                      <div className="runtime-download-track" role="progressbar" aria-label="Overall runtime setup progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={overallRuntimePercent(runtimeProvision)}>
                        <span style={{ width: `${overallRuntimePercent(runtimeProvision)}%` }} />
                      </div>
                      <span className="runtime-download-detail">{runtimeProvision.phase} ? {runtimeProvision.step}</span>
                    </div>
                  </div>
                )}
                {runtimeActionError && <div className="runtime-setup-error" role="alert">{runtimeActionError}</div>}
                <div className="runtime-log-actions">
                  <button className="runtime-setup-secondary" onClick={() => runtimeLogOpen ? setRuntimeLogOpen(false) : void loadRuntimeLog()} type="button">{runtimeLogOpen ? "Hide setup log" : "Show setup log"}</button>
                  {runtimeLogOpen && <button className="runtime-setup-secondary" onClick={() => void loadRuntimeLog()} type="button">Refresh log</button>}
                </div>
                {runtimeLogOpen && runtimeLog && (
                  <div className="runtime-log-view">
                    <code>{runtimeLog.path}</code>
                    <pre>{runtimeLog.contents || "Setup log is empty."}</pre>
                  </div>
                )}
                <div className="runtime-setup-actions">
                  {runtimeProvision?.status === "running" || runtimeProvision?.status === "cancelling" ? (
                    <button className="runtime-setup-secondary" disabled={runtimeProvision.status === "cancelling"} onClick={() => void cancelRuntimeInstall()} type="button">{runtimeProvision.status === "cancelling" ? "Cancelling?" : "Cancel setup"}</button>
                  ) : runtimeProvision?.status === "complete" || runtimeProvision?.status === "completed" ? (
                    runtimeStarting ? (
                      <span className="runtime-setup-ready">Starting backend...</span>
                    ) : (
                      <button className="runtime-setup-primary" onClick={() => void startBackendAfterProvision()} type="button">Start backend</button>
                    )
                  ) : runtimeProvision?.status === "failed" || runtimeProvision?.status === "interrupted" || runtimeProvision?.status === "cancelled" ? (
                    <button className="runtime-setup-primary" onClick={() => void installRuntime()} type="button">Try again</button>
                  ) : null}
                </div>
              </>
            )}
          </section>
        </div>
      )}
      {showSD15ConfigSetup && !showRuntimePrompt && (
        <div className="runtime-setup-backdrop" role="presentation">
          <section aria-labelledby="sd15-config-title" aria-modal="true" className="runtime-setup-dialog sd15-config-dialog" role="dialog">
            <div className="runtime-setup-eyebrow">SD 1.5 SUPPORT FILES</div>
            <h1 id="sd15-config-title">
              {sd15ConfigStatus?.status === "downloading" ? "Downloading SD 1.5 files" : sd15ConfigStatus?.available ? "SD 1.5 is ready" : "Download SD 1.5 support files?"}
            </h1>
            <p>Stable Diffusion 1.5 needs local configuration and tokenizer files in addition to your checkpoint. This download contains support files only; it does not download or replace any model checkpoint.</p>
            <div className="runtime-setup-list">
              <strong>Saved on this device</strong>
              <span>The files will be stored in the application data folder alongside the installation.</span>
              <code>{sd15ConfigStatus?.cacheDirectory || "Checking application data folder…"}</code>
            </div>
            {sd15ConfigStatus?.status === "downloading" && (
              <div className="runtime-setup-progress" role="status" aria-live="polite">
                <strong>{sd15ConfigStatus.message}</strong>
                <div className="runtime-download-list sd15-config-download-list">
                  {sd15ConfigStatus.downloads.map((file) => {
                    const percent = file.totalBytes > 0 ? Math.min(100, Math.floor(file.downloadedBytes * 100 / file.totalBytes)) : file.status === "completed" ? 100 : 0;
                    const label = file.status === "completed" ? "Downloaded" : file.status === "downloading" ? "Downloading" : file.status === "failed" ? "Failed" : "Waiting";
                    return (
                      <div className="runtime-download-item" key={file.id}>
                        <div className="runtime-download-heading"><span>{file.fileName}</span><span>{file.totalBytes > 0 ? `${percent}%` : label}</span></div>
                        <div className={`runtime-download-track${file.status === "downloading" && file.totalBytes === 0 ? " indeterminate" : ""}`} role="progressbar" aria-label={`${file.fileName} progress`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={file.totalBytes > 0 ? percent : undefined}>
                          <span style={{ width: `${file.totalBytes > 0 ? percent : file.status === "downloading" ? 35 : file.status === "completed" ? 100 : 0}%` }} />
                        </div>
                        <span className="runtime-download-detail">{label}{file.totalBytes > 0 ? ` · ${formatRuntimeBytes(file.downloadedBytes)} / ${formatRuntimeBytes(file.totalBytes)}` : ""}</span>
                      </div>
                    );
                  })}
                </div>
                <div className="runtime-total-progress">
                  <div className="runtime-download-heading"><strong>Total download progress</strong><span>{sd15ConfigStatus.progress}%</span></div>
                  <div className="runtime-download-track" role="progressbar" aria-label="Total SD 1.5 support-file progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={sd15ConfigStatus.progress}><span style={{ width: `${sd15ConfigStatus.progress}%` }} /></div>
                </div>
              </div>
            )}
            {sd15ConfigStatus?.status === "available" && <div className="runtime-setup-ready">Configuration and tokenizer files are ready. You can now generate with SD 1.5.</div>}
            {(sd15ConfigActionError || sd15ConfigStatus?.status === "failed") && <div className="runtime-setup-error" role="alert">{sd15ConfigActionError || sd15ConfigStatus?.error || "The download failed."}</div>}
            <div className="runtime-log-actions">
              <button className="runtime-setup-secondary" onClick={() => sd15ConfigLogOpen ? setSD15ConfigLogOpen(false) : void loadSD15ConfigLog()} type="button">{sd15ConfigLogOpen ? "Hide download log" : "Show download log"}</button>
              {sd15ConfigLogOpen && <button className="runtime-setup-secondary" onClick={() => void loadSD15ConfigLog()} type="button">Refresh log</button>}
            </div>
            {sd15ConfigLogOpen && sd15ConfigLog && <div className="runtime-log-view"><code>{sd15ConfigLog.path}</code><pre>{sd15ConfigLog.contents || "Download log is empty."}</pre></div>}
            {sd15ConfigStatus?.status !== "downloading" && (
              <div className="runtime-setup-actions">
                {sd15ConfigStatus?.available ? (
                  <button className="runtime-setup-primary" onClick={dismissSD15ConfigSetup} type="button">Continue</button>
                ) : (
                  <>
                    <button className="runtime-setup-secondary" onClick={dismissSD15ConfigSetup} type="button">Not now</button>
                    <button className="runtime-setup-primary" onClick={() => void startSD15ConfigDownload()} type="button">{sd15ConfigStatus?.status === "failed" ? "Retry download" : "Download support files"}</button>
                  </>
                )}
              </div>
            )}
          </section>
        </div>
      )}
      {showStyleSetup && !showRuntimePrompt && (
        <div className="runtime-setup-backdrop" role="presentation">
          <section
            aria-labelledby="style-setup-title"
            aria-modal="true"
            className="runtime-setup-dialog style-setup-dialog"
            role="dialog"
          >
            <div className="runtime-setup-eyebrow">QUICK START</div>
            <h1 id="style-setup-title">What do you like to create?</h1>
            <p>Choose a style and we’ll show matching checkpoint recommendations. You can change filters any time.</p>
            <div className="style-setup-options">
              {favoriteStyleOptions.map((option) => (
                <button
                  aria-pressed={styleChoice === option.value}
                  className={styleChoice === option.value ? "selected" : ""}
                  key={option.value}
                  onClick={() => setStyleChoice(option.value)}
                  type="button"
                >
                  <strong>{option.label}</strong>
                  <span>{option.description}</span>
                </button>
              ))}
            </div>
            <div className="runtime-setup-list style-setup-note">
              Recommendations are community models filtered by style and Stable Diffusion 1.5 compatibility. No model is downloaded automatically. Models and runtime are downloaded separately from the app package.
            </div>
            <div className="runtime-setup-actions">
              <button className="runtime-setup-secondary" onClick={() => saveFavoriteStyle("none")} type="button">Skip for now</button>
              <button className="runtime-setup-primary" disabled={!styleChoice} onClick={() => saveFavoriteStyle(styleChoice || null)} type="button">Find recommendations</button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

function App() {
  return getCurrentWindow().label === "splash" ? <StartupSplash /> : <StudioApp />;
}

export default App;
