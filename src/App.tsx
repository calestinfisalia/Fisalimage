import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import appIcon from "../src-tauri/icons/icon.png";
import { GeneratePage } from "./features/generation/GeneratePage";
import type { GenerationSystem } from "./features/generation/GeneratePage";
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

interface BackendConnection {
  baseUrl: string;
  status: "starting" | "error";
  message: string | null;
  logPath: string | null;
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
    typeof status.totalBytes === "number"
  );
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

function App() {
  const phase = useBackendStore((state) => state.phase);
  const baseUrl = useBackendStore((state) => state.baseUrl);
  const setConnection = useBackendStore((state) => state.setConnection);
  const [activePage, setActivePage] = useState<StudioPage>("Generate");
  const [systemStatus, setSystemStatus] = useState<GenerationSystem | null>(null);
  const [promptDraft, setPromptDraft] = useState<{ prompt: string; negativePrompt: string } | null>(null);
  const [hardwareExpanded, setHardwareExpanded] = useState(false);
  const [modelLibraryRevision, setModelLibraryRevision] = useState(0);
  const [showRuntimePrompt, setShowRuntimePrompt] = useState(false);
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
    if (phase === "connected" && !showRuntimePrompt && favoriteStyle === null) {
      setShowStyleSetup(true);
    }
  }, [favoriteStyle, phase, showRuntimePrompt]);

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
              "Open Fisalia Image Studio in its desktop app to start the local runtime.",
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
              if (diagnostics.mode === "installed" && diagnostics.status === "runtime_missing") {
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
    if (runtimeProvision?.status !== "completed" || backendRestartRequested.current) return;
    void startBackendAfterProvision();
  }, [runtimeProvision?.status, startBackendAfterProvision]);

  const installRuntime = async () => {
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
          <img className="brand-mark" src={appIcon} alt="Fisalia Image Studio" />
          <div className="brand-copy">
            <span className="brand-name">fisalia</span>
            <span className="brand-caption">IMAGE STUDIO</span>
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
            <h1 id="runtime-setup-title">Runtime belum terpasang</h1>
            <p>
              Fisalia membutuhkan Python dan paket inference lokal untuk menjalankan backend.
              Ingin mengunduh dan memasangnya sekarang?
            </p>
            <div className="runtime-setup-list">
              <strong>Komponen yang akan dipasang</strong>
              <ul>
                <li>CPython 3.14.10 x64</li>
                <li>PyTorch 2.11.0 dengan CUDA 12.8</li>
                <li>Diffusers 0.43.0 dan Transformers 5.26.0</li>
                <li>Accelerate 1.16.0, PEFT 0.22.0, dan paket backend yang dipatok</li>
              </ul>
              <span>Perlu sekitar 12 GB ruang kosong. File runtime disimpan di folder data aplikasi.</span>
            </div>
            {runtimeProvision && runtimeProvision.status !== "idle" && (
              <div className="runtime-setup-progress" role="status">
                <strong>{runtimeProvision.message}</strong>
                <span>{runtimeProvision.phase} · {runtimeProvision.step}</span>
                {runtimeProvision.totalBytes > 0 && (
                  <span>
                    Unduhan: {(runtimeProvision.downloadedBytes / 1024 ** 2).toFixed(0)} / {(
                      runtimeProvision.totalBytes / 1024 ** 2
                    ).toFixed(0)} MB
                  </span>
                )}
              </div>
            )}
            {runtimeActionError && <div className="runtime-setup-error" role="alert">{runtimeActionError}</div>}
            <div className="runtime-setup-actions">
              {runtimeProvision?.status === "running" || runtimeProvision?.status === "cancelling" ? (
                <button className="runtime-setup-secondary" disabled={runtimeProvision.status === "cancelling"} onClick={() => void cancelRuntimeInstall()} type="button">
                  Batalkan
                </button>
              ) : runtimeStarting ? (
                <button className="runtime-setup-primary" disabled type="button">Menyalakan backend…</button>
              ) : runtimeProvision?.status === "completed" ? (
                <button className="runtime-setup-primary" onClick={() => void startBackendAfterProvision()} type="button">
                  Coba jalankan backend lagi
                </button>
              ) : (
                <>
                  <button className="runtime-setup-secondary" onClick={() => setShowRuntimePrompt(false)} type="button">Nanti</button>
                  <button className="runtime-setup-primary" onClick={() => void installRuntime()} type="button">
                    {runtimeProvision?.status === "failed" || runtimeProvision?.status === "interrupted" ? "Coba lagi" : "Install runtime"}
                  </button>
                </>
              )}
            </div>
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

export default App;
