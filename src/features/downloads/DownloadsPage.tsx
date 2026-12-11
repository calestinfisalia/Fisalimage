import { useCallback, useEffect, useState } from "react";
import { notify } from "../../notifications";
import { describeError, jsonResponse } from "../generation/generationTypes";
import "./DownloadsPage.css";

type Provider = "civitai" | "huggingface";
type DownloadStatus =
  | "queued"
  | "downloading"
  | "paused"
  | "installing"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

interface DownloadItem {
  id: string;
  provider: Provider;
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

function isDownload(value: unknown): value is DownloadItem {
  if (typeof value !== "object" || value === null) return false;
  const item = value as Record<string, unknown>;
  return typeof item.id === "string" &&
    (item.provider === "civitai" || item.provider === "huggingface") &&
    typeof item.model_id === "string" && typeof item.version_id === "string" &&
    typeof item.file_id === "string" && typeof item.filename === "string" &&
    ["queued", "downloading", "paused", "installing", "completed", "failed", "cancelled", "interrupted"].includes(String(item.status)) &&
    typeof item.downloaded_bytes === "number" &&
    (typeof item.total_bytes === "number" || item.total_bytes === null) &&
    (typeof item.speed_bytes_per_second === "number" || item.speed_bytes_per_second === null) &&
    (typeof item.eta_seconds === "number" || item.eta_seconds === null) &&
    (typeof item.error === "string" || item.error === null) &&
    (typeof item.installed_model_id === "number" || item.installed_model_id === null) &&
    typeof item.installed_file_exists === "boolean" && typeof item.updated_at === "string";
}

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "Size unavailable";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes;
  let index = -1;
  do { value /= 1024; index += 1; } while (value >= 1024 && index < units.length - 1);
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[index]}`;
}

export function DownloadsPage({ baseUrl, backendReady }: { baseUrl: string; backendReady: boolean }) {
  const [items, setItems] = useState<DownloadItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  const refresh = useCallback(async () => {
    if (!backendReady || !baseUrl) return;
    setRefreshing(true);
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/downloads`);
      const body: unknown = await jsonResponse(response);
      if (typeof body !== "object" || body === null || !Array.isArray((body as { items?: unknown }).items) || !(body as { items: unknown[] }).items.every(isDownload)) {
        throw new Error("The download service returned an invalid list.");
      }
      setItems((body as { items: DownloadItem[] }).items);
      setError(null);
    } catch (refreshError) {
      setError(describeError(refreshError));
    } finally {
      setRefreshing(false);
    }
  }, [backendReady, baseUrl]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 1500);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const act = async (item: DownloadItem, action: "pause" | "resume" | "cancel") => {
    try {
      const response = await fetch(`${baseUrl}/api/v1/hub/downloads/${item.id}/${action}`, { method: "POST" });
      await jsonResponse(response);
      await refresh();
    } catch (actionError) {
      setError(describeError(actionError));
    }
  };

  const deleteHistory = async (item?: DownloadItem) => {
    const finished = items.filter((entry) => ["completed", "failed", "cancelled"].includes(entry.status));
    if (item && !["completed", "failed", "cancelled"].includes(item.status)) return;
    if (!finished.length) return;
    const message = item
      ? `Remove “${item.filename}” from download history? Installed model files will stay on disk.`
      : `Clear ${finished.length} finished download records? Installed model files will stay on disk.`;
    if (!window.confirm(message)) return;
    try {
      const response = await fetch(
        item ? `${baseUrl}/api/v1/hub/downloads/${item.id}` : `${baseUrl}/api/v1/hub/downloads`,
        { method: "DELETE" },
      );
      const body: unknown = await jsonResponse(response);
      if (typeof body !== "object" || body === null || typeof (body as { deleted?: unknown }).deleted !== "number") {
        throw new Error("The download service returned an invalid history result.");
      }
      await refresh();
      notify(item ? "Download removed from history." : "Finished download history cleared.", "success");
    } catch (deleteError) {
      setError(describeError(deleteError));
    }
  };

  return (
    <section className="downloads-page" aria-label="Downloads">
      <header className="downloads-heading">
        <div className="downloads-toolbar">
          <button disabled={!backendReady || !items.some((item) => ["completed", "failed", "cancelled"].includes(item.status))} onClick={() => void deleteHistory()} type="button">Clear finished history</button>
          <button disabled={refreshing || !backendReady} onClick={() => void refresh()} type="button">{refreshing ? "Refreshing..." : "Refresh"}</button>
        </div>
      </header>
      {!backendReady ? (
        <div className="downloads-empty">Connect the local backend to manage downloads.</div>
      ) : items.length === 0 ? (
        <div className="downloads-empty">No model downloads yet. Start one from Model Hub.</div>
      ) : (
        <div className="downloads-list">
          {items.map((item) => {
            const percent = item.total_bytes && item.total_bytes > 0
              ? Math.min(100, item.downloaded_bytes / item.total_bytes * 100)
              : item.status === "completed" ? 100 : null;
            return (
              <article className={`downloads-item status-${item.status}`} key={item.id}>
                <div className="downloads-item-heading">
                  <div>
                    <strong>{item.filename}</strong>
                  <span>{item.provider === "civitai" ? "Civitai" : "Hugging Face"} · {item.status}</span>
                  </div>
                  <div className="downloads-actions">
                    {item.status === "downloading" && <button onClick={() => void act(item, "pause")} type="button">Pause</button>}
                    {["paused", "interrupted", "failed"].includes(item.status) && <button onClick={() => void act(item, "resume")} type="button">Resume</button>}
                    {["queued", "downloading", "paused", "interrupted", "failed"].includes(item.status) && <button onClick={() => void act(item, "cancel")} type="button">Cancel</button>}
                    {["completed", "failed", "cancelled"].includes(item.status) && <button className="downloads-remove" onClick={() => void deleteHistory(item)} type="button">Remove</button>}
                  </div>
                </div>
                <div aria-label={percent === null ? "Download progress unknown" : `Download progress ${percent.toFixed(1)} percent`} className={`downloads-progress${percent === null && item.status === "downloading" ? " indeterminate" : ""}`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined}>
                  <span style={percent === null ? undefined : { width: `${percent}%` }} />
                </div>
                <div className="downloads-stats">
                  <span>{formatBytes(item.downloaded_bytes)} / {formatBytes(item.total_bytes)}{percent === null ? "" : ` · ${percent.toFixed(1)}%`}</span>
                  <span>{item.speed_bytes_per_second ? `${formatBytes(item.speed_bytes_per_second)}/s` : ""}{item.eta_seconds !== null ? ` · ${item.eta_seconds}s left` : ""}</span>
                  {item.installed_model_id !== null && <span>{item.installed_file_exists ? "Installed" : "Installed file missing"} · library #{item.installed_model_id}</span>}
                </div>
                {item.error && <p className="downloads-item-error">{item.error}</p>}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
