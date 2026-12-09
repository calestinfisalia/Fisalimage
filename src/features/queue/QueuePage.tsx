import { useCallback, useEffect, useMemo, useState } from "react";
import { notify } from "../../notifications";
import {
  describeError,
  isGenerationQueue,
  jsonResponse,
} from "../generation/generationTypes";
import type {
  GenerationJob,
  GenerationQueue,
  GenerationQueueEntry,
} from "../generation/generationTypes";
import "./QueuePage.css";

interface QueuePageProps {
  baseUrl: string;
  backendReady: boolean;
}

const activeStatuses = ["loading_model", "running", "cancelling"];
const terminalStatuses = ["completed", "failed", "cancelled"];

function isActiveJob(job: GenerationJob): boolean {
  return activeStatuses.includes(job.status);
}

function isTerminalJob(job: GenerationJob): boolean {
  return terminalStatuses.includes(job.status);
}

function formatDuration(seconds: number | null): string {
  if (seconds === null) return "Estimate unavailable";
  return seconds < 60
    ? `About ${seconds.toFixed(0)} sec`
    : `About ${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} sec`;
}

function QueueEntryCard({
  entry,
  pendingIndex,
  pendingCount,
  busy,
  onCancel,
  onRetry,
  onRemove,
  onMove,
}: {
  entry: GenerationQueueEntry;
  pendingIndex: number;
  pendingCount: number;
  busy: boolean;
  onCancel: (jobId: string) => void;
  onRetry: (jobId: string) => void;
  onRemove: (jobId: string) => void;
  onMove: (jobId: string, direction: -1 | 1) => void;
}) {
  const { job } = entry;
  const active = isActiveJob(job);
  const pending = job.status === "queued";

  return (
    <article className={`queue-job-card queue-${job.status}`}>
      <div className="queue-job-heading">
        <div>
          <strong>{job.prompt}</strong>
          <span>{job.model_filename}</span>
        </div>
        <span className={`queue-status status-${job.status}`}>
          {job.status.replace(/_/g, " ")}
        </span>
      </div>

      <div className="queue-job-settings">
        <span>
          {(job.architecture ?? "Stable Diffusion 1.5")} · {job.generation_mode === "img2img" ? "Image-to-Image" : "Text-to-Image"} · {job.width}×{job.height} · {job.steps} steps · batch {job.batch_size}
        </span>
        <span>CFG {job.guidance_scale} · seed {job.seed} · {job.scheduler}</span>
        {job.negative_prompt && <span>Negative: {job.negative_prompt}</span>}
        {job.generation_mode === "img2img" && (
          <>
            <span>Denoising · {job.denoising_strength.toFixed(2)}</span>
            <span>
              Input · {job.input_image_filename ?? "Unknown"}
              {job.input_image_width && job.input_image_height
                ? ` · ${job.input_image_width}×${job.input_image_height}`
                : ""}
            </span>
          </>
        )}
      </div>
      {job.loras.length > 0 && (
        <div className="queue-job-loras">
          <strong>LoRAs</strong>
          {job.loras.map((lora) => (
            <span key={`${lora.model_id}-${lora.sha256}`}>
              {lora.filename} · {lora.weight.toFixed(2)}
            </span>
          ))}
        </div>
      )}
      {job.embeddings?.length > 0 && (
        <div className="queue-job-loras">
          <strong>Embeddings</strong>
          {job.embeddings
            .filter((embedding) => embedding.enabled)
            .map((embedding) => (
              <span key={`${embedding.model_id}-${embedding.sha256}`}>
                {embedding.filename} · {embedding.trigger_tokens.join(", ")}
              </span>
            ))}
        </div>
      )}
      <div className="queue-job-loras">
        <strong>VAE</strong>
        <span>
          {job.vae.mode === "external"
            ? `${job.vae.filename ?? "Missing VAE"} · ${job.vae.sha256?.slice(0, 12) ?? "unknown hash"}`
            : "Automatic · checkpoint default"}
        </span>
      </div>

      {pending && (
        <div className="queue-job-estimate">
          {formatDuration(entry.estimated_duration_seconds)}
        </div>
      )}

      {active && (
        <div className="queue-job-progress">
          <div className="queue-progress-copy">
            <span>
              {job.status === "loading_model"
                ? "Loading selected checkpoint"
                : job.status === "cancelling"
                  ? "Cancelling at a safe step boundary"
                  : `Step ${job.current_step} of ${job.total_steps}`}
            </span>
            <span>{Math.round(job.progress * 100)}%</span>
          </div>
          <div
            aria-label={`Progress ${Math.round(job.progress * 100)}%`}
            aria-valuemax={100}
            aria-valuemin={0}
            aria-valuenow={Math.round(job.progress * 100)}
            className="queue-progress-track"
            role="progressbar"
          >
            <div style={{ width: `${job.progress * 100}%` }} />
          </div>
        </div>
      )}

      {job.status === "failed" && job.error && (
        <p className="queue-job-error">{job.error}</p>
      )}

      <div className="queue-job-actions">
        {pending && (
          <>
            <button
              disabled={busy || pendingIndex === 0}
              onClick={() => onMove(job.id, -1)}
              type="button"
            >
              Move up
            </button>
            <button
              disabled={busy || pendingIndex === pendingCount - 1}
              onClick={() => onMove(job.id, 1)}
              type="button"
            >
              Move down
            </button>
            <button disabled={busy} onClick={() => onCancel(job.id)} type="button">
              Cancel pending
            </button>
          </>
        )}
        {active && job.status !== "cancelling" && (
          <button disabled={busy} onClick={() => onCancel(job.id)} type="button">
            Cancel active job
          </button>
        )}
        {job.status === "failed" && (
          <button disabled={busy} onClick={() => onRetry(job.id)} type="button">
            Retry as new job
          </button>
        )}
        {isTerminalJob(job) && (
          <button disabled={busy} onClick={() => onRemove(job.id)} type="button">
            Remove from queue · keep history
          </button>
        )}
      </div>
    </article>
  );
}

export function QueuePage({ baseUrl, backendReady }: QueuePageProps) {
  const [queue, setQueue] = useState<GenerationQueue | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  const loadQueue = useCallback(async (signal?: AbortSignal) => {
    const response = await fetch(`${baseUrl}/api/v1/generation/queue`, { signal });
    const body = await jsonResponse(response);
    if (!isGenerationQueue(body)) {
      throw new Error("The generation queue returned an unexpected response.");
    }
    setQueue(body);
  }, [baseUrl]);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      await loadQueue(signal);
      if (!signal?.aborted) setError(null);
    } catch (loadError) {
      if (!signal?.aborted) setError(describeError(loadError));
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [loadQueue]);

  useEffect(() => {
    if (!backendReady || !baseUrl) return;
    const controller = new AbortController();
    void refresh(controller.signal);
    const timer = window.setInterval(() => {
      void loadQueue(controller.signal).catch((loadError: unknown) => {
        if (!controller.signal.aborted) setError(describeError(loadError));
      });
    }, 1000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [backendReady, baseUrl, loadQueue, refresh]);

  const pendingEntries = useMemo(
    () => (queue?.items ?? []).filter(({ job }) => job.status === "queued"),
    [queue],
  );
  const activeEntries = useMemo(
    () => (queue?.items ?? []).filter(({ job }) => isActiveJob(job)),
    [queue],
  );
  const completedEntries = useMemo(
    () => (queue?.items ?? []).filter(({ job }) => job.status === "completed"),
    [queue],
  );
  const failedEntries = useMemo(
    () => (queue?.items ?? []).filter(({ job }) => job.status === "failed"),
    [queue],
  );
  const cancelledEntries = useMemo(
    () => (queue?.items ?? []).filter(({ job }) => job.status === "cancelled"),
    [queue],
  );

  const request = async (
    path: string,
    method: "POST" | "DELETE" | "PATCH",
    body?: unknown,
  ) => {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/generation/${path}`, {
        method,
        headers: body === undefined ? undefined : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      await jsonResponse(response);
      await loadQueue();
    } catch (requestError) {
      setError(describeError(requestError));
    } finally {
      setBusy(false);
    }
  };

  const reorder = async (jobId: string, direction: -1 | 1) => {
    const ids = pendingEntries.map(({ job }) => job.id);
    const index = ids.indexOf(jobId);
    const target = index + direction;
    if (index < 0 || target < 0 || target >= ids.length) return;
    [ids[index], ids[target]] = [ids[target], ids[index]];
    await request("queue/order", "PATCH", { job_ids: ids });
  };

  return (
    <section className="queue-page" aria-label="Generation Queue">
      <div className="queue-heading">
        <div className="queue-heading-actions">
          <span className={`queue-processing-state ${queue?.paused ? "paused" : "processing"}`}>
            {queue ? (queue.paused ? "Paused" : "Processing") : "Loading"}
          </span>
          <button
            disabled={
              !backendReady ||
              busy ||
              Boolean(queue?.paused && pendingEntries.length === 0)
            }
            onClick={() =>
              void request(queue?.paused ? "queue/start" : "queue/pause", "POST")
            }
            type="button"
          >
            {queue?.paused ? "Start queue" : "Pause queue"}
          </button>
          <button
            disabled={!backendReady || loading || busy}
            onClick={() => void refresh()}
            type="button"
          >
            Refresh
          </button>
        </div>
      </div>

      {!backendReady && (
        <div className="queue-alert" role="status">
          Connect the local backend to manage generation jobs.
        </div>
      )}
      {queue?.paused && queue.items.some(({ job }) => isActiveJob(job)) && (
        <div className="queue-recovery-note" role="status">
          Pausing stops the next job; the active generation is allowed to finish or can be cancelled.
        </div>
      )}
      {queue?.paused && queue.items.some(({ job }) => job.status === "failed" && job.error?.includes("stopped during this generation")) && (
        <div className="queue-recovery-note" role="status">
          An interrupted job is not resumed automatically. Retry it explicitly after reviewing its error.
        </div>
      )}

      <div className="queue-sections">
        <QueueSection
          title="Active"
          entries={activeEntries}
          pendingEntries={pendingEntries}
          busy={busy}
          onCancel={(id) => void request(`queue/jobs/${id}/cancel`, "POST")}
          onRetry={(id) => void request(`queue/jobs/${id}/retry`, "POST")}
          onRemove={(id) => void request(`queue/jobs/${id}`, "DELETE")}
          onMove={(id, direction) => void reorder(id, direction)}
        />
        <QueueSection
          title={`Pending · ${pendingEntries.length}`}
          entries={pendingEntries}
          pendingEntries={pendingEntries}
          busy={busy}
          onCancel={(id) => void request(`queue/jobs/${id}/cancel`, "POST")}
          onRetry={(id) => void request(`queue/jobs/${id}/retry`, "POST")}
          onRemove={(id) => void request(`queue/jobs/${id}`, "DELETE")}
          onMove={(id, direction) => void reorder(id, direction)}
        />
        <QueueSection
          title="Failed"
          entries={failedEntries}
          pendingEntries={pendingEntries}
          busy={busy}
          onCancel={(id) => void request(`queue/jobs/${id}/cancel`, "POST")}
          onRetry={(id) => void request(`queue/jobs/${id}/retry`, "POST")}
          onRemove={(id) => void request(`queue/jobs/${id}`, "DELETE")}
          onMove={(id, direction) => void reorder(id, direction)}
        />
        <QueueSection
          title="Completed"
          entries={completedEntries}
          pendingEntries={pendingEntries}
          busy={busy}
          onCancel={(id) => void request(`queue/jobs/${id}/cancel`, "POST")}
          onRetry={(id) => void request(`queue/jobs/${id}/retry`, "POST")}
          onRemove={(id) => void request(`queue/jobs/${id}`, "DELETE")}
          onMove={(id, direction) => void reorder(id, direction)}
        />
        <QueueSection
          title="Cancelled"
          entries={cancelledEntries}
          pendingEntries={pendingEntries}
          busy={busy}
          onCancel={(id) => void request(`queue/jobs/${id}/cancel`, "POST")}
          onRetry={(id) => void request(`queue/jobs/${id}/retry`, "POST")}
          onRemove={(id) => void request(`queue/jobs/${id}`, "DELETE")}
          onMove={(id, direction) => void reorder(id, direction)}
        />
      </div>
      {!queue?.items.length && !loading && (
        <div className="queue-empty">
          <strong>Your queue is empty</strong>
          <span>Add a configured generation from the Generate page.</span>
        </div>
      )}
    </section>
  );
}

function QueueSection({
  title,
  entries,
  pendingEntries,
  busy,
  onCancel,
  onRetry,
  onRemove,
  onMove,
}: {
  title: string;
  entries: GenerationQueueEntry[];
  pendingEntries: GenerationQueueEntry[];
  busy: boolean;
  onCancel: (jobId: string) => void;
  onRetry: (jobId: string) => void;
  onRemove: (jobId: string) => void;
  onMove: (jobId: string, direction: -1 | 1) => void;
}) {
  if (entries.length === 0) return null;
  return (
    <section className="queue-section" aria-label={title}>
      <h2>{title}</h2>
      <div className="queue-job-list">
        {entries.map((entry) => (
          <QueueEntryCard
            busy={busy}
            entry={entry}
            key={entry.job.id}
            onCancel={onCancel}
            onMove={onMove}
            onRemove={onRemove}
            onRetry={onRetry}
            pendingCount={pendingEntries.length}
            pendingIndex={pendingEntries.findIndex(({ job }) => job.id === entry.job.id)}
          />
        ))}
      </div>
    </section>
  );
}
