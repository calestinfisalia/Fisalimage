import { useCallback, useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { notify } from "../../notifications";
import {
  describeError,
  isGenerationHistory,
  isGenerationJob,
  jsonResponse,
} from "../generation/generationTypes";
import type { GenerationHistory, GenerationJob } from "../generation/generationTypes";
import type { InputImageAsset } from "../generation/GeneratePage";
import "./GalleryPage.css";

interface GalleryPageProps {
  baseUrl: string;
  backendReady: boolean;
  active: boolean;
  onUsePrompt: (job: GenerationJob) => void;
  onRefineImage: (asset: InputImageAsset, prompt: string, negativePrompt: string) => void;
}

type SortOrder = "newest" | "oldest" | "prompt" | "model";

function isSortOrder(value: string): value is SortOrder {
  return ["newest", "oldest", "prompt", "model"].some(
    (sortOrder) => sortOrder === value,
  );
}

function localDateKey(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unknown date" : date.toLocaleString();
}

function formatDuration(value: number | null): string {
  if (value === null) return "Not recorded";
  return value < 60
    ? `${value.toFixed(1)} sec`
    : `${Math.floor(value / 60)} min ${Math.round(value % 60)} sec`;
}

function GalleryIcon({ name }: { name: "delete" | "folder" | "edit" | "info" }) {
  const paths = {
    delete: <><path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7" /><path d="M10 11v5m4-5v5" /></>,
    folder: <path d="M3.5 7.5A2.5 2.5 0 0 1 6 5h4l2 2h6a2.5 2.5 0 0 1 2.5 2.5v8A2.5 2.5 0 0 1 18 20H6a2.5 2.5 0 0 1-2.5-2.5zM4 10h16" />,
    edit: <path d="m14 5 5 5M4 20l4.1-.8L19 8.3a2.1 2.1 0 0 0-3-3L5.1 16.2 4 20Zm0 0h6" />,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
  };
  return <svg aria-hidden="true" viewBox="0 0 24 24">{paths[name]}</svg>;
}

function GalleryThumbnail({
  baseUrl,
  job,
  onOpen,
}: {
  baseUrl: string;
  job: GenerationJob;
  onOpen: () => void;
}) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const imageUrl = job.image_url ? `${baseUrl}${job.image_url}` : null;

  return (
    <button
      aria-label={`Open full-size image for ${job.prompt}`}
      className="gallery-thumbnail"
      disabled={!imageUrl || failedUrl === imageUrl}
      onClick={onOpen}
      type="button"
    >
      {imageUrl && failedUrl !== imageUrl ? (
        <img
          alt={job.prompt}
          loading="lazy"
          onError={() => setFailedUrl(imageUrl)}
          src={imageUrl}
        />
      ) : (
        <span className="gallery-missing-image">
          {job.image_url
            ? "Image file is missing"
            : job.status === "completed"
              ? "Image was deleted"
              : `No image · ${job.status}`}
        </span>
      )}
    </button>
  );
}

export function GalleryPage({
  baseUrl,
  backendReady,
  active,
  onUsePrompt,
  onRefineImage,
}: GalleryPageProps) {
  const [history, setHistory] = useState<GenerationHistory | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [modelFilter, setModelFilter] = useState("all");
  const [dateFilter, setDateFilter] = useState("");
  const [sortOrder, setSortOrder] = useState<SortOrder>("newest");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedImageIndex, setSelectedImageIndex] = useState(0);
  const [infoOpen, setInfoOpen] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [refiningId, setRefiningId] = useState<string | null>(null);
  const [failedFullImage, setFailedFullImage] = useState(false);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  const loadHistory = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      try {
        const response = await fetch(
          `${baseUrl}/api/v1/generation/history?limit=100`,
          { signal },
        );
        const body = await jsonResponse(response);
        if (!isGenerationHistory(body)) {
          throw new Error("The Gallery received an unexpected history response.");
        }
        setHistory(body);
      } catch (loadError) {
        if (!signal?.aborted) setError(describeError(loadError));
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [baseUrl],
  );

  useEffect(() => {
    if (!active || !backendReady || !baseUrl) return;
    const controller = new AbortController();
    void loadHistory(controller.signal);
    const timer = window.setInterval(() => void loadHistory(controller.signal), 2500);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [active, backendReady, baseUrl, loadHistory]);

  const galleryItems = useMemo(
    () => (history?.items ?? []).filter((job) => job.status !== "cancelled" && Boolean(job.image_url)),
    [history],
  );

  const models = useMemo(() => {
    const uniqueModels = new Map<number, string>();
    for (const job of galleryItems) {
      uniqueModels.set(job.model_id, job.model_filename);
    }
    return [...uniqueModels.entries()].sort((left, right) =>
      left[1].localeCompare(right[1]),
    );
  }, [galleryItems]);

  const filteredJobs = useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase();
    const jobs = galleryItems.filter((job) => {
      const matchesQuery =
        !normalizedQuery ||
        `${job.prompt}\n${job.negative_prompt}\n${job.model_filename}`
          .toLocaleLowerCase()
          .includes(normalizedQuery);
      const matchesModel =
        modelFilter === "all" || String(job.model_id) === modelFilter;
      const matchesDate = !dateFilter || localDateKey(job.created_at) === dateFilter;
      return matchesQuery && matchesModel && matchesDate;
    });

    return jobs.sort((left, right) => {
      if (sortOrder === "oldest") {
        return left.created_at.localeCompare(right.created_at);
      }
      if (sortOrder === "prompt") {
        return left.prompt.localeCompare(right.prompt);
      }
      if (sortOrder === "model") {
        return left.model_filename.localeCompare(right.model_filename);
      }
      return right.created_at.localeCompare(left.created_at);
    });
  }, [dateFilter, galleryItems, modelFilter, query, sortOrder]);

  const selectedJob = filteredJobs.find((job) => job.id === selectedId) ?? null;
  const selectedImageUrls = selectedJob
    ? selectedJob.image_urls.length
      ? selectedJob.image_urls
      : selectedJob.image_url
        ? [selectedJob.image_url]
        : []
    : [];
  const selectedImageUrl = selectedImageUrls[selectedImageIndex] ?? null;

  const refineImage = async (job: GenerationJob, imageIndex = 0) => {
    if (!job.image_urls.length && !job.image_url) return;
    setRefiningId(job.id);
    setError(null);
    try {
      const response = await fetch(`${baseUrl}/api/v1/generation/jobs/${job.id}/images/${imageIndex}/input`, { method: "POST" });
      const body = await jsonResponse(response);
      if (typeof body !== "object" || body === null || !("asset_id" in body) || typeof body.asset_id !== "string" || !("width" in body) || typeof body.width !== "number" || !("height" in body) || typeof body.height !== "number") {
        throw new Error("The backend returned invalid image metadata.");
      }
      onRefineImage(body as InputImageAsset, job.prompt, job.negative_prompt);
    } catch (refineError) {
      const message = describeError(refineError);
      setError(message);
      notify(message, "error");
    } finally {
      setRefiningId(null);
    }
  };

  useEffect(() => {
    setSelectedImageIndex(0);
    setFailedFullImage(false);
    setInfoOpen(false);
  }, [selectedJob?.id]);

  useEffect(() => {
    setFailedFullImage(false);
  }, [selectedImageUrl]);

  const deleteImage = async (job: GenerationJob) => {
    if (!job.image_url) return;
    if (
      !window.confirm(
        `Permanently delete all ${job.batch_size} generated PNG(s) for "${job.prompt}"? Its generation history will be kept.`,
      )
    ) {
      return;
    }

    setError(null);
    setDeletingId(job.id);
    try {
      const response = await fetch(
        `${baseUrl}/api/v1/generation/history/${job.id}/image`,
        { method: "DELETE" },
      );
      const body = await jsonResponse(response);
      if (!isGenerationJob(body)) {
        throw new Error("The image deletion returned an unexpected response.");
      }
      setHistory((current) =>
        current
          ? {
              ...current,
              items: current.items.map((item) =>
                item.id === body.id ? body : item,
              ),
            }
          : current,
      );
    } catch (deleteError) {
      setError(describeError(deleteError));
    } finally {
      setDeletingId(null);
    }
  };

  const openImageLocation = async (job: GenerationJob) => {
    if (!job.image_url) return;
    setError(null);
    setOpeningId(job.id);
    try {
      await invoke("open_gallery_image", { jobId: job.id });
    } catch (openError) {
      setError(describeError(openError));
    } finally {
      setOpeningId(null);
    }
  };

  return (
    <section className="gallery-page" aria-label="Gallery">
      <div className="gallery-heading">
        <button
          className="gallery-refresh"
          disabled={!backendReady || loading}
          onClick={() => void loadHistory()}
          type="button"
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      {!backendReady && (
        <div className="gallery-alert" role="status">
          The local backend is unavailable. Reconnect it to view generation history.
        </div>
      )}

      <div className="gallery-filters">
        <label>
          <span>SEARCH</span>
          <input
            onChange={(event) => setQuery(event.currentTarget.value)}
            placeholder="Prompt or model name"
            type="search"
            value={query}
          />
        </label>
        <label>
          <span>MODEL</span>
          <select
            onChange={(event) => setModelFilter(event.currentTarget.value)}
            value={modelFilter}
          >
            <option value="all">All models</option>
            {models.map(([id, filename]) => (
              <option key={id} value={id}>
                {filename}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>DATE</span>
          <input
            onChange={(event) => setDateFilter(event.currentTarget.value)}
            type="date"
            value={dateFilter}
          />
        </label>
        <label>
          <span>SORT</span>
          <select
            onChange={(event) => {
              const value = event.currentTarget.value;
              if (isSortOrder(value)) setSortOrder(value);
            }}
            value={sortOrder}
          >
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
            <option value="prompt">Prompt A–Z</option>
            <option value="model">Model A–Z</option>
          </select>
        </label>
      </div>

      {loading && !history ? (
        <div className="gallery-empty">Loading generation history…</div>
      ) : filteredJobs.length === 0 ? (
        <div className="gallery-empty">
          <strong>
            {galleryItems.length
              ? "No images match these filters"
              : "Your gallery is empty"}
          </strong>
          <span>
            {galleryItems.length
              ? "Change your search, model, or date filters."
              : "Completed images appear here. Cancelled jobs and deleted images are kept out of Gallery."}
          </span>
          {galleryItems.length ? (
            <button
              onClick={() => {
                setQuery("");
                setModelFilter("all");
                setDateFilter("");
              }}
              type="button"
            >
              Clear filters
            </button>
          ) : null}
        </div>
      ) : (
        <div className="gallery-grid">
          {filteredJobs.map((job) => (
            <article className="gallery-card" key={job.id}>
              <GalleryThumbnail
                baseUrl={baseUrl}
                job={job}
                onOpen={() => setSelectedId(job.id)}
              />
              <div className="gallery-card-content">
                <strong title={job.prompt}>{job.prompt}</strong>
                <span>{job.model_filename}</span>
                {job.generation_mode !== "text2img" && job.input_image_asset_id && (
                  <img
                    className="gallery-input-thumbnail"
                    src={`${baseUrl}/api/v1/generation/input-image/${job.input_image_asset_id}/preview`}
                    alt={`Input image for ${job.prompt}`}
                    loading="lazy"
                  />
                )}
                <small>
                  {(job.architecture ?? "Stable Diffusion 1.5")} · {job.generation_mode === "inpaint" ? "Inpainting" : job.generation_mode === "img2img" ? "Image-to-Image" : "Text-to-Image"} · {job.width}×{job.height} · {job.steps} steps · seed {job.seed}
                  {job.batch_size > 1 ? ` · ${job.batch_size} images` : ""}
                </small>
                {job.loras.length > 0 && (
                  <small>
                    LoRAs:{" "}
                    {job.loras
                      .map((lora) => `${lora.filename} (${lora.weight.toFixed(2)})`)
                      .join(", ")}
                  </small>
                )}
                {job.generation_mode !== "text2img" && (
                  <small>
                    Denoising {job.denoising_strength.toFixed(2)} · Input{" "}
                    {job.input_image_filename ?? "Unknown"}
                    {job.input_image_width && job.input_image_height
                      ? ` · ${job.input_image_width}×${job.input_image_height}`
                      : ""}
                  </small>
                )}
                {job.embeddings?.length > 0 && (
                  <small>
                    Embeddings:{" "}
                    {job.embeddings
                      .filter((embedding) => embedding.enabled)
                      .map(
                        (embedding) =>
                          `${embedding.filename} (${embedding.trigger_tokens.join(", ")})`,
                      )
                      .join(", ") || "None"}
                  </small>
                )}
                <small>
                  VAE:{" "}
                  {job.vae.mode === "external"
                    ? `${job.vae.filename ?? "Missing VAE"} (${job.vae.sha256?.slice(0, 12) ?? "unknown hash"})`
                    : "Automatic · checkpoint default"}
                </small>
                <small>{formatDate(job.created_at)}</small>
                <div className="gallery-card-actions" aria-label="Image actions">
                  <button
                    aria-label={job.image_urls.length > 1 ? "Choose an image to edit" : "Edit image details"}
                    disabled={!job.image_url || refiningId === job.id}
                    onClick={() => {
                      if (job.image_urls.length > 1) {
                        setSelectedImageIndex(0);
                        setSelectedId(job.id);
                      } else {
                        void refineImage(job, 0);
                      }
                    }}
                    title={job.image_urls.length > 1 ? "Choose image to edit" : "Edit details"}
                    type="button"
                  ><GalleryIcon name="edit" /></button>
                  <button
                    aria-label="Open image folder"
                    disabled={!job.image_url || openingId === job.id}
                    onClick={() => void openImageLocation(job)}
                    title="Open folder"
                    type="button"
                  ><GalleryIcon name="folder" /></button>
                  <button
                    aria-label={job.batch_size > 1 ? "Delete generated image batch" : "Delete image"}
                    className="gallery-delete"
                    disabled={
                      !job.image_url ||
                      deletingId === job.id ||
                      ["queued", "loading_model", "running", "cancelling"].includes(job.status)
                    }
                    onClick={() => void deleteImage(job)}
                    title={job.batch_size > 1 ? "Delete image batch" : "Delete image"}
                    type="button"
                  ><GalleryIcon name="delete" /></button>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}

      {selectedJob && (
        <div
          aria-label="Generation details"
          aria-modal="true"
          className="gallery-lightbox"
          onClick={(event) => {
            if (event.target === event.currentTarget) setSelectedId(null);
          }}
          role="dialog"
        >
          <div className="gallery-lightbox-panel">
            <div className="gallery-lightbox-header">
              <div>
                <strong>{selectedJob.model_filename}</strong>
                <span>
                  {formatDate(selectedJob.created_at)}
                  {selectedImageUrls.length > 1
                    ? ` · Image ${selectedImageIndex + 1} of ${selectedImageUrls.length}`
                    : ""}
                </span>
              </div>
              <button
                aria-label="Close image details"
                onClick={() => setSelectedId(null)}
                type="button"
              >
                Close
              </button>
            </div>
            <div className={`gallery-lightbox-content${infoOpen ? " info-open" : ""}`}>
              <div className="gallery-viewer-main">
            {!selectedImageUrl || failedFullImage ? (
              <div className="gallery-missing-image gallery-full-missing">
                {selectedImageUrl
                  ? "The generated PNG is no longer available."
                  : selectedJob.status === "completed"
                    ? "The generated image was deleted."
                    : `No image was generated · ${selectedJob.status}`}
              </div>
            ) : (
              <img
                alt={selectedJob.prompt}
                className="gallery-full-image"
                onError={() => setFailedFullImage(true)}
                src={`${baseUrl}${selectedImageUrl}`}
              />
            )}
            {selectedImageUrls.length > 1 && (
              <div className="gallery-batch-thumbnails" aria-label="Batch images">
                {selectedImageUrls.map((imageUrl, index) => (
                  <button
                    aria-current={index === selectedImageIndex ? "true" : undefined}
                    aria-label={`View batch image ${index + 1}`}
                    className={index === selectedImageIndex ? "selected" : ""}
                    key={imageUrl}
                    onClick={() => setSelectedImageIndex(index)}
                    type="button"
                  >
                    <img alt="" src={`${baseUrl}${imageUrl}`} />
                    <span>{index + 1}</span>
                  </button>
                ))}
              </div>
            )}
              </div>
              {infoOpen && (
                <aside className="gallery-info-panel" aria-label="Image metadata">
            <dl className="gallery-details">
              <div>
                <dt>Model</dt>
                <dd>{selectedJob.model_filename}</dd>
              </div>
              <div>
                <dt>Prompt</dt>
                <dd>{selectedJob.prompt}</dd>
              </div>
              <div>
                <dt>Negative prompt</dt>
                <dd>{selectedJob.negative_prompt || "None"}</dd>
              </div>
              <div>
                <dt>Seed</dt>
                <dd>{selectedJob.seed}</dd>
              </div>
              <div>
                <dt>CFG scale</dt>
                <dd>{selectedJob.guidance_scale}</dd>
              </div>
              <div>
                <dt>Steps</dt>
                <dd>{selectedJob.steps}</dd>
              </div>
              <div>
                <dt>Sampler</dt>
                <dd>{selectedJob.scheduler}</dd>
              </div>
              <div>
                <dt>Memory profile</dt>
                <dd>{selectedJob.memory_profile}</dd>
              </div>
              <div>
                <dt>Batch size</dt>
                <dd>{selectedJob.batch_size}</dd>
              </div>
              <div>
                <dt>Architecture</dt>
                <dd>{selectedJob.architecture}</dd>
              </div>
              <div>
                <dt>Created</dt>
                <dd>{formatDate(selectedJob.created_at)}</dd>
              </div>
              <div>
                <dt>Resolution</dt>
                <dd>
                  {selectedJob.width}×{selectedJob.height}
                </dd>
              </div>
              <div>
                <dt>Duration</dt>
                <dd>{formatDuration(selectedJob.duration_seconds)}</dd>
              </div>
              {selectedJob.generation_mode !== "text2img" && (
                <>
                  <div>
                    <dt>Generation mode</dt>
                    <dd>{selectedJob.generation_mode === "inpaint" ? "Inpainting" : "Image-to-Image"}</dd>
                  </div>
                  <div>
                    <dt>Denoising strength</dt>
                    <dd>{selectedJob.denoising_strength.toFixed(2)}</dd>
                  </div>
                  <div>
                    <dt>Input image</dt>
                    <dd>
                      {selectedJob.input_image_filename ?? "Unknown"}
                      {selectedJob.input_image_width && selectedJob.input_image_height
                        ? ` · ${selectedJob.input_image_width}×${selectedJob.input_image_height}`
                        : ""}
                    </dd>
                  </div>
                  {selectedJob.input_image_asset_id && (
                    <div className="gallery-input-preview">
                      <dt>Input preview</dt>
                      <dd>
                        <img
                          src={`${baseUrl}/api/v1/generation/input-image/${selectedJob.input_image_asset_id}/preview`}
                          alt={`Input image for ${selectedJob.prompt}`}
                        />
                      </dd>
                    </div>
                  )}
                  {selectedJob.input_image_sha256 && (
                    <div>
                      <dt>Input SHA-256</dt>
                      <dd>{selectedJob.input_image_sha256}</dd>
                    </div>
                  )}
                </>
              )}
              <div>
                <dt>LoRAs</dt>
                <dd>
                  {selectedJob.loras.length
                    ? selectedJob.loras
                        .map(
                          (lora) =>
                            `${lora.filename} · ${lora.weight.toFixed(2)}`,
                        )
                        .join(", ")
                    : "None"}
                </dd>
              </div>
              <div>
                <dt>Embeddings</dt>
                <dd>
                  {selectedJob.embeddings?.length
                    ? selectedJob.embeddings
                        .filter((embedding) => embedding.enabled)
                        .map(
                          (embedding) =>
                            `${embedding.filename} · ${embedding.trigger_tokens.join(", ")} · ${embedding.sha256}`,
                        )
                        .join(", ") || "None"
                    : "None"}
                </dd>
              </div>
              <div>
                <dt>VAE</dt>
                <dd>
                  {selectedJob.vae.mode === "external"
                    ? `${selectedJob.vae.filename ?? "Missing VAE"} · ${selectedJob.vae.sha256 ?? "unknown hash"}`
                    : "Automatic · checkpoint default"}
                </dd>
              </div>
            </dl>
                  <button
                    className="gallery-use-prompt"
                    onClick={() => {
                      onUsePrompt(selectedJob);
                      setSelectedId(null);
                    }}
                    type="button"
                  >
                    Use prompt and settings
                  </button>
                </aside>
              )}
            </div>
            <div className="gallery-lightbox-actions">
              <button
                aria-label={infoOpen ? "Hide image information" : "Show image information"}
                aria-pressed={infoOpen}
                className={`gallery-icon-button gallery-info-toggle${infoOpen ? " active" : ""}`}
                onClick={() => setInfoOpen((open) => !open)}
                title="Image information"
                type="button"
              >
                <GalleryIcon name="info" />
              </button>
              <button
                aria-label={`Edit image ${selectedImageIndex + 1}`}
                className="gallery-icon-button gallery-edit-selected"
                disabled={!selectedImageUrl || refiningId === selectedJob.id}
                onClick={() => void refineImage(selectedJob, selectedImageIndex)}
                title={`Edit image ${selectedImageIndex + 1}`}
                type="button"
              >
                <GalleryIcon name="edit" />
              </button>
              <button
                aria-label="Open image folder"
                className="gallery-icon-button"
                disabled={!selectedJob.image_url || openingId === selectedJob.id}
                onClick={() => void openImageLocation(selectedJob)}
                title={openingId === selectedJob.id ? "Opening folder" : "Show in Explorer"}
                type="button"
              >
                <GalleryIcon name="folder" />
              </button>
              <button
                aria-label="Delete image batch"
                className="gallery-delete"
                disabled={
                  !selectedJob.image_url ||
                  deletingId === selectedJob.id ||
                  ["queued", "loading_model", "running", "cancelling"].includes(selectedJob.status)
                }
                onClick={() => void deleteImage(selectedJob)}
                title={deletingId === selectedJob.id ? "Deleting" : "Delete image"}
                type="button"
              >
                <GalleryIcon name="delete" />
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
