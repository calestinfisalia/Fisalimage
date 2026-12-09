import { useEffect, useMemo, useState } from "react";
import { notify } from "../../notifications";
import {
  describeError,
  isGenerationHistory,
  jsonResponse,
} from "../generation/generationTypes";
import type { GenerationJob } from "../generation/generationTypes";
import "./PromptHistory.css";

interface PromptHistoryProps {
  baseUrl: string;
  backendReady: boolean;
  onUsePrompt: (prompt: string, negativePrompt: string) => void;
}

export function PromptHistory({
  baseUrl,
  backendReady,
  onUsePrompt,
}: PromptHistoryProps) {
  const [items, setItems] = useState<GenerationJob[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshRevision, setRefreshRevision] = useState(0);
  const [selectedImage, setSelectedImage] = useState<GenerationJob | null>(null);
  const [imageZoom, setImageZoom] = useState(1);

  useEffect(() => {
    if (error) notify(error, "error");
  }, [error]);

  useEffect(() => {
    if (!backendReady || !baseUrl) {
      setItems([]);
      setError(null);
      return;
    }

    const controller = new AbortController();
    const loadHistory = async () => {
      setLoading(true);
      setError(null);
      try {
        const response = await fetch(`${baseUrl}/api/v1/generation/history`, {
          signal: controller.signal,
        });
        const body = await jsonResponse(response);
        if (!isGenerationHistory(body)) {
          throw new Error("The prompt history returned an unexpected response.");
        }
        setItems(body.items);
      } catch (loadError) {
        if (!controller.signal.aborted) setError(describeError(loadError));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    };

    void loadHistory();
    return () => controller.abort();
  }, [backendReady, baseUrl, refreshRevision]);

  const filteredItems = useMemo(() => {
    const query = search.trim().toLocaleLowerCase();
    if (!query) return items;
    return items.filter((job) =>
      `${job.prompt}\n${job.negative_prompt}\n${job.model_filename}`
        .toLocaleLowerCase()
        .includes(query),
    );
  }, [items, search]);

  return (
    <section className="prompt-history-page" aria-label="Prompt History">
      <header className="prompt-history-heading">
        <button
          className="prompt-history-refresh"
          disabled={!backendReady || loading}
          onClick={() => setRefreshRevision((revision) => revision + 1)}
          type="button"
        >
          {loading ? "Loading..." : "Refresh"}
        </button>
      </header>

      <label className="prompt-history-search">
        <span aria-hidden="true">⌕</span>
        <input
          onChange={(event) => setSearch(event.currentTarget.value)}
          placeholder="Search prompts, negative prompts, or models..."
          type="search"
          value={search}
        />
      </label>

      {!backendReady ? (
        <div className="prompt-history-empty">Connect the local backend to view saved prompts.</div>
      ) : filteredItems.length === 0 ? (
        <div className="prompt-history-empty">
          {loading ? "Loading prompt history..." : search ? "No prompts match your search." : "Prompts from your generations will appear here."}
        </div>
      ) : (
        <div className="prompt-history-list">
          {filteredItems.map((job) => (
            <article className="prompt-history-card" key={job.id}>
              {job.image_url && (
                <button
                  aria-label={`Open generated image for prompt: ${job.prompt}`}
                  className="prompt-history-thumbnail-button"
                  onClick={() => {
                    setSelectedImage(job);
                    setImageZoom(1);
                  }}
                  type="button"
                >
                  <img
                    alt=""
                    className="prompt-history-thumbnail"
                    src={`${baseUrl}${job.image_url}`}
                  />
                </button>
              )}
              <div className="prompt-history-card-content">
                <div className="prompt-history-card-meta">
                  <span>{job.model_filename}</span>
                  <span>{job.width} × {job.height}</span>
                  <span>{new Date(job.created_at).toLocaleString()}</span>
                </div>
                <p className="prompt-history-prompt">{job.prompt}</p>
                {job.negative_prompt && (
                  <details className="prompt-history-negative">
                    <summary>Negative prompt</summary>
                    <p>{job.negative_prompt}</p>
                  </details>
                )}
              </div>
              <button
                className="prompt-history-use"
                onClick={() => onUsePrompt(job.prompt, job.negative_prompt)}
                type="button"
              >
                Use prompt
              </button>
            </article>
          ))}
        </div>
      )}
      {selectedImage?.image_url && (
        <div
          aria-label="Generated image preview"
          aria-modal="true"
          className="prompt-history-lightbox"
          onClick={(event) => {
            if (event.target === event.currentTarget) setSelectedImage(null);
          }}
          role="dialog"
        >
          <div className="prompt-history-lightbox-panel">
            <header>
              <strong>{selectedImage.model_filename}</strong>
              <div className="prompt-history-zoom-controls">
                <button aria-label="Zoom out" disabled={imageZoom <= 0.5} onClick={() => setImageZoom((zoom) => Math.max(0.5, Number((zoom - 0.25).toFixed(2))))} type="button">−</button>
                <span>{Math.round(imageZoom * 100)}%</span>
                <button aria-label="Zoom in" disabled={imageZoom >= 4} onClick={() => setImageZoom((zoom) => Math.min(4, Number((zoom + 0.25).toFixed(2))))} type="button">+</button>
                <button onClick={() => setImageZoom(1)} type="button">Reset</button>
                <button aria-label="Close image preview" onClick={() => setSelectedImage(null)} type="button">×</button>
              </div>
            </header>
            <div className="prompt-history-image-viewport">
              <img
                alt={`Generated image for prompt: ${selectedImage.prompt}`}
                src={`${baseUrl}${selectedImage.image_urls[0] ?? selectedImage.image_url}`}
                style={{ transform: `scale(${imageZoom})` }}
              />
            </div>
            <p>{selectedImage.prompt}</p>
          </div>
        </div>
      )}
    </section>
  );
}
