export type ModelType =
  | "checkpoint"
  | "lora"
  | "vae"
  | "embedding"
  | "controlnet";

export interface ModelSummary {
  id: number;
  filename: string;
  file_size_bytes: number;
  architecture: string;
  architecture_source: "inferred" | "user_confirmed" | "legacy" | "unknown";
  model_type: ModelType;
  imported_at: string;
  source_path: string;
  file_path: string;
  file_exists: boolean;
  provider: string | null;
  creator: string | null;
  source_url: string | null;
  version: string | null;
  license_name: string | null;
  provider_model_id: string | null;
  sha256: string;
  trigger_tokens: string[];
  preview_images: string[];
}

export interface ModelListResponse {
  items: ModelSummary[];
  storage_directory: string;
}
