import { create } from "zustand";

const STORAGE_KEY = "fisalimage.generation-preview-enabled";

function readInitialValue(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) !== "false";
  } catch {
    return true;
  }
}

interface GenerationSettingsState {
  livePreviewEnabled: boolean;
  setLivePreviewEnabled: (enabled: boolean) => void;
}

export const useGenerationSettingsStore = create<GenerationSettingsState>((set) => ({
  livePreviewEnabled: readInitialValue(),
  setLivePreviewEnabled: (enabled) => {
    try {
      window.localStorage.setItem(STORAGE_KEY, String(enabled));
    } catch {
      // The backend remains the persistent source if browser storage is unavailable.
    }
    set({ livePreviewEnabled: enabled });
  },
}));
