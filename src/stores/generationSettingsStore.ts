import { create } from "zustand";

const STORAGE_KEY = "fisalimage.generation-preview-enabled";
const ANIMATION_STORAGE_KEY = "fisalimage.generation-animation-enabled";

function readInitialValue(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) !== "false";
  } catch {
    return true;
  }
}

function readInitialAnimationValue(): boolean {
  try {
    return window.localStorage.getItem(ANIMATION_STORAGE_KEY) !== "false";
  } catch {
    return true;
  }
}

interface GenerationSettingsState {
  livePreviewEnabled: boolean;
  generationAnimationEnabled: boolean;
  setLivePreviewEnabled: (enabled: boolean) => void;
  setGenerationAnimationEnabled: (enabled: boolean) => void;
}

export const useGenerationSettingsStore = create<GenerationSettingsState>((set) => ({
  livePreviewEnabled: readInitialValue(),
  generationAnimationEnabled: readInitialAnimationValue(),
  setLivePreviewEnabled: (enabled) => {
    try {
      window.localStorage.setItem(STORAGE_KEY, String(enabled));
    } catch {
      // The backend remains the persistent source if browser storage is unavailable.
    }
    set({ livePreviewEnabled: enabled });
  },
  setGenerationAnimationEnabled: (enabled) => {
    try {
      window.localStorage.setItem(ANIMATION_STORAGE_KEY, String(enabled));
    } catch {
      // Keep the current session setting when browser storage is unavailable.
    }
    set({ generationAnimationEnabled: enabled });
  },
}));
