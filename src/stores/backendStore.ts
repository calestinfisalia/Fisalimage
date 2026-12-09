import { create } from "zustand";

export type BackendPhase = "checking" | "starting" | "connected" | "error";

interface BackendState {
  phase: BackendPhase;
  message: string;
  baseUrl: string;
  logPath: string | null;
  setConnection: (connection: {
    phase: BackendPhase;
    message: string;
    baseUrl?: string;
    logPath?: string | null;
  }) => void;
}

export const useBackendStore = create<BackendState>((set) => ({
  phase: "checking",
  message: "Checking the local runtime",
  baseUrl: "",
  logPath: null,
  setConnection: (connection) =>
    set((state) => ({
      phase: connection.phase,
      message: connection.message,
      baseUrl: connection.baseUrl ?? state.baseUrl,
      logPath: connection.logPath ?? state.logPath,
    })),
}));
