import { reactive } from "vue";

import { composerDrafts } from "./lib/drafts";
import type {
  ChatMessage,
  CorpusBootstrapStatus,
  CorpusFile,
  SessionItem,
  SessionMemory,
} from "./types";
import type { AcademicSkill, GenerationLimits } from "./api/system";
import type { AuthUser } from "./api/auth";

const PAGES = ["chat", "settings", "llm", "kb", "personal_kb"] as const;
export type PageKey = (typeof PAGES)[number];

export interface UiStatus {
  modelLoaded: boolean;
  chunkCount: number | string;
  corpusCount: number;
  indexPersisted: boolean;
  bootstrap: CorpusBootstrapStatus | null;
}

export interface AuthState {
  checked: boolean;
  enabled: boolean;
  needsSetup: boolean;
  user: AuthUser | null;
  inviteCode: string;
}

interface UiState {
  page: PageKey;
  auth: AuthState;
  sessions: SessionItem[];
  currentSessionId: string;
  settingsSessionId: string;
  messages: ChatMessage[];
  docs: CorpusFile[];
  selectedPaths: string[];
  scopeTagsText: string;
  yearFrom: number | null;
  yearTo: number | null;
  favoriteOnly: boolean;
  kbRetrievalEnabled: boolean;
  deepMode: boolean;
  maxLength: number;
  contextLen: number;
  temperature: number;
  limits: GenerationLimits | null;
  skills: AcademicSkill[];
  streaming: boolean;
  hasAttachment: boolean;
  sidebarCollapsed: boolean;
  mobileSidebarOpen: boolean;
  newChatSignal: number;
  status: UiStatus;
}

const SETTINGS_KEY = "chatsr.ui.settings.v1";

interface PersistedSettings {
  maxLength: number;
  contextLen: number;
  temperature: number;
  kbRetrievalEnabled?: boolean;
}

function readSettings(): Partial<PersistedSettings> {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    return raw ? (JSON.parse(raw) as PersistedSettings) : {};
  } catch {
    return {};
  }
}

const saved = readSettings();

export const ui = reactive<UiState>({
  page: "chat",
  auth: {
    checked: false,
    enabled: false,
    needsSetup: false,
    user: null,
    inviteCode: "",
  },
  sessions: [],
  currentSessionId: "",
  settingsSessionId: "",
  messages: [],
  docs: [],
  selectedPaths: [],
  scopeTagsText: "",
  yearFrom: null,
  yearTo: null,
  favoriteOnly: false,
  kbRetrievalEnabled: saved.kbRetrievalEnabled ?? true,
  deepMode: false,
  maxLength: saved.maxLength ?? 4096,
  contextLen: saved.contextLen ?? 32768,
  temperature: saved.temperature ?? 0.3,
  limits: null,
  skills: [],
  streaming: false,
  hasAttachment: false,
  sidebarCollapsed: false,
  mobileSidebarOpen: false,
  newChatSignal: 0,
  status: {
    modelLoaded: false,
    chunkCount: 0,
    corpusCount: 0,
    indexPersisted: false,
    bootstrap: null,
  },
});

export function persistSettings(): void {
  const payload: PersistedSettings = {
    maxLength: ui.maxLength,
    contextLen: ui.contextLen,
    temperature: ui.temperature,
    kbRetrievalEnabled: ui.kbRetrievalEnabled,
  };
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(payload));
  } catch {
    /* 隐私模式下忽略持久化失败 */
  }
}

export function resetScopeToDefault(): void {
  ui.selectedPaths = [];
  ui.scopeTagsText = "";
  ui.yearFrom = null;
  ui.yearTo = null;
  ui.favoriteOnly = false;
}

export function applySessionMemory(memory?: SessionMemory): void {
  const scope = memory?.scope;
  if (!scope || !Object.keys(scope).length) {
    // 旧会话没有结构化记忆时回到全库检索，避免沿用上一个会话的检索范围
    resetScopeToDefault();
    return;
  }
  ui.selectedPaths = [...(scope.selected_doc_paths ?? [])];
  ui.scopeTagsText = (scope.tags ?? []).join("，");
  ui.yearFrom = scope.year_from ?? null;
  ui.yearTo = scope.year_to ?? null;
  ui.favoriteOnly = Boolean(scope.favorite_only);
}

export function scopeTags(): string[] {
  return ui.scopeTagsText
    .split(/[,，、\s]+/)
    .map((tag) => tag.trim())
    .filter(Boolean);
}

export function hasScopeFilter(): boolean {
  return scopeTags().length > 0 || ui.yearFrom !== null || ui.yearTo !== null || ui.favoriteOnly;
}

export function isAdmin(): boolean {
  if (!ui.auth.enabled) return true;
  return ui.auth.user?.role === "admin";
}

export function isCurrentSessionEmpty(): boolean {
  if (!ui.currentSessionId) return false;
  const draftText = (composerDrafts[ui.currentSessionId] ?? "").trim();
  return ui.messages.length === 0 && !draftText && !ui.hasAttachment;
}

export function isNewChatDisabled(): boolean {
  return ui.streaming || (ui.page === "chat" && isCurrentSessionEmpty());
}

export function currentPageFromHash(): PageKey {
  const hash = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return (PAGES as readonly string[]).includes(hash) ? (hash as PageKey) : "chat";
}

export function navigate(page: PageKey): void {
  ui.page = page;
  ui.mobileSidebarOpen = false;
  const target = `#/${page}`;
  if (window.location.hash !== target) window.location.hash = target;
}

export function initRouter(): void {
  ui.page = currentPageFromHash();
  window.addEventListener("hashchange", () => {
    ui.page = currentPageFromHash();
  });
}

export function formatTime(timestamp: number | null | undefined): string {
  if (!timestamp) return "—";
  const date = new Date(timestamp);
  const now = new Date();
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  const pad = (value: number) => String(value).padStart(2, "0");
  if (sameDay) return `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unitIndex]}`;
}
