import { reactive } from "vue";

import { composerDrafts } from "./lib/drafts";
import type {
  ChatMessage,
  ChatSourceBbox,
  CorpusBootstrapStatus,
  CorpusFile,
  PreviewTab,
  SessionItem,
  SessionMemory,
} from "./types";
import type {
  AcademicSkill,
  AvailableLlmModel,
  GenerationLimits,
  LlmAdapterInfo,
} from "./api/system";
import type { AuthUser } from "./api/auth";

const PAGES = ["chat", "settings", "llm", "kb", "personal_kb", "skills", "members"] as const;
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
  archivedSessionCount: number;
  showingArchivedSessions: boolean;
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
  webSearchEnabled: boolean;
  deepMode: boolean;
  maxLength: number;
  contextLen: number;
  temperature: number;
  limits: GenerationLimits | null;
  skills: AcademicSkill[];
  activeSkillId: string;
  llmModels: AvailableLlmModel[];
  llmAdapters: LlmAdapterInfo[];
  selectedLlmProfileId: string;
  selectedModelName: string;
  thinkingEnabled: boolean;
  reasoningEffort: "low" | "medium" | "high";
  streaming: boolean;
  hasAttachment: boolean;
  sidebarCollapsed: boolean;
  mobileSidebarOpen: boolean;
  newChatSignal: number;
  status: UiStatus;
  previewPane: {
    open: boolean;
    width: number;
    tabs: PreviewTab[];
    activeDocHash: string;
  };
}

const SETTINGS_KEY = "chatsr.ui.settings.v1";
const PREVIEW_WIDTH_KEY = "chatsr.ui.preview_width.v1";
const LLM_PROFILE_KEY = "chatsr.ui.llm_profile.v1";
const LLM_MODEL_NAME_KEY = "chatsr.ui.llm_model_name.v1";
const LLM_THINKING_KEY = "chatsr.ui.llm_thinking.v1";
const LLM_EFFORT_KEY = "chatsr.ui.llm_effort.v1";
const ACTIVE_SKILL_KEY = "chatsr.ui.active_skill.v1";

function readSelectedLlmProfileId(): string {
  try {
    return localStorage.getItem(LLM_PROFILE_KEY) || "";
  } catch {
    return "";
  }
}

function readSelectedModelName(): string {
  try {
    return localStorage.getItem(LLM_MODEL_NAME_KEY) || "";
  } catch {
    return "";
  }
}

function readThinkingEnabled(): boolean {
  try {
    return localStorage.getItem(LLM_THINKING_KEY) === "true";
  } catch {
    return false;
  }
}

function readReasoningEffort(): "low" | "medium" | "high" {
  try {
    const val = localStorage.getItem(LLM_EFFORT_KEY);
    if (val === "low" || val === "medium" || val === "high") return val;
  } catch {
    /* 忽略读取异常 */
  }
  return "medium";
}

function readActiveSkillId(): string {
  try {
    return localStorage.getItem(ACTIVE_SKILL_KEY) || "";
  } catch {
    return "";
  }
}

function readPreviewWidth(): number {
  try {
    const raw = localStorage.getItem(PREVIEW_WIDTH_KEY);
    const parsed = raw ? Number(raw) : NaN;
    if (Number.isFinite(parsed) && parsed >= 380 && parsed <= 960) return Math.round(parsed);
  } catch {
    /* 忽略持久化读取异常 */
  }
  return 560;
}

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
  archivedSessionCount: 0,
  showingArchivedSessions: false,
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
  webSearchEnabled: false,
  deepMode: false,
  maxLength: saved.maxLength ?? 4096,
  contextLen: saved.contextLen ?? 32768,
  temperature: saved.temperature ?? 0.3,
  limits: null,
  skills: [],
  activeSkillId: readActiveSkillId(),
  llmModels: [],
  llmAdapters: [],
  selectedLlmProfileId: readSelectedLlmProfileId(),
  selectedModelName: readSelectedModelName(),
  thinkingEnabled: readThinkingEnabled(),
  reasoningEffort: readReasoningEffort(),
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
  previewPane: {
    open: false,
    width: readPreviewWidth(),
    tabs: [],
    activeDocHash: "",
  },
});

export function setActiveSkillId(skillId: string): void {
  const normalized = String(skillId || "").trim();
  ui.activeSkillId = normalized;
  try {
    if (normalized) {
      localStorage.setItem(ACTIVE_SKILL_KEY, normalized);
    } else {
      localStorage.removeItem(ACTIVE_SKILL_KEY);
    }
  } catch {
    /* 忽略持久化异常 */
  }
}

export function setSelectedLlmProfileId(profileId: string): void {
  const normalized = String(profileId || "").trim();
  ui.selectedLlmProfileId = normalized;
  try {
    if (normalized) {
      localStorage.setItem(LLM_PROFILE_KEY, normalized);
    } else {
      localStorage.removeItem(LLM_PROFILE_KEY);
    }
  } catch {
    /* 忽略持久化异常 */
  }
}

export function setSelectedModelName(modelName: string): void {
  const normalized = String(modelName || "").trim();
  ui.selectedModelName = normalized;
  try {
    if (normalized) {
      localStorage.setItem(LLM_MODEL_NAME_KEY, normalized);
    } else {
      localStorage.removeItem(LLM_MODEL_NAME_KEY);
    }
  } catch {
    /* 忽略持久化异常 */
  }
}

export function setThinkingEnabled(enabled: boolean): void {
  ui.thinkingEnabled = Boolean(enabled);
  try {
    localStorage.setItem(LLM_THINKING_KEY, ui.thinkingEnabled ? "true" : "false");
  } catch {
    /* 忽略持久化异常 */
  }
}

export function setReasoningEffort(effort: "low" | "medium" | "high"): void {
  ui.reasoningEffort = effort;
  try {
    localStorage.setItem(LLM_EFFORT_KEY, effort);
  } catch {
    /* 忽略持久化异常 */
  }
}

export function setPreviewPaneWidth(width: number): void {
  const clamped = Math.max(380, Math.min(960, Math.round(width)));
  ui.previewPane.width = clamped;
  try {
    localStorage.setItem(PREVIEW_WIDTH_KEY, String(clamped));
  } catch {
    /* 忽略持久化异常 */
  }
}

export function openPreviewTab(input: {
  docHash: string;
  title: string;
  page?: number | null;
  bboxes?: ChatSourceBbox[];
  sectionTitle?: string;
  sourceText?: string;
  viewMode?: "pdf" | "text";
}): void {
  const docHash = String(input.docHash || "").trim();
  if (!docHash) return;
  const page = input.page && input.page > 0 ? Math.floor(input.page) : 1;
  const existing = ui.previewPane.tabs.find((tab) => tab.docHash === docHash);
  if (existing) {
    if (input.title) existing.title = input.title;
    if (input.page && input.page > 0) existing.page = page;
    if (input.bboxes !== undefined) existing.bboxes = input.bboxes;
    if (input.sectionTitle !== undefined) existing.sectionTitle = input.sectionTitle;
    if (input.sourceText !== undefined) existing.sourceText = input.sourceText;
    if (input.viewMode !== undefined) existing.viewMode = input.viewMode;
  } else {
    ui.previewPane.tabs.push({
      docHash,
      title: input.title || "未命名文献",
      page,
      bboxes: input.bboxes,
      sectionTitle: input.sectionTitle,
      sourceText: input.sourceText,
      viewMode: input.viewMode ?? "pdf",
    });
  }
  ui.previewPane.activeDocHash = docHash;
  ui.previewPane.open = true;
}

export function closePreviewTab(docHash: string): void {
  const idx = ui.previewPane.tabs.findIndex((tab) => tab.docHash === docHash);
  if (idx < 0) return;
  ui.previewPane.tabs.splice(idx, 1);
  if (!ui.previewPane.tabs.length) {
    ui.previewPane.activeDocHash = "";
    ui.previewPane.open = false;
    return;
  }
  if (ui.previewPane.activeDocHash === docHash) {
    const next = ui.previewPane.tabs[Math.min(idx, ui.previewPane.tabs.length - 1)];
    ui.previewPane.activeDocHash = next?.docHash ?? "";
  }
}

export function closeAllPreviewTabs(): void {
  ui.previewPane.tabs = [];
  ui.previewPane.activeDocHash = "";
  ui.previewPane.open = false;
}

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
  return ui.streaming;
}

export function findReusableNewSession(): SessionItem | null {
  return ui.sessions.find((item) => !item.archived && item.message_count === 0) ?? null;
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
