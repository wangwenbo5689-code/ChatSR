import { fetchCorpusFiles, fetchEmbeddingStatus, fetchHealth } from "./api/corpus";
import { fetchAvailableLlmModels, fetchSkills, fetchSystemConfig } from "./api/system";
import { fetchSessions } from "./api/sessions";
import { setActiveSkillId, setSelectedLlmProfileId, ui } from "./state";

/** 顶部状态条：模型/索引/文献数量，失败时静默降级为灰点。 */
export async function refreshStatus(): Promise<void> {
  try {
    const health = await fetchHealth();
    ui.status.modelLoaded = health.checks.model_loaded;
    ui.status.chunkCount = health.details.chunk_count ?? 0;
    ui.status.bootstrap = health.details.corpus_bootstrap ?? null;
  } catch {
    ui.status.modelLoaded = false;
  }

  try {
    const embedding = await fetchEmbeddingStatus();
    ui.status.indexPersisted = embedding.persisted_index_exists;
  } catch {
    ui.status.indexPersisted = false;
  }

  try {
    const files = await fetchCorpusFiles();
    ui.docs = files;
    ui.status.corpusCount = files.length;
    const existing = new Set(files.map((file) => file.path));
    ui.selectedPaths = ui.selectedPaths.filter((path) => existing.has(path));
  } catch {
    /* 语料目录不可读时保留旧数据 */
  }
}

export async function refreshSessions(): Promise<void> {
  try {
    const filter = ui.showingArchivedSessions ? "true" : "false";
    const data = await fetchSessions(filter);
    ui.sessions = data.sessions;
    ui.archivedSessionCount = data.archived_count;
    if (!ui.currentSessionId && !ui.showingArchivedSessions && ui.sessions.length) {
      ui.currentSessionId = ui.sessions[0].id;
    }
  } catch {
    ui.sessions = [];
  }
}

export async function loadGenerationLimits(): Promise<void> {
  try {
    const config = await fetchSystemConfig();
    ui.limits = config.generation_limits;
  } catch {
    ui.limits = null;
  }
}

export async function loadSkills(): Promise<void> {
  try {
    const res = await fetchSkills();
    ui.skills = res.skills || [];
    if (ui.activeSkillId && !ui.skills.some((s) => s.id === ui.activeSkillId)) {
      setActiveSkillId("");
    }
  } catch {
    /* 接口不可用时保留现有状态 */
  }
}

export async function loadAvailableLlmModels(): Promise<void> {
  try {
    const catalog = await fetchAvailableLlmModels();
    ui.llmModels = catalog.models || [];
    ui.llmAdapters = catalog.adapters || [];
    const validIds = new Set(ui.llmModels.map((m) => m.id));
    if (!ui.selectedLlmProfileId || !validIds.has(ui.selectedLlmProfileId)) {
      const fallback = catalog.active_profile_id || ui.llmModels[0]?.id || "";
      setSelectedLlmProfileId(fallback);
    }
  } catch {
    /* 未登录或接口不可用时保留现有状态 */
  }
}
