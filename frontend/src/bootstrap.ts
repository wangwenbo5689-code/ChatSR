import { fetchCorpusFiles, fetchEmbeddingStatus, fetchHealth } from "./api/corpus";
import { fetchSystemConfig } from "./api/system";
import { listSessions } from "./api/sessions";
import { ui } from "./state";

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
    ui.sessions = await listSessions();
    if (!ui.currentSessionId && ui.sessions.length) {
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
