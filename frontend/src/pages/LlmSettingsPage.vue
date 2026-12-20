<script setup lang="ts">
import {
  NAlert,
  NButton,
  NForm,
  NFormItem,
  NInput,
  NInputNumber,
  NSelect,
  NTag,
  useMessage,
} from "naive-ui";
import { computed, onMounted, reactive, ref } from "vue";
import {
  ArrowPathIcon,
  ArrowsUpDownIcon,
  CircleStackIcon,
  CpuChipIcon,
} from "@heroicons/vue/24/outline";

import {
  applyEmbeddingProfile,
  applyLlmProfile,
  applyRerankProfile,
  deleteEmbeddingProfile,
  deleteLlmProfile,
  deleteRerankProfile,
  fetchEmbeddingSettings,
  fetchLlmSettings,
  fetchRerankSettings,
  testEmbeddingSettings,
  testLlmSettings,
  testRerankSettings,
  updateEmbeddingSettings,
  updateLlmSettings,
  updateRerankSettings,
} from "../api/system";
import type {
  EmbeddingConnectionResult,
  EmbeddingProfile,
  EmbeddingSettings,
  LlmConnectionResult,
  LlmProfile,
  LlmSettings,
  RerankProfile,
  RerankSettings,
} from "../api/system";
import PageHeader from "../components/PageHeader.vue";
import ModelEditorShell from "../components/settings/ModelEditorShell.vue";
import ModelProfilesCard, {
  type ModelProfileCardItem,
} from "../components/settings/ModelProfilesCard.vue";
import ModelStatusCard, {
  type ModelStatusRow,
} from "../components/settings/ModelStatusCard.vue";
import { loadAvailableLlmModels } from "../bootstrap";
import { formatTime } from "../state";

type ModelTab = "llm" | "embedding" | "rerank";

interface LlmForm {
  profile_name: string;
  gen_model_type: string;
  gen_model_name: string;
  api_protocol: string;
  api_base_url: string;
  api_key: string;
  api_timeout: number | null;
  api_version: string;
}

const messageApi = useMessage();
const activeTab = ref<ModelTab>("llm");

// ── 1. 生成模型 (LLM) ────────────────────────────────────────────────────────
const loading = ref(true);
const saving = ref(false);
const savingApply = ref(false);
const testing = ref(false);
const applyingId = ref<string | null>(null);
const deletingId = ref<string | null>(null);
const current = ref<LlmSettings | null>(null);
const testResult = ref<LlmConnectionResult | null>(null);
const editingProfileId = ref<string | null>(null);
const editorVisible = ref(false);

const form = reactive<LlmForm>({
  profile_name: "",
  gen_model_type: "deepseek",
  gen_model_name: "deepseek-chat",
  api_protocol: "openai",
  api_base_url: "https://api.deepseek.com",
  api_key: "",
  api_timeout: 120,
  api_version: "2023-06-01",
});

const modelTypeOptions = [
  { label: "DeepSeek / OpenAI 兼容", value: "deepseek" },
  { label: "通用 OpenAI 兼容", value: "openai-compatible" },
  { label: "Anthropic Messages", value: "api" },
];

const protocolOptions = [
  { label: "OpenAI 兼容（chat/completions）", value: "openai" },
  { label: "Anthropic Messages", value: "anthropic" },
];

const presets = [
  {
    label: "DeepSeek",
    type: "deepseek",
    protocol: "openai",
    baseUrl: "https://api.deepseek.com",
    model: "deepseek-chat",
    version: "2023-06-01",
  },
  {
    label: "OpenAI",
    type: "openai-compatible",
    protocol: "openai",
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
    version: "2023-06-01",
  },
  {
    label: "Anthropic",
    type: "api",
    protocol: "anthropic",
    baseUrl: "https://api.anthropic.com",
    model: "claude-3-5-sonnet-latest",
    version: "2023-06-01",
  },
];

const typeLabels: Record<string, string> = {
  deepseek: "DeepSeek",
  "openai-compatible": "OpenAI 兼容",
  openai_api: "OpenAI 兼容",
  api: "Anthropic",
  ollama: "Ollama",
};

const profiles = computed(() => current.value?.profiles ?? []);
const editingProfile = computed(
  () => profiles.value.find((profile) => profile.id === editingProfileId.value) ?? null,
);
const activeProfile = computed(
  () => profiles.value.find((profile) => profile.id === current.value?.active_profile_id) ?? null,
);

const runningLabel = computed(() => {
  if (!current.value) return "未知";
  if (!current.value.model_loaded) return "模型尚未加载";
  if (current.value.gen_model_type === "ollama") return "Ollama 本地模型";
  return "API 模型已加载";
});

const apiModeHint = computed(() => {
  if (!current.value) return "";
  if (current.value.gen_model_type === "ollama") {
    return "当前正在使用 Ollama 本地模型。保存 API 配置并点击「应用」后，才会切换为 API 生成模式。";
  }
  return "";
});

const keyHint = computed(() => {
  const source = editingProfile.value ?? current.value;
  if (!source?.has_api_key) return "请输入 API Key";
  return `已配置 ${source.api_key_masked}，留空保持不变`;
});

const formModeHint = computed(() => {
  if (editingProfile.value) return `正在编辑「${editingProfile.value.name}」`;
  return "新配置默认只保存，需保存后点击「应用」";
});

function typeLabel(value: string): string {
  return typeLabels[value] || value || "—";
}

function fillForm(settings: LlmSettings | LlmProfile): void {
  const supportedTypes = ["deepseek", "openai-compatible", "api"];
  form.gen_model_type = supportedTypes.includes(settings.gen_model_type)
    ? settings.gen_model_type
    : settings.gen_model_type === "ollama"
      ? "deepseek"
      : "openai-compatible";
  form.gen_model_name = settings.gen_model_name || "";
  form.api_protocol = settings.api_protocol || "openai";
  form.api_base_url = settings.api_base_url || "";
  form.api_timeout = settings.api_timeout ?? 120;
  form.api_version = settings.api_version || "";
  form.api_key = "";
}

function selectProfile(profile: LlmProfile, openEditor = false): void {
  editingProfileId.value = profile.id;
  fillForm(profile);
  form.profile_name = profile.name;
  testResult.value = null;
  if (openEditor) editorVisible.value = true;
}

function startNewProfile(): void {
  editingProfileId.value = null;
  if (current.value) fillForm(current.value);
  form.profile_name = "";
  form.api_key = "";
  testResult.value = null;
  editorVisible.value = true;
}

function closeEditor(): void {
  editorVisible.value = false;
  editingProfileId.value = null;
  testResult.value = null;
}

async function loadSettings(): Promise<void> {
  loading.value = true;
  try {
    const settings = await fetchLlmSettings();
    current.value = settings;
    if (editorVisible.value && editingProfileId.value) {
      const target = settings.profiles.find((profile) => profile.id === editingProfileId.value);
      if (target) selectProfile(target, true);
      else closeEditor();
    } else if (!editorVisible.value) {
      editingProfileId.value = null;
      fillForm(settings);
    }
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "读取 LLM 设置失败");
  } finally {
    loading.value = false;
  }
}

function usePreset(preset: (typeof presets)[number]): void {
  form.gen_model_type = preset.type;
  form.api_protocol = preset.protocol;
  form.api_base_url = preset.baseUrl;
  form.gen_model_name = preset.model;
  form.api_version = preset.version;
  if (!form.profile_name.trim()) form.profile_name = preset.label;
}

function buildPayload(apply: boolean) {
  return {
    profile_id: editingProfileId.value,
    profile_name: form.profile_name.trim() || null,
    gen_model_type: form.gen_model_type,
    gen_model_name: form.gen_model_name.trim(),
    api_protocol: form.api_protocol,
    api_base_url: form.api_base_url.trim(),
    api_key: form.api_key.trim() || null,
    api_timeout: Number(form.api_timeout || 120),
    api_version: form.api_version.trim(),
    apply,
  };
}

async function saveSettings(apply: boolean): Promise<void> {
  if (saving.value) return;
  saving.value = true;
  savingApply.value = apply;
  testResult.value = null;
  try {
    const result = await updateLlmSettings(buildPayload(apply));
    current.value = result;
    closeEditor();
    void loadAvailableLlmModels();
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "保存 LLM 配置失败");
  } finally {
    saving.value = false;
  }
}

async function applyProfile(profile: LlmProfile): Promise<void> {
  if (applyingId.value) return;
  applyingId.value = profile.id;
  testResult.value = null;
  try {
    const result = await applyLlmProfile(profile.id);
    current.value = result;
    void loadAvailableLlmModels();
    if (editorVisible.value && editingProfileId.value === profile.id) {
      const applied = result.profiles.find((item) => item.id === profile.id);
      if (applied) selectProfile(applied, true);
    }
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "应用 LLM 配置失败");
  } finally {
    applyingId.value = null;
  }
}

async function removeProfile(profile: LlmProfile): Promise<void> {
  if (deletingId.value) return;
  deletingId.value = profile.id;
  try {
    const result = await deleteLlmProfile(profile.id);
    current.value = result;
    void loadAvailableLlmModels();
    if (editingProfileId.value === profile.id) {
      closeEditor();
    }
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "删除 LLM 配置失败");
  } finally {
    deletingId.value = null;
  }
}

async function testConnection(): Promise<void> {
  testing.value = true;
  testResult.value = null;
  try {
    testResult.value = await testLlmSettings(buildPayload(false));
    if (testResult.value.ok) messageApi.success("连接测试通过");
    else messageApi.error("连接测试失败");
  } catch (error) {
    testResult.value = {
      ok: false,
      latency_ms: 0,
      message: error instanceof Error ? error.message : "连接测试失败",
    };
    messageApi.error(testResult.value.message);
  } finally {
    testing.value = false;
  }
}

// ── 2. 嵌入模型 (Embedding) ──────────────────────────────────────────────────
const embLoading = ref(false);
const embSaving = ref(false);
const embSavingApply = ref(false);
const embTesting = ref(false);
const embApplyingId = ref<string | null>(null);
const embDeletingId = ref<string | null>(null);
const embCurrent = ref<EmbeddingSettings | null>(null);
const embTestResult = ref<EmbeddingConnectionResult | null>(null);
const embEditingProfileId = ref<string | null>(null);
const embEditorVisible = ref(false);

const embForm = reactive({
  profile_name: "",
  embedding_provider: "api",
  embedding_model_name: "BAAI/bge-m3",
  embedding_api_base_url: "https://api.siliconflow.cn/v1",
  embedding_api_key: "",
  embedding_api_timeout: 60 as number | null,
  embedding_batch_size: 16 as number | null,
});

const embProviderOptions = [
  { label: "API（OpenAI 兼容 / 硅基流动 / 百炼 / Jina）", value: "api" },
  { label: "本地模型（HuggingFace 目录）", value: "local" },
];

const embPresets = [
  {
    label: "硅基流动 BGE-M3",
    baseUrl: "https://api.siliconflow.cn/v1",
    model: "BAAI/bge-m3",
  },
  {
    label: "阿里云百炼",
    baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    model: "text-embedding-v3",
  },
  {
    label: "Jina v3",
    baseUrl: "https://api.jina.ai/v1",
    model: "jina-embeddings-v3",
  },
  {
    label: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    model: "text-embedding-3-small",
  },
];

const embProfiles = computed<EmbeddingProfile[]>(() => embCurrent.value?.profiles || []);
const embEditingProfile = computed(
  () => embProfiles.value.find((p) => p.id === embEditingProfileId.value) ?? null,
);
const embActiveProfile = computed(() => embProfiles.value.find((p) => p.is_active) ?? null);
const embKeyHint = computed(() => {
  const masked = embEditingProfile.value?.api_key_masked || embCurrent.value?.api_key_masked;
  const hasKey = embEditingProfile.value?.has_api_key ?? embCurrent.value?.has_api_key;
  if (!hasKey) return "请输入 Embedding API Key";
  return `已配置 ${masked}，留空保持不变`;
});

function fillEmbForm(settings: EmbeddingSettings) {
  embForm.profile_name = "";
  embForm.embedding_provider = settings.embedding_provider || "api";
  embForm.embedding_model_name = settings.embedding_model_name || "";
  embForm.embedding_api_base_url = settings.embedding_api_base_url || "";
  embForm.embedding_api_timeout = settings.embedding_api_timeout ?? 60;
  embForm.embedding_batch_size = settings.embedding_batch_size ?? 16;
  embForm.embedding_api_key = "";
}

function editEmbProfile(profile: EmbeddingProfile) {
  embEditingProfileId.value = profile.id;
  embEditorVisible.value = true;
  embForm.profile_name = profile.name;
  embForm.embedding_provider = profile.embedding_provider || "api";
  embForm.embedding_model_name = profile.embedding_model_name || "";
  embForm.embedding_api_base_url = profile.embedding_api_base_url || "";
  embForm.embedding_api_timeout = profile.embedding_api_timeout ?? 60;
  embForm.embedding_batch_size = profile.embedding_batch_size ?? 16;
  embForm.embedding_api_key = "";
  embTestResult.value = null;
}

function startNewEmbProfile() {
  embEditingProfileId.value = null;
  embEditorVisible.value = true;
  embForm.profile_name = "";
  embForm.embedding_api_key = "";
  if (embCurrent.value) fillEmbForm(embCurrent.value);
  embTestResult.value = null;
}

function closeEmbEditor() {
  embEditorVisible.value = false;
  embEditingProfileId.value = null;
  embTestResult.value = null;
}

function useEmbPreset(preset: (typeof embPresets)[number]) {
  embForm.embedding_provider = "api";
  embForm.embedding_api_base_url = preset.baseUrl;
  embForm.embedding_model_name = preset.model;
  if (!embEditingProfileId.value) embForm.profile_name = "";
}

async function loadEmbeddingSettings(): Promise<void> {
  embLoading.value = true;
  try {
    const data = await fetchEmbeddingSettings();
    embCurrent.value = data;
    if (!embEditingProfileId.value) fillEmbForm(data);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "读取嵌入模型设置失败");
  } finally {
    embLoading.value = false;
  }
}

function buildEmbPayload(apply: boolean) {
  return {
    embedding_provider: embForm.embedding_provider,
    embedding_model_name: embForm.embedding_model_name.trim(),
    embedding_api_base_url: embForm.embedding_api_base_url.trim(),
    embedding_api_key: embForm.embedding_api_key.trim() || null,
    embedding_api_timeout: Number(embForm.embedding_api_timeout || 60),
    embedding_batch_size: Number(embForm.embedding_batch_size || 16),
    profile_id: embEditingProfileId.value,
    profile_name: embForm.profile_name.trim() || null,
    apply,
  };
}

async function saveEmbeddingSettings(apply: boolean): Promise<void> {
  if (embSaving.value) return;
  embSaving.value = true;
  embSavingApply.value = apply;
  embTestResult.value = null;
  try {
    const result = await updateEmbeddingSettings(buildEmbPayload(apply));
    embCurrent.value = result;
    embEditorVisible.value = false;
    embEditingProfileId.value = null;
    fillEmbForm(result);
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "保存嵌入模型设置失败");
  } finally {
    embSaving.value = false;
    embSavingApply.value = false;
  }
}

async function applyEmbProfile(profile: EmbeddingProfile): Promise<void> {
  if (embApplyingId.value) return;
  embApplyingId.value = profile.id;
  try {
    const result = await applyEmbeddingProfile(profile.id);
    embCurrent.value = result;
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "切换嵌入配置失败");
  } finally {
    embApplyingId.value = null;
  }
}

async function removeEmbProfile(profile: EmbeddingProfile): Promise<void> {
  if (embDeletingId.value) return;
  embDeletingId.value = profile.id;
  try {
    const result = await deleteEmbeddingProfile(profile.id);
    embCurrent.value = result;
    if (embEditingProfileId.value === profile.id) {
      embEditingProfileId.value = null;
      embEditorVisible.value = false;
    }
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "删除嵌入配置失败");
  } finally {
    embDeletingId.value = null;
  }
}

async function testEmbConnection(): Promise<void> {
  embTesting.value = true;
  embTestResult.value = null;
  try {
    embTestResult.value = await testEmbeddingSettings(buildEmbPayload(false));
    if (embTestResult.value.ok) messageApi.success("嵌入模型连接测试通过");
    else messageApi.error("嵌入模型连接测试失败");
  } catch (error) {
    embTestResult.value = {
      ok: false,
      latency_ms: 0,
      dimension: 0,
      message: error instanceof Error ? error.message : "连接测试失败",
    };
    messageApi.error(embTestResult.value.message);
  } finally {
    embTesting.value = false;
  }
}

// ── 3. 重排模型 (Reranker) ───────────────────────────────────────────────────
const rerankLoading = ref(false);
const rerankSaving = ref(false);
const rerankSavingApply = ref(false);
const rerankTesting = ref(false);
const rerankApplyingId = ref<string | null>(null);
const rerankDeletingId = ref<string | null>(null);
const rerankCurrent = ref<RerankSettings | null>(null);
const rerankTestResult = ref<LlmConnectionResult | null>(null);
const rerankEditingProfileId = ref<string | null>(null);
const rerankEditorVisible = ref(false);

const rerankForm = reactive({
  profile_name: "",
  rerank_provider: "api",
  rerank_api_model: "BAAI/bge-reranker-v2-m3",
  rerank_model_name: "models/bge-reranker-base",
  rerank_api_base_url: "https://api.siliconflow.cn/v1",
  rerank_api_key: "",
  rerank_api_timeout: 30 as number | null,
});

const rerankProviderOptions = [
  { label: "API（硅基流动 / 百炼 / Jina / Cohere）", value: "api" },
  { label: "本地重排模型（CrossEncoder 目录）", value: "local" },
  { label: "禁用重排（仅使用 RRF 混合检索）", value: "none" },
];

const rerankPresets = [
  {
    label: "硅基流动 BGE-Reranker-v2-m3",
    baseUrl: "https://api.siliconflow.cn/v1",
    model: "BAAI/bge-reranker-v2-m3",
  },
  {
    label: "阿里云百炼 gte-rerank",
    baseUrl: "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
    model: "gte-rerank-v2",
  },
  {
    label: "Jina Reranker v2",
    baseUrl: "https://api.jina.ai/v1",
    model: "jina-reranker-v2-base-multilingual",
  },
  {
    label: "Cohere Rerank",
    baseUrl: "https://api.cohere.com/v2",
    model: "rerank-multilingual-v3.0",
  },
];

const rerankProfiles = computed<RerankProfile[]>(() => rerankCurrent.value?.profiles || []);
const rerankEditingProfile = computed(
  () => rerankProfiles.value.find((p) => p.id === rerankEditingProfileId.value) ?? null,
);
const rerankActiveProfile = computed(() => rerankProfiles.value.find((p) => p.is_active) ?? null);
const rerankKeyHint = computed(() => {
  const masked = rerankEditingProfile.value?.api_key_masked || rerankCurrent.value?.api_key_masked;
  const hasKey = rerankEditingProfile.value?.has_api_key ?? rerankCurrent.value?.has_api_key;
  if (!hasKey) return "请输入 Rerank API Key（同源可留空复用）";
  return `已配置 ${masked}，留空保持不变`;
});

function fillRerankForm(settings: RerankSettings) {
  rerankForm.profile_name = "";
  rerankForm.rerank_provider = settings.rerank_provider || "api";
  rerankForm.rerank_api_model = settings.rerank_api_model || "";
  rerankForm.rerank_model_name = settings.rerank_model_name || "";
  rerankForm.rerank_api_base_url = settings.rerank_api_base_url || "";
  rerankForm.rerank_api_timeout = settings.rerank_api_timeout ?? 30;
  rerankForm.rerank_api_key = "";
}

function editRerankProfile(profile: RerankProfile) {
  rerankEditingProfileId.value = profile.id;
  rerankEditorVisible.value = true;
  rerankForm.profile_name = profile.name;
  rerankForm.rerank_provider = profile.rerank_provider || "api";
  rerankForm.rerank_api_model = profile.rerank_api_model || "";
  rerankForm.rerank_model_name = profile.rerank_model_name || "";
  rerankForm.rerank_api_base_url = profile.rerank_api_base_url || "";
  rerankForm.rerank_api_timeout = profile.rerank_api_timeout ?? 30;
  rerankForm.rerank_api_key = "";
  rerankTestResult.value = null;
}

function startNewRerankProfile() {
  rerankEditingProfileId.value = null;
  rerankEditorVisible.value = true;
  rerankForm.profile_name = "";
  rerankForm.rerank_api_key = "";
  if (rerankCurrent.value) fillRerankForm(rerankCurrent.value);
  rerankTestResult.value = null;
}

function closeRerankEditor() {
  rerankEditorVisible.value = false;
  rerankEditingProfileId.value = null;
  rerankTestResult.value = null;
}

function useRerankPreset(preset: (typeof rerankPresets)[number]) {
  rerankForm.rerank_provider = "api";
  rerankForm.rerank_api_base_url = preset.baseUrl;
  rerankForm.rerank_api_model = preset.model;
  if (!rerankEditingProfileId.value) rerankForm.profile_name = "";
}

async function loadRerankSettings(): Promise<void> {
  rerankLoading.value = true;
  try {
    const data = await fetchRerankSettings();
    rerankCurrent.value = data;
    if (!rerankEditingProfileId.value) fillRerankForm(data);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "读取重排模型设置失败");
  } finally {
    rerankLoading.value = false;
  }
}

function buildRerankPayload(apply: boolean) {
  return {
    rerank_provider: rerankForm.rerank_provider,
    rerank_api_model: rerankForm.rerank_api_model.trim(),
    rerank_model_name: rerankForm.rerank_model_name.trim(),
    rerank_api_base_url: rerankForm.rerank_api_base_url.trim(),
    rerank_api_key: rerankForm.rerank_api_key.trim() || null,
    rerank_api_timeout: Number(rerankForm.rerank_api_timeout || 30),
    profile_id: rerankEditingProfileId.value,
    profile_name: rerankForm.profile_name.trim() || null,
    apply,
  };
}

async function saveRerankSettings(apply: boolean): Promise<void> {
  if (rerankSaving.value) return;
  rerankSaving.value = true;
  rerankSavingApply.value = apply;
  rerankTestResult.value = null;
  try {
    const result = await updateRerankSettings(buildRerankPayload(apply));
    rerankCurrent.value = result;
    rerankEditorVisible.value = false;
    rerankEditingProfileId.value = null;
    fillRerankForm(result);
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "保存重排模型设置失败");
  } finally {
    rerankSaving.value = false;
    rerankSavingApply.value = false;
  }
}

async function applyRerankProfileAction(profile: RerankProfile): Promise<void> {
  if (rerankApplyingId.value) return;
  rerankApplyingId.value = profile.id;
  try {
    const result = await applyRerankProfile(profile.id);
    rerankCurrent.value = result;
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "切换重排配置失败");
  } finally {
    rerankApplyingId.value = null;
  }
}

async function removeRerankProfile(profile: RerankProfile): Promise<void> {
  if (rerankDeletingId.value) return;
  rerankDeletingId.value = profile.id;
  try {
    const result = await deleteRerankProfile(profile.id);
    rerankCurrent.value = result;
    if (rerankEditingProfileId.value === profile.id) {
      rerankEditingProfileId.value = null;
      rerankEditorVisible.value = false;
    }
    messageApi.success(result.message);
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "删除重排配置失败");
  } finally {
    rerankDeletingId.value = null;
  }
}

async function testRerankConn(): Promise<void> {
  rerankTesting.value = true;
  rerankTestResult.value = null;
  try {
    rerankTestResult.value = await testRerankSettings(buildRerankPayload(false));
    if (rerankTestResult.value.ok) messageApi.success("重排模型连接测试通过");
    else messageApi.error("重排模型连接测试失败");
  } catch (error) {
    rerankTestResult.value = {
      ok: false,
      latency_ms: 0,
      message: error instanceof Error ? error.message : "连接测试失败",
    };
    messageApi.error(rerankTestResult.value.message);
  } finally {
    rerankTesting.value = false;
  }
}

async function refreshActiveTab(): Promise<void> {
  if (activeTab.value === "llm") await loadSettings();
  else if (activeTab.value === "embedding") await loadEmbeddingSettings();
  else await loadRerankSettings();
}

function switchTab(tab: ModelTab) {
  activeTab.value = tab;
  if (tab === "embedding" && !embCurrent.value && !embLoading.value) {
    void loadEmbeddingSettings();
  } else if (tab === "rerank" && !rerankCurrent.value && !rerankLoading.value) {
    void loadRerankSettings();
  }
}

const isAnyLoading = computed(() =>
  activeTab.value === "llm"
    ? loading.value
    : activeTab.value === "embedding"
      ? embLoading.value
      : rerankLoading.value,
);

const llmProfileItems = computed<ModelProfileCardItem[]>(() =>
  profiles.value.map((p) => ({
    id: p.id,
    name: p.name,
    is_active: p.is_active,
    subtitle: `${typeLabel(p.gen_model_type)} · ${p.gen_model_name}`,
    baseUrl: p.api_base_url,
    meta: `密钥 ${p.api_key_masked || "未配置"} · 超时 ${p.api_timeout} 秒`,
    deleteConfirm: `确定删除「${p.name}」？仅删除保存的配置，当前运行模型不会因此切换。`,
  })),
);

const llmStatusRows = computed<ModelStatusRow[]>(() => [
  { label: "模型类型", value: current.value?.gen_model_type || "—" },
  { label: "模型名", value: current.value?.gen_model_name || "—" },
  { label: "协议", value: current.value?.api_protocol || "—" },
  { label: "Base URL", value: current.value?.api_base_url || "—", mono: true },
  { label: "API Key", value: current.value?.api_key_masked || "未配置" },
  { label: "超时", value: `${current.value?.api_timeout ?? "—"} 秒` },
  { label: "当前应用配置", value: activeProfile.value?.name || "未关联配置档案" },
  {
    label: "页面配置",
    value: current.value?.profile_count ? `已保存 ${current.value.profile_count} 个配置` : "尚未保存",
    muted: current.value?.settings_updated_at
      ? `（${formatTime(current.value.settings_updated_at)}）`
      : undefined,
  },
]);

const embProfileItems = computed<ModelProfileCardItem[]>(() =>
  embProfiles.value.map((p) => ({
    id: p.id,
    name: p.name,
    is_active: p.is_active,
    subtitle: `${p.embedding_provider === "api" ? "API" : "本地"} · ${p.embedding_model_name}`,
    baseUrl: p.embedding_provider === "api" ? p.embedding_api_base_url : undefined,
    meta: `${p.has_api_key ? `密钥 ${p.api_key_masked} · ` : ""}超时 ${p.embedding_api_timeout} 秒 · Batch ${p.embedding_batch_size}`,
    deleteConfirm: `删除配置「${p.name}」？不会立即中断当前正在运行的嵌入模型。`,
  })),
);

const embStatusRows = computed<ModelStatusRow[]>(() => [
  { label: "后端类型", value: embCurrent.value?.embedding_provider || "—" },
  { label: "当前模型", value: embCurrent.value?.embedding_model_name || "—", mono: true },
  { label: "Base URL", value: embCurrent.value?.embedding_api_base_url || "—", mono: true },
  { label: "API Key", value: embCurrent.value?.api_key_masked || "未配置" },
  {
    label: "超时 / 批大小",
    value: `${embCurrent.value?.embedding_api_timeout ?? "—"} 秒 · Batch ${embCurrent.value?.embedding_batch_size ?? "—"}`,
  },
  {
    label: "磁盘索引指纹",
    value: embCurrent.value?.index_fingerprint?.model || "尚未记录",
    muted: embCurrent.value?.index_fingerprint?.dimension
      ? `（${embCurrent.value.index_fingerprint.dimension} 维）`
      : undefined,
  },
  { label: "当前应用配置", value: embActiveProfile.value?.name || "未关联配置档案" },
  {
    label: "页面配置",
    value: embCurrent.value?.profile_count
      ? `已保存 ${embCurrent.value.profile_count} 个配置`
      : "尚未保存",
    muted: embCurrent.value?.settings_updated_at
      ? `（${formatTime(embCurrent.value.settings_updated_at)}）`
      : undefined,
  },
]);

const rerankProfileItems = computed<ModelProfileCardItem[]>(() =>
  rerankProfiles.value.map((p) => ({
    id: p.id,
    name: p.name,
    is_active: p.is_active,
    subtitle:
      p.rerank_provider === "api"
        ? `API · ${p.rerank_api_model}`
        : p.rerank_provider === "none"
          ? "禁用重排"
          : `本地 · ${p.rerank_model_name}`,
    baseUrl: p.rerank_provider === "api" ? p.rerank_api_base_url : undefined,
    meta: `${p.has_api_key ? `密钥 ${p.api_key_masked} · ` : ""}超时 ${p.rerank_api_timeout} 秒`,
    deleteConfirm: `删除配置「${p.name}」？不会立即中断当前正在运行的重排模型。`,
  })),
);

const rerankStatusRows = computed<ModelStatusRow[]>(() => [
  { label: "后端类型", value: rerankCurrent.value?.rerank_provider || "—" },
  {
    label: "当前模型",
    value:
      rerankCurrent.value?.rerank_provider === "api"
        ? rerankCurrent.value?.rerank_api_model || "—"
        : rerankCurrent.value?.rerank_provider === "none"
          ? "已关闭"
          : rerankCurrent.value?.rerank_model_name || "—",
    mono: true,
  },
  { label: "Base URL", value: rerankCurrent.value?.rerank_api_base_url || "—", mono: true },
  { label: "API Key", value: rerankCurrent.value?.api_key_masked || "未配置" },
  { label: "超时", value: `${rerankCurrent.value?.rerank_api_timeout ?? "—"} 秒` },
  { label: "当前应用配置", value: rerankActiveProfile.value?.name || "未关联配置档案" },
  {
    label: "页面配置",
    value: rerankCurrent.value?.profile_count
      ? `已保存 ${rerankCurrent.value.profile_count} 个配置`
      : "尚未保存",
    muted: rerankCurrent.value?.settings_updated_at
      ? `（${formatTime(rerankCurrent.value.settings_updated_at)}）`
      : undefined,
  },
]);

function handleProfileAction(
  kind: "llm" | "embedding" | "rerank",
  action: "edit" | "apply" | "delete",
  id: string,
) {
  if (kind === "llm") {
    const target = profiles.value.find((p) => p.id === id);
    if (!target) return;
    if (action === "edit") selectProfile(target, true);
    else if (action === "apply") void applyProfile(target);
    else void removeProfile(target);
  } else if (kind === "embedding") {
    const target = embProfiles.value.find((p) => p.id === id);
    if (!target) return;
    if (action === "edit") editEmbProfile(target);
    else if (action === "apply") void applyEmbProfile(target);
    else void removeEmbProfile(target);
  } else {
    const target = rerankProfiles.value.find((p) => p.id === id);
    if (!target) return;
    if (action === "edit") editRerankProfile(target);
    else if (action === "apply") void applyRerankProfileAction(target);
    else void removeRerankProfile(target);
  }
}

onMounted(() => {
  void loadSettings();
  void loadEmbeddingSettings();
  void loadRerankSettings();
});
</script>

<template>
  <div class="page">
    <PageHeader
      :icon="CpuChipIcon"
      kicker="MODEL RUNTIME · 模型与 API 设置"
      title="模型 API 设置"
      tip="统一管理生成模型（data/settings/llm.json）、嵌入与重排模型（data/settings/models.json），均支持连通性测试与运行时热切换。"
    >
      <template #actions>
        <span class="runtime-chip">
          <span class="runtime-dot" :class="{ ok: current?.model_loaded }"></span>
          {{ runningLabel }}
        </span>
        <NButton
          class="head-btn"
          size="small"
          secondary
          :loading="isAnyLoading"
          @click="refreshActiveTab"
        >
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新设置
        </NButton>
      </template>
    </PageHeader>

    <!-- Gemini 风格三模型胶囊切换条 -->
    <div class="model-tabs" role="tablist" aria-label="模型类别">
      <button
        type="button"
        role="tab"
        class="model-tab"
        :class="{ active: activeTab === 'llm' }"
        :aria-selected="activeTab === 'llm'"
        @click="switchTab('llm')"
      >
        <CpuChipIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        <span>生成模型（LLM）</span>
      </button>
      <button
        type="button"
        role="tab"
        class="model-tab"
        :class="{ active: activeTab === 'embedding' }"
        :aria-selected="activeTab === 'embedding'"
        @click="switchTab('embedding')"
      >
        <CircleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        <span>嵌入模型（Embedding）</span>
      </button>
      <button
        type="button"
        role="tab"
        class="model-tab"
        :class="{ active: activeTab === 'rerank' }"
        :aria-selected="activeTab === 'rerank'"
        @click="switchTab('rerank')"
      >
        <ArrowsUpDownIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        <span>重排模型（Reranker）</span>
      </button>
    </div>

    <!-- ================================================================== -->
    <!-- Tab 1: 生成模型 (LLM)                                              -->
    <!-- ================================================================== -->
    <div v-if="activeTab === 'llm'" class="llm-grid" :class="{ 'is-editing': editorVisible }">
      <ModelEditorShell
        v-if="editorVisible"
        :icon="CpuChipIcon"
        :title="editingProfile ? '编辑生成模型 API' : '新建生成模型 API'"
        :tip="formModeHint"
        :loading="loading"
        :presets="presets"
        :testing="testing"
        :saving="saving"
        :saving-apply="savingApply"
        :test-result="testResult"
        @close="closeEditor"
        @preset="(label) => { const p = presets.find((i) => i.label === label); if (p) usePreset(p); }"
        @test="testConnection"
        @save="saveSettings"
      >
        <template #alerts>
          <NAlert
            v-if="apiModeHint"
            type="info"
            :bordered="false"
            class="inline-alert"
            >{{ apiModeHint }}</NAlert
          >
          <NAlert
            v-if="current?.environment_overrides.length"
            type="warning"
            :bordered="false"
            class="inline-alert"
          >
            检测到环境变量已覆盖{{ current.environment_overrides.join("、") }}。当前运行使用页面配置；重启后环境变量仍优先于页面设置。
          </NAlert>
        </template>

        <NForm label-placement="top" :show-feedback="false" class="llm-form">
          <div class="form-grid">
            <NFormItem class="form-span-2" label="配置名称">
              <NInput
                v-model:value="form.profile_name"
                placeholder="例如：DeepSeek 主力（留空自动命名）"
                :maxlength="60"
              />
            </NFormItem>
            <NFormItem label="模型类型">
              <NSelect v-model:value="form.gen_model_type" :options="modelTypeOptions" />
            </NFormItem>
            <NFormItem label="接口协议">
              <NSelect v-model:value="form.api_protocol" :options="protocolOptions" />
            </NFormItem>
            <NFormItem class="form-span-2" label="Base URL">
              <NInput v-model:value="form.api_base_url" placeholder="https://api.deepseek.com" />
            </NFormItem>
            <NFormItem class="form-span-2" label="模型名">
              <NInput v-model:value="form.gen_model_name" placeholder="deepseek-chat" />
            </NFormItem>
            <NFormItem class="form-span-2" label="API Key">
              <div class="key-field">
                <NInput
                  v-model:value="form.api_key"
                  type="password"
                  show-password-on="click"
                  :placeholder="keyHint"
                />
                <NTag
                  v-if="editingProfile?.has_api_key || current?.has_api_key"
                  size="small"
                  :bordered="false"
                  type="success"
                  >已配置</NTag
                >
              </div>
            </NFormItem>
            <NFormItem label="超时（秒）">
              <NInputNumber
                v-model:value="form.api_timeout"
                :min="5"
                :max="600"
                :step="5"
                style="width: 100%"
              />
            </NFormItem>
            <NFormItem label="API 版本">
              <NInput
                v-model:value="form.api_version"
                placeholder="2023-06-01（Anthropic 使用）"
              />
            </NFormItem>
          </div>
        </NForm>
      </ModelEditorShell>

      <div class="side-stack">
        <ModelProfilesCard
          :items="llmProfileItems"
          :editing-id="editingProfileId"
          :applying-id="applyingId"
          :deleting-id="deletingId"
          @create="startNewProfile"
          @edit="(id) => handleProfileAction('llm', 'edit', id)"
          @apply="(id) => handleProfileAction('llm', 'apply', id)"
          @delete="(id) => handleProfileAction('llm', 'delete', id)"
        />
        <ModelStatusCard
          :badge-text="runningLabel"
          :badge-type="current?.model_loaded ? 'success' : 'warning'"
          tip="保存配置不会自动切换模型，只有点击配置条目里的「应用」才会热替换。API Key 不会以明文回传前端；测试连接会实际发起一次短请求，可能产生少量模型调用费用。"
          :rows="llmStatusRows"
        />
      </div>
    </div>

    <!-- ================================================================== -->
    <!-- Tab 2: 嵌入模型 (Embedding)                                         -->
    <!-- ================================================================== -->
    <div v-else-if="activeTab === 'embedding'" class="llm-grid" :class="{ 'is-editing': embEditorVisible }">
      <ModelEditorShell
        v-if="embEditorVisible"
        :icon="CircleStackIcon"
        :title="embEditingProfile ? '编辑嵌入模型 API' : '新建嵌入模型 API'"
        tip="用于文献入库向量化与语义检索"
        :loading="embLoading"
        :presets="embPresets"
        :show-test="embForm.embedding_provider === 'api'"
        :testing="embTesting"
        :saving="embSaving"
        :saving-apply="embSavingApply"
        :test-result="embTestResult"
        @close="closeEmbEditor"
        @preset="(label) => { const p = embPresets.find((i) => i.label === label); if (p) useEmbPreset(p); }"
        @test="testEmbConnection"
        @save="saveEmbeddingSettings"
      >
        <template #alerts>
          <NAlert
            v-if="embCurrent?.mismatch"
            type="warning"
            :bordered="false"
            class="inline-alert"
          >
            现有向量索引由「{{ embCurrent.mismatch.stored_model || "旧模型" }}」构建，与当前嵌入模型「{{
              embCurrent.mismatch.current_model
            }}」不一致；如向量维度不同，请前往「文献库」重建索引。
          </NAlert>
          <NAlert
            v-if="embCurrent?.environment_overrides.length"
            type="info"
            :bordered="false"
            class="inline-alert"
          >
            检测到环境变量已设置{{ embCurrent.environment_overrides.join("、") }}；服务重启后环境变量仍优先于页面设置。
          </NAlert>
        </template>

        <NForm label-placement="top" :show-feedback="false" class="llm-form">
          <div class="form-grid">
            <NFormItem class="form-span-2" label="配置名称">
              <NInput
                v-model:value="embForm.profile_name"
                placeholder="例如：硅基流动 BGE-M3（留空自动命名）"
                :maxlength="60"
              />
            </NFormItem>

            <NFormItem class="form-span-2" label="后端类型">
              <NSelect
                v-model:value="embForm.embedding_provider"
                :options="embProviderOptions"
              />
            </NFormItem>

            <NFormItem
              v-if="embForm.embedding_provider === 'api'"
              class="form-span-2"
              label="Base URL"
            >
              <NInput
                v-model:value="embForm.embedding_api_base_url"
                placeholder="https://api.siliconflow.cn/v1"
              />
            </NFormItem>

            <NFormItem
              class="form-span-2"
              :label="embForm.embedding_provider === 'api' ? '模型名' : '本地模型目录'"
            >
              <NInput
                v-model:value="embForm.embedding_model_name"
                :placeholder="
                  embForm.embedding_provider === 'api' ? 'BAAI/bge-m3' : 'models/bge-m3'
                "
              />
            </NFormItem>

            <NFormItem
              v-if="embForm.embedding_provider === 'api'"
              class="form-span-2"
              label="API Key"
            >
              <div class="key-field">
                <NInput
                  v-model:value="embForm.embedding_api_key"
                  type="password"
                  show-password-on="click"
                  :placeholder="embKeyHint"
                />
                <NTag
                  v-if="embEditingProfile?.has_api_key || embCurrent?.has_api_key"
                  size="small"
                  :bordered="false"
                  type="success"
                  >已配置</NTag
                >
              </div>
            </NFormItem>

            <NFormItem label="超时（秒）">
              <NInputNumber
                v-model:value="embForm.embedding_api_timeout"
                :min="5"
                :max="300"
                :step="5"
                style="width: 100%"
              />
            </NFormItem>

            <NFormItem label="编码批大小（Batch Size）">
              <NInputNumber
                v-model:value="embForm.embedding_batch_size"
                :min="1"
                :max="64"
                :step="1"
                style="width: 100%"
              />
            </NFormItem>
          </div>
        </NForm>
      </ModelEditorShell>

      <div class="side-stack">
        <ModelProfilesCard
          :items="embProfileItems"
          :editing-id="embEditingProfileId"
          :applying-id="embApplyingId"
          :deleting-id="embDeletingId"
          @create="startNewEmbProfile"
          @edit="(id) => handleProfileAction('embedding', 'edit', id)"
          @apply="(id) => handleProfileAction('embedding', 'apply', id)"
          @delete="(id) => handleProfileAction('embedding', 'delete', id)"
        />
        <ModelStatusCard
          :badge-text="embCurrent?.embedding_provider === 'api' ? 'API 模式' : '本地模式'"
          :badge-type="embCurrent?.mismatch ? 'warning' : 'success'"
          tip="保存配置不会自动切换模型，只有点击配置条目里的「应用」才会热替换。切换不同向量维度的嵌入模型后，建议前往「文献库」重建索引。"
          :rows="embStatusRows"
        />
      </div>
    </div>

    <!-- ================================================================== -->
    <!-- Tab 3: 重排模型 (Reranker)                                          -->
    <!-- ================================================================== -->
    <div v-else class="llm-grid" :class="{ 'is-editing': rerankEditorVisible }">
      <ModelEditorShell
        v-if="rerankEditorVisible"
        :icon="ArrowsUpDownIcon"
        :title="rerankEditingProfile ? '编辑重排模型 API' : '新建重排模型 API'"
        tip="对召回候选做交叉精排与低相关噪声剪枝"
        :loading="rerankLoading"
        :presets="rerankPresets"
        :show-test="rerankForm.rerank_provider === 'api'"
        :testing="rerankTesting"
        :saving="rerankSaving"
        :saving-apply="rerankSavingApply"
        :test-result="rerankTestResult"
        @close="closeRerankEditor"
        @preset="(label) => { const p = rerankPresets.find((i) => i.label === label); if (p) useRerankPreset(p); }"
        @test="testRerankConn"
        @save="saveRerankSettings"
      >
        <template #alerts>
          <NAlert
            v-if="rerankCurrent?.environment_overrides.length"
            type="info"
            :bordered="false"
            class="inline-alert"
          >
            检测到环境变量已设置{{ rerankCurrent.environment_overrides.join("、") }}；服务重启后环境变量仍优先于页面设置。
          </NAlert>
        </template>

        <NForm label-placement="top" :show-feedback="false" class="llm-form">
          <div class="form-grid">
            <NFormItem class="form-span-2" label="配置名称">
              <NInput
                v-model:value="rerankForm.profile_name"
                placeholder="例如：硅基流动 BGE-Reranker（留空自动命名）"
                :maxlength="60"
              />
            </NFormItem>

            <NFormItem class="form-span-2" label="后端类型">
              <NSelect
                v-model:value="rerankForm.rerank_provider"
                :options="rerankProviderOptions"
              />
            </NFormItem>

            <template v-if="rerankForm.rerank_provider === 'api'">
              <NFormItem class="form-span-2" label="Base URL">
                <NInput
                  v-model:value="rerankForm.rerank_api_base_url"
                  placeholder="https://api.siliconflow.cn/v1"
                />
              </NFormItem>

              <NFormItem class="form-span-2" label="API 模型名">
                <NInput
                  v-model:value="rerankForm.rerank_api_model"
                  placeholder="BAAI/bge-reranker-v2-m3"
                />
              </NFormItem>

              <NFormItem class="form-span-2" label="API Key">
                <div class="key-field">
                  <NInput
                    v-model:value="rerankForm.rerank_api_key"
                    type="password"
                    show-password-on="click"
                    :placeholder="rerankKeyHint"
                  />
                  <NTag
                    v-if="rerankEditingProfile?.has_api_key || rerankCurrent?.has_api_key"
                    size="small"
                    :bordered="false"
                    type="success"
                    >已配置</NTag
                  >
                </div>
              </NFormItem>

              <NFormItem label="超时（秒）">
                <NInputNumber
                  v-model:value="rerankForm.rerank_api_timeout"
                  :min="5"
                  :max="300"
                  :step="5"
                  style="width: 100%"
                />
              </NFormItem>
            </template>

            <NFormItem
              v-else-if="rerankForm.rerank_provider === 'local'"
              class="form-span-2"
              label="本地重排模型目录"
            >
              <NInput
                v-model:value="rerankForm.rerank_model_name"
                placeholder="models/bge-reranker-base"
              />
            </NFormItem>
          </div>
        </NForm>
      </ModelEditorShell>

      <div class="side-stack">
        <ModelProfilesCard
          :items="rerankProfileItems"
          :editing-id="rerankEditingProfileId"
          :applying-id="rerankApplyingId"
          :deleting-id="rerankDeletingId"
          @create="startNewRerankProfile"
          @edit="(id) => handleProfileAction('rerank', 'edit', id)"
          @apply="(id) => handleProfileAction('rerank', 'apply', id)"
          @delete="(id) => handleProfileAction('rerank', 'delete', id)"
        />
        <ModelStatusCard
          :badge-text="rerankCurrent?.rerank_provider === 'api' ? 'API 模式' : rerankCurrent?.rerank_provider === 'none' ? '已禁用' : '本地模式'"
          :badge-type="rerankCurrent?.rerank_provider === 'none' ? 'default' : 'success'"
          tip="保存配置不会自动切换模型，只有点击配置条目里的「应用」才会热替换。重排模型无需重建文献索引，应用后下一轮提问立即生效。"
          :rows="rerankStatusRows"
        />
      </div>
    </div>
  </div>
</template>

<style scoped>
/* Gemini Pill Tabs */
.model-tabs {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 24px;
  padding: 5px;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
}

.model-tab {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  height: 40px;
  padding: 0 20px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  font-size: 14.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}

.model-tab:hover {
  color: var(--chatsr-text);
  background: rgba(255, 255, 255, 0.6);
}

.model-tab.active {
  background: #ffffff;
  color: var(--chatsr-accent-hover);
  font-weight: 600;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
}

.llm-grid {
  display: grid;
  align-items: start;
  grid-template-columns: minmax(0, 1fr);
  gap: 24px;
}

.llm-grid.is-editing {
  align-items: stretch;
  grid-template-columns: minmax(0, 1.4fr) minmax(350px, 0.9fr);
}

.config-card {
  min-width: 0;
}

.profiles-card {
  min-width: 0;
}

.status-card {
  min-width: 0;
  flex: 1 1 auto;
}

.side-stack {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: stretch;
  min-width: 0;
  gap: 24px;
}

.side-stack > .profiles-card,
.side-stack > .status-card {
  height: 100%;
}

.llm-grid.is-editing .side-stack {
  display: flex;
  flex-direction: column;
  height: 100%;
  gap: 20px;
}

.llm-grid.is-editing .side-stack > .profiles-card {
  height: auto;
}

.card-head {
  display: flex;
  align-items: center;
  gap: 9px;
}

.card-head--spread {
  justify-content: space-between;
  gap: 10px;
}

.card-title {
  letter-spacing: 0.01em;
  font-family: var(--chatsr-font-display);
  font-size: 18px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.head-hint {
  font-weight: 400;
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--chatsr-faint);
  white-space: normal;
}

.inline-alert {
  margin-bottom: 14px;
}

.preset-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 0 0 16px;
  padding: 0 0 14px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.preset-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.field-label {
  font-family: var(--chatsr-font-body);
  font-size: 13.5px;
  font-weight: 500;
  letter-spacing: 0;
  color: var(--chatsr-muted);
  text-transform: none;
  flex: none;
}

.key-field {
  display: flex;
  align-items: center;
  width: 100%;
  gap: 8px;
}

.form-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.test-result {
  margin-top: 14px;
}

.page-actions {
  display: flex;
  flex: none;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.runtime-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 34px;
  padding: 0 14px;
  border: 0;
  border-radius: var(--chatsr-r-pill);
  background: var(--chatsr-surface-muted);
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-text-secondary);
  white-space: nowrap;
}

.runtime-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--chatsr-faint);
}

.runtime-dot.ok {
  background: var(--chatsr-success);
}

.llm-form :deep(.n-form-item) {
  margin-bottom: 14px;
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  column-gap: 16px;
}

.form-span-2 {
  grid-column: 1 / -1;
}

.llm-form :deep(.n-form-item-label) {
  padding-bottom: 6px;
  font-family: var(--chatsr-font-body);
  font-size: 14px;
  font-weight: 500;
  color: var(--chatsr-text-secondary);
}

@media (max-width: 1000px) {
  .llm-grid,
  .llm-grid.is-editing {
    grid-template-columns: minmax(0, 1fr);
    gap: 18px;
  }

  .side-stack,
  .llm-grid.is-editing .side-stack {
    gap: 18px;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-items: stretch;
    height: auto;
  }

  .status-card {
    flex: none;
  }
}

@media (max-width: 760px) {
  .model-tabs {
    width: 100%;
    border-radius: 20px;
  }

  .model-tab {
    flex: 1 1 auto;
    justify-content: center;
    padding: 0 12px;
    font-size: 13.5px;
  }

  .page-head {
    flex-wrap: wrap;
  }

  .card-head {
    flex-wrap: wrap;
  }

  .preset-row {
    align-items: flex-start;
    flex-direction: column;
    gap: 8px;
  }

  .form-actions {
    justify-content: flex-start;
  }

  .page-actions {
    width: 100%;
    justify-content: flex-start;
  }

  .form-grid {
    grid-template-columns: minmax(0, 1fr);
  }

  .form-span-2 {
    grid-column: auto;
  }

  .side-stack,
  .llm-grid.is-editing .side-stack {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
