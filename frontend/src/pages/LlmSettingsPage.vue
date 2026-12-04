<script setup lang="ts">
import {
  NAlert,
  NButton,
  NCard,
  NForm,
  NFormItem,
  NInput,
  NInputNumber,
  NPopconfirm,
  NSelect,
  NSpin,
  NTag,
  useMessage,
} from "naive-ui";
import { computed, onMounted, reactive, ref } from "vue";
import {
  ArrowPathIcon,
  CpuChipIcon,
  PlusIcon,
  RectangleStackIcon,
  SignalIcon,
} from "@heroicons/vue/24/outline";

import {
  applyLlmProfile,
  deleteLlmProfile,
  fetchLlmSettings,
  testLlmSettings,
  updateLlmSettings,
} from "../api/system";
import type { LlmConnectionResult, LlmProfile, LlmSettings } from "../api/system";
import { formatTime } from "../state";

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
const loading = ref(true);
const saving = ref(false);
const savingApply = ref(false);
const testing = ref(false);
const applyingId = ref<string | null>(null);
const deletingId = ref<string | null>(null);
const current = ref<LlmSettings | null>(null);
const testResult = ref<LlmConnectionResult | null>(null);
const editingProfileId = ref<string | null>(null);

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

function selectProfile(profile: LlmProfile): void {
  editingProfileId.value = profile.id;
  fillForm(profile);
  form.profile_name = profile.name;
  testResult.value = null;
}

function startNewProfile(): void {
  editingProfileId.value = null;
  form.profile_name = "";
  form.api_key = "";
  testResult.value = null;
}

async function loadSettings(): Promise<void> {
  loading.value = true;
  try {
    const settings = await fetchLlmSettings();
    current.value = settings;
    const active = settings.profiles.find(
      (profile) => profile.id === settings.active_profile_id,
    );
    if (active) {
      selectProfile(active);
    } else {
      editingProfileId.value = null;
      form.profile_name = "";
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
    const saved = result.profiles.find((profile) => profile.id === result.saved_profile_id);
    if (saved) selectProfile(saved);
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
    const applied = result.profiles.find((item) => item.id === profile.id);
    if (applied) selectProfile(applied);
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
    if (editingProfileId.value === profile.id) {
      const active = result.profiles.find(
        (item) => item.id === result.active_profile_id,
      );
      if (active) {
        selectProfile(active);
      } else {
        editingProfileId.value = null;
        form.profile_name = "";
        fillForm(result);
      }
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

onMounted(loadSettings);
</script>

<template>
  <div class="page">
    <div class="page-head">
      <div class="page-heading">
        <p class="page-kicker">
          <CpuChipIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          MODEL RUNTIME · 生成模型
        </p>
        <h1 class="page-title">LLM API 设置</h1>
        <p class="page-desc">
          每条配置独立保存到本机 <code>data/settings/llm.json</code>；点击「应用」后才热替换当前生成模型，无需重启服务。
        </p>
      </div>
      <div class="page-actions">
        <span class="runtime-chip">
          <span class="runtime-dot" :class="{ ok: current?.model_loaded }"></span>
          {{ runningLabel }}
        </span>
        <NButton class="head-btn" size="small" secondary :loading="loading" @click="loadSettings">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新设置
        </NButton>
      </div>
    </div>

    <div class="llm-grid">
      <NCard size="small" class="config-card">
        <template #header>
          <div class="card-head">
            <CpuChipIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            <span class="card-title">生成模型 API</span>
            <span class="head-hint">{{ formModeHint }}</span>
          </div>
        </template>

        <NSpin :show="loading">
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

          <div class="preset-row">
            <span class="field-label">常用服务</span>
            <div class="preset-buttons">
              <NButton
                v-for="preset in presets"
                :key="preset.label"
                size="tiny"
                secondary
                @click="usePreset(preset)"
              >
                {{ preset.label }}
              </NButton>
            </div>
          </div>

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

          <div class="form-actions">
            <NButton :loading="testing" :disabled="loading" @click="testConnection"
              >测试连接</NButton
            >
            <NButton
              :loading="saving && !savingApply"
              :disabled="loading"
              @click="saveSettings(false)"
              >保存配置</NButton
            >
            <NButton
              type="primary"
              :loading="saving && savingApply"
              :disabled="loading"
              @click="saveSettings(true)"
              >保存并应用</NButton
            >
          </div>

          <NAlert
            v-if="testResult"
            :type="testResult.ok ? 'success' : 'error'"
            :bordered="false"
            class="test-result"
          >
            {{ testResult.message }}
            <span v-if="testResult.ok && testResult.latency_ms"
              >（{{ testResult.latency_ms }} ms）</span
            >
          </NAlert>
        </NSpin>
      </NCard>

      <div class="side-stack">
        <NCard size="small" class="profiles-card">
          <template #header>
            <div class="card-head card-head--spread">
              <RectangleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              <span class="card-title">已保存的配置</span>
              <span class="profile-count">{{ profiles.length }}</span>
              <NButton size="tiny" secondary @click="startNewProfile">
                <template #icon><PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
                新建配置
              </NButton>
            </div>
          </template>

          <div v-if="profiles.length" class="profile-list">
            <div
              v-for="profile in profiles"
              :key="profile.id"
              class="profile-item"
              :class="{
                'profile-item--active': profile.is_active,
                'profile-item--editing': editingProfileId === profile.id,
              }"
            >
              <div class="profile-main">
                <div class="profile-title-row">
                  <span class="profile-name">{{ profile.name }}</span>
                  <NTag v-if="profile.is_active" size="tiny" type="success" :bordered="false"
                    >使用中</NTag
                  >
                </div>
                <div class="profile-meta">
                  {{ typeLabel(profile.gen_model_type) }} · {{ profile.gen_model_name }}
                </div>
                <div class="profile-meta profile-meta--mono">{{ profile.api_base_url }}</div>
                <div class="profile-meta">
                  密钥 {{ profile.api_key_masked || "未配置" }} · 超时
                  {{ profile.api_timeout }} 秒
                </div>
              </div>
              <div class="profile-actions">
                <NButton size="tiny" @click="selectProfile(profile)">编辑</NButton>
                <NButton
                  size="tiny"
                  type="primary"
                  :loading="applyingId === profile.id"
                  :disabled="applyingId !== null || deletingId !== null"
                  @click="applyProfile(profile)"
                  >应用</NButton
                >
                <NPopconfirm @positive-click="removeProfile(profile)">
                  <template #trigger>
                    <NButton
                      size="tiny"
                      quaternary
                      type="error"
                      :loading="deletingId === profile.id"
                      :disabled="deletingId !== null || applyingId !== null"
                      >删除</NButton
                    >
                  </template>
                  确定删除「{{ profile.name }}」？仅删除保存的配置，当前运行模型不会因此切换。
                </NPopconfirm>
              </div>
            </div>
          </div>
          <div v-else class="profile-empty">
            还没有保存的配置。填写上方表单后点击「保存配置」；保存后可在配置条目里点击「应用」切换运行时。
          </div>
        </NCard>

        <NCard size="small" class="status-card">
          <template #header>
            <div class="card-head">
              <SignalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              <span class="card-title">当前运行状态</span>
              <NTag size="small" :bordered="false" :type="current?.model_loaded ? 'success' : 'warning'">
                {{ runningLabel }}
              </NTag>
            </div>
          </template>

          <div class="status-list">
            <div class="status-row">
              <span class="status-label">模型类型</span>
              <span class="status-value">{{ current?.gen_model_type || "—" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">模型名</span>
              <span class="status-value">{{ current?.gen_model_name || "—" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">协议</span>
              <span class="status-value">{{ current?.api_protocol || "—" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">Base URL</span>
              <span class="status-value mono">{{ current?.api_base_url || "—" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">API Key</span>
              <span class="status-value">{{ current?.api_key_masked || "未配置" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">超时</span>
              <span class="status-value">{{ current?.api_timeout ?? "—" }} 秒</span>
            </div>
            <div class="status-row">
              <span class="status-label">当前应用配置</span>
              <span class="status-value">{{ activeProfile?.name || "未关联配置档案" }}</span>
            </div>
            <div class="status-row">
              <span class="status-label">页面配置</span>
              <span class="status-value">
                {{ current?.profile_count ? `已保存 ${current.profile_count} 个配置` : "尚未保存" }}
                <span v-if="current?.settings_updated_at" class="muted"
                  >（{{ formatTime(current.settings_updated_at) }}）</span
                >
              </span>
            </div>
          </div>

          <div class="status-note">
            保存配置不会自动切换模型，只有点击配置条目里的「应用」才会热替换。API Key 不会以明文回传前端；测试连接会实际发起一次短请求，可能产生少量模型调用费用。
          </div>
        </NCard>
      </div>
    </div>
  </div>
</template>

<style scoped>
.llm-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(320px, 1fr);
  gap: 16px;
  align-items: stretch;
}

.config-card,
.profiles-card,
.status-card {
  min-width: 0;
}

.status-card {
  flex: 1 1 auto;
}

.side-stack {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
  height: 100%;
}

.card-head {
  display: flex;
  align-items: center;
  gap: 10px;
}

.card-head--spread {
  justify-content: space-between;
}

.card-title {
  font-size: 14px;
  font-weight: 600;
  color: #111827;
}

.head-hint {
  font-size: 12.5px;
  font-weight: 400;
  color: #6b7280;
}

.inline-alert {
  margin-bottom: 14px;
}

.preset-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 2px 0 14px;
}

.preset-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.field-label {
  font-size: 13px;
  color: #4b5563;
}

.key-field {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
}

.form-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 12px;
}

.test-result {
  margin-top: 12px;
}

.profile-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.profile-item {
  padding: 10px;
  border: 1px solid #e8edf1;
  border-radius: 8px;
  background: #fff;
}

.profile-item--active {
  border-color: #b7e0d8;
  background: #f7fcfb;
}

.profile-item--editing {
  box-shadow: 0 0 0 1px #2f7a6b inset;
}

.profile-main {
  min-width: 0;
}

.profile-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 4px;
}

.profile-name {
  font-size: 13px;
  font-weight: 600;
  color: #111827;
  word-break: break-all;
}

.profile-meta {
  font-size: 12.5px;
  line-height: 1.6;
  color: #4b5563;
  word-break: break-all;
}

.profile-meta--mono {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}

.profile-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 6px;
  margin-top: 8px;
}

.profile-empty {
  padding: 18px 4px;
  text-align: center;
  font-size: 13px;
  line-height: 1.7;
  color: #6b7280;
}

.status-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.status-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 14px;
  font-size: 13px;
}

.status-label {
  flex: 0 0 auto;
  color: #4b5563;
}

.status-value {
  min-width: 0;
  text-align: right;
  color: #111827;
  word-break: break-all;
}

.status-value.mono {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 12.5px;
}

.muted {
  color: #6b7280;
}

.status-note {
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid #eef2f5;
  font-size: 12.5px;
  line-height: 1.6;
  color: #6b7280;
}

@media (max-width: 1000px) {
  .llm-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.llm-grid {
  grid-template-columns: minmax(0, 1.45fr) minmax(330px, 0.85fr);
  gap: 18px;
}

.side-stack {
  gap: 18px;
}

.card-head {
  gap: 9px;
}

.card-head--spread {
  gap: 10px;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 16px;
  font-weight: 600;
  letter-spacing: 0.01em;
  color: var(--chatsr-text);
}

.profile-count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 20px;
  height: 18px;
  margin-right: auto;
  padding: 0 5px;
  border: 1px solid var(--chatsr-line);
  border-radius: 2px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.head-hint {
  margin-left: 4px;
  font-size: 12.5px;
  font-weight: 400;
  color: var(--chatsr-faint);
  white-space: normal;
}

.inline-alert {
  margin-bottom: 14px;
}

.preset-row {
  gap: 12px;
  margin: 0 0 15px;
  padding: 0 0 12px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.preset-buttons {
  gap: 5px;
}

.field-label {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.07em;
  color: var(--chatsr-muted);
  text-transform: uppercase;
}

.key-field {
  gap: 8px;
}

.form-actions {
  gap: 8px;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--chatsr-line);
}

.test-result {
  margin-top: 12px;
}

.profile-list {
  gap: 8px;
}

.profile-item {
  padding: 12px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface);
  transition:
    border-color 0.16s ease,
    background 0.16s ease;
}

.profile-item:hover {
  border-color: var(--chatsr-line-strong);
}

.profile-item--active {
  border-color: rgba(46, 90, 68, 0.3);
  background: var(--chatsr-accent-wash);
}

.profile-item--editing {
  box-shadow: inset 0 0 0 1px var(--chatsr-accent);
}

.profile-title-row {
  gap: 7px;
  margin-bottom: 5px;
}

.profile-name {
  font-family: var(--chatsr-font-display);
  font-size: 14.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.profile-meta {
  font-size: 12.5px;
  line-height: 1.65;
  color: var(--chatsr-muted);
}

.profile-meta--mono {
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  color: var(--chatsr-text-secondary);
}

.profile-actions {
  justify-content: flex-end;
  gap: 6px;
  margin-top: 10px;
  padding-top: 9px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.profile-empty {
  padding: 28px 10px;
  font-size: 12.5px;
  line-height: 1.8;
  color: var(--chatsr-faint);
}

.status-list {
  gap: 0;
}

.status-row {
  padding: 7px 0;
  border-bottom: 1px solid var(--chatsr-line-soft);
  font-size: 12.5px;
}

.status-row:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.status-label {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.05em;
  color: var(--chatsr-muted);
  text-transform: uppercase;
}

.status-value {
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.status-value.mono {
  font-size: 12px;
  color: var(--chatsr-text);
}

.muted {
  color: var(--chatsr-faint);
}

.status-note {
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--chatsr-line);
  font-size: 12.5px;
  line-height: 1.75;
  color: var(--chatsr-faint);
}

@media (max-width: 1000px) {
  .llm-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
  }

  .side-stack {
    gap: 14px;
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
  }

  .card-head {
    flex-wrap: wrap;
  }

  .preset-row {
    align-items: flex-start;
    flex-direction: column;
    gap: 7px;
  }

  .form-actions {
    justify-content: flex-start;
  }

  .profile-actions {
    justify-content: flex-start;
  }
}
/* ── Model runtime workspace ───────────────────────────────────────────── */
.page-heading {
  flex: 1 1 auto;
  min-width: 0;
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
  gap: 6px;
  height: 28px;
  padding: 0 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  background: var(--chatsr-surface);
  font-size: 12.5px;
  color: var(--chatsr-muted);
  white-space: nowrap;
}

.runtime-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--chatsr-faint);
}

.runtime-dot.ok {
  background: var(--chatsr-success);
}

.head-btn :deep(.n-button__content) {
  gap: 6px;
}

.llm-form :deep(.n-form-item) {
  margin-bottom: 12px;
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  column-gap: 14px;
}

.form-span-2 {
  grid-column: 1 / -1;
}

.llm-form :deep(.n-form-item-label) {
  padding-bottom: 5px;
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  font-weight: 500;
  color: var(--chatsr-muted);
}

.field-label {
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  font-weight: 500;
  letter-spacing: 0;
  color: var(--chatsr-muted);
  text-transform: none;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 16px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.head-hint {
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 12.5px;
  line-height: 1.45;
  color: var(--chatsr-faint);
  white-space: normal;
}

.profile-item--active {
  border-color: rgba(17, 24, 39, 0.16);
  background: var(--chatsr-accent-wash);
}

.profile-item--editing {
  box-shadow: inset 0 0 0 1px var(--chatsr-accent);
}

.profile-actions {
  border-top-color: var(--chatsr-line-soft);
}

.status-row {
  border-bottom-color: var(--chatsr-line-soft);
}

.status-label {
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  font-weight: 500;
  letter-spacing: 0;
  color: var(--chatsr-muted);
  text-transform: none;
}

.status-note {
  border-top-color: var(--chatsr-line-soft);
}

@media (max-width: 1000px) {
  .side-stack {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-items: start;
    height: auto;
  }

  .status-card {
    flex: none;
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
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

  .side-stack {
    grid-template-columns: minmax(0, 1fr);
  }
}

</style>
