import { getJson, sendJson } from "./http";

export interface GenerationLimits {
  max_length_min: number;
  max_length_max: number;
  max_length_default: number;
  context_len_min: number;
  context_len_max: number;
  context_len_default: number;
  temperature_min: number;
  temperature_max: number;
  temperature_default: number;
}

export interface SystemConfig {
  generation_limits: GenerationLimits;
  retrieval_strategy: Record<string, unknown>;
}

export interface LlmProfile {
  id: string;
  name: string;
  gen_model_type: string;
  gen_model_name: string;
  api_protocol: string;
  api_base_url: string;
  api_timeout: number;
  api_version: string;
  ollama_host: string;
  api_key_masked: string;
  has_api_key: boolean;
  is_active: boolean;
}

export interface LlmSettings {
  gen_model_type: string;
  gen_model_name: string;
  api_protocol: string;
  api_base_url: string;
  api_timeout: number;
  api_version: string;
  ollama_host: string;
  api_key_masked: string;
  has_api_key: boolean;
  api_key_env_override: boolean;
  environment_overrides: string[];
  model_loaded: boolean;
  settings_persisted: boolean;
  settings_updated_at: number | null;
  profiles: LlmProfile[];
  active_profile_id: string | null;
  profile_count: number;
}

export interface LlmSettingsUpdate {
  gen_model_type: string;
  gen_model_name: string;
  api_protocol: string;
  api_base_url: string;
  api_key?: string | null;
  api_timeout: number;
  api_version: string;
  profile_id?: string | null;
  profile_name?: string | null;
  apply?: boolean;
}

export interface LlmSettingsResult extends LlmSettings {
  applied: boolean;
  saved_profile_id: string | null;
  message: string;
}

export interface LlmConnectionResult {
  ok: boolean;
  latency_ms: number;
  message: string;
}

export interface AdapterPresetModel {
  id: string;
  label: string;
  supports_thinking?: boolean;
  supports_reasoning_effort?: boolean;
}

export interface LlmAdapterInfo {
  id: string;
  label: string;
  description: string;
  protocols: string[];
  preset_models?: AdapterPresetModel[];
}

export interface AvailableLlmModel {
  id: string;
  name: string;
  gen_model_type: string;
  gen_model_name: string;
  api_protocol: string;
  adapter_id: string;
  adapter_label: string;
  preset_models?: AdapterPresetModel[];
  is_active: boolean;
}

export interface AvailableLlmCatalog {
  active_profile_id: string | null;
  active_model_name: string;
  adapters: LlmAdapterInfo[];
  models: AvailableLlmModel[];
}

export function fetchSystemConfig() {
  return getJson<SystemConfig>("/api/system/config");
}

export function fetchAvailableLlmModels() {
  return getJson<AvailableLlmCatalog>("/api/system/llm/models");
}

export function fetchLlmSettings() {
  return getJson<LlmSettings>("/api/system/llm");
}

export function updateLlmSettings(payload: LlmSettingsUpdate) {
  return sendJson<LlmSettingsResult>("/api/system/llm", "PATCH", payload);
}

export function applyLlmProfile(profileId: string) {
  return sendJson<LlmSettingsResult>(
    `/api/system/llm/profiles/${encodeURIComponent(profileId)}/apply`,
    "POST",
  );
}

export function deleteLlmProfile(profileId: string) {
  return sendJson<LlmSettingsResult>(
    `/api/system/llm/profiles/${encodeURIComponent(profileId)}`,
    "DELETE",
  );
}

export function testLlmSettings(payload: LlmSettingsUpdate) {
  return sendJson<LlmConnectionResult>("/api/system/llm/test", "POST", payload);
}

export interface EmbeddingProfile {
  id: string;
  name: string;
  embedding_provider: string;
  embedding_model_name: string;
  embedding_api_base_url: string;
  embedding_api_timeout: number;
  embedding_batch_size: number;
  api_key_masked: string;
  has_api_key: boolean;
  is_active: boolean;
}

export interface EmbeddingSettings {
  embedding_provider: string;
  embedding_model_name: string;
  embedding_api_base_url: string;
  embedding_api_timeout: number;
  embedding_batch_size: number;
  api_key_masked: string;
  has_api_key: boolean;
  environment_overrides: string[];
  model_loaded: boolean;
  settings_persisted: boolean;
  settings_updated_at: number | null;
  profiles: EmbeddingProfile[];
  active_profile_id: string | null;
  profile_count: number;
  index_fingerprint: {
    provider?: string;
    model?: string;
    dimension?: number;
  } | null;
  mismatch: {
    stored_model?: string;
    current_model?: string;
    stored_dimension?: number;
  } | null;
}

export interface EmbeddingSettingsUpdate {
  embedding_provider: string;
  embedding_model_name: string;
  embedding_api_base_url: string;
  embedding_api_key?: string | null;
  embedding_api_timeout: number;
  embedding_batch_size: number;
  profile_id?: string | null;
  profile_name?: string | null;
  apply?: boolean;
}

export interface EmbeddingSettingsResult extends EmbeddingSettings {
  applied: boolean;
  saved_profile_id: string | null;
  message: string;
}

export interface EmbeddingConnectionResult extends LlmConnectionResult {
  dimension: number;
}

export interface RerankProfile {
  id: string;
  name: string;
  rerank_provider: string;
  rerank_api_model: string;
  rerank_model_name: string;
  rerank_api_base_url: string;
  rerank_api_timeout: number;
  api_key_masked: string;
  has_api_key: boolean;
  is_active: boolean;
}

export interface RerankSettings {
  rerank_provider: string;
  rerank_api_model: string;
  rerank_model_name: string;
  rerank_api_base_url: string;
  rerank_api_timeout: number;
  api_key_masked: string;
  has_api_key: boolean;
  environment_overrides: string[];
  model_loaded: boolean;
  settings_persisted: boolean;
  settings_updated_at: number | null;
  profiles: RerankProfile[];
  active_profile_id: string | null;
  profile_count: number;
}

export interface RerankSettingsUpdate {
  rerank_provider: string;
  rerank_api_model: string;
  rerank_model_name: string;
  rerank_api_base_url: string;
  rerank_api_key?: string | null;
  rerank_api_timeout: number;
  profile_id?: string | null;
  profile_name?: string | null;
  apply?: boolean;
}

export interface RerankSettingsResult extends RerankSettings {
  applied: boolean;
  saved_profile_id: string | null;
  message: string;
}

export function fetchEmbeddingSettings() {
  return getJson<EmbeddingSettings>("/api/system/embedding");
}

export function updateEmbeddingSettings(payload: EmbeddingSettingsUpdate) {
  return sendJson<EmbeddingSettingsResult>("/api/system/embedding", "PATCH", payload);
}

export function applyEmbeddingProfile(profileId: string) {
  return sendJson<EmbeddingSettingsResult>(
    `/api/system/embedding/profiles/${encodeURIComponent(profileId)}/apply`,
    "POST",
  );
}

export function deleteEmbeddingProfile(profileId: string) {
  return sendJson<EmbeddingSettingsResult>(
    `/api/system/embedding/profiles/${encodeURIComponent(profileId)}`,
    "DELETE",
  );
}

export function testEmbeddingSettings(payload: EmbeddingSettingsUpdate) {
  return sendJson<EmbeddingConnectionResult>("/api/system/embedding/test", "POST", payload);
}

export function fetchRerankSettings() {
  return getJson<RerankSettings>("/api/system/rerank");
}

export function updateRerankSettings(payload: RerankSettingsUpdate) {
  return sendJson<RerankSettingsResult>("/api/system/rerank", "PATCH", payload);
}

export function applyRerankProfile(profileId: string) {
  return sendJson<RerankSettingsResult>(
    `/api/system/rerank/profiles/${encodeURIComponent(profileId)}/apply`,
    "POST",
  );
}

export function deleteRerankProfile(profileId: string) {
  return sendJson<RerankSettingsResult>(
    `/api/system/rerank/profiles/${encodeURIComponent(profileId)}`,
    "DELETE",
  );
}

export function testRerankSettings(payload: RerankSettingsUpdate) {
  return sendJson<LlmConnectionResult>("/api/system/rerank/test", "POST", payload);
}

export interface AcademicSkill {
  id: string;
  name: string;
  short_label: string;
  description: string;
  recommended_modes: string[];
  temperature_hint: number | null;
  enabled?: boolean;
  is_builtin?: boolean;
  prompt?: string;
}

export interface SkillUpsertPayload {
  id: string;
  name: string;
  short_label: string;
  description: string;
  recommended_modes: string[];
  temperature_hint: number | null;
  prompt: string;
  enabled: boolean;
}

export function fetchSkills(options?: { includePrompt?: boolean; includeDisabled?: boolean }) {
  const params = new URLSearchParams();
  if (options?.includePrompt) params.set("include_prompt", "true");
  if (options?.includeDisabled) params.set("include_disabled", "true");
  const query = params.toString();
  return getJson<{ skills: AcademicSkill[] }>(query ? `/api/skills?${query}` : "/api/skills");
}

export function createSkill(payload: SkillUpsertPayload) {
  return sendJson<{ skill: AcademicSkill; skills: AcademicSkill[] }>("/api/skills", "POST", payload);
}

export function updateSkill(skillId: string, payload: SkillUpsertPayload) {
  return sendJson<{ skill: AcademicSkill; skills: AcademicSkill[] }>(
    `/api/skills/${encodeURIComponent(skillId)}`,
    "PUT",
    payload,
  );
}

export function toggleSkill(skillId: string, enabled: boolean) {
  return sendJson<{ skill: AcademicSkill; skills: AcademicSkill[] }>(
    `/api/skills/${encodeURIComponent(skillId)}/toggle`,
    "PATCH",
    { enabled },
  );
}

export function deleteSkill(skillId: string) {
  return sendJson<{ deleted: boolean; skills: AcademicSkill[] }>(
    `/api/skills/${encodeURIComponent(skillId)}`,
    "DELETE",
  );
}

export function reloadSkills() {
  return sendJson<{ skills: AcademicSkill[] }>("/api/skills/reload", "POST");
}

export interface McpServerInfo {
  name: string;
  transport: string;
  endpoint: string;
  stdio_bridge: string;
  tools: string[];
}

export function fetchMcpInfo() {
  return getJson<McpServerInfo>("/mcp/info");
}
