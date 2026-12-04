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

export function fetchSystemConfig() {
  return getJson<SystemConfig>("/api/system/config");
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
