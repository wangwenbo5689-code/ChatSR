/**
 * 流式问答客户端：/api/chat/stream 返回 text/event-stream，
 * 帧格式为 `data: {json}\n\n`，事件类型 progress / start / delta / done / error。
 */
import type { ComparisonResult } from "./agents";
import { reportUnauthorized } from "./http";
import type {
  ChatAttachmentInfo,
  ChatImage,
  ChatSource,
  ScopeSuggestion,
  TrajectoryStep,
  UiActionEvent,
} from "../types";

export interface ChatRequest {
  message: string;
  sessionId: string;
  maxLength: number;
  contextLen: number;
  temperature: number;
  selectedDocPaths: string[];
  scopeTags: string[];
  yearFrom: number | null;
  yearTo: number | null;
  favoriteOnly: boolean;
  kbRetrievalEnabled: boolean;
  deepMode?: boolean;
  compareMode?: boolean;
  comparisonAspects?: string[];
  attachmentId?: string | null;
  skillId?: string | null;
  kbSource?: "literature" | "personal" | "both";
  modelProfileId?: string | null;
  modelName?: string | null;
  thinkingEnabled?: boolean | null;
  reasoningEffort?: "low" | "medium" | "high" | null;
  webSearchEnabled?: boolean;
}

export interface StreamHandlers {
  onStart?: (event: { query_id: string; intent: string; mode_id?: string; skill_id?: string }) => void;
  /** 精读/对比等长任务在首字前推送的阶段说明。 */
  onProgress?: (text: string) => void;
  /** 多文献对比 Agent 秒出的六维证据矩阵。 */
  onComparison?: (matrix: ComparisonResult) => void;
  /** 对比意图但未勾选足够文献时，后端自动匹配的候选范围（等待用户确认）。 */
  onScopeConfirm?: (suggestion: ScopeSuggestion) => void;
  /** 后端 Agent 下发的实时界面动作（如打开右侧 PDF 预览标签页）。 */
  onUiAction?: (event: UiActionEvent) => void;
  onDelta: (text: string) => void;
  onDone: (event: {
    abstained?: boolean;
    abstain_reason?: string;
    intent?: string;
    mode_id?: string;
    skill_id?: string;
    images?: ChatImage[];
    sources?: ChatSource[];
    followups?: string[];
    comparison?: ComparisonResult;
    trajectory?: TrajectoryStep[];
  }) => void;
  onError: (message: string) => void;
}

export function buildChatForm(request: ChatRequest): FormData {
  const form = new FormData();
  form.append("message", request.message);
  form.append("session_id", request.sessionId);
  form.append("max_length", String(request.maxLength));
  form.append("context_len", String(request.contextLen));
  form.append("temperature", String(request.temperature));
  form.append("selected_doc_paths_json", JSON.stringify(request.selectedDocPaths));
  form.append("scope_tags_json", JSON.stringify(request.scopeTags));
  if (request.yearFrom !== null) form.append("scope_year_from", String(request.yearFrom));
  if (request.yearTo !== null) form.append("scope_year_to", String(request.yearTo));
  form.append("scope_favorite_only", request.favoriteOnly ? "true" : "false");
  form.append("kb_retrieval_enabled", request.kbRetrievalEnabled ? "true" : "false");
  form.append("deep_mode", request.deepMode ? "true" : "false");
  if (request.compareMode) form.append("compare_mode", "true");
  if (request.comparisonAspects?.length) {
    form.append("comparison_aspects_json", JSON.stringify(request.comparisonAspects));
  }
  if (request.attachmentId) form.append("attachment_id", request.attachmentId);
  if (request.skillId) form.append("skill_id", request.skillId);
  if (request.kbSource) form.append("kb_source", request.kbSource);
  if (request.modelProfileId) form.append("model_profile_id", request.modelProfileId);
  if (request.modelName) form.append("model_name", request.modelName);
  if (typeof request.thinkingEnabled === "boolean") {
    form.append("thinking_enabled", request.thinkingEnabled ? "true" : "false");
  }
  if (request.reasoningEffort) form.append("reasoning_effort", request.reasoningEffort);
  if (request.webSearchEnabled) form.append("web_search_enabled", "true");
  return form;
}

export async function uploadChatAttachment(file: File): Promise<ChatAttachmentInfo> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch("/api/chat/attachments", {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    reportUnauthorized(response.status, "/api/chat/attachments");
    let detail = `附件上传失败（HTTP ${response.status}）`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* 非 JSON 错误体 */
    }
    throw new Error(detail);
  }
  return (await response.json()) as ChatAttachmentInfo;
}

export async function deleteChatAttachment(attachmentId: string): Promise<void> {
  const response = await fetch(
    `/api/chat/attachments/${encodeURIComponent(attachmentId)}`,
    { method: "DELETE" },
  );
  reportUnauthorized(response.status, "/api/chat/attachments");
}

/** 解析一帧 SSE（可含多行 data:），按事件类型分发给处理器；非 JSON 帧忽略。 */
export function dispatchFrame(frame: string, handlers: StreamHandlers) {
  const dataLines = frame
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trim());
  if (!dataLines.length) return;

  let payload: Record<string, any>;
  try {
    payload = JSON.parse(dataLines.join("\n"));
  } catch {
    return;
  }

  if (payload.type === "delta") {
    handlers.onDelta(String(payload.content ?? ""));
  } else if (payload.type === "progress") {
    handlers.onProgress?.(String(payload.content ?? ""));
  } else if (payload.type === "comparison" && payload.data) {
    handlers.onComparison?.(payload.data as ComparisonResult);
  } else if (payload.type === "scope_confirm" && payload.data) {
    handlers.onScopeConfirm?.(payload.data as ScopeSuggestion);
  } else if (payload.type === "ui_action") {
    handlers.onUiAction?.({
      action: String(payload.action ?? ""),
      payload: (payload.payload as UiActionEvent["payload"]) || {},
    });
  } else if (payload.type === "start") {
    handlers.onStart?.(payload as any);
  } else if (payload.type === "done") {
    handlers.onDone(payload as any);
  } else if (payload.type === "error") {
    handlers.onError(String(payload.message ?? "问答失败"));
  }
}

export async function streamChat(
  request: ChatRequest,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    body: buildChatForm(request),
    signal,
  });

  if (!response.ok) {
    reportUnauthorized(response.status, "/api/chat/stream");
    let detail = `请求失败（HTTP ${response.status}）`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* 非 JSON 错误体 */
    }
    handlers.onError(detail);
    return;
  }
  if (!response.body) {
    handlers.onError("浏览器不支持流式响应");
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let match = /\r?\n\r?\n/.exec(buffer);
    while (match !== null) {
      dispatchFrame(buffer.slice(0, match.index), handlers);
      buffer = buffer.slice(match.index + match[0].length);
      match = /\r?\n\r?\n/.exec(buffer);
    }
  }
  if (buffer.trim()) dispatchFrame(buffer, handlers);
}
