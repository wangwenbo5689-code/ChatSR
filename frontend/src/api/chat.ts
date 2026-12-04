/**
 * 流式问答客户端：/api/chat/stream 返回 text/event-stream，
 * 帧格式为 `data: {json}\n\n`，事件类型 progress / start / delta / done / error。
 */
import type { ChatAttachmentInfo, ChatImage, ChatSource } from "../types";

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
  attachmentId?: string | null;
}

export interface StreamHandlers {
  onStart?: (event: { query_id: string; intent: string }) => void;
  /** 精读等长任务在首字前推送的阶段说明，如“正在精读 3.4 Simplified training objective”。 */
  onProgress?: (text: string) => void;
  onDelta: (text: string) => void;
  onDone: (event: {
    abstained?: boolean;
    abstain_reason?: string;
    intent?: string;
    images?: ChatImage[];
    sources?: ChatSource[];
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
  if (request.attachmentId) form.append("attachment_id", request.attachmentId);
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
  await fetch(`/api/chat/attachments/${encodeURIComponent(attachmentId)}`, {
    method: "DELETE",
  });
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

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      dispatchFrame(buffer.slice(0, boundary), handlers);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) dispatchFrame(buffer, handlers);
}
