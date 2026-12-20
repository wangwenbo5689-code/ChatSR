import type {
  ChatImage,
  ChatMessage,
  ChatSource,
  SessionItem,
  SessionMemory,
  SessionPayload,
  SessionScopeMemory,
} from "../types";
import { getJson, sendForm, sendJson } from "./http";

export type SessionArchiveFilter = "false" | "true" | "all";

export interface SessionListResponse {
  sessions: SessionItem[];
  archived_count: number;
}

export async function fetchSessions(
  archived: SessionArchiveFilter = "false",
): Promise<SessionListResponse> {
  const data = await getJson<{ sessions?: SessionItem[]; archived_count?: number }>(
    `/api/sessions?archived=${archived}`,
  );
  return {
    sessions: data.sessions ?? [],
    archived_count: Number(data.archived_count ?? 0),
  };
}

export async function listSessions(
  archived: SessionArchiveFilter = "false",
): Promise<SessionItem[]> {
  const data = await fetchSessions(archived);
  return data.sessions;
}

export async function createSession(): Promise<string> {
  const data = await sendJson<{ id: string }>("/api/sessions", "POST");
  return data.id;
}

export async function loadSession(sessionId: string): Promise<SessionPayload> {
  const data = await getJson<{
    messages?: {
      role: string;
      content: string;
      sources?: ChatSource[];
      images?: ChatImage[];
    }[];
    memory?: SessionMemory;
  }>(`/api/sessions/${sessionId}`);
  return {
    messages: (data.messages ?? []).map((item) => ({
      role: item.role === "user" ? "user" : "assistant",
      content: item.content,
      sources: item.sources ?? [],
      images: item.images ?? [],
    })),
    memory: data.memory,
  };
}

export async function loadSessionMessages(sessionId: string): Promise<ChatMessage[]> {
  const payload = await loadSession(sessionId);
  return payload.messages;
}

export async function saveSessionScope(
  sessionId: string,
  scope: SessionScopeMemory,
): Promise<void> {
  const form = new FormData();
  form.append("selected_doc_paths_json", JSON.stringify(scope.selected_doc_paths ?? []));
  form.append("scope_tags_json", JSON.stringify(scope.tags ?? []));
  if (scope.year_from !== null) form.append("scope_year_from", String(scope.year_from));
  if (scope.year_to !== null) form.append("scope_year_to", String(scope.year_to));
  form.append("scope_favorite_only", scope.favorite_only ? "true" : "false");
  await sendForm(`/api/sessions/${sessionId}/scope`, form, "PATCH");
}

export async function renameSession(sessionId: string, title: string): Promise<void> {
  const form = new FormData();
  form.append("title", title);
  await sendForm(`/api/sessions/${sessionId}`, form, "PATCH");
}

export async function deleteSession(sessionId: string): Promise<void> {
  await sendJson(`/api/sessions/${sessionId}`, "DELETE");
}

export async function deleteSessionTurn(
  sessionId: string,
  turnIndex: number,
): Promise<SessionPayload> {
  const data = await sendJson<{ session: SessionPayload }>(
    `/api/sessions/${sessionId}/turns/${turnIndex}`,
    "DELETE",
  );
  return data.session;
}

export async function clearAllSessions(): Promise<void> {
  await sendJson("/api/sessions", "DELETE");
}

export async function batchDeleteSessions(
  sessionIds: string[],
): Promise<{ deleted_count: number; deleted_ids: string[] }> {
  return await sendJson("/api/sessions/batch-delete", "POST", {
    session_ids: sessionIds,
  });
}

export async function archiveSession(sessionId: string, archived: boolean): Promise<void> {
  await sendJson(`/api/sessions/${sessionId}/archive`, "PATCH", { archived });
}

export async function batchArchiveSessions(
  sessionIds: string[],
  archived: boolean,
): Promise<{ updated_count: number; updated_ids: string[] }> {
  return await sendJson("/api/sessions/batch-archive", "POST", {
    session_ids: sessionIds,
    archived,
  });
}
