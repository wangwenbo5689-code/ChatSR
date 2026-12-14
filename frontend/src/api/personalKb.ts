import { getJson, reportUnauthorized, sendJson } from "./http";

export interface PersonalKbCategory {
  name: string;
  count: number;
}

export interface PersonalKbOverview {
  documents: number;
  chunks: number;
  vector_chunks: number;
  categories: PersonalKbCategory[];
  supported_exts: string[];
}

export interface PersonalKbChunk {
  chunk_id: string;
  chunk_index: number;
  heading_path: string;
  text: string;
  char_count: number;
}

export interface PersonalKbDocument {
  doc_id: string;
  title: string;
  category: string;
  tags: string[];
  source_type: "note" | "file";
  file_name: string;
  content?: string;
  preview?: string;
  chunk_count: number;
  char_count: number;
  created_at: number;
  updated_at: number;
  chunks?: PersonalKbChunk[];
}

export interface PersonalKbSearchHit {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  category: string;
  heading_path: string;
  chunk_index: number;
  text: string;
  score: number;
}

export function fetchPersonalOverview() {
  return getJson<PersonalKbOverview>("/api/personal-kb/overview");
}

export function fetchPersonalDocuments(params: {
  keyword?: string;
  category?: string;
  page?: number;
  page_size?: number;
} = {}) {
  const sp = new URLSearchParams();
  if (params.keyword) sp.set("keyword", params.keyword);
  if (params.category) sp.set("category", params.category);
  sp.set("page", String(params.page ?? 1));
  sp.set("page_size", String(params.page_size ?? 100));
  return getJson<{ total: number; page: number; page_size: number; items: PersonalKbDocument[] }>(
    `/api/personal-kb/documents?${sp.toString()}`,
  );
}

export async function fetchPersonalDocument(docId: string) {
  const res = await getJson<{ document: PersonalKbDocument }>(
    `/api/personal-kb/documents/${encodeURIComponent(docId)}`,
  );
  return res.document;
}

export function createPersonalNote(payload: {
  title: string;
  content: string;
  category: string;
  tags: string[];
}) {
  return sendJson<{ ok: boolean; document: PersonalKbDocument }>(
    "/api/personal-kb/notes",
    "POST",
    payload,
  );
}

export async function uploadPersonalFiles(files: File[], category = "个人资料", tags = "") {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("category", category);
  form.append("tags_json", tags);
  const resp = await fetch("/api/personal-kb/upload", { method: "POST", body: form });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    reportUnauthorized(resp.status, "/api/personal-kb/upload");
    throw new Error(typeof data?.detail === "string" ? data.detail : `上传失败（HTTP ${resp.status}）`);
  }
  return data as { ok: boolean; created: PersonalKbDocument[]; errors: string[] };
}

export function updatePersonalDocument(
  docId: string,
  payload: { title?: string; content?: string; category?: string; tags?: string[] },
) {
  return sendJson<{ ok: boolean; document: PersonalKbDocument }>(
    `/api/personal-kb/documents/${encodeURIComponent(docId)}`,
    "PATCH",
    payload,
  );
}

export function deletePersonalDocument(docId: string) {
  return sendJson<{ ok: boolean; deleted: boolean }>(
    `/api/personal-kb/documents/${encodeURIComponent(docId)}`,
    "DELETE",
  );
}

export function reindexPersonalDocument(docId: string) {
  return sendJson<{ ok: boolean; document: PersonalKbDocument }>(
    `/api/personal-kb/documents/${encodeURIComponent(docId)}/reindex`,
    "POST",
  );
}

export function searchPersonalKb(query: string, topK = 6, category = "") {
  return sendJson<{ hits: PersonalKbSearchHit[] }>("/api/personal-kb/search", "POST", {
    query,
    top_k: topK,
    category,
  });
}
