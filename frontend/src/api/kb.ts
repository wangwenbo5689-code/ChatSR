import type { KbOverview } from "../types";
import { download, getJson, sendJson } from "./http";

export interface KbDocument {
  doc_id: string;
  title: string;
  file_name: string;
  status: "indexed" | "pending" | "file_missing";
  indexed: boolean;
  file_exists: boolean;
  authors: string;
  year: number | null;
  venue: string;
  tags: string[];
  note: string;
  favorite: boolean;
  section_count: number;
  chunk_count: number;
  page_count: number | null;
  size_bytes: number | null;
  updated_at: number | null;
  metadata_updated_at: number | null;
  has_abstract: boolean;
  abstract?: string;
  file_path?: string | null;
  sections?: KbSection[];
}

export interface KbSection {
  section_id: string;
  section_title: string;
  section_hierarchy: string;
  section_number: string;
  start_page: number | null;
  end_page: number | null;
  chunk_count: number;
  is_noise_section: boolean;
}

export interface KbListQuery {
  keyword?: string;
  tag?: string;
  status?: string;
  sort?: string;
  page?: number;
  page_size?: number;
  favorite?: boolean;
}

export interface KbIndexHealthCounts {
  pending: number;
  broken: number;
  hash_changed: number;
  missing_source: number;
  orphan_vectors: number;
  orphan_registry: number;
  renamed_copies: number;
  duplicate_files: number;
}

export interface KbIndexReport {
  ok: boolean;
  checked: { papers: number; local_files: number };
  counts: KbIndexHealthCounts;
  report: Record<string, unknown>;
  updated_at: number;
}

export interface KbRepairResult {
  ok: boolean;
  dry_run: boolean;
  before?: Record<string, number>;
  after?: Record<string, number>;
  indexed_pending?: number;
  reindexed?: number;
  removed_orphan_vector_docs?: number;
  report?: KbIndexReport;
  actions?: { action: string; status: string; detail?: string }[];
}

export interface KbDedupeResult {
  ok: boolean;
  enriched_documents: number;
  filled_fields: Record<string, number>;
  tags_generated: number;
  tag_generation?: {
    requested: number;
    generated: number;
    error?: string | null;
  };
  duplicate_groups: number;
  duplicates_removed: number;
  metadata_merged: number;
  conflicts: { doc_id: string; title?: string; reason: string }[];
  groups: {
    title?: string;
    canonical_doc_id: string;
    members: string[];
    removed: string[];
    kept: string[];
  }[];
  before_total: number;
  after_total: number;
}

export interface KbDeleteResult {
  ok: boolean;
  doc_id: string;
  file_name?: string;
  deleted_vectors: Record<string, number>;
  deleted_file: boolean;
  removed_metadata: boolean;
}

export interface KbBatchDeleteResult {
  ok: boolean;
  deleted_count: number;
  deleted_file_count: number;
  deleted_ids: string[];
  failed: { doc_id: string; detail: string }[];
}

export function fetchOverview() {
  return getJson<KbOverview>("/api/kb/overview");
}

export function fetchTags() {
  return getJson<{ tags: { tag: string; count: number }[] }>("/api/kb/tags");
}

export async function fetchDocuments(query: KbListQuery) {
  const params = new URLSearchParams();
  params.set("keyword", query.keyword ?? "");
  params.set("tag", query.tag ?? "");
  params.set("status", query.status ?? "");
  params.set("sort", query.sort ?? "updated_desc");
  params.set("page", String(query.page ?? 1));
  params.set("page_size", String(query.page_size ?? 20));
  if (query.favorite) params.set("favorite", "true");
  return getJson<{ total: number; page: number; page_size: number; items: KbDocument[] }>(
    `/api/kb/documents?${params.toString()}`,
  );
}

export async function fetchDocument(docId: string) {
  const data = await getJson<{ document: KbDocument }>(`/api/kb/documents/${docId}`);
  return data.document;
}

export async function updateDocument(docId: string, patch: Record<string, unknown>) {
  return sendJson(`/api/kb/documents/${docId}`, "PATCH", patch);
}

export async function deleteDocument(docId: string, deleteFile: boolean) {
  return sendJson<KbDeleteResult>(
    `/api/kb/documents/${docId}?delete_file=${deleteFile ? "true" : "false"}`,
    "DELETE",
  );
}

export async function batchDeleteDocuments(docIds: string[], deleteFile: boolean) {
  return sendJson<KbBatchDeleteResult>("/api/kb/documents/batch-delete", "POST", {
    doc_ids: docIds,
    delete_file: deleteFile,
  });
}

export async function reindexDocument(docId: string) {
  return sendJson<{ ok?: boolean; doc_id?: string; mode?: string }>(
    `/api/kb/documents/${docId}/reindex`,
    "POST",
  );
}

export async function indexPending() {
  return sendJson<{ ok: boolean; indexed?: number }>("/api/kb/index-pending", "POST");
}

export function fetchIndexReport() {
  return getJson<KbIndexReport>("/api/kb/index-report");
}

export function repairIndex(dryRun = false) {
  return sendJson<KbRepairResult>(
    `/api/kb/repair-index?dry_run=${dryRun ? "true" : "false"}`,
    "POST",
  );
}

export function dedupeEnrich(deleteDuplicates = true) {
  return sendJson<KbDedupeResult>(
    `/api/kb/dedupe-enrich?delete_duplicates=${deleteDuplicates ? "true" : "false"}`,
    "POST",
  );
}

export async function exportKb(format: "csv" | "json") {
  const blob = await download(`/api/kb/export?format=${format}`);
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `chatsr-literature.${format}`;
  link.click();
  URL.revokeObjectURL(url);
}

export function fetchBibtex(docHashes?: string[]) {
  const query = docHashes?.length
    ? `?doc_hashes=${encodeURIComponent(docHashes.join(","))}`
    : "";
  return getJson<{ bibtex: string; count: number }>(`/api/kb/bibtex${query}`);
}

export interface OnlinePaperItem {
  id: string;
  title: string;
  authors: string;
  year: number | null;
  venue: string;
  abstract: string;
  doi: string;
  arxiv_id: string;
  url: string;
  pdf_url: string;
  citation_count: number | null;
  source: "arxiv" | "openalex" | "crossref" | string;
}

export interface OnlineSearchResponse {
  query: string;
  total: number;
  sources_used: string[];
  items: OnlinePaperItem[];
}

export function searchOnlinePapers(params: {
  q: string;
  sources?: string[];
  limit?: number;
  yearFrom?: number | null;
}) {
  const sp = new URLSearchParams();
  sp.set("q", params.q.trim());
  if (params.sources?.length) sp.set("sources", params.sources.join(","));
  if (params.limit) sp.set("limit", String(params.limit));
  if (params.yearFrom) sp.set("year_from", String(params.yearFrom));
  return getJson<OnlineSearchResponse>(`/api/online/search?${sp.toString()}`);
}

export function importOnlinePaper(payload: { pdf_url: string; title: string }) {
  return sendJson<{ ok: boolean; filename: string; job_id: string }>(
    "/api/online/import",
    "POST",
    payload,
  );
}
