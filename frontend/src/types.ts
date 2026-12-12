import type { ComparisonResult } from "./api/agents";

export interface SessionItem {
  id: string;
  title: string;
  updated_at: number;
  message_count: number;
}

export interface ChatImage {
  url: string;
  caption: string;
  page: number | null;
  doc_title?: string;
}

export interface ChatSourceBbox {
  page: number;
  l: number;
  t: number;
  r: number;
  b: number;
  coord_origin?: string;
}

export interface ChatSource {
  index: number;
  source: string;
  doc_hash?: string;
  doc_title: string;
  section_title: string;
  page: number | null;
  element_type?: string;
  text: string;
  bboxes?: ChatSourceBbox[];
  ref_indexes?: number[];
}

export interface ChatAttachmentInfo {
  id: string;
  filename: string;
  ext: string;
  type_label: string;
  char_count: number;
  page_count: number;
  created_at: number;
  preview: string;
}

export interface ChatMessageAttachment {
  filename: string;
  type_label: string;
  char_count: number;
}

export interface TrajectoryStep {
  kind: string;
  label: string;
  detail?: string;
  status?: "ok" | "warn" | "error";
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  pending?: boolean;
  error?: boolean;
  /** 等待首字期间的阶段说明（精读进度），有内容后清空。 */
  status?: string;
  images?: ChatImage[];
  sources?: ChatSource[];
  followups?: string[];
  comparison?: ComparisonResult;
  trajectory?: TrajectoryStep[];
  mode_id?: string;
  skill_id?: string;
  attachment?: ChatMessageAttachment;
}

export interface SessionScopeMemory {
  selected_doc_paths: string[];
  doc_titles: string[];
  tags: string[];
  year_from: number | null;
  year_to: number | null;
  favorite_only: boolean;
}

export interface SessionMemory {
  schema: string;
  topic: string;
  scope: SessionScopeMemory;
  answered_points: { question: string; summary: string; citations: string[] }[];
  open_questions: { question: string; reason: string }[];
  updated_at: number;
}

export interface SessionPayload {
  messages: ChatMessage[];
  memory?: SessionMemory;
}

export interface CorpusFile {
  name: string;
  path: string;
  size_bytes: number;
  updated_at: number;
}

export interface CorpusBootstrapStatus {
  state: "idle" | "running" | "done" | "error";
  total_files: number;
  processed_files: number;
  current_file: string;
  failed_files: number;
  error: string;
}

export interface HealthResponse {
  ok: boolean;
  checks: {
    model_loaded: boolean;
    corpus_service_ok: boolean;
    session_store_ok: boolean;
  };
  details: {
    chunk_count?: number | string;
    corpus_bootstrap?: CorpusBootstrapStatus;
  };
}

export interface EmbeddingStatus {
  corpus_file_count: number;
  embedding_exists: boolean;
  persisted_index_exists: boolean;
  in_memory_chunk_count: number;
}

export interface KbTag {
  tag: string;
  count: number;
}

export interface KbOverview {
  papers: number;
  sections: number;
  elements: number;
  indexed_documents: number;
  pending_documents: number;
  missing_documents: number;
  local_files: number;
  storage: { chroma_size_bytes: number; corpus_size_bytes: number };
  models: { embedding: string; rerank: string };
  tags: KbTag[];
  tag_count: number;
}
