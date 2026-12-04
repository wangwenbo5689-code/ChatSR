/**
 * 科研 Agent 接口：单篇精读与多文献对比。
 * 两个 Agent 都只读当前 Chroma 章节/元素索引，返回的全部是抽取式证据，前端只做呈现。
 */
import { getJson, sendJson } from "./http";

export interface AgentAspect {
  key: string;
  label: string;
}

export interface AgentEvidence {
  text: string;
  matched_terms: string[];
  section_id: string;
  section_title: string;
  section_number: string;
  page_start: number | null;
  page_end: number | null;
  citation: string;
  kind?: string;
}

export interface ReadingNote extends AgentEvidence {
  category: string;
  evidence_id?: string;
}

export interface ReadingSummary {
  text: string;
  citations: string[];
}

export interface ReadingSectionOutline {
  section_id: string;
  section_title: string;
  section_hierarchy: string;
  section_number: string;
  role: string;
  page_start: number | null;
  page_end: number | null;
  chunk_count: number;
  table_count: number;
  image_count: number;
  is_noise_section: boolean;
}

export interface ReadingTraceStep {
  action: string;
  category?: string;
  section_id?: string;
  section_title?: string;
  page_start?: number | null;
  page_end?: number | null;
  snippets?: number;
  sections?: number;
  tables?: number;
  images?: number;
  [key: string]: unknown;
}

export interface ReadingTable {
  element_id: string;
  section_id: string;
  section_title: string;
  page: number | null;
  text: string;
}

export interface ReadingImage {
  url: string;
  caption: string;
  page: number | null;
  section_id?: string;
  section_title?: string;
}

export interface ReadingResult {
  agent: "reading";
  doc_hash: string;
  title: string;
  year: number | null;
  focus: string;
  focus_category: string;
  outline: {
    doc_hash: string;
    title: string;
    year: number | null;
    sections: ReadingSectionOutline[];
    counts: { sections: number; tables: number; images: number; noise_sections: number };
  };
  notes: Record<string, ReadingNote[]>;
  /** 大模型对每个模块的归纳，键为 contributions / method / experiments / limitations */
  summaries?: Record<string, ReadingSummary>;
  /** ok = 归纳已生成；disabled = 未调用模型；failed / empty = 回退到原文清单 */
  summary_status?: "ok" | "disabled" | "failed" | "empty";
  key_terms: string[];
  note_markdown: string;
  trace: ReadingTraceStep[];
  coverage: Record<string, number>;
  coverage_ratio: number;
  evidence_count: number;
  missing_notes: string[];
  citations: string[];
  status: "complete" | "partial" | "insufficient";
  sections_read: string[];
  budget: { max_sections: number; sections_read: number; remaining: number };
  tables: ReadingTable[];
  images: ReadingImage[];
}

export interface ComparisonEvidence extends AgentEvidence {
  kind?: string;
}

export interface ComparisonCell {
  doc_hash: string;
  status: "supported" | "not_reported" | "conflict";
  summary: string;
  evidence: ComparisonEvidence[];
  evidence_count: number;
  polarity?: string | null;
  citations: string[];
  confidence: number;
}

export interface ComparisonRow {
  aspect: string;
  label: string;
  status: "supported" | "partial" | "insufficient" | "conflict";
  supported_docs: number;
  conflict: { aspect?: string; label?: string; positive?: string[]; negative?: string[] } | null;
  cells: ComparisonCell[];
}

export interface ComparisonDocument {
  doc_hash: string;
  title: string;
  year: number | null;
  section_count: number;
  element_count: number;
}

export interface ComparisonResult {
  agent: "comparison";
  question: string;
  question_focus_aspects: string[];
  documents: ComparisonDocument[];
  aspects: string[];
  rows: ComparisonRow[];
  coverage: { supported: number; not_reported: number; conflict: number };
  coverage_ratio: number;
  evidence_count: number;
  supported_aspects: string[];
  missing_cells: { aspect: string; doc_hash: string; title: string }[];
  conflict_cells: { aspect: string; doc_hash: string; title: string }[];
  conflict_aspects: (ComparisonRow["conflict"] & { aspect?: string; label?: string })[];
  synthesis_markdown: string;
  status: "complete" | "partial" | "insufficient";
}

export interface ReadingPayload {
  doc_id: string;
  focus?: string;
  max_sections?: number;
  max_chars_per_section?: number;
}

export interface ComparisonPayload {
  doc_ids: string[];
  aspects?: string[];
  question?: string;
  max_chars_per_section?: number;
}

export async function fetchAgentAspects(): Promise<AgentAspect[]> {
  const data = await getJson<{ aspects: AgentAspect[] }>("/api/agents/aspects");
  return data.aspects;
}

export function runReadingAgent(payload: ReadingPayload) {
  return sendJson<ReadingResult>("/api/agents/reading", "POST", payload);
}

export function runComparisonAgent(payload: ComparisonPayload) {
  return sendJson<ComparisonResult>("/api/agents/comparison", "POST", payload);
}
