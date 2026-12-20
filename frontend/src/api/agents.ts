/**
 * 科研 Agent 接口：单篇精读与多文献对比。
 * 两个 Agent 都只读当前 Chroma 章节/元素索引，返回的全部是抽取式证据，前端只做呈现。
 */
import { getJson, reportUnauthorized, sendJson } from "./http";
import type { ChatSourceBbox } from "../types";

export interface AgentAspect {
  key: string;
  label: string;
}

export interface AgentEvidence {
  doc_hash?: string;
  text: string;
  matched_terms: string[];
  section_id: string;
  section_title: string;
  section_number: string;
  page_start: number | null;
  page_end: number | null;
  citation: string;
  kind?: string;
  bboxes?: ChatSourceBbox[];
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
  synthesis_mode?: "agentic" | "llm" | "extractive";
  cached?: boolean;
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
  use_cache?: boolean;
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

export interface ComparisonStreamHandlers {
  onMatrix?: (result: ComparisonResult) => void;
  onDelta?: (content: string) => void;
  onDone?: (payload: {
    synthesis_mode: "agentic" | "llm" | "extractive";
    synthesis_markdown: string;
    cached?: boolean;
  }) => void;
  onError?: (message: string) => void;
}

export async function streamComparisonAgent(
  payload: ComparisonPayload,
  handlers: ComparisonStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/agents/comparison/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok || !response.body) {
    reportUnauthorized(response.status, "/api/agents/comparison/stream");
    let detail = `对比请求失败 (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* 非 JSON 错误体忽略 */
    }
    throw new Error(detail);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (rawBlock: string) => {
    const dataLines = rawBlock
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim());
    if (!dataLines.length) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    } catch {
      return;
    }
    const type = parsed.type;
    if (type === "matrix" && parsed.data) {
      handlers.onMatrix?.(parsed.data as ComparisonResult);
    } else if (type === "delta" && typeof parsed.content === "string") {
      handlers.onDelta?.(parsed.content);
    } else if (type === "done") {
      const mode = parsed.synthesis_mode as "agentic" | "llm" | "extractive";
      handlers.onDone?.({
        synthesis_mode: mode === "agentic" || mode === "llm" ? mode : "extractive",
        synthesis_markdown: String(parsed.synthesis_markdown || ""),
        cached: Boolean(parsed.cached),
      });
    } else if (type === "error") {
      handlers.onError?.(String(parsed.message || "流式综合失败"));
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    let idx = buffer.indexOf("\n\n");
    while (idx !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      dispatchBlock(block);
      idx = buffer.indexOf("\n\n");
    }
  }
  buffer += decoder.decode().replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}
