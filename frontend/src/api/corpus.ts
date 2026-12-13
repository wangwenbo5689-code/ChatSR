import type { CorpusFile, EmbeddingStatus, HealthResponse } from "../types";
import { getJson, sendForm } from "./http";

export function fetchHealth() {
  return getJson<HealthResponse>("/api/health");
}

export function fetchEmbeddingStatus() {
  return getJson<EmbeddingStatus>("/api/embeddings/status");
}

export async function fetchCorpusFiles() {
  const data = await getJson<{ count: number; files: CorpusFile[] }>("/api/corpus/files");
  return data.files;
}

export interface AsyncUploadJob {
  ok: boolean;
  job_id: string;
  status: "running" | "done" | "error";
  total: number;
  processed: number;
  current_file: string;
  added: number;
  skipped: number;
  failed: { filename: string; detail: string }[];
  error: string;
}

export async function uploadFiles(files: File[]) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));
  return sendForm<{
    ok?: boolean;
    added?: number;
    skipped?: number;
    message?: string;
    detail?: string;
  }>("/api/upload", form);
}

export async function uploadFilesAsync(files: File[]) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));
  return sendForm<{ ok: boolean; job_id: string; total: number }>("/api/upload/async", form);
}

export function fetchUploadJob(jobId: string) {
  return getJson<AsyncUploadJob>(`/api/upload/jobs/${encodeURIComponent(jobId)}`);
}
