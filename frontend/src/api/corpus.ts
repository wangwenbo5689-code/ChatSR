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
