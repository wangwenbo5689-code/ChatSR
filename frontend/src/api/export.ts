import { downloadTextFile } from "../lib/clipboard";
import { reportUnauthorized } from "./http";

export type ExportFormat = "md" | "docx";

function triggerBlobDownload(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function sanitizeBaseName(raw: string, fallback = "chatsr-export"): string {
  const cleaned = raw
    .replace(/[\\/:*?"<>|\r\n\t]+/g, "_")
    .trim()
    .replace(/^[._]+|[._]+$/g, "");
  return (cleaned || fallback).slice(0, 80);
}

export async function exportDocumentFile(
  markdown: string,
  format: ExportFormat,
  options?: { title?: string; filename?: string },
): Promise<void> {
  const title = (options?.title || "").trim();
  const baseName = sanitizeBaseName(options?.filename || title || "chatsr-export");

  if (format === "md") {
    let content = markdown.trim();
    if (title && !content.startsWith("# ")) {
      content = content ? `# ${title}\n\n${content}` : `# ${title}`;
    }
    downloadTextFile(`${baseName}.md`, `${content}\n`, "text/markdown;charset=utf-8");
    return;
  }

  const response = await fetch("/api/export/document", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      markdown,
      format: "docx",
      title,
      filename: baseName,
    }),
  });
  if (!response.ok) {
    reportUnauthorized(response.status, "/api/export/document");
    const text = await response.text().catch(() => "");
    throw new Error(text || `导出 Word 失败 (${response.status})`);
  }
  const blob = await response.blob();
  triggerBlobDownload(`${baseName}.docx`, blob);
}

export async function exportSessionFile(
  sessionId: string,
  format: ExportFormat,
  title?: string,
): Promise<void> {
  const baseName = sanitizeBaseName(title || "chatsr-session", "chatsr-session");
  const response = await fetch(
    `/api/sessions/${encodeURIComponent(sessionId)}/export?format=${format}`,
  );
  if (!response.ok) {
    reportUnauthorized(response.status, `/api/sessions/${sessionId}/export`);
    const text = await response.text().catch(() => "");
    throw new Error(text || `导出会话失败 (${response.status})`);
  }
  const blob = await response.blob();
  triggerBlobDownload(`${baseName}.${format}`, blob);
}
