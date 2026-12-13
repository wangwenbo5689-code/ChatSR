import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../lib/clipboard", () => ({
  downloadTextFile: vi.fn(),
}));

import { downloadTextFile } from "../lib/clipboard";
import { exportDocumentFile, exportSessionFile } from "./export";

describe("export API client", () => {
  const anchorClick = vi.fn();
  const createdAnchor = { href: "", download: "", click: anchorClick };

  beforeEach(() => {
    anchorClick.mockReset();
    createdAnchor.href = "";
    createdAnchor.download = "";
    vi.mocked(downloadTextFile).mockReset();
    vi.stubGlobal("document", {
      createElement: vi.fn(() => createdAnchor),
    });
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-url");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("exports markdown locally with title prepended", async () => {
    await exportDocumentFile("正文内容", "md", { title: "测试标题", filename: "report:1" });
    expect(downloadTextFile).toHaveBeenCalledWith(
      "report_1.md",
      "# 测试标题\n\n正文内容\n",
      "text/markdown;charset=utf-8",
    );
  });

  it("posts to /api/export/document for docx and triggers download", async () => {
    const fakeBlob = new Blob(["docx-bytes"]);
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(fakeBlob),
    });
    vi.stubGlobal("fetch", fetchMock);

    await exportDocumentFile("## 正文", "docx", { title: "实验报告" });

    expect(fetchMock).toHaveBeenCalledWith("/api/export/document", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        markdown: "## 正文",
        format: "docx",
        title: "实验报告",
        filename: "实验报告",
      }),
    });
    expect(createdAnchor.download).toBe("实验报告.docx");
    expect(anchorClick).toHaveBeenCalledOnce();
  });

  it("throws when docx export endpoint fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 500,
        text: () => Promise.resolve("转换失败"),
      }),
    );

    await expect(exportDocumentFile("hello", "docx")).rejects.toThrow("转换失败");
  });

  it("fetches /api/sessions/{id}/export for session export", async () => {
    const fakeBlob = new Blob(["session-docx"]);
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(fakeBlob),
    });
    vi.stubGlobal("fetch", fetchMock);

    await exportSessionFile("sess/1", "docx", "论文精读");

    expect(fetchMock).toHaveBeenCalledWith("/api/sessions/sess%2F1/export?format=docx");
    expect(createdAnchor.download).toBe("论文精读.docx");
    expect(anchorClick).toHaveBeenCalledOnce();
  });
});
