import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAllComposerDrafts, composerDrafts } from "./lib/drafts";
import {
  closeAllPreviewTabs,
  closePreviewTab,
  currentPageFromHash,
  findReusableNewSession,
  formatBytes,
  isCurrentSessionEmpty,
  isNewChatDisabled,
  navigate,
  openPreviewTab,
  scopeTags,
  setPreviewPaneWidth,
  ui,
} from "./state";

describe("state router & helpers", () => {
  const mockWindow = { location: { hash: "" } };

  beforeEach(() => {
    mockWindow.location.hash = "";
    vi.stubGlobal("window", mockWindow);
    ui.page = "chat";
    ui.currentSessionId = "";
    ui.messages = [];
    ui.hasAttachment = false;
    ui.streaming = false;
    clearAllComposerDrafts();
  });

  afterEach(() => {
    clearAllComposerDrafts();
    vi.unstubAllGlobals();
  });

  it("resolves all registered page hashes including personal_kb", () => {
    for (const page of ["chat", "settings", "llm", "kb", "personal_kb", "members"] as const) {
      mockWindow.location.hash = `#/${page}`;
      expect(currentPageFromHash()).toBe(page);
    }
  });

  it("falls back to chat for unknown hashes", () => {
    mockWindow.location.hash = "#/nonexistent";
    expect(currentPageFromHash()).toBe("chat");
  });

  it("updates ui.page and window.location.hash on navigate", () => {
    ui.mobileSidebarOpen = true;
    navigate("personal_kb");
    expect(ui.page).toBe("personal_kb");
    expect(mockWindow.location.hash).toBe("#/personal_kb");
    expect(ui.mobileSidebarOpen).toBe(false);
  });

  it("splits scopeTags across Chinese and English separators", () => {
    ui.scopeTagsText = "RAG, 检索，Agent、LLM 综述";
    expect(scopeTags()).toEqual(["RAG", "检索", "Agent", "LLM", "综述"]);
  });

  it("formats byte sizes cleanly", () => {
    expect(formatBytes(null)).toBe("—");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(15 * 1024 * 1024)).toBe("15 MB");
  });

  it("detects empty current session and keeps new-chat clickable unless streaming", () => {
    expect(isCurrentSessionEmpty()).toBe(false);
    expect(isNewChatDisabled()).toBe(false);

    ui.currentSessionId = "s-1";
    expect(isCurrentSessionEmpty()).toBe(true);
    expect(isNewChatDisabled()).toBe(false);

    composerDrafts["s-1"] = "   \n  ";
    expect(isCurrentSessionEmpty()).toBe(true);
    expect(isNewChatDisabled()).toBe(false);

    composerDrafts["s-1"] = "hello";
    expect(isCurrentSessionEmpty()).toBe(false);
    expect(isNewChatDisabled()).toBe(false);

    composerDrafts["s-1"] = "";
    ui.hasAttachment = true;
    expect(isCurrentSessionEmpty()).toBe(false);
    expect(isNewChatDisabled()).toBe(false);

    ui.hasAttachment = false;
    ui.messages = [{ role: "user", content: "hi" }];
    expect(isCurrentSessionEmpty()).toBe(false);
    expect(isNewChatDisabled()).toBe(false);

    ui.messages = [];
    ui.page = "kb";
    expect(isCurrentSessionEmpty()).toBe(true);
    expect(isNewChatDisabled()).toBe(false);

    ui.streaming = true;
    expect(isNewChatDisabled()).toBe(true);
  });

  it("manages multi-tab preview pane open, dedup, switch, and close", () => {
    closeAllPreviewTabs();
    expect(ui.previewPane.open).toBe(false);
    expect(ui.previewPane.tabs).toHaveLength(0);

    openPreviewTab({ docHash: "h1", title: "Paper One", page: 2 });
    openPreviewTab({ docHash: "h2", title: "Paper Two", page: 5 });
    expect(ui.previewPane.open).toBe(true);
    expect(ui.previewPane.tabs).toHaveLength(2);
    expect(ui.previewPane.activeDocHash).toBe("h2");

    openPreviewTab({ docHash: "h1", title: "Paper One", page: 7 });
    expect(ui.previewPane.tabs).toHaveLength(2);
    expect(ui.previewPane.activeDocHash).toBe("h1");
    expect(ui.previewPane.tabs[0].page).toBe(7);

    setPreviewPaneWidth(640);
    expect(ui.previewPane.width).toBe(640);

    closePreviewTab("h1");
    expect(ui.previewPane.tabs).toHaveLength(1);
    expect(ui.previewPane.activeDocHash).toBe("h2");
    expect(ui.previewPane.open).toBe(true);

    closePreviewTab("h2");
    expect(ui.previewPane.tabs).toHaveLength(0);
    expect(ui.previewPane.open).toBe(false);
  });

  it("finds an existing active empty session to reuse instead of creating duplicates", () => {
    ui.sessions = [
      { id: "s-archived", title: "新对话", updated_at: 300, message_count: 0, archived: true },
      { id: "s-used", title: "论文提问", updated_at: 200, message_count: 2 },
    ];
    expect(findReusableNewSession()).toBeNull();

    ui.sessions.push({ id: "s-empty", title: "新对话", updated_at: 100, message_count: 0 });
    expect(findReusableNewSession()?.id).toBe("s-empty");
  });
});
