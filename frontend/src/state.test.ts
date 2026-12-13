import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAllComposerDrafts, composerDrafts } from "./lib/drafts";
import {
  currentPageFromHash,
  formatBytes,
  isCurrentSessionEmpty,
  isNewChatDisabled,
  navigate,
  scopeTags,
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
    for (const page of ["chat", "settings", "llm", "kb", "personal_kb"] as const) {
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

  it("detects empty current session and disables duplicate new-chat creation", () => {
    expect(isCurrentSessionEmpty()).toBe(false);
    expect(isNewChatDisabled()).toBe(false);

    ui.currentSessionId = "s-1";
    expect(isCurrentSessionEmpty()).toBe(true);
    expect(isNewChatDisabled()).toBe(true);

    composerDrafts["s-1"] = "   \n  ";
    expect(isCurrentSessionEmpty()).toBe(true);
    expect(isNewChatDisabled()).toBe(true);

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
  });
});
