import { describe, expect, it, vi } from "vitest";
import { buildChatForm, dispatchFrame, streamChat, type StreamHandlers } from "./chat";

function recorder() {
  const calls: Array<[string, unknown]> = [];
  const handlers: StreamHandlers = {
    onStart: (event) => calls.push(["start", event]),
    onProgress: (text) => calls.push(["progress", text]),
    onComparison: (matrix) => calls.push(["comparison", matrix]),
    onUiAction: (event) => calls.push(["ui_action", event]),
    onDelta: (text) => calls.push(["delta", text]),
    onDone: (event) => calls.push(["done", event]),
    onError: (text) => calls.push(["error", text]),
  };
  return { calls, handlers };
}

describe("dispatchFrame", () => {
  it("routes progress frames so long-running reading steps reach the UI", () => {
    const { calls, handlers } = recorder();
    dispatchFrame('data: {"type":"progress","content":"正在精读 3.4"}', handlers);
    expect(calls).toEqual([["progress", "正在精读 3.4"]]);
  });

  it("routes start / delta / done / error in payload order", () => {
    const { calls, handlers } = recorder();
    dispatchFrame('data: {"type":"start","query_id":"q1","intent":"reading"}', handlers);
    dispatchFrame('data: {"type":"delta","content":"### 方法与机制"}', handlers);
    dispatchFrame('data: {"type":"done","sources":[{"index":1}]}', handlers);
    dispatchFrame('data: {"type":"error"}', handlers);
    expect(calls.map(([kind]) => kind)).toEqual(["start", "delta", "done", "error"]);
    expect(calls[3]).toEqual(["error", "问答失败"]);
  });

  it("routes ui_action frames to open paper tabs in real time", () => {
    const { calls, handlers } = recorder();
    dispatchFrame(
      'data: {"type":"ui_action","action":"open_paper","payload":{"doc_hash":"abc","doc_title":"ReAct","page":4}}',
      handlers,
    );
    expect(calls).toEqual([
      [
        "ui_action",
        {
          action: "open_paper",
          payload: { doc_hash: "abc", doc_title: "ReAct", page: 4 },
        },
      ],
    ]);
  });

  it("ignores frames that are not JSON data lines", () => {
    const { calls, handlers } = recorder();
    dispatchFrame(": keep-alive", handlers);
    dispatchFrame("data: not-json", handlers);
    dispatchFrame("", handlers);
    expect(calls).toEqual([]);
  });

  it("routes comparison frames to onComparison handler", () => {
    const { calls, handlers } = recorder();
    dispatchFrame(
      'data: {"type":"comparison","data":{"agent":"comparison","documents":[],"rows":[]}}',
      handlers,
    );
    expect(calls).toEqual([
      ["comparison", { agent: "comparison", documents: [], rows: [] }],
    ]);
  });

  it("progress handler is optional", () => {
    const handlers: StreamHandlers = { onDelta: () => {}, onDone: () => {}, onError: () => {} };
    expect(() =>
      dispatchFrame('data: {"type":"progress","content":"x"}', handlers),
    ).not.toThrow();
  });
});

describe("buildChatForm", () => {
  it("serializes the request the way the FastAPI form expects", () => {
    const form = buildChatForm({
      message: "精读一下",
      sessionId: "s1",
      maxLength: 512,
      contextLen: 2048,
      temperature: 0.2,
      selectedDocPaths: ["E:\\papers\\a.pdf"],
      scopeTags: ["扩散模型"],
      yearFrom: 2020,
      yearTo: null,
      favoriteOnly: false,
      kbRetrievalEnabled: true,
      attachmentId: null,
    });
    expect(form.get("message")).toBe("精读一下");
    expect(form.get("selected_doc_paths_json")).toBe(JSON.stringify(["E:\\papers\\a.pdf"]));
    expect(form.get("scope_tags_json")).toBe(JSON.stringify(["扩散模型"]));
    expect(form.get("scope_year_from")).toBe("2020");
    expect(form.has("scope_year_to")).toBe(false);
    expect(form.has("attachment_id")).toBe(false);
    expect(form.get("kb_retrieval_enabled")).toBe("true");
  });

  it("serializes compareMode and comparisonAspects when explicitly triggered", () => {
    const form = buildChatForm({
      message: "横向对比",
      sessionId: "s2",
      maxLength: 512,
      contextLen: 2048,
      temperature: 0.2,
      selectedDocPaths: ["a.pdf", "b.pdf"],
      scopeTags: [],
      yearFrom: null,
      yearTo: null,
      favoriteOnly: false,
      kbRetrievalEnabled: true,
      compareMode: true,
      comparisonAspects: ["method", "result"],
      modelProfileId: "profile-claude",
      modelName: "deepseek-flash",
      thinkingEnabled: true,
      reasoningEffort: "high",
    });
    expect(form.get("compare_mode")).toBe("true");
    expect(form.get("comparison_aspects_json")).toBe(JSON.stringify(["method", "result"]));
    expect(form.get("model_profile_id")).toBe("profile-claude");
    expect(form.get("model_name")).toBe("deepseek-flash");
    expect(form.get("thinking_enabled")).toBe("true");
    expect(form.get("reasoning_effort")).toBe("high");
  });
});

describe("streamChat", () => {
  it("parses SSE frames delimited by CRLF as well as LF", async () => {
    const encoder = new TextEncoder();
    const chunks = [
      'data: {"type":"delta","content":"Hello"}\r\n\r\n',
      'data: {"type":"done","sources":[]}\r\n\r\n',
    ];
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    });
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(body, { status: 200 }));

    const { calls, handlers } = recorder();
    try {
      await streamChat(
        {
          message: "hi",
          sessionId: "s1",
          maxLength: 512,
          contextLen: 2048,
          temperature: 0.2,
          selectedDocPaths: [],
          scopeTags: [],
          yearFrom: null,
          yearTo: null,
          favoriteOnly: false,
          kbRetrievalEnabled: true,
          attachmentId: null,
        },
        handlers,
        new AbortController().signal,
      );
    } finally {
      fetchSpy.mockRestore();
    }

    expect(calls).toEqual([
      ["delta", "Hello"],
      ["done", { type: "done", sources: [] }],
    ]);
  });
});
