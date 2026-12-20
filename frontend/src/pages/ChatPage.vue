<script setup lang="ts">
import { NDrawer, useDialog, useMessage } from "naive-ui";
import { computed, nextTick, onActivated, onBeforeUnmount, onMounted, reactive, ref, watch } from "vue";

defineOptions({ name: "ChatPage" });
import {
  AdjustmentsHorizontalIcon,
  ArrowUpIcon,
  ArrowsRightLeftIcon,
  Bars3Icon,
  BookOpenIcon,
  ChatBubbleLeftRightIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CpuChipIcon,
  DocumentTextIcon,
  GlobeAltIcon,
  PaperClipIcon,
  PlusIcon,
  SparklesIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import ChatBubble from "../components/ChatBubble.vue";
import DocumentPreviewPane from "../components/chat/DocumentPreviewPane.vue";
import InfoTip from "../components/InfoTip.vue";
import SourceEvidenceDrawer from "../components/chat/SourceEvidenceDrawer.vue";
import TurnNavigator from "../components/chat/TurnNavigator.vue";
import type { TurnNavItem } from "../components/chat/TurnNavigator.vue";
import { refreshSessions } from "../bootstrap";
import { deleteChatAttachment, streamChat, uploadChatAttachment } from "../api/chat";
import { createSession, deleteSessionTurn } from "../api/sessions";
import { composerDrafts, persistComposerDrafts } from "../lib/drafts";
import {
  applySessionMemory,
  isAdmin,
  navigate,
  openPreviewTab,
  persistSettings,
  scopeTags,
  setPreviewPaneWidth,
  setReasoningEffort,
  setSelectedLlmProfileId,
  setSelectedModelName,
  setThinkingEnabled,
  ui,
} from "../state";
import type {
  ChatAttachmentInfo,
  ChatMessage,
  ChatSource,
} from "../types";

const messageApi = useMessage();
const dialog = useDialog();

const draft = ref("");
const textareaRef = ref<HTMLTextAreaElement | null>(null);
const composerWrapRef = ref<HTMLElement | null>(null);
const toolsMenuOpen = ref(false);
const modeMenuOpen = ref(false);
const modelMenuOpen = ref(false);
const isMultiline = ref(false);

const TEXTAREA_MAX_HEIGHT = 220;
const SINGLE_LINE_HEIGHT = 40;
const SINGLE_LINE_THRESHOLD = 52;
let heightRafId: number | null = null;

function measureTextareaHeight(el: HTMLTextAreaElement): number {
  const prevHeight = el.style.height || `${el.clientHeight || SINGLE_LINE_HEIGHT}px`;
  el.style.transition = "none";
  el.style.height = "0px";
  const measured = el.scrollHeight;
  el.style.height = prevHeight;
  void el.offsetHeight;
  el.style.transition = "";
  return measured;
}

function scheduleTextareaHeight(el: HTMLTextAreaElement, targetPx: number, overflowY: "auto" | "hidden") {
  if (heightRafId !== null) {
    window.cancelAnimationFrame(heightRafId);
  }
  heightRafId = window.requestAnimationFrame(() => {
    heightRafId = null;
    if (textareaRef.value !== el) return;
    el.style.height = `${targetPx}px`;
    el.style.overflowY = overflowY;
  });
}

function syncTextareaHeight() {
  const el = textareaRef.value;
  if (!el) return;
  const text = draft.value;
  if (!text) {
    isMultiline.value = false;
    el.style.height = `${SINGLE_LINE_HEIGHT}px`;
    el.style.overflowY = "hidden";
    return;
  }

  const measured = measureTextareaHeight(el);

  if (!isMultiline.value && (text.includes("\n") || measured > SINGLE_LINE_THRESHOLD)) {
    isMultiline.value = true;
    void nextTick(() => {
      const target = textareaRef.value;
      if (!target) return;
      const fullMeasured = measureTextareaHeight(target);
      const fullH = Math.min(fullMeasured, TEXTAREA_MAX_HEIGHT);
      scheduleTextareaHeight(target, fullH, fullMeasured > TEXTAREA_MAX_HEIGHT ? "auto" : "hidden");
    });
    return;
  }

  if (isMultiline.value && !text.includes("\n") && text.length < 20) {
    isMultiline.value = false;
    void nextTick(() => {
      const target = textareaRef.value;
      if (!target) return;
      scheduleTextareaHeight(target, SINGLE_LINE_HEIGHT, "hidden");
    });
    return;
  }

  const next = isMultiline.value ? Math.min(measured, TEXTAREA_MAX_HEIGHT) : SINGLE_LINE_HEIGHT;
  el.style.height = `${next}px`;
  el.style.overflowY = measured > TEXTAREA_MAX_HEIGHT ? "auto" : "hidden";
}

const draftKey = computed(() => ui.currentSessionId || "__new__");

watch(draft, (value) => {
  composerDrafts[draftKey.value] = value;
  persistComposerDrafts();
  void nextTick(syncTextareaHeight);
});

watch(
  () => ui.currentSessionId,
  (id, previous) => {
    draft.value = composerDrafts[id || "__new__"] ?? "";
    if (previous !== undefined && id !== previous) {
      clearAttachmentSilently();
      closeAllPopovers();
      scrollToBottom(true);
    }
    void nextTick(syncTextareaHeight);
  },
  { immediate: true },
);

const attachment = ref<ChatAttachmentInfo | null>(null);
watch(
  attachment,
  (val) => {
    ui.hasAttachment = Boolean(val);
  },
  { immediate: true },
);
const attachmentInput = ref<HTMLInputElement | null>(null);
const attachmentUploading = ref(false);
const attachmentClearing = ref(false);
const kbSource = ref<"literature" | "personal" | "both">("literature");
const kbSourceLabel = computed(() =>
  kbSource.value === "personal" ? "个人库" : kbSource.value === "both" ? "双库" : "",
);
function selectKbSource(next: "literature" | "personal" | "both") {
  kbSource.value = next;
  if (!ui.kbRetrievalEnabled) ui.kbRetrievalEnabled = true;
  modeMenuOpen.value = false;
}
const scrollEl = ref<HTMLElement | null>(null);
const activeTurnMsgIndex = ref(0);
let scrollSpyScheduled = false;

const chatTurns = computed<TurnNavItem[]>(() => {
  const list: TurnNavItem[] = [];
  let turnNo = 0;
  for (let i = 0; i < ui.messages.length; i += 1) {
    const msg = ui.messages[i];
    if (msg.role !== "user") continue;
    turnNo += 1;
    const cleaned = String(msg.content || "").replace(/\s+/g, " ").trim();
    list.push({
      turnNumber: turnNo,
      messageIndex: i,
      preview: cleaned || "（空提问）",
    });
  }
  return list;
});

const currentSessionTitle = computed(() => {
  const found = ui.sessions.find((s) => s.id === ui.currentSessionId);
  return found?.title || "当前对话";
});

function syncActiveTurnFromScroll() {
  const el = scrollEl.value;
  if (!el || !chatTurns.value.length) {
    activeTurnMsgIndex.value = 0;
    return;
  }
  if (el.scrollTop + el.clientHeight >= el.scrollHeight - 36) {
    activeTurnMsgIndex.value = chatTurns.value[chatTurns.value.length - 1].messageIndex;
    return;
  }
  const threshold = el.scrollTop + 140;
  let current = chatTurns.value[0].messageIndex;
  const nodes = el.querySelectorAll<HTMLElement>("[data-turn-msg]");
  nodes.forEach((node) => {
    const idx = Number(node.dataset.turnMsg);
    if (!Number.isNaN(idx) && node.offsetTop <= threshold) {
      current = idx;
    }
  });
  activeTurnMsgIndex.value = current;
}

function onChatScroll() {
  if (scrollSpyScheduled) return;
  scrollSpyScheduled = true;
  window.requestAnimationFrame(() => {
    scrollSpyScheduled = false;
    syncActiveTurnFromScroll();
  });
}

function jumpToTurn(messageIndex: number) {
  const el = scrollEl.value;
  if (!el) return;
  const target = el.querySelector<HTMLElement>(`[data-turn-msg="${messageIndex}"]`);
  if (!target) return;
  activeTurnMsgIndex.value = messageIndex;
  target.scrollIntoView({ behavior: "smooth", block: "start" });
}

watch(
  () => ui.messages.length,
  () => {
    void nextTick(syncActiveTurnFromScroll);
  },
);
const sourceDrawerVisible = ref(false);
const activeSource = ref<ChatSource | null>(null);
const viewportWidth = ref(typeof window === "undefined" ? 1440 : window.innerWidth);

const isMobileViewport = computed(() => viewportWidth.value <= 960);

function openSource(source: ChatSource) {
  if (source.doc_hash) {
    openPreviewTab({
      docHash: source.doc_hash,
      title: source.doc_title || "未命名文献",
      page: source.page ?? 1,
      bboxes: source.bboxes,
      sectionTitle: source.section_title,
      sourceText: source.text,
      viewMode: "pdf",
    });
    return;
  }
  activeSource.value = source;
  sourceDrawerVisible.value = true;
}

function startPreviewResize(event: PointerEvent) {
  if (isMobileViewport.value) return;
  event.preventDefault();
  const startX = event.clientX;
  const startWidth = ui.previewPane.width;
  const maxWidth = Math.min(920, Math.floor(viewportWidth.value * 0.65));

  const onMove = (moveEvent: PointerEvent) => {
    const delta = startX - moveEvent.clientX;
    const clamped = Math.max(380, Math.min(maxWidth, startWidth + delta));
    setPreviewPaneWidth(clamped);
  };
  const onUp = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
}

let controller: AbortController | null = null;
let scrollScheduled = false;

const scopeSummary = computed(() => {
  if (ui.selectedPaths.length > 0) return `已选 ${ui.selectedPaths.length} 篇`;
  return `全库 ${ui.status.corpusCount || ui.docs.length} 篇`;
});
const heroGreeting = computed(() => {
  const name = ui.auth.user?.display_name?.trim();
  return name ? `${name}，今天想研读哪篇论文？` : "你好，今天想研读哪篇论文？";
});

const activeModeLabel = computed(() => {
  if (attachment.value) return "附件问答";
  if (!ui.kbRetrievalEnabled) return "纯模型";
  return "智能研究";
});

const canQuickCompare = computed(
  () =>
    !attachment.value &&
    ui.kbRetrievalEnabled &&
    ui.selectedPaths.length >= 2 &&
    ui.selectedPaths.length <= 5,
);

const canSend = computed(
  () => draft.value.trim().length > 0 && !ui.streaming && !attachmentUploading.value,
);

const attachmentMeta = computed(() => {
  const item = attachment.value;
  if (!item) return "";
  const pages = item.page_count > 1 ? ` · ${item.page_count} 页` : "";
  return `${item.type_label} · ${item.char_count.toLocaleString("zh-CN")} 字符${pages}`;
});

const composerPlaceholder = computed(() =>
  attachment.value ? "针对上传的附件提问…" : "问问 ChatSR",
);

const activeLlmModel = computed(() => {
  if (!ui.llmModels.length) return null;
  return (
    ui.llmModels.find((item) => item.id === ui.selectedLlmProfileId) ??
    ui.llmModels.find((item) => item.is_active) ??
    ui.llmModels[0]
  );
});

const presetModelOptions = computed(() => {
  const active = activeLlmModel.value;
  if (!active) return [];
  const seen = new Set<string>();
  const list: {
    id: string;
    label: string;
    supports_thinking?: boolean;
    supports_reasoning_effort?: boolean;
  }[] = [];
  for (const preset of active.preset_models || []) {
    if (!preset?.id || seen.has(preset.id)) continue;
    seen.add(preset.id);
    list.push(preset);
  }
  if (active.gen_model_name && !seen.has(active.gen_model_name)) {
    list.unshift({
      id: active.gen_model_name,
      label: active.gen_model_name,
    });
  }
  return list;
});

const currentEffectiveModelName = computed(() => {
  if (ui.selectedModelName) return ui.selectedModelName;
  return activeLlmModel.value?.gen_model_name || activeLlmModel.value?.name || "";
});

const activePresetMeta = computed(() =>
  presetModelOptions.value.find((item) => item.id === currentEffectiveModelName.value) ?? null,
);

const supportsThinking = computed(() => {
  const adapterId = activeLlmModel.value?.adapter_id;
  if (activePresetMeta.value?.supports_thinking !== undefined) {
    return Boolean(activePresetMeta.value.supports_thinking);
  }
  return adapterId === "deepseek";
});

const supportsReasoningEffort = computed(() => {
  const adapterId = activeLlmModel.value?.adapter_id;
  if (activePresetMeta.value?.supports_reasoning_effort !== undefined) {
    return Boolean(activePresetMeta.value.supports_reasoning_effort);
  }
  const name = currentEffectiveModelName.value.toLowerCase();
  return (
    (adapterId === "deepseek" &&
      (name.includes("v4") ||
        name.includes("pro") ||
        name.includes("flash") ||
        name.includes("reasoner"))) ||
    name.startsWith("o1") ||
    name.startsWith("o3")
  );
});

const activeLlmLabel = computed(() => {
  const base = currentEffectiveModelName.value;
  if (!base) return "";
  if (supportsThinking.value && ui.thinkingEnabled) {
    const effortTag = supportsReasoningEffort.value
      ? { low: "低", medium: "中", high: "高" }[ui.reasoningEffort]
      : "思考";
    return `${base} · ${effortTag}`;
  }
  return base;
});

function closeAllPopovers() {
  toolsMenuOpen.value = false;
  modeMenuOpen.value = false;
  modelMenuOpen.value = false;
}

function toggleToolsMenu() {
  if (ui.streaming) return;
  modeMenuOpen.value = false;
  modelMenuOpen.value = false;
  toolsMenuOpen.value = !toolsMenuOpen.value;
}

function toggleModeMenu() {
  if (ui.streaming || attachment.value) return;
  toolsMenuOpen.value = false;
  modelMenuOpen.value = false;
  modeMenuOpen.value = !modeMenuOpen.value;
}

function toggleModelMenu() {
  if (ui.streaming) return;
  toolsMenuOpen.value = false;
  modeMenuOpen.value = false;
  modelMenuOpen.value = !modelMenuOpen.value;
}

function selectLlmModel(profileId: string) {
  setSelectedLlmProfileId(profileId);
  setSelectedModelName("");
}

function selectPresetModel(modelId: string) {
  setSelectedModelName(modelId);
}

function openLlmSettings() {
  closeAllPopovers();
  navigate("llm");
}

function openSkillsPage() {
  closeAllPopovers();
  navigate("skills");
}

function toggleWebSearch() {
  ui.webSearchEnabled = !ui.webSearchEnabled;
  if (ui.webSearchEnabled && !ui.kbRetrievalEnabled) {
    ui.kbRetrievalEnabled = true;
  }
}

const activeSkillLabel = computed(() => {
  if (!ui.activeSkillId) return "";
  const found = ui.skills.find((s) => s.id === ui.activeSkillId);
  return found?.short_label || found?.name || ui.activeSkillId;
});

function selectMode(mode: "kb" | "plain") {
  ui.kbRetrievalEnabled = mode === "kb";
  ui.deepMode = false;
  persistSettings();
  modeMenuOpen.value = false;
}

function pickAttachment() {
  if (ui.streaming || attachmentUploading.value) return;
  closeAllPopovers();
  attachmentInput.value?.click();
}

async function onAttachmentChange(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  attachmentUploading.value = true;
  try {
    const uploaded = await uploadChatAttachment(file);
    const previous = attachment.value;
    attachment.value = uploaded;
    if (previous?.id) {
      deleteChatAttachment(previous.id).catch(() => undefined);
    }
    messageApi.success(`已载入附件：${uploaded.filename}`);
  } catch (error) {
    messageApi.error((error as Error)?.message || "附件上传失败");
  } finally {
    attachmentUploading.value = false;
    input.value = "";
  }
}

async function removeAttachment() {
  const current = attachment.value;
  attachment.value = null;
  if (!current?.id) return;
  attachmentClearing.value = true;
  try {
    await deleteChatAttachment(current.id);
  } catch {
    /* 临时附件删除失败不阻塞对话 */
  } finally {
    attachmentClearing.value = false;
  }
}

function clearAttachmentSilently() {
  const current = attachment.value;
  attachment.value = null;
  if (current?.id) {
    deleteChatAttachment(current.id).catch(() => undefined);
  }
}

function scrollToBottom(force = false) {
  if (scrollScheduled) return;
  scrollScheduled = true;
  requestAnimationFrame(async () => {
    scrollScheduled = false;
    const el = scrollEl.value;
    if (!el) return;
    if (!force) {
      const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
      if (distanceFromBottom > 120) return;
    }
    await nextTick();
    el.scrollTop = ui.messages.length ? el.scrollHeight : 0;
  });
}

watch(
  () => ui.messages.length,
  (length) => {
    if (length) scrollToBottom(true);
    void nextTick(syncTextareaHeight);
  },
);

async function ensureSession(): Promise<string> {
  if (ui.currentSessionId) return ui.currentSessionId;
  const id = await createSession();
  ui.currentSessionId = id;
  await refreshSessions();
  return id;
}

async function openCurrentSettings() {
  if (ui.streaming) return;
  ui.mobileSidebarOpen = false;
  closeAllPopovers();
  const id = await ensureSession();
  ui.settingsSessionId = id;
  navigate("settings");
}

function handleViewportResize() {
  viewportWidth.value = window.innerWidth;
}

function handleGlobalPointerDown(event: PointerEvent) {
  if (!toolsMenuOpen.value && !modeMenuOpen.value) return;
  const target = event.target as Node | null;
  if (composerWrapRef.value && target && !composerWrapRef.value.contains(target)) {
    closeAllPopovers();
  }
}

function handleGlobalKeydown(event: KeyboardEvent) {
  if (event.key === "Escape" && (toolsMenuOpen.value || modeMenuOpen.value)) {
    closeAllPopovers();
  }
}

async function send(options?: {
  compareMode?: boolean;
  promptOverride?: string;
  reuseLast?: boolean;
}) {
  const compareMode = Boolean(options?.compareMode);
  const reuseLast = Boolean(options?.reuseLast);
  const text = (options?.promptOverride ?? draft.value).trim();
  if (!text || ui.streaming || attachmentUploading.value) return;
  closeAllPopovers();
  const currentAttachment = attachment.value;
  if (!options?.promptOverride) {
    draft.value = "";
  } else if (draft.value.trim() === text) {
    draft.value = "";
  }
  ui.streaming = true;

  try {
    await ensureSession();
  } catch {
    ui.streaming = false;
    messageApi.error("会话创建失败，请稍后重试");
    return;
  }

  let assistant: ChatMessage;
  if (reuseLast) {
    // 确认对比范围后重发：复用最后一条助手气泡，不重复用户消息
    const last = ui.messages[ui.messages.length - 1];
    if (last && last.role === "assistant") {
      last.pending = true;
      last.error = false;
      last.content = "";
      last.status = undefined;
      last.scopeSuggestion = undefined;
      last.sources = undefined;
      last.comparison = undefined;
      last.trajectory = undefined;
      last.followups = undefined;
      assistant = last;
    } else {
      assistant = reactive<ChatMessage>({ role: "assistant", content: "", pending: true });
      ui.messages.push(assistant);
    }
  } else {
    const userMessage: ChatMessage = { role: "user", content: text };
    if (currentAttachment) {
      userMessage.attachment = {
        filename: currentAttachment.filename,
        type_label: currentAttachment.type_label,
        char_count: currentAttachment.char_count,
      };
    }
    ui.messages.push(userMessage);
    assistant = reactive<ChatMessage>({ role: "assistant", content: "", pending: true });
    ui.messages.push(assistant);
  }
  scrollToBottom(true);

  controller = new AbortController();
  try {
    await streamChat(
      {
        message: text,
        sessionId: ui.currentSessionId,
        maxLength: ui.maxLength,
        contextLen: ui.contextLen,
        temperature: ui.temperature,
        selectedDocPaths: currentAttachment ? [] : ui.selectedPaths,
        scopeTags: currentAttachment ? [] : scopeTags(),
        yearFrom: currentAttachment ? null : ui.yearFrom,
        yearTo: currentAttachment ? null : ui.yearTo,
        favoriteOnly: currentAttachment ? false : ui.favoriteOnly,
        kbRetrievalEnabled: currentAttachment ? false : ui.kbRetrievalEnabled,
        deepMode: false,
        compareMode: currentAttachment || !ui.kbRetrievalEnabled ? false : compareMode,
        attachmentId: currentAttachment?.id ?? null,
        skillId: ui.activeSkillId || null,
        kbSource: kbSource.value,
        modelProfileId: ui.selectedLlmProfileId || null,
        modelName: currentEffectiveModelName.value || null,
        thinkingEnabled: supportsThinking.value ? ui.thinkingEnabled : null,
        reasoningEffort: supportsReasoningEffort.value ? ui.reasoningEffort : null,
        webSearchEnabled: currentAttachment ? false : ui.webSearchEnabled,
      },
      {
        onStart: (event) => {
          if (event.mode_id) {
            assistant.mode_id = event.mode_id;
          }
          if (event.skill_id) {
            assistant.skill_id = event.skill_id;
          }
        },
        onProgress: (text) => {
          assistant.status = text;
        },
        onUiAction: (event) => {
          if (event.action === "open_paper" && event.payload?.doc_hash) {
            openPreviewTab({
              docHash: String(event.payload.doc_hash),
              title: String(event.payload.doc_title || event.payload.doc_hash),
              page: event.payload.page ?? 1,
              sectionTitle: event.payload.section_title ? String(event.payload.section_title) : undefined,
              bboxes: event.payload.bboxes,
              viewMode: "pdf",
            });
          }
        },
        onComparison: (matrix) => {
          assistant.comparison = matrix;
          assistant.status = undefined;
          scrollToBottom();
        },
        onScopeConfirm: (suggestion) => {
          assistant.pending = false;
          assistant.status = undefined;
          assistant.scopeSuggestion = suggestion;
          scrollToBottom();
        },
        onDelta: (chunk) => {
          assistant.content += chunk;
          assistant.status = undefined;
          scrollToBottom();
        },
        onDone: (event) => {
          assistant.pending = false;
          assistant.status = undefined;
          if (event.mode_id) {
            assistant.mode_id = event.mode_id;
          }
          if (event.skill_id) {
            assistant.skill_id = event.skill_id;
          }
          if (event.comparison) {
            assistant.comparison = event.comparison;
          }
          if (event.trajectory?.length) {
            assistant.trajectory = event.trajectory;
          }
          if (event.images?.length) {
            assistant.images = event.images;
          }
          if (event.sources?.length) {
            assistant.sources = event.sources;
          }
          if (event.followups?.length) {
            assistant.followups = event.followups;
          }
          if (event.abstained) {
            assistant.content =
              assistant.content ||
              `未在文献范围内找到足够证据，已拒答。${event.abstain_reason ? `（${event.abstain_reason}）` : ""}`;
          }
        },
        onError: (text) => {
          assistant.pending = false;
          assistant.error = true;
          assistant.content = assistant.content || text;
        },
      },
      controller.signal,
    );
  } catch (error) {
    if ((error as Error)?.name === "AbortError") {
      assistant.pending = false;
      if (!assistant.content) assistant.content = "已停止生成。";
    } else {
      assistant.pending = false;
      assistant.error = true;
      const reason = (error as Error)?.message || "请求失败";
      assistant.content = assistant.content
        ? `${assistant.content}\n\n（连接中断：${reason}）`
        : reason;
    }
  } finally {
    if (assistant.pending) {
      assistant.pending = false;
      assistant.status = undefined;
    }
    ui.streaming = false;
    controller = null;
    scrollToBottom(false);
    refreshSessions();
  }
}

function onComposerKeydown(event: KeyboardEvent) {
  if (event.key !== "Enter" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) {
    return;
  }
  if (event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  void send();
}

function stop() {
  controller?.abort();
}

function triggerQuickComparison() {
  if (ui.streaming || ui.selectedPaths.length < 2 || ui.selectedPaths.length > 5) return;
  closeAllPopovers();
  const custom = draft.value.trim();
  const prompt =
    custom ||
    "请从研究问题、方法、数据、指标、结果与局限六个维度横向对比所选文献的核心差异与互补性。";
  void send({ compareMode: true, promptOverride: prompt });
}

/** 用户确认自动匹配的文献范围：写入勾选并立即按对比模式重发。 */
function confirmScope(message: ChatMessage) {
  const suggestion = message.scopeSuggestion;
  if (!suggestion || ui.streaming) return;
  const paths = suggestion.candidates.map((candidate) => candidate.path).filter(Boolean);
  if (paths.length < 2) return;
  ui.selectedPaths = paths;
  message.scopeSuggestion = undefined;
  void send({ compareMode: true, promptOverride: suggestion.question, reuseLast: true });
}

/** 用户取消自动匹配：保留提示，让用户手动勾选。 */
function cancelScope(message: ChatMessage) {
  message.scopeSuggestion = undefined;
  message.pending = false;
  message.content =
    "已取消自动勾选。你可以手动在文献库勾选需要对比的论文，或直接告诉我论文标题，我再帮你匹配。";
}

function askFollowup(text: string) {
  if (ui.streaming) return;
  for (const msg of ui.messages) {
    if (msg.followups) msg.followups = undefined;
  }
  draft.value = text;
  void send();
}

function handlePdfAskSelection(payload: { text: string; page: number; title?: string }) {
  const excerpt = payload.text.trim().slice(0, 360);
  if (!excerpt) return;
  const docTitle = payload.title || activeSource.value?.doc_title;
  const title = docTitle ? `《${docTitle}》` : "该论文";
  draft.value = `请结合${title}第 ${payload.page} 页中的这段原文，详细解释其含义与作用：\n“${excerpt}”`;
  if (!payload.title) {
    sourceDrawerVisible.value = false;
  }
  messageApi.info("已填入选中原文追问，可直接发送或补充问题");
}

async function regenerateTurn(messageIndex: number) {
  if (ui.streaming || !ui.currentSessionId) return;
  const turnIndex = Math.floor(messageIndex / 2);
  const question = ui.messages[turnIndex * 2];
  if (!question || question.role !== "user") return;
  const promptText = question.content;
  try {
    const payload = await deleteSessionTurn(ui.currentSessionId, turnIndex);
    ui.messages = payload.messages;
    applySessionMemory(payload.memory);
    await refreshSessions();
    draft.value = promptText;
    await send();
  } catch {
    messageApi.error("重新生成失败");
  }
}

function confirmDeleteTurn(messageIndex: number) {
  if (ui.streaming) {
    messageApi.warning("回答生成中，请先停止当前回答再删除对话");
    return;
  }
  const turnIndex = Math.floor(messageIndex / 2);
  const question = ui.messages[turnIndex * 2];
  if (!question || question.role !== "user") return;
  const preview =
    question.content.length > 40 ? `${question.content.slice(0, 40)}…` : question.content;
  dialog.warning({
    title: "删除这轮对话",
    content: `将删除问题「${preview}」及其回答，删除后不可恢复。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      if (!ui.currentSessionId) return;
      try {
        const payload = await deleteSessionTurn(ui.currentSessionId, turnIndex);
        ui.messages = payload.messages;
        applySessionMemory(payload.memory);
        await refreshSessions();
        messageApi.success("已删除该轮对话");
      } catch {
        messageApi.error("删除对话失败");
      }
    },
  });
}

onMounted(async () => {
  viewportWidth.value = window.innerWidth;
  window.addEventListener("resize", handleViewportResize);
  window.addEventListener("pointerdown", handleGlobalPointerDown);
  window.addEventListener("keydown", handleGlobalKeydown);
  await nextTick();
  syncTextareaHeight();
  scrollToBottom(true);
});

onActivated(() => {
  void nextTick(() => {
    syncTextareaHeight();
    scrollToBottom(true);
  });
});

onBeforeUnmount(() => {
  if (heightRafId !== null) {
    window.cancelAnimationFrame(heightRafId);
    heightRafId = null;
  }
  window.removeEventListener("resize", handleViewportResize);
  window.removeEventListener("pointerdown", handleGlobalPointerDown);
  window.removeEventListener("keydown", handleGlobalKeydown);
  controller?.abort();
  ui.streaming = false;
});
</script>

<template>
  <div class="chat-workspace">
    <div class="chat-canvas">
    <!-- 仅窄屏保留左上角呼出侧边栏的悬浮图标 -->
    <button
      v-if="isMobileViewport"
      type="button"
      class="mobile-menu-fab"
      aria-label="打开导航与会话"
      @click="ui.mobileSidebarOpen = true"
    >
      <Bars3Icon class="ow-icon ow-icon-md" aria-hidden="true" />
    </button>

    <!-- 右上角文献预览开关按钮 -->
    <button
      v-if="!ui.previewPane.open"
      type="button"
      class="preview-toggle-fab"
      title="打开文献预览工作区"
      aria-label="打开文献预览工作区"
      @click="ui.previewPane.open = true"
    >
      <BookOpenIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      <span>文献预览</span>
      <span v-if="ui.previewPane.tabs.length" class="preview-toggle-badge">
        {{ ui.previewPane.tabs.length }}
      </span>
    </button>

    <div class="chat-stage" :class="{ 'is-empty': !ui.messages.length }">
      <!-- 空态：居中极简问候语 + 白色小胶囊 -->
      <section v-if="!ui.messages.length" class="welcome-hero">
        <h2 class="hero-greeting">{{ heroGreeting }}</h2>
        <button
          type="button"
          class="hero-pill"
          title="配置检索范围"
          @click="openCurrentSettings"
        >
          已索引 {{ ui.status.corpusCount }} 篇文献 · {{ ui.status.chunkCount }} 个片段
        </button>
      </section>

      <!-- 有消息时：全高无顶栏舒朗阅读流 -->
      <div v-else ref="scrollEl" class="chat-scroll" @scroll="onChatScroll">
        <div class="chat-stream">
          <template
            v-for="(item, index) in ui.messages"
            :key="`${ui.currentSessionId || 'draft'}-${index}`"
          >
            <div :data-turn-msg="item.role === 'user' ? index : undefined">
              <ChatBubble
                :message="item"
                :can-delete="!ui.streaming"
                :can-regenerate="!ui.streaming && index === ui.messages.length - 1"
                @open-source="openSource"
                @delete-turn="confirmDeleteTurn(index)"
                @regenerate="regenerateTurn(index)"
                @ask-followup="askFollowup"
              />
            </div>
            <section v-if="item.scopeSuggestion" class="scope-confirm">
              <div class="scope-confirm-head">
                <span class="scope-confirm-title">已从文献库匹配到可对比文献</span>
              </div>
              <p class="scope-confirm-reason">{{ item.scopeSuggestion.reason }}</p>
              <ul class="scope-confirm-list">
                <li v-for="cand in item.scopeSuggestion.candidates" :key="cand.path">
                  <span class="scope-confirm-name">{{ cand.title || cand.file_name }}</span>
                  <span class="scope-confirm-meta">
                    {{ cand.year ? `${cand.year} · ` : "" }}匹配度
                    {{ Math.round(cand.confidence * 100) }}%
                  </span>
                </li>
              </ul>
              <div class="scope-confirm-actions">
                <button
                  class="scope-btn scope-btn-primary"
                  type="button"
                  @click="confirmScope(item)"
                >
                  确认并开始对比
                </button>
                <button class="scope-btn" type="button" @click="cancelScope(item)">取消</button>
              </div>
            </section>
          </template>
        </div>
      </div>

      <!-- 仿最新 Google Gemini 极简胶囊输入框（左侧 + 弹出悬浮菜单，输入增多时自动增高至上限） -->
      <footer
        ref="composerWrapRef"
        class="composer-wrap"
        :class="{
          'is-docked': ui.messages.length > 0,
          'is-hero': !ui.messages.length && !isMultiline && !attachment,
        }"
      >
        <input
          ref="attachmentInput"
          class="attachment-input"
          type="file"
          accept=".pdf,.docx,.md,.markdown,.txt"
          @change="onAttachmentChange"
        />

        <div class="composer-anchor">
          <!-- 左侧 + 弹出的悬浮工具菜单 -->
          <div v-if="toolsMenuOpen" class="gemini-popover tools-popover" role="menu">
            <button
              type="button"
              class="popover-item"
              role="menuitem"
              :disabled="attachmentUploading"
              @click="pickAttachment"
            >
              <PaperClipIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">
                {{ attachmentUploading ? "解析附件中…" : attachment ? "更换上传文件" : "上传文件" }}
              </span>
            </button>

            <button
              v-if="!attachment"
              type="button"
              class="popover-item"
              role="menuitem"
              @click="openCurrentSettings"
            >
              <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">检索范围</span>
              <span class="popover-meta">{{ scopeSummary }}</span>
              <ChevronRightIcon class="ow-icon ow-icon-xs popover-chevron" aria-hidden="true" />
            </button>

            <button
              type="button"
              class="popover-item"
              role="menuitem"
              @click="openSkillsPage"
            >
              <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">技能管理</span>
              <span v-if="activeSkillLabel" class="popover-meta">{{ activeSkillLabel }}</span>
              <ChevronRightIcon class="ow-icon ow-icon-xs popover-chevron" aria-hidden="true" />
            </button>

            <button
              v-if="!attachment"
              type="button"
              class="popover-item"
              role="menuitemcheckbox"
              :aria-checked="ui.webSearchEnabled"
              @click="toggleWebSearch"
            >
              <GlobeAltIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">联网检索文献</span>
              <InfoTip text="允许通过 arXiv / OpenAlex / Crossref 补充检索库外学术文献" placement="right" />
              <span v-if="ui.webSearchEnabled" class="popover-dot" aria-hidden="true"></span>
            </button>

            <div v-if="canQuickCompare" class="popover-divider" role="separator"></div>

            <button
              v-if="canQuickCompare"
              type="button"
              class="popover-item"
              role="menuitem"
              @click="triggerQuickComparison"
            >
              <ArrowsRightLeftIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">六维对比（{{ ui.selectedPaths.length }} 篇）</span>
              <ChevronRightIcon class="ow-icon ow-icon-xs popover-chevron" aria-hidden="true" />
            </button>
          </div>

          <!-- 右侧模式快捷切换菜单 -->
          <div v-if="modeMenuOpen" class="gemini-popover mode-popover" role="menu">
            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="ui.kbRetrievalEnabled"
              @click="selectMode('kb')"
            >
              <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">智能研究</span>
              <InfoTip text="模型自主调用检索、精读与对比工具并溯源页码" placement="right" />
              <span
                v-if="ui.kbRetrievalEnabled"
                class="popover-dot"
                aria-hidden="true"
              ></span>
            </button>

            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="!ui.kbRetrievalEnabled"
              @click="selectMode('plain')"
            >
              <ChatBubbleLeftRightIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">纯模型对话</span>
              <InfoTip text="不检索文献库，直接对话" placement="right" />
              <span v-if="!ui.kbRetrievalEnabled" class="popover-dot" aria-hidden="true"></span>
            </button>

            <div class="popover-divider" role="separator"></div>
            <div class="popover-section-title">检索数据源</div>
            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="kbSource === 'literature'"
              @click="selectKbSource('literature')"
            >
              <BookOpenIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">仅科研文献库</span>
              <InfoTip text="检索学术论文与精读证据库" placement="right" />
              <span v-if="kbSource === 'literature'" class="popover-dot" aria-hidden="true"></span>
            </button>
            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="kbSource === 'personal'"
              @click="selectKbSource('personal')"
            >
              <DocumentTextIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">仅个人知识库</span>
              <InfoTip text="检索你的笔记、文稿与个人资料" placement="right" />
              <span v-if="kbSource === 'personal'" class="popover-dot" aria-hidden="true"></span>
            </button>
            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="kbSource === 'both'"
              @click="selectKbSource('both')"
            >
              <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">双库联合检索</span>
              <InfoTip text="结合论文库与个人笔记综合回答" placement="right" />
              <span v-if="kbSource === 'both'" class="popover-dot" aria-hidden="true"></span>
            </button>

            <template v-if="canQuickCompare">
              <div class="popover-divider" role="separator"></div>
              <button
                type="button"
                class="popover-item"
                role="menuitem"
                @click="triggerQuickComparison"
              >
                <ArrowsRightLeftIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
                <span class="popover-label">六维对比（{{ ui.selectedPaths.length }} 篇）</span>
              </button>
            </template>
          </div>

          <!-- 右侧模型适配器切换菜单 -->
          <div v-if="modelMenuOpen" class="gemini-popover model-popover" role="menu">
            <div class="popover-section-title">
              模型（{{ activeLlmModel?.adapter_label || "默认适配器" }}）
            </div>
            <button
              v-for="preset in presetModelOptions"
              :key="preset.id"
              type="button"
              class="popover-item model-popover-item"
              role="menuitemradio"
              :aria-checked="currentEffectiveModelName === preset.id"
              @click="selectPresetModel(preset.id)"
            >
              <CpuChipIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <div class="model-item-main">
                <div class="model-item-top">
                  <span class="model-item-name">{{ preset.label }}</span>
                  <span v-if="preset.supports_reasoning_effort" class="model-adapter-badge">
                    可调推理
                  </span>
                </div>
              </div>
              <span
                v-if="currentEffectiveModelName === preset.id"
                class="popover-dot"
                aria-hidden="true"
              ></span>
            </button>

            <template v-if="supportsThinking">
              <div class="popover-divider" role="separator"></div>
              <div class="popover-section-title">思考模式</div>
              <div class="effort-row">
                <span class="effort-label">模式</span>
                <div class="effort-pills" role="radiogroup" aria-label="思考模式">
                  <button
                    type="button"
                    class="effort-pill"
                    :class="{ 'is-active': !ui.thinkingEnabled }"
                    @click="setThinkingEnabled(false)"
                  >
                    标准模式
                  </button>
                  <button
                    type="button"
                    class="effort-pill"
                    :class="{ 'is-active': ui.thinkingEnabled }"
                    @click="setThinkingEnabled(true)"
                  >
                    深度思考
                  </button>
                </div>
              </div>
              <div v-if="ui.thinkingEnabled && supportsReasoningEffort" class="effort-row">
                <span class="effort-label">推理强度</span>
                <div class="effort-pills" role="radiogroup" aria-label="推理强度">
                  <button
                    v-for="opt in [
                      { key: 'low', label: '低' },
                      { key: 'medium', label: '中' },
                      { key: 'high', label: '高' },
                    ] as const"
                    :key="opt.key"
                    type="button"
                    class="effort-pill"
                    :class="{ 'is-active': ui.reasoningEffort === opt.key }"
                    @click="setReasoningEffort(opt.key)"
                  >
                    {{ opt.label }}
                  </button>
                </div>
              </div>
            </template>

            <template v-if="ui.llmModels.length > 1">
              <div class="popover-divider" role="separator"></div>
              <div class="popover-section-title">切换 API 端点档案</div>
              <button
                v-for="model in ui.llmModels"
                :key="model.id"
                type="button"
                class="popover-item model-popover-item"
                role="menuitemradio"
                :aria-checked="activeLlmModel?.id === model.id"
                @click="selectLlmModel(model.id)"
              >
                <div class="model-item-main">
                  <div class="model-item-top">
                    <span class="model-item-name">{{ model.name }}</span>
                    <span class="model-adapter-badge">{{ model.adapter_label }}</span>
                  </div>
                </div>
                <span
                  v-if="activeLlmModel?.id === model.id"
                  class="popover-dot"
                  aria-hidden="true"
                ></span>
              </button>
            </template>

            <template v-if="isAdmin()">
              <div class="popover-divider" role="separator"></div>
              <button
                type="button"
                class="popover-item"
                role="menuitem"
                @click="openLlmSettings"
              >
                <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
                <span class="popover-label">管理模型与适配器</span>
                <ChevronRightIcon class="ow-icon ow-icon-xs popover-chevron" aria-hidden="true" />
              </button>
            </template>
          </div>

          <div
            class="composer-pill"
            :class="{
              'is-multiline': isMultiline || Boolean(attachment),
              'is-hero-single': !ui.messages.length && !isMultiline && !attachment,
            }"
          >
            <div v-if="attachment" class="composer-attachment">
              <span class="attachment-icon" aria-hidden="true">
                <DocumentTextIcon class="ow-icon ow-icon-sm" />
              </span>
              <div class="attachment-text">
                <p class="attachment-name">{{ attachment.filename }}</p>
                <p class="attachment-meta">
                  <span>{{ attachmentMeta }}</span>
                  <InfoTip text="本轮仅解析该附件，不检索知识库" />
                </p>
              </div>
              <button
                class="attachment-remove"
                type="button"
                title="移除附件"
                :disabled="ui.streaming || attachmentClearing"
                @click="removeAttachment"
              >
                <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              </button>
            </div>

            <div
              class="composer-grid"
              :class="{
                'is-multiline': isMultiline || Boolean(attachment),
                'is-hero-single': !ui.messages.length && !isMultiline && !attachment,
              }"
            >
              <button
                type="button"
                class="plus-circle"
                :class="{ 'is-open': toolsMenuOpen }"
                :disabled="ui.streaming"
                :aria-expanded="toolsMenuOpen"
                :aria-label="toolsMenuOpen ? '收起工具菜单' : '打开工具与上传菜单'"
                :title="toolsMenuOpen ? '收起菜单' : '上传文件与工具'"
                @click="toggleToolsMenu"
              >
                <XMarkIcon v-if="toolsMenuOpen" class="ow-icon ow-icon-md" aria-hidden="true" />
                <PlusIcon v-else class="ow-icon ow-icon-md" aria-hidden="true" />
              </button>

              <textarea
                ref="textareaRef"
                v-model="draft"
                rows="1"
                class="composer-native-textarea"
                :placeholder="composerPlaceholder"
                :disabled="ui.streaming"
                @input="syncTextareaHeight"
                @keydown="onComposerKeydown"
              ></textarea>

              <div class="composer-trailing">
                <button
                  v-if="ui.webSearchEnabled && !attachment"
                  type="button"
                  class="mode-trigger"
                  title="已开启联网检索（点击关闭）"
                  :disabled="ui.streaming"
                  @click="toggleWebSearch"
                >
                  <GlobeAltIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                  <span>联网</span>
                </button>
                <button
                  v-if="ui.llmModels.length"
                  type="button"
                  class="mode-trigger model-trigger"
                  :class="{ 'is-open': modelMenuOpen }"
                  :disabled="ui.streaming"
                  :aria-expanded="modelMenuOpen"
                  :title="activeLlmModel ? `${activeLlmModel.name}（${activeLlmModel.adapter_label}）` : '切换模型'"
                  @click="toggleModelMenu"
                >
                  <span class="model-trigger-label">{{ activeLlmLabel }}</span>
                  <ChevronDownIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                </button>

                <button
                  type="button"
                  class="mode-trigger"
                  :class="{ 'is-open': modeMenuOpen, 'is-static': Boolean(attachment) }"
                  :disabled="ui.streaming || Boolean(attachment)"
                  :aria-expanded="modeMenuOpen"
                  title="切换问答模式"
                  @click="toggleModeMenu"
                >
                  <span>
                    {{ activeModeLabel }}{{ kbSourceLabel ? ` · ${kbSourceLabel}` : "" }}
                  </span>
                  <ChevronDownIcon v-if="!attachment" class="ow-icon ow-icon-xs" aria-hidden="true" />
                </button>

                <button
                  type="button"
                  class="send-circle"
                  :class="{ 'is-ready': canSend, 'is-streaming': ui.streaming }"
                  :disabled="!ui.streaming && !canSend"
                  :aria-label="ui.streaming ? '停止回答' : '发送'"
                  :title="ui.streaming ? '停止回答' : '发送'"
                  @click="ui.streaming ? stop() : send()"
                >
                  <span v-if="ui.streaming" class="send-stop-square" aria-hidden="true"></span>
                  <ArrowUpIcon v-else class="ow-icon ow-icon-md" aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </footer>

      <!-- 空态输入框下方居中模式切换条 -->
      <div v-if="!ui.messages.length" class="hero-mode-tabs" role="tablist" aria-label="快速切换模式">
        <button
          type="button"
          class="hero-mode-tab"
          :class="{ active: ui.kbRetrievalEnabled }"
          role="tab"
          :aria-selected="ui.kbRetrievalEnabled"
          @click="selectMode('kb')"
        >
          智能研究
        </button>
        <button
          type="button"
          class="hero-mode-tab"
          :class="{ active: !ui.kbRetrievalEnabled }"
          role="tab"
          :aria-selected="!ui.kbRetrievalEnabled"
          @click="selectMode('plain')"
        >
          纯模型
        </button>
      </div>
    </div>
    <TurnNavigator
      v-if="chatTurns.length"
      :turns="chatTurns"
      :active-message-index="activeTurnMsgIndex"
      :session-title="currentSessionTitle"
      @jump="jumpToTurn"
    />
    </div>

    <div
      v-if="ui.previewPane.open && !isMobileViewport"
      class="preview-resizer"
      role="separator"
      aria-orientation="vertical"
      aria-label="调整文献预览宽度"
      @pointerdown="startPreviewResize"
    ></div>

    <aside
      v-if="ui.previewPane.open && !isMobileViewport"
      class="preview-pane-host"
      :style="{ width: `${ui.previewPane.width}px` }"
    >
      <DocumentPreviewPane @ask-selection="handlePdfAskSelection" />
    </aside>
  </div>

  <NDrawer
    v-if="isMobileViewport"
    :show="ui.previewPane.open"
    placement="right"
    :width="Math.min(Math.max(320, viewportWidth - 16), 680)"
    :z-index="1300"
    :auto-focus="false"
    @update:show="ui.previewPane.open = $event"
  >
    <DocumentPreviewPane @ask-selection="handlePdfAskSelection" />
  </NDrawer>

  <!-- 非 PDF 文本来源抽屉 -->
  <SourceEvidenceDrawer
    v-model:show="sourceDrawerVisible"
    :source="activeSource"
    :viewport-width="viewportWidth"
    @ask-selection="handlePdfAskSelection"
  />
</template>

<style scoped>
.chat-workspace {
  display: flex;
  flex: 1;
  min-width: 0;
  min-height: 0;
  height: 100%;
  overflow: hidden;
}

.chat-canvas {
  --chat-col-max: 800px;
  --chat-gutter-x: 32px;
  position: relative;
  display: flex;
  flex-direction: column;
  flex: 1;
  min-width: 340px;
  min-height: 0;
  height: 100%;
  background: var(--chatsr-bg);
}

.preview-resizer {
  flex: none;
  width: 5px;
  cursor: col-resize;
  background: transparent;
  transition: background 0.15s ease;
}

.preview-resizer:hover {
  background: rgba(26, 115, 232, 0.25);
}

.preview-pane-host {
  flex: none;
  min-width: 380px;
  max-width: 65vw;
  height: 100%;
  min-height: 0;
}

.mobile-menu-fab {
  position: absolute;
  top: 12px;
  left: 12px;
  z-index: 20;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 42px;
  height: 42px;
  padding: 0;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.92);
  color: var(--chatsr-text-secondary);
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
  cursor: pointer;
}

.mobile-menu-fab:hover {
  background: var(--chatsr-surface-muted);
}

.preview-toggle-fab {
  position: absolute;
  top: 14px;
  right: 18px;
  z-index: 20;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 34px;
  padding: 0 12px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.92);
  color: var(--chatsr-text-secondary);
  font-size: 12.5px;
  font-weight: 500;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  backdrop-filter: blur(8px);
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.preview-toggle-fab:hover {
  border-color: var(--chatsr-line-strong);
  background: #ffffff;
  color: var(--chatsr-text);
}

.preview-toggle-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 18px;
  height: 18px;
  padding: 0 5px;
  border-radius: 999px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  font-weight: 600;
}

/* Main Stage */
.chat-stage {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  position: relative;
}

.chat-stage.is-empty {
  justify-content: center;
  align-items: center;
  overflow-y: auto;
  padding: 28px 0 72px;
  background: radial-gradient(
    ellipse 64% 52% at 50% 56%,
    rgba(168, 212, 255, 0.42) 0%,
    rgba(198, 226, 255, 0.2) 40%,
    rgba(255, 255, 255, 0) 74%
  );
}

/* Centered Welcome Hero */
.welcome-hero {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  margin: 0 auto 22px;
  text-align: center;
  padding: 0 var(--chat-gutter-x);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
}

.hero-greeting {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: clamp(26px, 3vw, 34px);
  font-weight: 400;
  line-height: 1.3;
  letter-spacing: -0.015em;
  color: #1f1f1f;
}

.hero-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 32px;
  padding: 0 16px;
  border: 1px solid rgba(255, 255, 255, 0.9);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.92);
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
  color: var(--chatsr-text-secondary);
  font-size: 13px;
  font-weight: 400;
  cursor: pointer;
  transition: background 0.16s ease, transform 0.14s ease, box-shadow 0.16s ease;
}

.hero-pill:hover {
  background: #ffffff;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
  transform: translateY(-1px);
}

/* Message Stream */
.chat-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: scroll;
  scroll-behavior: smooth;
}

.chat-stream {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  margin: 0 auto;
  padding: 24px var(--chat-gutter-x) 36px;
}

/* Gemini Single-Row Auto-Expanding Pill Composer */
.composer-wrap {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  padding: 0 var(--chat-gutter-x);
  margin: 0 auto;
  flex: none;
}

.composer-wrap.is-hero {
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
}

.composer-wrap.is-docked {
  max-width: none;
  width: 100%;
  padding: 10px 6px 22px 0;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0) 0%, #ffffff 26%);
}

.composer-wrap.is-docked .composer-anchor {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  margin: 0 auto;
  padding: 0 var(--chat-gutter-x);
}

.attachment-input {
  display: none;
}

.composer-anchor {
  position: relative;
  width: 100%;
}

.composer-pill {
  width: 100%;
  padding: 10px 14px 10px 16px;
  border: 1px solid #dfe4ea;
  border-radius: 33px;
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-composer);
  transition:
    border-color 0.18s ease,
    box-shadow 0.18s ease,
    border-radius 0.22s cubic-bezier(0.22, 1, 0.36, 1),
    padding 0.22s cubic-bezier(0.22, 1, 0.36, 1);
}

.composer-pill.is-multiline {
  padding: 14px 16px 12px;
  border-radius: 28px;
}

.composer-pill.is-hero-single {
  border-color: rgba(255, 255, 255, 0.95);
  box-shadow: 0 4px 24px rgba(26, 115, 232, 0.08), 0 1px 3px rgba(15, 23, 42, 0.04);
}

.composer-pill:focus-within {
  border-color: #c2d7fa;
  box-shadow: 0 4px 22px rgba(26, 115, 232, 0.13), 0 1px 4px rgba(15, 23, 42, 0.05);
}

.composer-attachment {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 2px 4px 10px;
  padding: 8px 12px;
  border-radius: 18px;
  background: var(--chatsr-surface-muted);
}

.attachment-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  border-radius: 10px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  flex: none;
}

.attachment-text {
  min-width: 0;
  flex: 1;
}

.attachment-name {
  margin: 0;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--chatsr-text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.attachment-meta {
  margin: 1px 0 0;
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.attachment-remove {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.attachment-remove:hover {
  background: #dfe5ee;
  color: var(--chatsr-text);
}

.composer-grid {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  grid-template-areas: "plus input trailing";
  align-items: center;
  column-gap: 10px;
  row-gap: 0;
  min-height: 44px;
}

.composer-grid.is-multiline {
  grid-template-columns: auto minmax(0, 1fr) auto;
  grid-template-areas:
    "input input input"
    "plus . trailing";
  row-gap: 8px;
  min-height: 44px;
  align-items: center;
}

.hero-mode-tabs {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 18px auto 0;
}

.hero-mode-tab {
  height: 30px;
  padding: 0 14px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 13px;
  font-weight: 400;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}

.hero-mode-tab:hover {
  color: var(--chatsr-text);
}

.hero-mode-tab.active {
  background: rgba(255, 255, 255, 0.95);
  color: var(--chatsr-text);
  font-weight: 500;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}

.plus-circle {
  grid-area: plus;
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: var(--chatsr-text-secondary);
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease;
}

.plus-circle:hover:not(:disabled) {
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text);
}

.plus-circle.is-open {
  background: #e2e7ee;
  color: var(--chatsr-text);
}

.plus-circle:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.composer-native-textarea {
  grid-area: input;
  box-sizing: border-box;
  width: 100%;
  min-width: 0;
  height: 40px;
  min-height: 40px;
  max-height: 220px;
  margin: 0;
  padding: 8px 6px;
  border: 0;
  background: transparent;
  color: var(--chatsr-text);
  font-size: 16px;
  line-height: 24px;
  resize: none;
  outline: none;
  overflow-y: hidden;
  word-break: break-word;
  transition:
    height 0.2s cubic-bezier(0.22, 1, 0.36, 1),
    padding 0.2s cubic-bezier(0.22, 1, 0.36, 1);
}

.composer-grid.is-multiline .composer-native-textarea {
  min-height: 44px;
  padding: 2px 6px 4px;
}

.composer-native-textarea::placeholder {
  color: var(--chatsr-muted);
}

.composer-trailing {
  grid-area: trailing;
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
  gap: 6px;
}

.mode-trigger {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 36px;
  padding: 0 12px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  font-size: 13.5px;
  font-weight: 500;
  white-space: nowrap;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.mode-trigger:hover:not(:disabled),
.mode-trigger.is-open {
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text);
}

.mode-trigger.is-static {
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  cursor: default;
}

.mode-trigger:disabled:not(.is-static) {
  opacity: 0.5;
  cursor: not-allowed;
}

.send-circle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-faint);
  cursor: not-allowed;
  transition: background 0.16s ease, color 0.16s ease, transform 0.12s ease;
}

.send-circle.is-ready {
  background: var(--chatsr-accent);
  color: #ffffff;
  cursor: pointer;
}

.send-circle.is-ready:hover {
  background: var(--chatsr-accent-hover);
}

.send-circle.is-ready:active {
  transform: scale(0.95);
}

.send-circle.is-streaming {
  background: var(--chatsr-text);
  color: #ffffff;
  cursor: pointer;
}

.send-stop-square {
  width: 13px;
  height: 13px;
  border-radius: 3px;
  background: #ffffff;
}

/* Floating Gemini Popover Menus */
.gemini-popover {
  position: absolute;
  bottom: calc(100% + 12px);
  z-index: 60;
  min-width: 248px;
  padding: 8px;
  border: 1px solid #e8edf3;
  border-radius: 22px;
  background: #ffffff;
  box-shadow: 0 12px 36px rgba(15, 23, 42, 0.12), 0 2px 8px rgba(15, 23, 42, 0.05);
  animation: popover-in 0.14s var(--chatsr-ease);
}

.composer-wrap.is-hero .gemini-popover {
  top: calc(100% + 12px);
  bottom: auto;
  max-height: min(460px, 46vh);
  animation-name: popover-in-down;
}

.tools-popover {
  left: 0;
}

.mode-popover {
  right: 48px;
  min-width: 268px;
  max-height: min(460px, 70vh);
  overflow-y: auto;
}

.model-popover {
  right: 112px;
  min-width: 296px;
  max-width: 340px;
  max-height: min(460px, 70vh);
  overflow-y: auto;
}

.model-trigger-label {
  max-width: 128px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.model-popover-item {
  align-items: center;
}

.model-item-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.model-item-top {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.model-item-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 500;
}

.model-adapter-badge {
  flex: none;
  padding: 1px 6px;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-muted);
  font-size: 11px;
  font-weight: 500;
}

.model-item-sub {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  color: var(--chatsr-muted);
}

.effort-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 14px 8px;
}

.effort-label {
  font-size: 12.5px;
  color: var(--chatsr-text-secondary);
}

.effort-pills {
  display: inline-flex;
  gap: 4px;
  padding: 2px;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
}

.effort-pill {
  padding: 2px 10px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  font-size: 12px;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.effort-pill.is-active {
  background: #ffffff;
  color: var(--chatsr-accent-hover);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.popover-section-title {
  padding: 6px 14px 2px;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--chatsr-muted);
  letter-spacing: 0.02em;
}

@keyframes popover-in {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes popover-in-down {
  from {
    opacity: 0;
    transform: translateY(-6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.popover-item {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  min-height: 44px;
  padding: 9px 14px;
  border: 0;
  border-radius: 14px;
  background: transparent;
  color: var(--chatsr-text);
  font-size: 14.5px;
  font-weight: 400;
  text-align: left;
  cursor: pointer;
  transition: background 0.14s ease;
}

.popover-item:hover:not(:disabled) {
  background: var(--chatsr-surface-muted);
}

.popover-item:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.popover-icon {
  flex: none;
  color: var(--chatsr-text-secondary);
}

.popover-copy {
  display: flex;
  flex-direction: column;
  gap: 1px;
  flex: 1;
  min-width: 0;
}

.popover-label {
  flex: 1;
  min-width: 0;
  color: var(--chatsr-text);
  line-height: 1.35;
}

.popover-sub {
  font-size: 12.5px;
  color: var(--chatsr-muted);
  line-height: 1.35;
}

.popover-meta {
  font-size: 12.5px;
  color: var(--chatsr-muted);
  white-space: nowrap;
}

.popover-chevron {
  color: var(--chatsr-muted);
}

.popover-dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--chatsr-accent);
}

.popover-divider {
  height: 1px;
  margin: 6px 10px;
  background: #edf1f6;
}

.composer-disclaimer {
  margin: 10px 0 0;
  text-align: center;
  font-size: 13px;
  color: var(--chatsr-faint);
}

@media (max-width: 720px) {
  .chat-canvas {
    --chat-gutter-x: 14px;
  }

  .chat-stage.is-empty {
    justify-content: flex-start;
    padding: 68px 0 32px;
  }

  .welcome-hero {
    margin-bottom: 22px;
  }

  .hero-sub {
    font-size: 15px;
  }

  .chat-scroll {
    overflow-y: auto;
  }

  .chat-stream {
    padding: 60px var(--chat-gutter-x) 28px;
  }

  .composer-wrap.is-hero {
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
}

.composer-wrap.is-docked {
    padding: 8px 0 14px;
  }

  .composer-pill {
    border-radius: 26px;
    padding: 8px 10px;
  }

  .composer-native-textarea {
    font-size: 15.5px;
  }

  .mode-trigger {
    padding: 0 10px;
    font-size: 13.5px;
  }

  .mode-popover {
    right: 0;
  }

  .composer-disclaimer {
    display: none;
  }
}

/* 对比范围自动匹配确认卡片 */
.scope-confirm {
  margin: 4px 0 16px;
  padding: 14px 16px;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  background: #f8fafc;
}

.scope-confirm-head {
  display: flex;
  align-items: center;
  margin-bottom: 6px;
}

.scope-confirm-title {
  font-size: 13px;
  font-weight: 600;
  color: #334155;
}

.scope-confirm-reason {
  margin: 0 0 10px;
  font-size: 13px;
  line-height: 1.6;
  color: #64748b;
}

.scope-confirm-list {
  margin: 0 0 12px;
  padding: 0;
  list-style: none;
  display: grid;
  gap: 6px;
}

.scope-confirm-list li {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 8px 10px;
  border-radius: 8px;
  background: #ffffff;
  border: 1px solid #eef2f7;
}

.scope-confirm-name {
  font-size: 13px;
  color: #1e293b;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.scope-confirm-meta {
  flex: none;
  font-size: 12px;
  color: #94a3b8;
}

.scope-confirm-actions {
  display: flex;
  gap: 8px;
}

.scope-btn {
  padding: 7px 14px;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #334155;
  font-size: 13px;
  cursor: pointer;
}

.scope-btn:hover {
  background: #f1f5f9;
}

.scope-btn-primary {
  border-color: #334155;
  background: #334155;
  color: #ffffff;
}

.scope-btn-primary:hover {
  background: #1e293b;
}
</style>
