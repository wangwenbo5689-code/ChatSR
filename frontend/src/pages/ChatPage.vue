<script setup lang="ts">
import { NDrawer, NDrawerContent, useDialog, useMessage } from "naive-ui";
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
  DocumentTextIcon,
  MagnifyingGlassIcon,
  PaperClipIcon,
  PlusIcon,
  SparklesIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import ChatBubble from "../components/ChatBubble.vue";
import InfoTip from "../components/InfoTip.vue";
import PdfEvidenceViewer from "../components/PdfEvidenceViewer.vue";
import { refreshSessions } from "../bootstrap";
import { deleteChatAttachment, streamChat, uploadChatAttachment } from "../api/chat";
import { fetchSkills } from "../api/system";
import { createSession, deleteSessionTurn } from "../api/sessions";
import { composerDrafts, persistComposerDrafts } from "../lib/drafts";
import { renderMarkdownCached } from "../lib/markdown";
import { applySessionMemory, persistSettings, scopeTags, ui, navigate } from "../state";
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
const isMultiline = ref(false);

const TEXTAREA_MAX_HEIGHT = 220;
const SINGLE_LINE_THRESHOLD = 52;

function syncTextareaHeight() {
  const el = textareaRef.value;
  if (!el) return;
  const text = draft.value;
  if (!text) {
    isMultiline.value = false;
    el.style.height = "44px";
    el.style.overflowY = "hidden";
    return;
  }

  el.style.height = "auto";
  const measured = el.scrollHeight;

  if (!isMultiline.value && (text.includes("\n") || measured > SINGLE_LINE_THRESHOLD)) {
    isMultiline.value = true;
    void nextTick(() => {
      const target = textareaRef.value;
      if (!target) return;
      target.style.height = "auto";
      const fullH = Math.min(target.scrollHeight, TEXTAREA_MAX_HEIGHT);
      target.style.height = `${fullH}px`;
      target.style.overflowY = target.scrollHeight > TEXTAREA_MAX_HEIGHT ? "auto" : "hidden";
    });
    return;
  }

  if (isMultiline.value && !text.includes("\n") && text.length < 20) {
    isMultiline.value = false;
    void nextTick(() => {
      const target = textareaRef.value;
      if (!target) return;
      target.style.height = "44px";
      target.style.overflowY = "hidden";
    });
    return;
  }

  const next = Math.min(measured, TEXTAREA_MAX_HEIGHT);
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
const attachmentInput = ref<HTMLInputElement | null>(null);
const attachmentUploading = ref(false);
const attachmentClearing = ref(false);
const availableSkills = computed(() => ui.skills);
const selectedSkillId = ref<string | null>(null);
const kbSource = ref<"literature" | "personal" | "both">("literature");
const kbSourceLabel = computed(() =>
  kbSource.value === "personal" ? "个人库" : kbSource.value === "both" ? "双库" : "",
);
function selectKbSource(next: "literature" | "personal" | "both") {
  kbSource.value = next;
  if (!ui.kbRetrievalEnabled) ui.kbRetrievalEnabled = true;
  modeMenuOpen.value = false;
}
const selectedSkill = computed(
  () => availableSkills.value.find((s) => s.id === selectedSkillId.value) ?? null,
);
function toggleSkill(skillId: string) {
  selectedSkillId.value = selectedSkillId.value === skillId ? null : skillId;
  modeMenuOpen.value = false;
}
const scrollEl = ref<HTMLElement | null>(null);
const sourceDrawerVisible = ref(false);
const activeSource = ref<ChatSource | null>(null);
const activeSourceHtml = computed(() =>
  activeSource.value?.text ? renderMarkdownCached(activeSource.value.text) : "",
);
const viewportWidth = ref(typeof window === "undefined" ? 1440 : window.innerWidth);

const isMobileViewport = computed(() => viewportWidth.value <= 960);

const sourceDrawerTab = ref<"text" | "pdf">("text");

const pdfBaseUrl = computed(() => {
  const hash = activeSource.value?.doc_hash;
  if (!hash) return "";
  return `/api/kb/documents/${encodeURIComponent(hash)}/pdf`;
});

const pdfViewerUrl = computed(() => {
  if (!pdfBaseUrl.value) return "";
  const page =
    activeSource.value?.page && activeSource.value.page > 0 ? activeSource.value.page : 1;
  return `${pdfBaseUrl.value}#page=${page}`;
});

const sourceDrawerWidth = computed(() => {
  if (sourceDrawerTab.value === "pdf" && pdfViewerUrl.value) {
    return Math.min(820, Math.max(540, viewportWidth.value - 80));
  }
  return Math.min(480, Math.max(340, viewportWidth.value - 40));
});

function openSource(source: ChatSource) {
  activeSource.value = source;
  if (!source.doc_hash) {
    sourceDrawerTab.value = "text";
  }
  sourceDrawerVisible.value = true;
}

let controller: AbortController | null = null;
let scrollScheduled = false;

const scopeSummary = computed(() => {
  if (ui.selectedPaths.length > 0) return `已选 ${ui.selectedPaths.length} 篇`;
  return `全库 ${ui.status.corpusCount || ui.docs.length} 篇`;
});

const activeModeLabel = computed(() => {
  if (attachment.value) return "附件问答";
  if (!ui.kbRetrievalEnabled) return "纯模型";
  if (ui.deepMode) return "深度推导";
  return "知识库";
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

function closeAllPopovers() {
  toolsMenuOpen.value = false;
  modeMenuOpen.value = false;
}

function toggleToolsMenu() {
  if (ui.streaming) return;
  modeMenuOpen.value = false;
  toolsMenuOpen.value = !toolsMenuOpen.value;
}

function toggleModeMenu() {
  if (ui.streaming || attachment.value) return;
  toolsMenuOpen.value = false;
  modeMenuOpen.value = !modeMenuOpen.value;
}

function selectMode(mode: "kb" | "deep" | "plain") {
  if (mode === "plain") {
    ui.kbRetrievalEnabled = false;
    ui.deepMode = false;
  } else if (mode === "kb") {
    ui.kbRetrievalEnabled = true;
    ui.deepMode = false;
  } else {
    ui.kbRetrievalEnabled = true;
    ui.deepMode = true;
  }
  persistSettings();
  modeMenuOpen.value = false;
}

function toggleKbRetrieval() {
  if (ui.streaming || attachment.value) return;
  ui.kbRetrievalEnabled = !ui.kbRetrievalEnabled;
  if (!ui.kbRetrievalEnabled) ui.deepMode = false;
  persistSettings();
}

function toggleDeepMode() {
  if (ui.streaming || attachment.value) return;
  if (!ui.kbRetrievalEnabled) ui.kbRetrievalEnabled = true;
  ui.deepMode = !ui.deepMode;
  persistSettings();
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

const suggestions = [
  {
    title: "理解核心思想",
    text: "这批文献里，检索增强生成主要解决什么问题？",
    icon: ChatBubbleLeftRightIcon,
  },
  {
    title: "多篇横向对比",
    text: "对比各篇论文的实验设置与评价指标。",
    icon: ArrowsRightLeftIcon,
  },
  {
    title: "精准溯源查找",
    text: "有哪些工作讨论了跨模态对齐？给出出处。",
    icon: MagnifyingGlassIcon,
  },
  {
    title: "梳理方法细节",
    text: "总结文献中关于长文档切分的做法。",
    icon: DocumentTextIcon,
  },
];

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

async function send(options?: { compareMode?: boolean; promptOverride?: string }) {
  const compareMode = Boolean(options?.compareMode);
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

  const userMessage: ChatMessage = { role: "user", content: text };
  if (currentAttachment) {
    userMessage.attachment = {
      filename: currentAttachment.filename,
      type_label: currentAttachment.type_label,
      char_count: currentAttachment.char_count,
    };
  }
  ui.messages.push(userMessage);
  const assistant = reactive<ChatMessage>({ role: "assistant", content: "", pending: true });
  ui.messages.push(assistant);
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
        deepMode: currentAttachment || !ui.kbRetrievalEnabled || compareMode ? false : ui.deepMode,
        compareMode: currentAttachment || !ui.kbRetrievalEnabled ? false : compareMode,
        attachmentId: currentAttachment?.id ?? null,
        skillId: selectedSkillId.value,
        kbSource: kbSource.value,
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
        onComparison: (matrix) => {
          assistant.comparison = matrix;
          assistant.status = undefined;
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

function useSuggestion(text: string) {
  draft.value = text;
  void nextTick(() => {
    syncTextareaHeight();
    textareaRef.value?.focus();
  });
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

function askFollowup(text: string) {
  if (ui.streaming) return;
  for (const msg of ui.messages) {
    if (msg.followups) msg.followups = undefined;
  }
  draft.value = text;
  void send();
}

function handlePdfAskSelection(payload: { text: string; page: number }) {
  const excerpt = payload.text.trim().slice(0, 360);
  if (!excerpt) return;
  const title = activeSource.value?.doc_title ? `《${activeSource.value.doc_title}》` : "该论文";
  draft.value = `请结合${title}第 ${payload.page} 页中的这段原文，详细解释其含义与作用：\n“${excerpt}”`;
  sourceDrawerVisible.value = false;
  messageApi.info("已填入选中原文追问，可直接发送或补充问题");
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
  fetchSkills()
    .then((res) => {
      ui.skills = res.skills || [];
    })
    .catch(() => {
      ui.skills = [];
    });
});

onActivated(() => {
  void nextTick(() => {
    syncTextareaHeight();
    scrollToBottom(true);
  });
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", handleViewportResize);
  window.removeEventListener("pointerdown", handleGlobalPointerDown);
  window.removeEventListener("keydown", handleGlobalKeydown);
  controller?.abort();
  ui.streaming = false;
});
</script>

<template>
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

    <div class="chat-stage" :class="{ 'is-empty': !ui.messages.length }">
      <!-- 空态：Gemini 风格垂直居中欢迎语 -->
      <section v-if="!ui.messages.length" class="welcome-hero">
        <div class="hero-kicker">
          <svg class="hero-spark" viewBox="0 0 28 28" fill="none" aria-hidden="true">
            <defs>
              <linearGradient id="chatsr-hero-grad" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#4285F4" />
                <stop offset="50%" stop-color="#9B72CB" />
                <stop offset="100%" stop-color="#D96570" />
              </linearGradient>
            </defs>
            <path
              d="M14 2C14.8 9.2 18.8 13.2 26 14C18.8 14.8 14.8 18.8 14 26C13.2 18.8 9.2 14.8 2 14C9.2 13.2 13.2 9.2 14 2Z"
              fill="url(#chatsr-hero-grad)"
            />
          </svg>
          <span>科研文献智能工作台</span>
        </div>
        <h2 class="hero-greeting">你好，今天想研读哪篇论文？</h2>
        <p class="hero-sub">
          <span>已索引 {{ ui.status.corpusCount }} 篇文献 · {{ ui.status.chunkCount }} 个片段</span>
          <InfoTip text="所有回答均可点击引用编号，一键溯源至 PDF 原文页。" />
        </p>
      </section>

      <!-- 有消息时：全高无顶栏舒朗阅读流 -->
      <div v-else ref="scrollEl" class="chat-scroll">
        <div class="chat-stream">
          <ChatBubble
            v-for="(item, index) in ui.messages"
            :key="`${ui.currentSessionId || 'draft'}-${index}`"
            :message="item"
            :can-delete="!ui.streaming"
            @open-source="openSource"
            @delete-turn="confirmDeleteTurn(index)"
            @ask-followup="askFollowup"
          />
        </div>
      </div>

      <!-- 仿最新 Google Gemini 极简胶囊输入框（左侧 + 弹出悬浮菜单，输入增多时自动增高至上限） -->
      <footer
        ref="composerWrapRef"
        class="composer-wrap"
        :class="{ 'is-docked': ui.messages.length > 0 }"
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

            <div v-if="!attachment" class="popover-divider" role="separator"></div>

            <button
              v-if="!attachment"
              type="button"
              class="popover-item"
              role="menuitemcheckbox"
              :aria-checked="ui.kbRetrievalEnabled"
              @click="toggleKbRetrieval"
            >
              <BookOpenIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">知识库检索</span>
              <span v-if="ui.kbRetrievalEnabled" class="popover-dot" aria-hidden="true"></span>
            </button>

            <button
              v-if="!attachment"
              type="button"
              class="popover-item"
              role="menuitemcheckbox"
              :aria-checked="ui.deepMode"
              @click="toggleDeepMode"
            >
              <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">深度推导</span>
              <span v-if="ui.deepMode" class="popover-dot" aria-hidden="true"></span>
            </button>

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
              :aria-checked="ui.kbRetrievalEnabled && !ui.deepMode"
              @click="selectMode('kb')"
            >
              <BookOpenIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">知识库问答</span>
              <InfoTip text="检索本地文献并溯源页码" placement="right" />
              <span
                v-if="ui.kbRetrievalEnabled && !ui.deepMode"
                class="popover-dot"
                aria-hidden="true"
              ></span>
            </button>

            <button
              type="button"
              class="popover-item"
              role="menuitemradio"
              :aria-checked="ui.kbRetrievalEnabled && ui.deepMode"
              @click="selectMode('deep')"
            >
              <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
              <span class="popover-label">深度推导</span>
              <InfoTip text="Agent 多步精读公式与章节" placement="right" />
              <span
                v-if="ui.kbRetrievalEnabled && ui.deepMode"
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

            <template v-if="availableSkills.length">
              <div class="popover-divider" role="separator"></div>
              <div class="popover-section-title">CCF-A 科研技能（可选）</div>
              <button
                v-for="skill in availableSkills"
                :key="skill.id"
                type="button"
                class="popover-item"
                role="menuitemradio"
                :aria-checked="selectedSkillId === skill.id"
                @click="toggleSkill(skill.id)"
              >
                <SparklesIcon class="ow-icon ow-icon-sm popover-icon" aria-hidden="true" />
                <span class="popover-label">{{ skill.short_label }}</span>
                <InfoTip v-if="skill.description" :text="skill.description" placement="right" />
                <span
                  v-if="selectedSkillId === skill.id"
                  class="popover-dot"
                  aria-hidden="true"
                ></span>
              </button>
            </template>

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

          <div class="composer-pill" :class="{ 'is-multiline': isMultiline }">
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

            <div class="composer-grid" :class="{ 'is-multiline': isMultiline }">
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
                  type="button"
                  class="mode-trigger"
                  :class="{ 'is-open': modeMenuOpen, 'is-static': Boolean(attachment) }"
                  :disabled="ui.streaming || Boolean(attachment)"
                  :aria-expanded="modeMenuOpen"
                  title="切换问答模式"
                  @click="toggleModeMenu"
                >
                  <span>
                    {{ activeModeLabel }}{{ kbSourceLabel ? ` · ${kbSourceLabel}` : "" }}{{ selectedSkill ? ` · ${selectedSkill.short_label}` : "" }}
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

      <!-- 空态：推荐问题卡片置在输入框下方 -->
      <div v-if="!ui.messages.length" class="welcome-suggestions">
        <button
          v-for="item in suggestions"
          :key="item.text"
          type="button"
          class="suggestion-card"
          @click="useSuggestion(item.text)"
        >
          <span class="suggestion-icon-badge" aria-hidden="true">
            <component :is="item.icon" class="ow-icon ow-icon-sm" />
          </span>
          <span class="suggestion-copy">
            <span class="suggestion-title">{{ item.title }}</span>
            <span class="suggestion-text">{{ item.text }}</span>
          </span>
        </button>
      </div>
    </div>
  </div>

  <!-- 原文与 PDF 溯源抽屉 -->
  <NDrawer
    v-model:show="sourceDrawerVisible"
    placement="right"
    :width="sourceDrawerWidth"
    :z-index="1300"
    :auto-focus="false"
  >
    <NDrawerContent v-if="activeSource" closable>
      <template #header>
        <div class="source-drawer-head">
          <span class="source-drawer-badge">[{{ activeSource.index }}]</span>
          <span class="source-drawer-kicker">引用原文核验</span>
        </div>
      </template>
      <h2 class="source-drawer-title">{{ activeSource.doc_title }}</h2>
      <p class="source-drawer-meta">
        {{ activeSource.section_title }}
        <span v-if="activeSource.page"> · 第 {{ activeSource.page }} 页</span>
      </p>
      <div v-if="pdfViewerUrl" class="source-drawer-tabs">
        <button
          type="button"
          class="source-tab-btn"
          :class="{ active: sourceDrawerTab === 'text' }"
          @click="sourceDrawerTab = 'text'"
        >
          原文摘录
        </button>
        <button
          type="button"
          class="source-tab-btn"
          :class="{ active: sourceDrawerTab === 'pdf' }"
          @click="sourceDrawerTab = 'pdf'"
        >
          PDF 原文{{ activeSource.page ? `（第 ${activeSource.page} 页）` : "" }}
        </button>
        <a
          :href="pdfViewerUrl"
          target="_blank"
          rel="noopener"
          class="source-tab-open"
        >
          新窗口打开 ↗
        </a>
      </div>
      <div v-if="sourceDrawerTab === 'pdf' && pdfBaseUrl" class="source-pdf-wrap">
        <PdfEvidenceViewer
          :pdf-url="pdfBaseUrl"
          :page="activeSource.page"
          :bboxes="activeSource.bboxes"
          :allow-ask="true"
          @ask-selection="handlePdfAskSelection"
        />
      </div>
      <div v-else class="source-drawer-body">
        <div
          v-if="activeSource.text"
          class="md-body source-drawer-text"
          v-html="activeSourceHtml"
        ></div>
        <p v-else class="source-drawer-empty">该来源没有可展示的原文段。</p>
      </div>
    </NDrawerContent>
  </NDrawer>
</template>

<style scoped>
.chat-canvas {
  --chat-col-max: 1040px;
  --chat-gutter-x: 56px;
  position: relative;
  display: flex;
  flex-direction: column;
  flex: 1;
  min-width: 0;
  min-height: 0;
  height: 100%;
  background: var(--chatsr-bg);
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
  padding: 28px 0 64px;
}

/* Gemini Centered Welcome Hero */
.welcome-hero {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  margin: 0 auto 36px;
  text-align: left;
  padding: 0 var(--chat-gutter-x);
}

.hero-kicker {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
  font-size: 15.5px;
  font-weight: 500;
  color: var(--chatsr-muted);
}

.hero-spark {
  width: 26px;
  height: 26px;
}

.hero-greeting {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: clamp(34px, 4.5vw, 50px);
  font-weight: 500;
  line-height: 1.22;
  letter-spacing: -0.025em;
  background: var(--chatsr-gemini-grad);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero-sub {
  margin: 14px 0 0;
  font-size: 17px;
  line-height: 1.7;
  color: var(--chatsr-muted);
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
  padding: 40px var(--chat-gutter-x) 44px;
}

/* Gemini Single-Row Auto-Expanding Pill Composer */
.composer-wrap {
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  padding: 0 var(--chat-gutter-x);
  margin: 0 auto;
  flex: none;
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
  padding: 10px 12px;
  border: 1px solid #e3e8ef;
  border-radius: 32px;
  background: #ffffff;
  box-shadow: 0 2px 14px rgba(15, 23, 42, 0.07), 0 1px 2px rgba(15, 23, 42, 0.04);
  transition: border-color 0.18s ease, box-shadow 0.18s ease, border-radius 0.18s ease;
}

.composer-pill.is-multiline {
  padding: 14px 14px 10px;
  border-radius: 28px;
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
  min-height: 44px;
}

.composer-grid.is-multiline {
  grid-template-columns: auto minmax(0, 1fr) auto;
  grid-template-areas:
    "input input input"
    "plus . trailing";
  row-gap: 12px;
  align-items: center;
}

.plus-circle {
  grid-area: plus;
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 44px;
  height: 44px;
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
  width: 100%;
  min-width: 0;
  min-height: 44px;
  max-height: 220px;
  margin: 0;
  padding: 9px 4px;
  border: 0;
  background: transparent;
  color: var(--chatsr-text);
  font-size: 17px;
  line-height: 26px;
  resize: none;
  outline: none;
  overflow-y: hidden;
  word-break: break-word;
}

.composer-grid.is-multiline .composer-native-textarea {
  padding: 4px 10px 2px;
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
  height: 40px;
  padding: 0 14px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  font-size: 14.5px;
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
  width: 44px;
  height: 44px;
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

.tools-popover {
  left: 0;
}

.mode-popover {
  right: 48px;
  min-width: 268px;
  max-height: min(460px, 70vh);
  overflow-y: auto;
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

/* Suggestion Cards (below centered composer in empty state) */
.welcome-suggestions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  width: 100%;
  max-width: calc(var(--chat-col-max) + var(--chat-gutter-x) * 2);
  padding: 0 var(--chat-gutter-x);
  margin: 28px auto 0;
}

.suggestion-card {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  padding: 18px 20px;
  border: 1px solid transparent;
  border-radius: 20px;
  background: var(--chatsr-surface-muted);
  text-align: left;
  cursor: pointer;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.14s ease;
}

.suggestion-card:hover {
  background: var(--chatsr-surface-hover);
  border-color: #d3dbe5;
  transform: translateY(-1px);
}

.suggestion-icon-badge {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 40px;
  height: 40px;
  border-radius: 14px;
  background: #ffffff;
  color: var(--chatsr-accent-hover);
}

.suggestion-copy {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.suggestion-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.suggestion-text {
  font-size: 14.5px;
  line-height: 1.55;
  color: var(--chatsr-muted);
}

/* Source Drawer Styles */
.source-drawer-head {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.source-drawer-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 2px 9px;
  border-radius: 999px;
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-size: 12px;
  font-weight: 600;
}

.source-drawer-kicker {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.source-drawer-title {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 18px;
  font-weight: 600;
  line-height: 1.4;
  color: var(--chatsr-text);
}

.source-drawer-meta {
  margin: 6px 0 0;
  font-size: 13.5px;
  color: var(--chatsr-muted);
}

.source-drawer-tabs {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 14px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.source-tab-btn {
  padding: 6px 14px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text-secondary);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.source-tab-btn.active {
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-weight: 600;
}

.source-tab-open {
  margin-left: auto;
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-accent-hover);
  text-decoration: none;
}

.source-tab-open:hover {
  text-decoration: underline;
}

.source-drawer-body {
  margin-top: 14px;
}

.source-drawer-text {
  margin: 0;
  font-size: 15px;
  line-height: 1.82;
  color: var(--chatsr-text);
}

.source-drawer-empty {
  color: var(--chatsr-muted);
  font-size: 14px;
}

.source-pdf-wrap {
  margin-top: 12px;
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

  .welcome-suggestions {
    grid-template-columns: minmax(0, 1fr);
    gap: 10px;
    margin-top: 18px;
  }

  .suggestion-card {
    padding: 14px 16px;
  }

  .composer-disclaimer {
    display: none;
  }
}
</style>
