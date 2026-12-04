<script setup lang="ts">
import { NButton, NDrawer, NDrawerContent, NInput, NModal, useDialog, useMessage } from "naive-ui";
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowRightIcon,
  ArrowUpIcon,
  ArrowsRightLeftIcon,
  Bars3Icon,
  BookOpenIcon,
  ChatBubbleLeftRightIcon,
  ChatBubbleOvalLeftEllipsisIcon,
  DocumentTextIcon,
  MagnifyingGlassIcon,
  PaperClipIcon,
  PlusIcon,
  TrashIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import ChatBubble from "../components/ChatBubble.vue";
import SessionRail from "../components/SessionRail.vue";
import { refreshSessions } from "../bootstrap";
import { deleteChatAttachment, streamChat, uploadChatAttachment } from "../api/chat";
import {
  batchDeleteSessions,
  clearAllSessions,
  createSession,
  deleteSession,
  deleteSessionTurn,
  loadSession,
  renameSession,
} from "../api/sessions";
import { resetScopeToDefault, persistSettings, scopeTags, ui, navigate } from "../state";
import type {
  ChatAttachmentInfo,
  ChatMessage,
  ChatSource,
  SessionItem,
  SessionMemory,
} from "../types";

const messageApi = useMessage();
const dialog = useDialog();

const draft = ref("");

// 每个会话单独缓存输入框内容，切换会话或刷新页面后未发送的文字不会丢
const DRAFT_STORAGE_KEY = "chatsr:composer-drafts";
const drafts = reactive<Record<string, string>>({});
let draftPersistTimer: ReturnType<typeof setTimeout> | undefined;

try {
  const cached = window.localStorage.getItem(DRAFT_STORAGE_KEY);
  if (cached) Object.assign(drafts, JSON.parse(cached) as Record<string, string>);
} catch {
  // localStorage 不可用时退回纯内存缓存
}

/** 草稿槽位：尚未入库的新会话共用一个槽位 */
const draftKey = computed(() => ui.currentSessionId || "__new__");

function persistDrafts() {
  if (draftPersistTimer) clearTimeout(draftPersistTimer);
  draftPersistTimer = setTimeout(() => {
    try {
      const payload: Record<string, string> = {};
      for (const [key, value] of Object.entries(drafts)) {
        if (value) payload[key] = value;
      }
      window.localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // 写入失败不影响当前输入
    }
  }, 200);
}

function dropDraft(id: string) {
  delete drafts[id];
  if (draftKey.value === id) draft.value = "";
  persistDrafts();
}

watch(draft, (value) => {
  drafts[draftKey.value] = value;
  persistDrafts();
});

watch(
  () => ui.currentSessionId,
  (id, previous) => {
    if (previous) drafts[previous] = draft.value;
    draft.value = drafts[id || "__new__"] ?? "";
  },
  { immediate: true },
);

const attachment = ref<ChatAttachmentInfo | null>(null);
const attachmentInput = ref<HTMLInputElement | null>(null);
const attachmentUploading = ref(false);
const attachmentClearing = ref(false);
const scrollEl = ref<HTMLElement | null>(null);
const renameVisible = ref(false);
const renameValue = ref("");
const renameTarget = ref<SessionItem | null>(null);
const sourceDrawerVisible = ref(false);
const activeSource = ref<ChatSource | null>(null);
const sessionDrawerVisible = ref(false);
const sessionManaging = ref(false);
const selectedSessionIds = ref<string[]>([]);
const railCollapsed = ref(false);
const viewportWidth = ref(typeof window === "undefined" ? 1440 : window.innerWidth);

const isMobile = computed(() => viewportWidth.value <= 1260);
const railVisible = computed(() => !isMobile.value && !railCollapsed.value);

function openSource(source: ChatSource) {
  activeSource.value = source;
  sourceDrawerVisible.value = true;
}

let controller: AbortController | null = null;
let scrollScheduled = false;

const currentTitle = computed(() => {
  const current = ui.sessions.find((item) => item.id === ui.currentSessionId);
  return current?.title || "新对话";
});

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
  attachment.value
    ? "针对上传文件提问，Enter 发送，Shift + Enter 换行"
    : "基于文献提问，Enter 发送，Shift + Enter 换行",
);

const kbToggleTitle = computed(() =>
  ui.kbRetrievalEnabled
    ? "已开启：由模型根据会话记忆判断本轮是否需要检索文献库"
    : "已关闭：不检索知识库，只用模型通用知识与当前会话记忆回答",
);

function toggleKbRetrieval() {
  if (ui.streaming || attachment.value) return;
  ui.kbRetrievalEnabled = !ui.kbRetrievalEnabled;
  persistSettings();
}

function pickAttachment() {
  if (ui.streaming || attachmentUploading.value) return;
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
    text: "这批文献里，检索增强生成主要解决什么问题？",
    icon: ChatBubbleLeftRightIcon,
  },
  {
    text: "对比各篇论文的实验设置与评价指标。",
    icon: ArrowsRightLeftIcon,
  },
  {
    text: "有哪些工作讨论了跨模态对齐？给出出处。",
    icon: MagnifyingGlassIcon,
  },
  {
    text: "总结文献中关于长文档切分的做法。",
    icon: DocumentTextIcon,
  },
];

function scrollToBottom(force = false) {
  if (scrollScheduled) return;
  scrollScheduled = true;
  requestAnimationFrame(async () => {
    scrollScheduled = false;
    if (!force && !scrollEl.value) return;
    await nextTick();
    const el = scrollEl.value;
    if (!el) return;
    el.scrollTop = ui.messages.length ? el.scrollHeight : 0;
  });
}

watch(
  () => ui.messages.length,
  (length) => {
    if (!length) scrollToBottom(true);
  },
);

async function ensureSession(): Promise<string> {
  if (ui.currentSessionId) return ui.currentSessionId;
  const id = await createSession();
  ui.currentSessionId = id;
  await refreshSessions();
  return id;
}

function applySessionMemory(memory?: SessionMemory) {
  const scope = memory?.scope;
  if (!scope || !Object.keys(scope).length) {
    // 旧会话没有结构化记忆时回到全库检索，避免沿用上一个会话的检索范围
    resetScopeToDefault();
    return;
  }
  ui.selectedPaths = [...(scope.selected_doc_paths ?? [])];
  ui.scopeTagsText = (scope.tags ?? []).join("，");
  ui.yearFrom = scope.year_from ?? null;
  ui.yearTo = scope.year_to ?? null;
  ui.favoriteOnly = Boolean(scope.favorite_only);
}

async function openSession(id: string) {
  sessionDrawerVisible.value = false;
  if (ui.streaming || id === ui.currentSessionId) return;
  clearAttachmentSilently();
  ui.currentSessionId = id;
  try {
    const payload = await loadSession(id);
    ui.messages = payload.messages;
    applySessionMemory(payload.memory);
  } catch {
    ui.messages = [];
    messageApi.error("加载会话消息失败");
  }
  scrollToBottom(true);
}

async function newSession() {
  if (ui.streaming) return;
  sessionDrawerVisible.value = false;
  sessionManaging.value = false;
  selectedSessionIds.value = [];
  clearAttachmentSilently();  try {
    const id = await createSession();
    ui.currentSessionId = id;
    ui.settingsSessionId = "";
    ui.messages = [];
    resetScopeToDefault();
    await refreshSessions();
  } catch {
    messageApi.error("新建会话失败");
  }
}

async function configureSession(id: string) {
  if (ui.streaming) return;
  sessionDrawerVisible.value = false;
  ui.currentSessionId = id;
  ui.settingsSessionId = id;
  navigate("settings");
}

async function openCurrentSettings() {
  if (ui.streaming) return;
  sessionDrawerVisible.value = false;
  const id = await ensureSession();
  ui.settingsSessionId = id;
  navigate("settings");
}

function openSessionDrawer() {
  sessionDrawerVisible.value = true;
}

function toggleRail() {
  if (isMobile.value) {
    openSessionDrawer();
    return;
  }
  railCollapsed.value = !railCollapsed.value;
}

function handleViewportResize() {
  viewportWidth.value = window.innerWidth;
}

async function resetSession() {
  if (ui.streaming) return;
  sessionManaging.value = false;
  selectedSessionIds.value = [];
  clearAttachmentSilently();  const previous = ui.currentSessionId;
  if (previous) {
    try {
      await deleteSession(previous);
    } catch {
      messageApi.error("清空会话失败");
      return;
    }
    dropDraft(previous);
  }
  try {
    const id = await createSession();
    ui.currentSessionId = id;
    ui.settingsSessionId = "";
    ui.messages = [];
    resetScopeToDefault();
    await refreshSessions();
  } catch {
    messageApi.error("新建会话失败");
  }
}

async function send() {
  if (!canSend.value) return;
  const text = draft.value.trim();
  const currentAttachment = attachment.value;
  draft.value = "";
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
  // 必须用 reactive 包一层：直接 push 原始对象后，局部变量上的赋值不会触发视图更新。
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
        attachmentId: currentAttachment?.id ?? null,
      },
      {
        onProgress: (text) => {
          assistant.status = text;
        },
        onDelta: (chunk) => {
          assistant.content += chunk;
          assistant.status = undefined;
          scrollToBottom();
        },
        onDone: (event) => {
          assistant.pending = false;
          assistant.status = undefined;
          if (event.images?.length) {
            assistant.images = event.images;
          }
          if (event.sources?.length) {
            assistant.sources = event.sources;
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
      assistant.content = (error as Error)?.message || "请求失败";
    }
  } finally {
    ui.streaming = false;
    controller = null;
    scrollToBottom(true);
    refreshSessions();
  }
}

function stop() {
  controller?.abort();
}

function useSuggestion(text: string) {
  draft.value = text;
}

function openRename(session: SessionItem) {
  renameTarget.value = session;
  renameValue.value = session.title;
  renameVisible.value = true;
}

async function confirmRename() {
  const target = renameTarget.value;
  const title = renameValue.value.trim();
  if (!target || !title) return;
  try {
    await renameSession(target.id, title.slice(0, 100));
    renameVisible.value = false;
    await refreshSessions();
    messageApi.success("会话已重命名");
  } catch {
    messageApi.error("重命名失败");
  }
}

function toggleSessionManage() {
  sessionManaging.value = !sessionManaging.value;
  if (!sessionManaging.value) selectedSessionIds.value = [];
}

function toggleSessionSelect(id: string) {
  const exists = selectedSessionIds.value.includes(id);
  selectedSessionIds.value = exists
    ? selectedSessionIds.value.filter((item) => item !== id)
    : [...selectedSessionIds.value, id];
}

function confirmBatchRemove(ids: string[]) {
  if (!ids.length) return;
  if (ui.streaming && ids.includes(ui.currentSessionId)) {
    messageApi.warning("当前会话正在生成回答，请先停止当前回答再删除");
    return;
  }
  dialog.warning({
    title: `删除 ${ids.length} 个会话`,
    content: "选中的会话及其全部问答记录会被删除，该操作不可撤销。",
    positiveText: "删除选中",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        const result = await batchDeleteSessions(ids);
        const deletedIds = result.deleted_ids ?? [];
        deletedIds.forEach(dropDraft);
        sessionManaging.value = false;
        selectedSessionIds.value = [];
        if (deletedIds.includes(ui.currentSessionId)) {
          ui.currentSessionId = "";
          ui.settingsSessionId = "";
          ui.messages = [];
          await refreshSessions();
          await ensureSession();
          ui.messages = [];
        } else {
          await refreshSessions();
        }
        messageApi.success(`已删除 ${result.deleted_count ?? deletedIds.length} 个会话`);
      } catch {
        messageApi.error("批量删除失败");
      }
    },
  });
}

function confirmRemove(session: SessionItem) {
  if (ui.streaming && session.id === ui.currentSessionId) {
    messageApi.warning("回答生成中，请先停止当前回答再删除会话");
    return;
  }
  dialog.warning({
    title: "删除会话",
    content: `确定删除「${session.title}」？该会话的问答记录会一并移除。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        await deleteSession(session.id);
        dropDraft(session.id);
        if (ui.currentSessionId === session.id) {
          ui.currentSessionId = "";
          ui.messages = [];
          await refreshSessions();
          await ensureSession();
          ui.messages = [];
        } else {
          await refreshSessions();
        }
        messageApi.success("会话已删除");
      } catch {
        messageApi.error("删除失败");
      }
    },
  });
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

function confirmClearCurrent() {
  dialog.warning({
    title: "清空当前对话",
    content: "当前会话的全部问答记录将被清空，是否继续？",
    positiveText: "清空",
    negativeText: "取消",
    onPositiveClick: resetSession,
  });
}

function confirmClearAll() {
  dialog.warning({
    title: "清空全部会话",
    content: "全部历史会话都会被删除，该操作不可撤销。",
    positiveText: "全部清空",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        await clearAllSessions();
        ui.sessions = [];
        for (const key of Object.keys(drafts)) delete drafts[key];
        persistDrafts();
        ui.currentSessionId = "";
        ui.messages = [];
        await newSession();
        messageApi.success("已清空全部会话");
      } catch {
        messageApi.error("清空失败");
      }
    },
  });
}

onMounted(async () => {
  viewportWidth.value = window.innerWidth;
  window.addEventListener("resize", handleViewportResize);
  await refreshSessions();
  if (ui.currentSessionId) {
    try {
      const payload = await loadSession(ui.currentSessionId);
      ui.messages = payload.messages;
      applySessionMemory(payload.memory);
    } catch {
      ui.messages = [];
    }
  } else if (ui.sessions.length) {
    ui.currentSessionId = ui.sessions[0].id;
    try {
      const payload = await loadSession(ui.currentSessionId);
      ui.messages = payload.messages;
      applySessionMemory(payload.memory);
    } catch {
      ui.messages = [];
    }
  } else {
    await newSession();
  }
  scrollToBottom(true);
});

// 切页时中断仍在进行的流式请求，避免返回后消息列表与后端记录不一致
onBeforeUnmount(() => {
  window.removeEventListener("resize", handleViewportResize);
  controller?.abort();
  ui.streaming = false;
});
</script>

<template>
  <div class="chat-shell" :class="{ 'rail-collapsed': !railVisible }">
    <aside class="chat-sidebar" aria-label="历史会话">
      <SessionRail
        :sessions="ui.sessions"
        :active-id="ui.currentSessionId"
        :selected-count="ui.selectedPaths.length"
        :doc-count="ui.docs.length"
        :managing="sessionManaging"
        :selected-session-ids="selectedSessionIds"
        :collapsible="!isMobile"
        @select="openSession"
        @create="newSession"
        @rename="openRename"
        @remove="confirmRemove"
        @clear-all="confirmClearAll"
        @config="configureSession"
        @settings="openCurrentSettings"
        @toggle-manage="toggleSessionManage"
        @toggle-select="toggleSessionSelect"
        @batch-remove="confirmBatchRemove"
        @collapse="railCollapsed = true"
      />
    </aside>

    <div class="chat-page">
    <header class="chat-topbar">
      <div class="chat-topbar-left">
        <button
          v-if="isMobile"
          class="rail-toggle"
          type="button"
          aria-label="打开历史会话"
          title="历史会话"
          @click="toggleRail"
        >
          <Bars3Icon class="ow-icon ow-icon-md" aria-hidden="true" />
        </button>
        <button
          v-else-if="!railVisible"
          class="rail-toggle rail-expand"
          type="button"
          aria-label="展开历史会话"
          title="展开历史会话"
          @click="toggleRail"
        >
          <Bars3Icon class="ow-icon ow-icon-md" aria-hidden="true" />
        </button>
      </div>
      <div class="chat-heading">
        <h1 class="chat-title">{{ currentTitle }}</h1>
        <span v-if="attachment" class="attachment-mode-pill">
          <PaperClipIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          附件模式 · 仅本次文件
        </span>
      </div>
      <div class="chat-actions">
        <span v-if="ui.streaming" class="live-indicator">
          <span class="live-dot"></span>
          正在生成回答
        </span>
        <NButton size="small" quaternary @click="confirmClearCurrent">
          <template #icon><TrashIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          清空
        </NButton>
        <NButton size="small" type="primary" @click="newSession">
          <template #icon><PlusIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          新建
        </NButton>
      </div>
    </header>

    <div ref="scrollEl" class="chat-scroll">
      <div class="chat-stream">
        <div v-if="!ui.messages.length" class="welcome">
          <div class="welcome-seal" aria-hidden="true">
            <ChatBubbleOvalLeftEllipsisIcon class="ow-icon ow-icon-xl" />
          </div>
          <p class="welcome-kicker">
            LOCAL CORPUS · 语料 {{ ui.status.corpusCount }} 篇 · {{ ui.status.chunkCount }} 片段
          </p>
          <h2 class="welcome-title">从文献中，找到有出处的答案</h2>
          <p class="welcome-desc">
            在「检索配置」里限定文献、标签与年份，答案会落到章节与页码级的引用。没有证据时，它应当拒答，而不是替你补写。
          </p>
          <div class="suggestions">
            <button
              v-for="item in suggestions"
              :key="item.text"
              type="button"
              class="suggestion"
              @click="useSuggestion(item.text)"
            >
              <span class="suggestion-mark" aria-hidden="true">
                <component :is="item.icon" class="ow-icon ow-icon-sm" />
              </span>
              <span class="suggestion-text">{{ item.text }}</span>
              <span class="suggestion-arrow" aria-hidden="true">
                <ArrowRightIcon class="ow-icon ow-icon-sm" />
              </span>
            </button>
          </div>
        </div>

        <ChatBubble
          v-for="(item, index) in ui.messages"
          :key="`${ui.currentSessionId || 'draft'}-${index}`"
          :message="item"
          :can-delete="!ui.streaming"
          @open-source="openSource"
          @delete-turn="confirmDeleteTurn(index)"
        />
      </div>
    </div>

    <footer class="composer">
      <div class="composer-box">
        <div v-if="attachment" class="composer-attachment">
          <span class="attachment-icon" aria-hidden="true">
            <DocumentTextIcon class="ow-icon ow-icon-sm" />
          </span>
          <div class="attachment-text">
            <p class="attachment-name">{{ attachment.filename }}</p>
            <p class="attachment-meta">{{ attachmentMeta }}</p>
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
        <div v-if="attachment" class="attachment-mode-note">
          附件模式：本轮只解析该文件，<strong>不检索知识库</strong>
        </div>
        <NInput
          v-model:value="draft"
          type="textarea"
          :placeholder="composerPlaceholder"
          :autosize="{ minRows: 1, maxRows: 6 }"
          :disabled="ui.streaming"
          :bordered="false"
          @keydown.enter.exact.prevent="send"
        />
        <div class="composer-bar">
          <div class="composer-tools">
            <input
              ref="attachmentInput"
              class="attachment-input"
              type="file"
              accept=".pdf,.docx,.md,.markdown,.txt"
              @change="onAttachmentChange"
            />
            <button
              v-if="!attachment"
              class="composer-chip kb-toggle"
              :class="{ 'is-on': ui.kbRetrievalEnabled }"
              type="button"
              :disabled="ui.streaming"
              :aria-pressed="ui.kbRetrievalEnabled"
              :title="kbToggleTitle"
              @click="toggleKbRetrieval"
            >
              <BookOpenIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              知识库检索
              <span class="kb-toggle-switch" aria-hidden="true">
                <span class="kb-toggle-thumb"></span>
              </span>
            </button>
            <button
              class="composer-chip"
              type="button"
              :disabled="ui.streaming || attachmentUploading"
              @click="pickAttachment"
            >
              <PaperClipIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              {{ attachmentUploading ? "解析中…" : attachment ? "更换附件" : "上传文件" }}
            </button>
            <button
              v-if="!attachment"
              class="composer-chip composer-chip-settings"
              type="button"
              :disabled="ui.streaming"
              @click="openCurrentSettings"
            >
              <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              检索范围
            </button>
            <span v-if="!attachment" class="composer-hint">
              文献 {{ ui.selectedPaths.length }} / {{ ui.docs.length }} · {{ ui.maxLength }} tokens
            </span>
            <span v-else class="composer-hint">附件问答不走知识库检索</span>
          </div>
          <div class="composer-actions">
            <button
              type="button"
              class="send-btn"
              :class="{ 'is-streaming': ui.streaming }"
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
    </footer>
    </div>
  </div>

  <NDrawer
    v-model:show="sessionDrawerVisible"
    placement="left"
    :width="348"
    :z-index="1300"
    class="session-drawer"
  >
    <div class="drawer-shell">
      <SessionRail
        drawer
        :sessions="ui.sessions"
        :active-id="ui.currentSessionId"
        :selected-count="ui.selectedPaths.length"
        :doc-count="ui.docs.length"
        :managing="sessionManaging"
        :selected-session-ids="selectedSessionIds"
        @select="openSession"
        @create="newSession"
        @rename="openRename"
        @remove="confirmRemove"
        @clear-all="confirmClearAll"
        @config="configureSession"
        @settings="openCurrentSettings"
        @toggle-manage="toggleSessionManage"
        @toggle-select="toggleSessionSelect"
        @batch-remove="confirmBatchRemove"
      />
    </div>
  </NDrawer>

    <NDrawer
      v-model:show="sourceDrawerVisible"
      placement="right"
      :width="440"
      :z-index="1300"
      :auto-focus="false"
    >
      <NDrawerContent v-if="activeSource" closable>
        <template #header>
          <div class="source-drawer-head">
            <p class="source-drawer-kicker">REFERENCE · 引用原文</p>
            <p class="source-drawer-number">[{{ activeSource.index }}]</p>
          </div>
        </template>
        <h2 class="source-drawer-title">{{ activeSource.doc_title }}</h2>
        <p class="source-drawer-meta">
          {{ activeSource.section_title }}
          <span v-if="activeSource.page"> · 第 {{ activeSource.page }} 页</span>
        </p>
        <div class="source-drawer-body">
          <p v-if="activeSource.text" class="source-drawer-text">{{ activeSource.text }}</p>
          <p v-else class="source-drawer-empty">该来源没有可展示的原文段。</p>
        </div>
      </NDrawerContent>
    </NDrawer>

    <NModal v-model:show="renameVisible" preset="card" style="width: 420px" title="重命名会话">
      <NInput
        v-model:value="renameValue"
        maxlength="100"
        show-count
        placeholder="输入新的会话标题"
        @keydown.enter.prevent="confirmRename"
      />
      <div class="modal-actions">
        <NButton size="small" quaternary @click="renameVisible = false">取消</NButton>
        <NButton size="small" type="primary" @click="confirmRename">保存</NButton>
      </div>
    </NModal>
</template>

<style scoped>
.chat-page {
  display: grid;
  grid-template-columns: 430px minmax(0, 1fr);
  gap: 16px;
  height: calc(100vh - 60px);
  padding: 18px 24px 16px;
  margin: 0 auto;
}

.chat-panel {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  background: #fff;
  border: 1px solid #e6ecf0;
  border-radius: 14px;
  box-shadow: 0 1px 2px rgba(23, 34, 43, 0.04);
  overflow: hidden;
}

.chat-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding: 16px 22px 14px;
  border-bottom: 1px solid #f0f4f4;
}

.head-left {
  min-width: 0;
}

.chat-title {
  margin: 0;
  font-size: 17px;
  font-weight: 650;
  letter-spacing: -0.01em;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.head-actions {
  flex: none;
}

.chat-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 22px 22px 8px;
  background: linear-gradient(180deg, #fbfcfc 0%, #ffffff 60%);
}

.chat-stream {
  max-width: 900px;
  margin: 0 auto;
}

.welcome {
  padding: 48px 8px 32px;
  text-align: center;
}

.welcome-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 52px;
  height: 52px;
  border-radius: 14px;
  background: #0f766e;
  color: #fff;
  font-weight: 650;
  font-size: 15px;
  margin-bottom: 16px;
}

.welcome-title {
  margin: 0;
  font-size: 17px;
  font-weight: 600;
  color: #111827;
}

.welcome-desc {
  margin: 8px auto 0;
  max-width: 560px;
  font-size: 13px;
  line-height: 1.7;
  color: #4b5563;
}

.suggestions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
  margin-top: 28px;
}

.suggestion {
  border: 1px solid #e2e8ec;
  background: #fff;
  color: #374151;
  border-radius: 10px;
  padding: 8px 12px;
  font-size: 13px;
  cursor: pointer;
  transition: border-color 0.15s ease, background 0.15s ease;
}

.suggestion:hover {
  border-color: #bcd8d3;
  background: #f5fbf9;
}

.composer {
  border-top: 1px solid #f0f4f4;
  padding: 12px 22px 14px;
  background: #fff;
}

.composer-box {
  max-width: 900px;
  margin: 0 auto;
  border: 1px solid #e2e8ec;
  border-radius: 12px;
  padding: 8px 10px 6px;
  background: #fff;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.composer-box:focus-within {
  border-color: #9ccbc2;
  box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.08);
}

.composer-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 4px 0;
}

.composer-hint {
  font-size: 12.5px;
  color: #6b7280;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.composer-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: none;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 16px;
}

@media (min-width: 901px) and (max-width: 1180px) {
  .chat-page {
    grid-template-columns: 350px minmax(0, 1fr);
  }
}

@media (max-width: 900px) {
  .chat-page {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto minmax(0, 1fr);
    gap: 10px;
    height: calc(100vh - 60px);
    padding: 10px 12px;
  }

  .chat-panel {
    min-height: 0;
  }

  .chat-head {
    padding: 12px 14px 10px;
  }

  .chat-scroll {
    padding: 16px 14px 6px;
  }

  .composer {
    padding: 10px 14px 12px;
  }

  .bubble {
    max-width: 100%;
  }
}

.source-drawer-kicker {
  margin: 0;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: #0f766e;
  text-transform: uppercase;
}

.source-drawer-title {
  margin: 4px 0 6px;
  font-size: 17px;
  line-height: 1.4;
  color: #16262c;
  word-break: break-word;
}

.source-drawer-meta {
  margin: 0;
  font-size: 13px;
  color: #6b7d85;
  line-height: 1.5;
}

.source-drawer-body {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px dashed #e2eaea;
}

.source-drawer-text {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.85;
  color: #2c3c43;
  white-space: pre-wrap;
  word-break: break-word;
}

.source-drawer-empty {
  margin: 0;
  font-size: 13px;
  color: #8a9aa1;
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.chat-page {
  grid-template-columns: 350px minmax(0, 1fr);
  gap: 18px;
  height: calc(100vh - var(--app-header-h));
  padding: 20px 30px 18px;
}

.chat-panel {
  background: var(--chatsr-surface);
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-shell);
  box-shadow: var(--chatsr-shadow-card);
}

.chat-head {
  padding: 15px 22px 13px;
  border-bottom: 1px solid var(--chatsr-line);
  background: linear-gradient(180deg, rgba(255, 253, 248, 0.7), rgba(252, 251, 246, 0.96));
}

.chat-title {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 22px;
  font-weight: 600;
  line-height: 1.3;
  letter-spacing: 0;
  color: var(--chatsr-text);
}

.head-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}

.live-indicator {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--chatsr-accent);
  white-space: nowrap;
}

.live-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--chatsr-accent);
  animation: live-pulse 1.6s ease-in-out infinite;
}

@keyframes live-pulse {
  0%,
  100% {
    opacity: 0.35;
    transform: scale(0.8);
  }
  50% {
    opacity: 1;
    transform: scale(1);
  }
}

.chat-scroll {
  padding: 24px 26px 8px;
  background:
    linear-gradient(180deg, #faf8f1 0%, var(--chatsr-surface) 36%),
    var(--chatsr-surface);
}

.chat-stream {
  max-width: 860px;
}

.welcome {
  max-width: 780px;
  padding: 44px 4px 34px;
  text-align: left;
}

.welcome-seal {
  display: grid;
  place-items: center;
  width: 45px;
  height: 51px;
  margin-bottom: 18px;
  border: 1px solid var(--chatsr-accent);
  border-radius: 2px;
  color: var(--chatsr-accent);
  font-family: var(--chatsr-font-display);
  font-size: 24px;
  line-height: 1;
  background: rgba(252, 251, 246, 0.7);
  box-shadow: inset 0 0 0 4px var(--chatsr-surface), inset 0 0 0 5px rgba(46, 90, 68, 0.18);
}

.welcome-kicker {
  margin: 0 0 9px;
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  line-height: 1.5;
  letter-spacing: 0.13em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.welcome-title {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 29px;
  font-weight: 600;
  line-height: 1.35;
  letter-spacing: 0;
  color: var(--chatsr-text);
}

.welcome-desc {
  max-width: 600px;
  margin: 10px 0 0;
  font-size: 14px;
  line-height: 1.85;
  color: var(--chatsr-muted);
}

.suggestions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  justify-content: stretch;
  gap: 8px;
  max-width: 760px;
  margin-top: 28px;
}

.suggestion {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-raised);
  color: var(--chatsr-text-secondary);
  padding: 12px 12px 12px 13px;
  text-align: left;
  transition:
    border-color 0.16s ease,
    background 0.16s ease,
    transform 0.16s ease;
}

.suggestion:hover {
  border-color: rgba(46, 90, 68, 0.38);
  background: var(--chatsr-accent-wash);
  transform: translateY(-1px);
}

.suggestion-mark {
  flex: none;
  display: grid;
  place-items: center;
  width: 21px;
  height: 23px;
  margin-top: 1px;
  border: 1px solid rgba(154, 97, 40, 0.35);
  border-radius: 2px;
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-display);
  font-size: 12.5px;
  line-height: 1;
}

.suggestion-text {
  font-size: 13px;
  line-height: 1.65;
}

.suggestion-arrow {
  flex: none;
  display: inline-flex;
  align-items: center;
  margin-left: auto;
  color: var(--chatsr-faint);
  font-size: 13px;
  line-height: 1.65;
}

.composer {
  padding: 13px 26px 16px;
  border-top: 1px solid var(--chatsr-line);
  background: var(--chatsr-surface);
}

.composer-box {
  max-width: 860px;
  border: 1px solid var(--chatsr-line-strong);
  border-radius: 6px;
  background: var(--chatsr-surface-raised);
  padding: 9px 12px 7px;
  box-shadow: inset 0 1px 2px rgba(31, 45, 35, 0.035);
}

.composer-box:focus-within {
  border-color: var(--chatsr-accent);
  box-shadow: 0 0 0 3px var(--chatsr-accent-faint);
}

.composer-bar {
  padding: 5px 3px 0;
}

.composer-hint {
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  letter-spacing: 0.02em;
  color: var(--chatsr-faint);
}

.source-drawer-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 14px;
  width: 100%;
}

.source-drawer-kicker {
  margin: 0;
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  font-weight: 500;
  letter-spacing: 0.15em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.source-drawer-number {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 18px;
  color: var(--chatsr-citation);
}

.source-drawer-title {
  margin: 3px 0 8px;
  font-family: var(--chatsr-font-display);
  font-size: 24px;
  font-weight: 600;
  line-height: 1.4;
  letter-spacing: 0;
  color: var(--chatsr-text);
  word-break: break-word;
}

.source-drawer-meta {
  margin: 0;
  font-size: 13px;
  color: var(--chatsr-muted);
  line-height: 1.6;
}

.source-drawer-body {
  margin-top: 18px;
  padding-top: 16px;
  border-top: 1px solid var(--chatsr-line);
}

.source-drawer-text {
  margin: 0;
  font-size: 14.5px;
  line-height: 1.95;
  color: var(--chatsr-text-secondary);
  white-space: pre-wrap;
  word-break: break-word;
}

.source-drawer-empty {
  margin: 0;
  font-size: 13px;
  color: var(--chatsr-muted);
}

:deep(.n-drawer-header) {
  padding: 20px 22px 14px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

:deep(.n-drawer-body-content-wrapper) {
  padding: 18px 22px 28px;
}

@media (min-width: 901px) and (max-width: 1180px) {
  .chat-page {
    grid-template-columns: 315px minmax(0, 1fr);
    gap: 14px;
    padding: 16px 20px;
  }

  .chat-head {
    padding: 13px 18px 11px;
  }

  .chat-scroll {
    padding: 20px 20px 8px;
  }

  .composer {
    padding: 11px 20px 14px;
  }
}

@media (max-width: 900px) {
  .chat-page {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto minmax(0, 1fr);
    gap: 10px;
    height: calc(100vh - var(--app-header-h));
    padding: 10px 12px;
  }

  .chat-panel {
    border-radius: 10px;
  }

  .chat-head {
    padding: 11px 14px 9px;
  }

  .chat-title {
    font-size: 19px;
  }

  .chat-scroll {
    padding: 18px 14px 6px;
  }

  .welcome {
    padding: 14px 2px 15px;
  }

  .welcome-seal {
    display: none;
  }

  .welcome-title {
    font-size: 23px;
    line-height: 1.3;
  }

  .welcome-kicker {
    margin-bottom: 5px;
    font-size: 11.5px;
  }

  .welcome-desc {
    display: none;
  }

  .suggestions {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
    margin-top: 10px;
  }

  .suggestion {
    gap: 7px;
    padding: 8px 9px;
  }

  .suggestion-mark {
    width: 18px;
    height: 20px;
    margin-top: 0;
    font-size: 11.5px;
  }

  .suggestion-text {
    font-size: 12.5px;
    line-height: 1.45;
  }

  .composer {
    padding: 10px 14px 12px;
  }

  .live-indicator {
    display: none;
  }
}

@media (max-width: 600px) {
  .suggestions {
    grid-template-columns: minmax(0, 1fr);
  }
}

/* ── DeepSeek-style reading canvas ─────────────────────────────────────── */
.chat-page {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 0;
  width: 100%;
  max-width: none;
  height: calc(100vh - var(--app-header-h));
  margin: 0 auto;
  padding: 0 30px 16px;
}

.chat-topbar {
  flex: none;
  display: flex;
  align-items: center;
  gap: 14px;
  width: 100%;
  margin: 0 auto;
  padding: 14px 0;
}

.chat-topbar-left {
  flex: none;
  display: flex;
  align-items: center;
  min-width: 0;
}

.rail-toggle {
  flex: none;
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  margin-top: 1px;
  border: 1px solid rgba(255, 255, 255, 0.65);
  border-radius: 11px;
  background: rgba(255, 255, 255, 0.36);
  color: var(--chatsr-text-secondary);
  box-shadow:
    0 10px 22px -18px rgba(41, 64, 150, 0.36),
    inset 0 1px 0 rgba(255, 255, 255, 0.75);
  cursor: pointer;
  transition:
    background 0.16s ease,
    border-color 0.16s ease,
    color 0.16s ease;
}

.rail-toggle:hover,
.rail-toggle:focus-visible {
  border-color: rgba(77, 107, 254, 0.3);
  background: rgba(255, 255, 255, 0.62);
  color: var(--chatsr-accent);
}

.chat-heading {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  align-items: flex-start;
  min-width: 0;
  text-align: left;
}

.chat-title {
  max-width: 100%;
  margin: 0;
  overflow: hidden;
  color: var(--chatsr-text);
  font-family: var(--chatsr-font-display);
  font-size: 20px;
  font-weight: 600;
  line-height: 1.35;
  letter-spacing: 0;
  text-align: left;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chat-actions {
  display: flex;
  align-items: center;
  margin-left: auto;
  gap: 6px;
  flex: none;
}

.chat-actions .n-button {
  height: 29px;
  font-size: 12.5px;
}

.chat-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 8px 0 192px;
  background: transparent;
}

.chat-stream {
  width: 100%;
  max-width: none;
  margin: 0 auto;
}

.welcome {
  max-width: 820px;
  margin: 0 auto;
  padding: 54px 0 20px;
  text-align: center;
}

.welcome-seal {
  display: grid;
  place-items: center;
  width: 58px;
  height: 58px;
  margin: 0 auto 18px;
  border: 1px solid rgba(255, 255, 255, 0.72);
  border-radius: 17px;
  background: linear-gradient(145deg, #7d96ff 0%, #4d6bfe 52%, #7c66ff 100%);
  color: #ffffff;
  font-family: var(--chatsr-font-display);
  font-size: 22px;
  line-height: 1;
  box-shadow:
    0 20px 40px -16px rgba(77, 107, 254, 0.65),
    inset 0 1px 0 rgba(255, 255, 255, 0.38);
}

.welcome-kicker {
  margin: 0 0 9px;
  color: var(--chatsr-citation);
  font-size: 11.5px;
  line-height: 1.5;
  letter-spacing: 0.13em;
  text-transform: uppercase;
}

.welcome-title {
  margin: 0;
  color: var(--chatsr-text);
  font-family: var(--chatsr-font-display);
  font-size: 35px;
  font-weight: 500;
  line-height: 1.32;
  letter-spacing: 0;
}

.welcome-desc {
  max-width: 620px;
  margin: 12px auto 0;
  color: var(--chatsr-muted);
  font-size: 14px;
  line-height: 1.85;
}

.suggestions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  max-width: 720px;
  margin: 30px auto 0;
}

.suggestion {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 12px 13px;
  border: 1px solid rgba(255, 255, 255, 0.7);
  border-radius: 13px;
  background: rgba(255, 255, 255, 0.48);
  color: var(--chatsr-text-secondary);
  text-align: left;
  box-shadow:
    0 14px 30px -24px rgba(47, 73, 160, 0.38),
    inset 0 1px 0 rgba(255, 255, 255, 0.7);
  cursor: pointer;
  transition:
    border-color 0.16s ease,
    background 0.16s ease,
    transform 0.16s ease;
}

.suggestion:hover {
  border-color: rgba(77, 107, 254, 0.32);
  background: rgba(255, 255, 255, 0.68);
  transform: translateY(-1px);
}

/* Floating capsule composer, pinned over the reading canvas */
.composer {
  position: absolute;
  right: 0;
  bottom: 10px;
  left: 0;
  z-index: 20;
  width: auto;
  margin: 0 auto;
  padding: 0;
  border: 0;
  background: transparent;
}

.composer::before {
  content: "";
  position: absolute;
  top: -58px;
  right: 0;
  bottom: -24px;
  left: 0;
  z-index: -1;
  background: linear-gradient(
    180deg,
    rgba(238, 243, 253, 0) 0%,
    rgba(238, 243, 253, 0.68) 38%,
    rgba(238, 243, 253, 0.98) 68%,
    #edf2fc 100%
  );
  pointer-events: none;
}

.composer-box {
  width: 100%;
  max-width: none;
  margin: 0;
  padding: 10px 12px 8px;
  border: 1px solid rgba(255, 255, 255, 0.82);
  border-radius: 24px;
  background: rgba(255, 255, 255, 0.9);
  box-shadow:
    0 22px 48px -26px rgba(41, 64, 150, 0.46),
    0 4px 12px -8px rgba(41, 64, 150, 0.14),
    inset 0 1px 0 rgba(255, 255, 255, 0.9);
  backdrop-filter: blur(24px) saturate(1.1);
  transition:
    border-color 0.16s ease,
    box-shadow 0.16s ease;
}

.composer-box:focus-within {
  border-color: rgba(77, 107, 254, 0.4);
  box-shadow:
    0 0 0 3px rgba(77, 107, 254, 0.1),
    0 22px 48px -26px rgba(41, 64, 150, 0.5),
    inset 0 1px 0 rgba(255, 255, 255, 0.9);
}

.composer-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 2px 0;
}

.composer-tools {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.attachment-input {
  display: none;
}

.composer-attachment {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 2px 4px 8px;
  padding: 8px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 12px;
  background: #f9fafb;
}

.attachment-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: #fff;
  border: 1px solid var(--chatsr-line);
  color: var(--chatsr-text-secondary);
  flex: none;
}

.attachment-text {
  min-width: 0;
  flex: 1;
}

.attachment-name {
  margin: 0;
  color: var(--chatsr-text-primary);
  font-size: 13px;
  font-weight: 600;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.attachment-meta {
  margin: 2px 0 0;
  color: var(--chatsr-text-tertiary);
  font-size: 12.5px;
}

.attachment-remove {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: var(--chatsr-text-tertiary);
  cursor: pointer;
  flex: none;
}

.attachment-remove:hover,
.attachment-remove:focus-visible {
  background: #f1f3f5;
  color: var(--chatsr-text-primary);
}

.attachment-remove:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.attachment-mode-note {
  margin: 0 4px 6px;
  color: var(--chatsr-text-tertiary);
  font-size: 12.5px;
}

.attachment-mode-note strong {
  color: var(--chatsr-text-secondary);
  font-weight: 600;
}

.attachment-mode-pill {
  display: inline-flex;
  align-self: flex-start;
  align-items: center;
  gap: 5px;
  margin-top: 6px;
  padding: 3px 9px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  background: #f9fafb;
  color: var(--chatsr-text-secondary);
  font-size: 12.5px;
  width: fit-content;
}

.composer-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 26px;
  padding: 0 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  background: #f9fafb;
  color: var(--chatsr-text-secondary);
  font-size: 12.5px;
  cursor: pointer;
  white-space: nowrap;
  transition:
    background 0.16s ease,
    border-color 0.16s ease;
}

.composer-chip:hover,
.composer-chip:focus-visible {
  border-color: var(--chatsr-line-strong);
  background: #f3f4f6;
}

.composer-chip:disabled {
  cursor: not-allowed;
  opacity: 0.6;
}

.composer-chip.kb-toggle {
  gap: 7px;
  padding-right: 9px;
}

.composer-chip.kb-toggle.is-on {
  border-color: #d1d5db;
  background: #f3f4f6;
  color: var(--chatsr-text);
}

.kb-toggle-switch {
  position: relative;
  display: inline-flex;
  width: 22px;
  height: 12px;
  border-radius: 999px;
  background: #d1d5db;
  transition: background 0.16s ease;
}

.kb-toggle-thumb {
  position: absolute;
  top: 2px;
  left: 2px;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #ffffff;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.12);
  transition: transform 0.16s ease;
}

.composer-chip.kb-toggle.is-on .kb-toggle-switch {
  background: #4b5563;
}

.composer-chip.kb-toggle.is-on .kb-toggle-thumb {
  transform: translateX(10px);
}

.composer-hint {
  overflow: hidden;
  color: var(--chatsr-muted);
  font-size: 12.5px;
  letter-spacing: 0.01em;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.send-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  padding: 0;
  border: 1px solid rgba(17, 24, 39, 0.12);
  border-radius: 999px;
  background: var(--chatsr-accent);
  color: var(--chatsr-on-accent);
  cursor: pointer;
  transition:
    background 0.16s ease,
    box-shadow 0.16s ease,
    transform 0.16s ease;
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.16),
    0 1px 2px rgba(17, 24, 39, 0.16),
    0 6px 14px -4px rgba(17, 24, 39, 0.36);
}

.send-btn:hover:not(:disabled) {
  background: var(--chatsr-accent-hover);
  transform: translateY(-1px);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.18),
    0 2px 4px rgba(17, 24, 39, 0.18),
    0 10px 22px -6px rgba(17, 24, 39, 0.44);
}

.send-btn:active:not(:disabled) {
  transform: translateY(0) scale(0.97);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.12),
    0 1px 2px rgba(17, 24, 39, 0.2);
}

.send-btn:focus-visible {
  outline: none;
  box-shadow:
    0 0 0 3px var(--chatsr-accent-faint),
    0 0 0 1px rgba(255, 255, 255, 0.6),
    inset 0 1px 0 rgba(255, 255, 255, 0.16);
}

.send-btn:disabled {
  border-color: transparent;
  background: var(--chatsr-line-soft);
  color: var(--chatsr-faint);
  cursor: not-allowed;
  box-shadow: none;
}

.send-btn.is-streaming {
  background: var(--chatsr-accent);
  color: var(--chatsr-on-accent);
  box-shadow:
    0 0 0 3px var(--chatsr-accent-faint),
    inset 0 1px 0 rgba(255, 255, 255, 0.16);
}

.send-btn.is-streaming:hover {
  background: var(--chatsr-accent-hover);
  transform: translateY(-1px);
}

.send-btn.is-streaming:active {
  transform: translateY(0) scale(0.97);
}

.send-btn .ow-icon {
  width: 16px;
  height: 16px;
  color: inherit;
}

.send-stop-square {
  display: block;
  width: 12px;
  height: 12px;
  border-radius: 3px;
  background: var(--chatsr-on-accent);
  animation: stop-square-in 0.16s ease-out;
}

@keyframes stop-square-in {
  from {
    opacity: 0;
    transform: scale(0.7);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

.composer-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: none;
}

.drawer-shell {
  height: 100vh;
  padding: 14px;
}

:deep(.session-drawer .n-drawer-body-content-wrapper) {
  padding: 0;
}

@media (max-width: 900px) {
  .chat-page {
    display: flex;
    grid-template-columns: none;
    grid-template-rows: none;
    gap: 0;
    height: calc(100vh - var(--app-header-h));
    padding: 0 28px 12px;
  }

  .chat-topbar {
    gap: 10px;
    padding: 8px 0;
  }

  .chat-topbar-left {
    gap: 8px;
  }

  .rail-toggle {
    width: 32px;
    height: 32px;
    border-radius: 10px;
  }

  .chat-title {
    max-width: 100%;
    font-size: 18px;
  }

  .chat-actions .n-button {
    height: 28px;
    padding: 0 10px;
  }

  .chat-scroll {
    padding: 4px 0 156px;
  }

  .welcome {
    padding: 28px 0 14px;
  }

  .welcome-seal {
    display: none;
  }

  .welcome-title {
    font-size: 27px;
  }

  .welcome-desc {
    display: none;
  }

  .suggestions {
    gap: 6px;
    margin-top: 14px;
  }

  .suggestion {
    gap: 8px;
    padding: 8px 10px;
  }

  .composer {
    right: 28px;
    bottom: 10px;
    left: 28px;
    width: auto;
    max-width: none;
  }

  .composer-box {
    padding: 8px 10px 6px;
    border-radius: 20px;
  }

  .composer-chip {
    height: 24px;
    padding: 0 9px;
    font-size: 12.5px;
  }
}

@media (max-width: 600px) {
  .chat-page {
    padding: 0 18px 10px;
  }

  .chat-actions .n-button:first-of-type {
    display: none;
  }

  .chat-title {
    max-width: 100%;
    font-size: 17px;
  }

  .composer {
    right: 18px;
    left: 18px;
  }

  .composer-hint {
    display: none;
  }

  .suggestions {
    grid-template-columns: minmax(0, 1fr);
  }
}

/* Neutral history-rail toggle */
.rail-toggle {
  border: 1px solid var(--chatsr-line);
  border-radius: 10px;
  background: var(--chatsr-bg-deep);
  color: var(--chatsr-muted);
  box-shadow: none;
}

.rail-toggle:hover,
.rail-toggle:focus-visible {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface);
  color: var(--chatsr-text);
}

.chat-topbar-left .rail-toggle {
  flex: none;
  width: 36px;
  height: 36px;
  margin-top: 0;
}
</style>
