<script setup lang="ts">
import { NButton, NInput, NModal, useDialog, useMessage } from "naive-ui";
import { computed, onMounted, ref, watch } from "vue";

import SessionRail from "./SessionRail.vue";
import { exportSessionFile } from "../api/export";
import { refreshSessions } from "../bootstrap";
import {
  archiveSession,
  batchArchiveSessions,
  batchDeleteSessions,
  clearAllSessions,
  createSession,
  deleteSession,
  loadSession,
  renameSession,
} from "../api/sessions";
import { clearAllComposerDrafts, dropComposerDraft } from "../lib/drafts";
import {
  applySessionMemory,
  findReusableNewSession,
  isCurrentSessionEmpty,
  isNewChatDisabled,
  navigate,
  resetScopeToDefault,
  ui,
} from "../state";
import type { SessionItem } from "../types";

defineProps<{
  compact?: boolean;
  searchOpen?: boolean;
}>();

const emit = defineEmits<{
  (e: "close-search"): void;
}>();

const messageApi = useMessage();
const dialog = useDialog();

const renameVisible = ref(false);
const renameValue = ref("");
const renameTarget = ref<SessionItem | null>(null);
const sessionManaging = ref(false);
const selectedSessionIds = ref<string[]>([]);
const newChatDisabled = computed(() => isNewChatDisabled());

async function ensureSession(): Promise<string> {
  if (ui.currentSessionId) return ui.currentSessionId;
  const reusable = findReusableNewSession();
  if (reusable) {
    ui.currentSessionId = reusable.id;
    return reusable.id;
  }
  const id = await createSession();
  ui.currentSessionId = id;
  await refreshSessions();
  return id;
}

async function openSession(id: string) {
  ui.mobileSidebarOpen = false;
  if (ui.streaming) return;
  if (ui.page !== "chat") {
    navigate("chat");
  }
  if (id === ui.currentSessionId) return;
  ui.currentSessionId = id;
  try {
    const payload = await loadSession(id);
    ui.messages = payload.messages;
    applySessionMemory(payload.memory);
  } catch {
    ui.messages = [];
    messageApi.error("加载会话消息失败");
  }
}

async function newSession(navigateToChat = true) {
  if (ui.streaming) return;
  ui.mobileSidebarOpen = false;
  sessionManaging.value = false;
  selectedSessionIds.value = [];
  if (ui.showingArchivedSessions) {
    ui.showingArchivedSessions = false;
    await refreshSessions();
  }
  if (isCurrentSessionEmpty()) {
    if (navigateToChat && ui.page !== "chat") {
      navigate("chat");
    }
    return;
  }
  const existingNew = findReusableNewSession();
  if (existingNew) {
    if (navigateToChat && ui.page !== "chat") {
      navigate("chat");
    }
    await openSession(existingNew.id);
    return;
  }
  if (navigateToChat && ui.page !== "chat") {
    navigate("chat");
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

function configureSession(id: string) {
  if (ui.streaming) return;
  ui.mobileSidebarOpen = false;
  ui.currentSessionId = id;
  ui.settingsSessionId = id;
  navigate("settings");
}

async function openCurrentSettings() {
  if (ui.streaming) return;
  ui.mobileSidebarOpen = false;
  const id = await ensureSession();
  ui.settingsSessionId = id;
  navigate("settings");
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
        deletedIds.forEach(dropComposerDraft);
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
        dropComposerDraft(session.id);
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
        clearAllComposerDrafts();
        ui.currentSessionId = "";
        ui.messages = [];
        await newSession(false);
        messageApi.success("已清空全部会话");
      } catch {
        messageApi.error("清空失败");
      }
    },
  });
}

async function exportSession(session: SessionItem, format: "md" | "docx") {
  try {
    await exportSessionFile(session.id, format, session.title);
    messageApi.success(format === "md" ? "已导出会话 Markdown" : "已导出会话 Word");
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出会话失败");
  }
}

async function switchAwayFromCurrentSession() {
  if (ui.sessions.length) {
    const nextId = ui.sessions[0].id;
    ui.currentSessionId = nextId;
    try {
      const payload = await loadSession(nextId);
      ui.messages = payload.messages;
      applySessionMemory(payload.memory);
    } catch {
      ui.messages = [];
    }
    return;
  }
  ui.currentSessionId = "";
  ui.settingsSessionId = "";
  ui.messages = [];
  resetScopeToDefault();
  await ensureSession();
}

async function toggleArchivedView() {
  if (ui.streaming) return;
  ui.showingArchivedSessions = !ui.showingArchivedSessions;
  sessionManaging.value = false;
  selectedSessionIds.value = [];
  await refreshSessions();
}

async function handleArchive(session: SessionItem, archived: boolean) {
  if (archived && ui.streaming && session.id === ui.currentSessionId) {
    messageApi.warning("回答生成中，请先停止当前回答再归档");
    return;
  }
  try {
    await archiveSession(session.id, archived);
    await refreshSessions();
    if (archived && ui.currentSessionId === session.id) {
      await switchAwayFromCurrentSession();
    } else if (!archived && ui.showingArchivedSessions && ui.sessions.length === 0) {
      ui.showingArchivedSessions = false;
      await refreshSessions();
    }
    messageApi.success(archived ? "会话已归档" : "已取消归档");
  } catch {
    messageApi.error(archived ? "归档失败" : "取消归档失败");
  }
}

async function handleBatchArchive(ids: string[], archived: boolean) {
  if (!ids.length) return;
  if (archived && ui.streaming && ids.includes(ui.currentSessionId)) {
    messageApi.warning("当前会话正在生成回答，请先停止当前回答再归档");
    return;
  }
  try {
    const result = await batchArchiveSessions(ids, archived);
    const updatedIds = result.updated_ids ?? [];
    sessionManaging.value = false;
    selectedSessionIds.value = [];
    await refreshSessions();
    if (archived && updatedIds.includes(ui.currentSessionId)) {
      await switchAwayFromCurrentSession();
    } else if (!archived && ui.showingArchivedSessions && ui.sessions.length === 0) {
      ui.showingArchivedSessions = false;
      await refreshSessions();
    }
    const count = result.updated_count ?? updatedIds.length;
    messageApi.success(archived ? `已归档 ${count} 个会话` : `已取消归档 ${count} 个会话`);
  } catch {
    messageApi.error(archived ? "批量归档失败" : "批量取消归档失败");
  }
}

watch(
  () => ui.newChatSignal,
  () => {
    void newSession(true);
  },
);

onMounted(async () => {
  await refreshSessions();
  if (ui.newChatSignal > 0) {
    await newSession(true);
    return;
  }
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
    await newSession(false);
  }
});
</script>

<template>
  <SessionRail
    :sessions="ui.sessions"
    :active-id="ui.currentSessionId"
    :selected-count="ui.selectedPaths.length"
    :doc-count="ui.docs.length"
    :managing="sessionManaging"
    :selected-session-ids="selectedSessionIds"
    :compact="compact"
    :search-open="searchOpen"
    :new-chat-disabled="newChatDisabled"
    :showing-archived="ui.showingArchivedSessions"
    :archived-count="ui.archivedSessionCount"
    @close-search="emit('close-search')"
    @select="openSession"
    @create="newSession(true)"
    @rename="openRename"
    @remove="confirmRemove"
    @archive="handleArchive"
    @clear-all="confirmClearAll"
    @config="configureSession"
    @settings="openCurrentSettings"
    @toggle-manage="toggleSessionManage"
    @toggle-select="toggleSessionSelect"
    @batch-remove="confirmBatchRemove"
    @batch-archive="handleBatchArchive"
    @toggle-archived-view="toggleArchivedView"
    @export-session="exportSession"
  />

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
.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 16px;
}
</style>
