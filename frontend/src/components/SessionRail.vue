<script setup lang="ts">
import { NButton, NDropdown, NEmpty } from "naive-ui";
import { computed, h, ref } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowDownTrayIcon,
  ChatBubbleLeftIcon,
  CheckIcon,
  EllipsisHorizontalIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
  PlusIcon,
  TrashIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import type { SessionItem } from "../types";

const props = defineProps<{
  sessions: SessionItem[];
  activeId: string;
  selectedCount: number;
  docCount: number;
  managing: boolean;
  selectedSessionIds: string[];
  compact?: boolean;
  newChatDisabled?: boolean;
}>();

const emit = defineEmits<{
  (e: "select", id: string): void;
  (e: "create"): void;
  (e: "rename", session: SessionItem): void;
  (e: "remove", session: SessionItem): void;
  (e: "clear-all"): void;
  (e: "settings"): void;
  (e: "config", id: string): void;
  (e: "toggle-manage"): void;
  (e: "toggle-select", id: string): void;
  (e: "batch-remove", ids: string[]): void;
  (e: "export-session", session: SessionItem, format: "md" | "docx"): void;
}>();

const keyword = ref("");

const filtered = computed(() => {
  const key = keyword.value.trim().toLowerCase();
  if (!key) return props.sessions;
  return props.sessions.filter((item) => item.title.toLowerCase().includes(key));
});

const manageOptions = [
  {
    label: "重命名当前会话",
    key: "rename",
    icon: () => h(PencilSquareIcon, { class: "ow-icon ow-icon-sm" }),
  },
  {
    label: "导出会话 (Markdown)",
    key: "export-md",
    icon: () => h(ArrowDownTrayIcon, { class: "ow-icon ow-icon-sm" }),
  },
  {
    label: "导出会话 (Word)",
    key: "export-docx",
    icon: () => h(ArrowDownTrayIcon, { class: "ow-icon ow-icon-sm" }),
  },
  {
    label: "删除当前会话",
    key: "remove",
    icon: () => h(TrashIcon, { class: "ow-icon ow-icon-sm" }),
  },
  { type: "divider", key: "d1" },
  {
    label: "清空全部会话",
    key: "clear",
    icon: () => h(TrashIcon, { class: "ow-icon ow-icon-sm" }),
  },
];

function onManage(key: string) {
  const current = props.sessions.find((item) => item.id === props.activeId);
  if (key === "rename" && current) emit("rename", current);
  if (key === "export-md" && current) emit("export-session", current, "md");
  if (key === "export-docx" && current) emit("export-session", current, "docx");
  if (key === "remove" && current) emit("remove", current);
  if (key === "clear") emit("clear-all");
}

function isSelected(id: string) {
  return props.selectedSessionIds.includes(id);
}

function requestBatchRemove() {
  if (!props.selectedSessionIds.length) return;
  emit("batch-remove", [...props.selectedSessionIds]);
}
</script>

<template>
  <div class="rail" :class="{ 'is-compact': compact }">
    <div v-if="compact" class="rail-cta-wrap">
      <button
        type="button"
        class="new-chat-pill is-icon-only"
        :title="newChatDisabled ? '当前已是空白新对话' : '发起新对话'"
        aria-label="发起新对话"
        :disabled="newChatDisabled"
        @click="emit('create')"
      >
        <PlusIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      </button>
    </div>

    <template v-if="!compact">
      <div class="rail-search-wrap">
        <div class="rail-search-pill">
          <MagnifyingGlassIcon class="ow-icon ow-icon-xs search-icon" aria-hidden="true" />
          <input
            v-model="keyword"
            type="text"
            class="rail-search-input"
            placeholder="搜索近期对话"
            aria-label="搜索近期对话"
          />
          <button
            v-if="keyword"
            type="button"
            class="rail-search-clear"
            aria-label="清空搜索"
            @click="keyword = ''"
          >
            <XMarkIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div class="rail-section-head">
        <span class="rail-section-label">近期对话</span>
        <div class="rail-tools">
          <NButton
            size="tiny"
            quaternary
            :disabled="!sessions.length && !managing"
            @click="emit('toggle-manage')"
          >
            <template v-if="managing" #icon>
              <CheckIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </template>
            {{ managing ? "完成" : "管理" }}
          </NButton>
          <NDropdown
            trigger="click"
            :options="manageOptions"
            :disabled="!sessions.length || managing"
            @select="onManage"
          >
            <NButton size="tiny" quaternary title="更多会话操作" aria-label="更多会话操作">
              <template #icon>
                <EllipsisHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              </template>
            </NButton>
          </NDropdown>
        </div>
      </div>

      <div v-if="managing" class="rail-batch">
        <span class="batch-count">已选 {{ selectedSessionIds.length }} 项</span>
        <NButton
          size="tiny"
          type="error"
          secondary
          :disabled="!selectedSessionIds.length"
          @click="requestBatchRemove"
        >
          <template #icon><TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
          删除选中
        </NButton>
      </div>

      <div class="session-list">
        <div
          v-for="item in filtered"
          :key="item.id"
          class="session-item"
          :class="{
            active: item.id === activeId,
            managing,
            selected: managing && isSelected(item.id),
          }"
          role="button"
          tabindex="0"
          @click="managing ? emit('toggle-select', item.id) : emit('select', item.id)"
          @keydown.enter.prevent="
            managing ? emit('toggle-select', item.id) : emit('select', item.id)
          "
        >
          <span
            v-if="managing"
            class="session-check"
            :class="{ checked: isSelected(item.id) }"
            role="checkbox"
            :aria-checked="isSelected(item.id)"
            :aria-label="`选择会话：${item.title}`"
          ></span>
          <ChatBubbleLeftIcon
            v-else
            class="ow-icon ow-icon-xs session-leading-icon"
            aria-hidden="true"
          />

          <span class="session-title" :title="item.title">{{ item.title }}</span>

          <div v-if="!managing" class="session-actions">
            <button
              type="button"
              class="session-act-btn"
              title="配置该会话检索范围"
              :aria-label="`设置会话检索范围：${item.title}`"
              @click.stop="emit('config', item.id)"
            >
              <AdjustmentsHorizontalIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
            <button
              type="button"
              class="session-act-btn is-danger"
              title="删除该会话"
              :aria-label="`删除会话：${item.title}`"
              @click.stop="emit('remove', item)"
            >
              <TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
          </div>
        </div>

        <NEmpty
          v-if="!filtered.length"
          size="small"
          :description="sessions.length ? '没有匹配的对话' : '暂无历史对话'"
          class="rail-empty"
        />
      </div>
    </template>
  </div>
</template>

<style scoped>
.rail {
  display: flex;
  flex-direction: column;
  flex: 1;
  min-height: 0;
  width: 100%;
}

.rail-cta-wrap {
  flex: none;
  margin-bottom: 14px;
}

.new-chat-pill {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  height: 46px;
  padding: 0 22px 0 16px;
  border: 0;
  border-radius: 999px;
  background: #dde3ea;
  color: var(--chatsr-text);
  font-size: 15px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.16s ease, transform 0.12s ease;
}

.new-chat-pill:hover:not(:disabled) {
  background: #d3dbe5;
}

.new-chat-pill:active:not(:disabled) {
  transform: scale(0.98);
}

.new-chat-pill:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.new-chat-pill.is-icon-only {
  display: flex;
  width: 46px;
  height: 46px;
  padding: 0;
  margin: 0 auto;
  justify-content: center;
}

.rail-search-wrap {
  flex: none;
  padding: 4px 4px 0;
  margin-bottom: 14px;
}

.rail-search-pill {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  height: 40px;
  padding: 0 14px;
  border: 1px solid transparent;
  border-radius: 999px;
  background: #e6ecf3;
  transition: background 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}

.rail-search-pill:hover {
  background: #dfe6ef;
}

.rail-search-pill:focus-within {
  background: #ffffff;
  border-color: #a8c7fa;
  box-shadow: 0 0 0 3px rgba(26, 115, 232, 0.12);
}

.search-icon {
  flex: none;
  color: var(--chatsr-muted);
}

.rail-search-input {
  flex: 1;
  min-width: 0;
  height: 100%;
  border: 0;
  background: transparent;
  color: var(--chatsr-text);
  font-size: 14px;
  outline: none;
}

.rail-search-input::placeholder {
  color: var(--chatsr-muted);
}

.rail-search-clear {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.rail-search-clear:hover {
  background: rgba(31, 31, 31, 0.08);
  color: var(--chatsr-text);
}

.rail-section-head {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 6px 8px 14px;
}

.rail-section-label {
  font-size: 13px;
  font-weight: 600;
  color: var(--chatsr-muted);
  letter-spacing: 0.02em;
}

.rail-tools {
  display: inline-flex;
  align-items: center;
  gap: 2px;
}

.rail-batch {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  padding: 6px 10px;
  border-radius: 12px;
  background: #fce8e6;
}

.batch-count {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--chatsr-danger);
}

.session-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding-right: 2px;
}

.session-item {
  position: relative;
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  height: 44px;
  padding: 0 14px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.session-item:hover {
  background: #e2e7ee;
  color: var(--chatsr-text);
}

.session-item.active {
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
}

.session-item.selected {
  background: var(--chatsr-accent-wash);
}

.session-leading-icon {
  flex: none;
  color: var(--chatsr-muted);
  opacity: 0.8;
}

.session-item.active .session-leading-icon {
  color: var(--chatsr-accent-hover);
  opacity: 1;
}

.session-title {
  flex: 1;
  min-width: 0;
  font-size: 14.5px;
  line-height: 1.45;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.session-item.active .session-title {
  font-weight: 600;
}

.session-actions {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 2px;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.14s ease;
}

.session-item:hover .session-actions,
.session-item:focus-within .session-actions {
  opacity: 1;
  pointer-events: auto;
}

.session-act-btn {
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
  transition: background 0.14s ease, color 0.14s ease;
}

.session-act-btn:hover {
  background: rgba(31, 31, 31, 0.08);
  color: var(--chatsr-text);
}

.session-act-btn.is-danger:hover {
  background: #fce8e6;
  color: var(--chatsr-danger);
}

.session-check {
  position: relative;
  flex: none;
  width: 16px;
  height: 16px;
  border: 1.5px solid var(--chatsr-line-strong);
  border-radius: 4px;
  background: #ffffff;
}

.session-check.checked {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent);
}

.session-check.checked::after {
  content: "";
  position: absolute;
  left: 4px;
  top: 1px;
  width: 4.5px;
  height: 8.5px;
  border: solid #ffffff;
  border-width: 0 1.8px 1.8px 0;
  transform: rotate(45deg);
}

.rail-empty {
  margin-top: 28px;
}
</style>
