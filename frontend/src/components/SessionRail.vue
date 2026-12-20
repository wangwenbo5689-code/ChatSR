<script setup lang="ts">
import { NButton, NDropdown, NEmpty } from "naive-ui";
import { computed, h, nextTick, ref, watch } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArchiveBoxArrowDownIcon,
  ArchiveBoxIcon,
  ArrowDownTrayIcon,
  ArrowLeftIcon,
  ArrowUturnLeftIcon,
  CheckIcon,
  ChevronDownIcon,
  EllipsisVerticalIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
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
  searchOpen?: boolean;
  newChatDisabled?: boolean;
  showingArchived?: boolean;
  archivedCount?: number;
}>();

const emit = defineEmits<{
  (e: "select", id: string): void;
  (e: "create"): void;
  (e: "rename", session: SessionItem): void;
  (e: "remove", session: SessionItem): void;
  (e: "archive", session: SessionItem, archived: boolean): void;
  (e: "clear-all"): void;
  (e: "settings"): void;
  (e: "config", id: string): void;
  (e: "toggle-manage"): void;
  (e: "toggle-select", id: string): void;
  (e: "batch-remove", ids: string[]): void;
  (e: "batch-archive", ids: string[], archived: boolean): void;
  (e: "toggle-archived-view"): void;
  (e: "close-search"): void;
  (e: "export-session", session: SessionItem, format: "md" | "docx"): void;
}>();

const keyword = ref("");
const listExpanded = ref(true);
const searchInputRef = ref<HTMLInputElement | null>(null);

watch(
  () => props.searchOpen,
  (open) => {
    if (open) {
      void nextTick(() => searchInputRef.value?.focus());
    } else {
      keyword.value = "";
    }
  },
);

const filtered = computed(() => {
  const key = keyword.value.trim().toLowerCase();
  if (!key) return props.sessions;
  return props.sessions.filter((item) => item.title.toLowerCase().includes(key));
});

function isSelected(id: string) {
  return props.selectedSessionIds.includes(id);
}

function requestBatchRemove() {
  if (!props.selectedSessionIds.length) return;
  emit("batch-remove", [...props.selectedSessionIds]);
}

function requestBatchArchive() {
  if (!props.selectedSessionIds.length) return;
  emit("batch-archive", [...props.selectedSessionIds], !props.showingArchived);
}

const openMenuSessionId = ref<string | null>(null);

const itemMenuOptions = computed(() => [
  {
    label: "重命名",
    key: "rename",
    icon: () => h(PencilSquareIcon, { class: "ow-icon ow-icon-sm" }),
  },
  ...(!props.showingArchived
    ? [
        {
          label: "检索范围",
          key: "config",
          icon: () => h(AdjustmentsHorizontalIcon, { class: "ow-icon ow-icon-sm" }),
        },
      ]
    : []),
  {
    label: props.showingArchived ? "取消归档" : "归档",
    key: "archive",
    icon: () =>
      h(props.showingArchived ? ArrowUturnLeftIcon : ArchiveBoxArrowDownIcon, {
        class: "ow-icon ow-icon-sm",
      }),
  },
  {
    label: "导出 Markdown",
    key: "export-md",
    icon: () => h(ArrowDownTrayIcon, { class: "ow-icon ow-icon-sm" }),
  },
  {
    label: "导出 Word",
    key: "export-docx",
    icon: () => h(ArrowDownTrayIcon, { class: "ow-icon ow-icon-sm" }),
  },
  { type: "divider", key: "d1" },
  {
    label: "删除",
    key: "remove",
    props: { style: "color: var(--chatsr-danger)" },
    icon: () =>
      h(TrashIcon, {
        class: "ow-icon ow-icon-sm",
        style: "color: var(--chatsr-danger)",
      }),
  },
]);

function onItemMenuSelect(key: string, session: SessionItem) {
  openMenuSessionId.value = null;
  if (key === "rename") emit("rename", session);
  if (key === "config") emit("config", session.id);
  if (key === "archive") emit("archive", session, !props.showingArchived);
  if (key === "export-md") emit("export-session", session, "md");
  if (key === "export-docx") emit("export-session", session, "docx");
  if (key === "remove") emit("remove", session);
}

function onItemMenuShow(show: boolean, id: string) {
  if (show) {
    openMenuSessionId.value = id;
  } else if (openMenuSessionId.value === id) {
    openMenuSessionId.value = null;
  }
}
</script>

<template>
  <div v-if="!compact" class="rail">
    <div v-if="searchOpen" class="rail-search-wrap">
      <div class="rail-search-pill">
        <MagnifyingGlassIcon class="ow-icon ow-icon-xs search-icon" aria-hidden="true" />
        <input
          ref="searchInputRef"
          v-model="keyword"
          type="text"
          class="rail-search-input"
          :placeholder="showingArchived ? '搜索已归档对话' : '搜索对话'"
          :aria-label="showingArchived ? '搜索已归档对话' : '搜索对话'"
          @keydown.esc.prevent="emit('close-search')"
        />
        <button
          type="button"
          class="rail-search-clear"
          aria-label="关闭搜索"
          @click="keyword ? (keyword = '') : emit('close-search')"
        >
          <XMarkIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
      </div>
    </div>

    <div class="rail-section-head">
      <button
        v-if="showingArchived"
        type="button"
        class="rail-back-btn"
        title="返回全部对话"
        @click="emit('toggle-archived-view')"
      >
        <ArrowLeftIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        <span>已归档</span>
      </button>
      <button
        v-else
        type="button"
        class="rail-collapse-btn"
        :aria-expanded="listExpanded"
        @click="listExpanded = !listExpanded"
      >
        <span>全部</span>
        <ChevronDownIcon
          class="ow-icon ow-icon-xs rail-collapse-chevron"
          :class="{ 'is-collapsed': !listExpanded }"
          aria-hidden="true"
        />
      </button>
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
      </div>
    </div>

    <template v-if="listExpanded || showingArchived">
      <div v-if="managing" class="rail-batch">
        <span class="batch-count">已选 {{ selectedSessionIds.length }} 项</span>
        <div class="rail-batch-actions">
          <NButton
            size="tiny"
            secondary
            :disabled="!selectedSessionIds.length"
            @click="requestBatchArchive"
          >
            <template #icon>
              <ArrowUturnLeftIcon
                v-if="showingArchived"
                class="ow-icon ow-icon-xs"
                aria-hidden="true"
              />
              <ArchiveBoxArrowDownIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
            </template>
            {{ showingArchived ? "取消归档" : "归档" }}
          </NButton>
          <NButton
            size="tiny"
            type="error"
            secondary
            :disabled="!selectedSessionIds.length"
            @click="requestBatchRemove"
          >
            <template #icon><TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
            删除
          </NButton>
        </div>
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
            'menu-open': openMenuSessionId === item.id,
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

          <span class="session-title" :title="item.title">{{ item.title }}</span>

          <div v-if="!managing" class="session-more-wrap" @click.stop>
            <NDropdown
              trigger="click"
              placement="right-start"
              :options="itemMenuOptions"
              @select="(key) => onItemMenuSelect(String(key), item)"
              @update:show="(show) => onItemMenuShow(show, item.id)"
            >
              <button
                type="button"
                class="session-more-btn"
                title="会话操作"
                :aria-label="`会话操作：${item.title}`"
              >
                <EllipsisVerticalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              </button>
            </NDropdown>
          </div>
        </div>

        <NEmpty
          v-if="!filtered.length"
          size="small"
          :description="
            sessions.length
              ? '没有匹配的对话'
              : showingArchived
                ? '暂无已归档对话'
                : '暂无历史对话'
          "
          class="rail-empty"
        />
      </div>

      <button
        v-if="!showingArchived && (archivedCount ?? 0) > 0"
        type="button"
        class="rail-archive-toggle"
        @click="emit('toggle-archived-view')"
      >
        <ArchiveBoxIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        <span class="rail-archive-label">已归档</span>
        <span class="rail-archive-badge">{{ archivedCount }}</span>
      </button>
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
  padding: 2px 2px 0;
  margin-bottom: 10px;
}

.rail-search-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  height: 36px;
  padding: 0 12px;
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
  font-size: 13.5px;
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
  padding: 4px 4px 6px 12px;
}

.rail-collapse-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 6px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 13px;
  font-weight: 400;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease;
}

.rail-collapse-btn:hover {
  background: #f0f1f3;
  color: var(--chatsr-text);
}

.rail-collapse-chevron {
  transition: transform 0.16s ease;
}

.rail-collapse-chevron.is-collapsed {
  transform: rotate(-90deg);
}

.rail-back-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 8px 2px 4px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease;
}

.rail-back-btn:hover {
  background: #e2e7ee;
  color: var(--chatsr-text);
}

.rail-tools {
  display: inline-flex;
  align-items: center;
  gap: 2px;
}

.rail-filter-btn {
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

.rail-filter-btn:hover {
  background: #f0f1f3;
  color: var(--chatsr-text);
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
  background: #eef3fb;
}

.rail-batch-actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.batch-count {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--chatsr-text-secondary);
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
  gap: 10px;
  width: 100%;
  height: 36px;
  padding: 0 12px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.session-item:hover,
.session-item.menu-open {
  background: #f5f6f8;
  color: var(--chatsr-text);
}

.session-item.active {
  background: #f0f1f3;
  color: #1f1f1f;
}

.session-item.selected {
  background: var(--chatsr-accent-wash);
}

.session-title {
  flex: 1;
  min-width: 0;
  font-size: 14px;
  font-weight: 400;
  line-height: 1.4;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.session-item.active .session-title {
  font-weight: 500;
}

.session-more-wrap {
  flex: none;
  display: inline-flex;
  align-items: center;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.14s ease;
}

.session-item:hover .session-more-wrap,
.session-item:focus-within .session-more-wrap,
.session-item.menu-open .session-more-wrap {
  opacity: 1;
  pointer-events: auto;
}

.session-more-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: var(--chatsr-text-secondary);
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease;
}

.session-more-btn:hover,
.session-item.menu-open .session-more-btn {
  background: rgba(31, 31, 31, 0.1);
  color: var(--chatsr-text);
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

.rail-archive-toggle {
  flex: none;
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  height: 34px;
  margin-top: 4px;
  padding: 0 12px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 13px;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.rail-archive-toggle:hover {
  background: #e2e7ee;
  color: var(--chatsr-text);
}

.rail-archive-label {
  flex: 1;
  text-align: left;
}

.rail-archive-badge {
  font-size: 12px;
  font-weight: 500;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(31, 31, 31, 0.07);
  color: var(--chatsr-text-secondary);
}
</style>
