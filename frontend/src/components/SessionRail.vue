<script setup lang="ts">
import { NButton, NDropdown, NEmpty, NInput, NTooltip } from "naive-ui";
import { computed, h, ref } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArchiveBoxIcon,
  CheckIcon,
  ChevronDoubleLeftIcon,
  ChevronRightIcon,
  EllipsisHorizontalIcon,
  FolderOpenIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
  PlusIcon,
  TrashIcon,
} from "@heroicons/vue/24/outline";

import type { SessionItem } from "../types";

const props = defineProps<{
  sessions: SessionItem[];
  activeId: string;
  selectedCount: number;
  docCount: number;
  managing: boolean;
  selectedSessionIds: string[];
  drawer?: boolean;
  collapsible?: boolean;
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
  (e: "collapse"): void;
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
  <aside class="rail" :class="{ 'rail--drawer': drawer }">
    <button
      v-if="collapsible"
      class="rail-collapse"
      type="button"
      title="收起历史会话"
      aria-label="收起历史会话"
      @click="emit('collapse')"
    >
      <ChevronDoubleLeftIcon class="ow-icon ow-icon-md" aria-hidden="true" />
    </button>
    <div class="rail-head">
      <div class="rail-heading">
        <span class="rail-kicker">CHATS</span>
        <span class="rail-title">
          <ArchiveBoxIcon class="ow-icon ow-icon-sm rail-title-icon" aria-hidden="true" />
          历史会话 <span class="rail-count">{{ sessions.length }}</span>
        </span>
      </div>
      <div class="rail-tools">
        <NButton
          size="tiny"
          quaternary
          :disabled="!sessions.length && !managing"
          @click="emit('toggle-manage')"
        >
          <template v-if="managing" #icon><CheckIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
          {{ managing ? "完成" : "管理" }}
        </NButton>
        <NDropdown
          trigger="click"
          :options="manageOptions"
          :disabled="!sessions.length || managing"
          @select="onManage"
        >
          <NButton size="tiny" quaternary title="更多会话操作" aria-label="更多会话操作">
            <template #icon><EllipsisHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          </NButton>
        </NDropdown>
        <NButton size="tiny" tertiary type="primary" @click="emit('create')">
          <template #icon><PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
          新建
        </NButton>
      </div>
    </div>

    <NInput
      v-model:value="keyword"
      size="small"
      clearable
      placeholder="检索会话标题"
      class="rail-search"
    >
      <template #prefix><MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
    </NInput>

    <div v-if="managing" class="rail-batch">
      <span class="batch-count">已选 {{ selectedSessionIds.length }} 个会话</span>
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
        <NTooltip trigger="hover" placement="top-start">
          <template #trigger>
            <span class="session-title">{{ item.title }}</span>
          </template>
          {{ item.title }}
        </NTooltip>
        <span
          v-if="!managing"
          class="session-config"
          role="button"
          tabindex="0"
          title="为该会话设置检索范围"
          :aria-label="`设置会话检索范围：${item.title}`"
          @click.stop="emit('config', item.id)"
          @keydown.enter.stop.prevent="emit('config', item.id)"
        >
          <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        </span>
        <span
          v-if="!managing"
          class="session-delete"
          role="button"
          tabindex="0"
          title="删除该会话"
          :aria-label="`删除会话：${item.title}`"
          @click.stop="emit('remove', item)"
          @keydown.enter.stop.prevent="emit('remove', item)"
        >
          <TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </span>
      </div>

      <NEmpty
        v-if="!filtered.length"
        size="small"
        :description="sessions.length ? '没有匹配的会话' : '还没有会话，点右上角新建'"
        class="rail-empty"
      />
    </div>

    <div class="rail-foot">
      <button class="scope-entry" type="button" @click="emit('settings')">
        <span class="scope-entry-icon" aria-hidden="true">
          <FolderOpenIcon class="ow-icon ow-icon-md" />
        </span>
        <span class="scope-entry-text">
          <span class="scope-entry-label">检索配置</span>
          <span class="scope-entry-meta">文档 {{ selectedCount }} / {{ docCount }} 篇</span>
        </span>
        <span class="scope-entry-arrow" aria-hidden="true">
          <ChevronRightIcon class="ow-icon ow-icon-sm" />
        </span>
      </button>
    </div>
  </aside>
</template>

<style scoped>
.rail {
  position: relative;
  display: flex;
  flex-direction: column;
  min-height: 0;
  background: #fff;
  border: 1px solid #e6ecf0;
  border-radius: 14px;
  padding: 14px 12px 10px;
  box-shadow: 0 1px 2px rgba(23, 34, 43, 0.04);
}

.rail-collapse {
  position: absolute;
  top: 18px;
  right: 12px;
  z-index: 2;
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  padding: 0;
  border: 1px solid var(--chatsr-line);
  border-radius: 10px;
  background: var(--chatsr-bg-deep);
  color: var(--chatsr-muted);
  cursor: pointer;
  transition:
    background 0.16s ease,
    border-color 0.16s ease,
    color 0.16s ease;
}

.rail-collapse:hover,
.rail-collapse:focus-visible {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface);
  color: var(--chatsr-text);
}

.rail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 0 4px 10px;
}

.rail-tools {
  display: flex;
  align-items: center;
  gap: 4px;
  flex: none;
}

.rail-title {
  font-size: 13px;
  font-weight: 600;
  color: #374151;
  letter-spacing: 0.02em;
}

.rail-search {
  margin-bottom: 10px;
}

.rail-batch {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 8px;
  margin-bottom: 8px;
  border: 1px solid #f0d9d9;
  border-radius: 8px;
  background: #fffafa;
}

.batch-count {
  font-size: 12.5px;
  color: #7c6a6a;
}

.rail-foot {
  flex: none;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid #eef3f3;
}

.scope-entry {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  border: 1px solid #d9ece7;
  background: #f4faf8;
  border-radius: 10px;
  padding: 8px 10px;
  cursor: pointer;
  text-align: left;
  transition: border-color 0.15s ease, background 0.15s ease;
}

.scope-entry:hover {
  border-color: #a9d3ca;
  background: #e8f4f1;
}

.scope-entry-icon {
  flex: none;
  width: 24px;
  height: 24px;
  border-radius: 7px;
  background: #fff;
  border: 1px solid #d9ece7;
  color: #0f766e;
  font-size: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.scope-entry-text {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
  flex: 1;
}

.scope-entry-label {
  font-size: 13px;
  font-weight: 600;
  color: #0b5f58;
}

.scope-entry-meta {
  font-size: 12.5px;
  color: #4b5563;
}

.scope-entry-arrow {
  flex: none;
  color: #9ccbc2;
  font-size: 14px;
}

.session-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding-right: 2px;
}

.session-item {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 2px;
  width: 100%;
  text-align: left;
  border: none;
  background: transparent;
  border-radius: 9px;
  padding: 8px 52px 8px 10px;
  cursor: pointer;
  transition: background 0.15s ease;
}

.session-item:hover {
  background: #f4f8f9;
}

.session-item.active {
  background: #e8f4f1;
}

.session-item.managing {
  padding-left: 34px;
  padding-right: 10px;
}

.session-item.selected {
  background: #eef7f4;
}

.session-check {
  position: absolute;
  left: 10px;
  top: 50%;
  width: 16px;
  height: 16px;
  transform: translateY(-50%);
  border: 1.5px solid #b8c8cb;
  border-radius: 4px;
  background: #fff;
  box-sizing: border-box;
}

.session-check.checked {
  border-color: #0f766e;
  background: #0f766e;
}

.session-check.checked::after {
  content: "";
  position: absolute;
  left: 4px;
  top: 1px;
  width: 5px;
  height: 9px;
  border: solid #fff;
  border-width: 0 1.5px 1.5px 0;
  transform: rotate(45deg);
}

.session-title {
  display: block;
  width: 100%;
  min-width: 0;
  font-size: 13px;
  color: #111827;
  line-height: 1.4;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.session-item.active .session-title {
  color: #0b5f58;
  font-weight: 600;
}

.session-config,
.session-delete {
  position: absolute;
  top: 50%;
  width: 20px;
  height: 20px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  opacity: 0;
  transform: translateY(-50%);
  transition: opacity 0.15s ease, background 0.15s ease, color 0.15s ease;
}

.session-config {
  right: 27px;
  color: #5f7d79;
}

.session-delete {
  right: 4px;
  color: #6b7280;
  font-size: 14px;
  line-height: 1;
}

.session-item:hover .session-config,
.session-item:hover .session-delete,
.session-item:focus-within .session-config,
.session-item:focus-within .session-delete {
  opacity: 1;
}

.session-item.active .session-config {
  opacity: 0.85;
}

.session-config:hover,
.session-config:focus-visible {
  background: #e8f4f1;
  color: #0f766e;
  outline: none;
}

.session-delete:hover,
.session-delete:focus-visible {
  background: #fdecec;
  color: #d03050;
  outline: none;
}

.rail-empty {
  margin-top: 28px;
}

@media (max-width: 900px) {
  .rail {
    padding: 10px 10px 8px;
  }

  .rail-search {
    display: none;
  }

  .rail-foot {
    margin-top: 8px;
    padding-top: 8px;
  }

  .scope-entry {
    padding: 6px 8px;
  }

  .session-list {
    flex-direction: row;
    overflow-x: auto;
    overflow-y: hidden;
    gap: 6px;
    padding-right: 0;
    padding-bottom: 2px;
    scrollbar-width: none;
  }

  .session-list::-webkit-scrollbar {
    display: none;
  }

  .session-item {
    min-width: 150px;
    max-width: 210px;
    background: #f7f9fa;
  }

  .rail-empty {
    margin: 8px 0;
  }
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.rail {
  padding: 15px 12px 11px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-shell);
  background: var(--chatsr-surface);
  box-shadow: var(--chatsr-shadow-card);
}

.rail-head {
  align-items: flex-end;
  padding: 0 4px 11px;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.rail-heading {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
}

.rail-kicker {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  line-height: 1.35;
  letter-spacing: 0.15em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.rail-title {
  display: flex;
  align-items: center;
  gap: 7px;
  font-family: var(--chatsr-font-display);
  font-size: 17px;
  font-weight: 600;
  line-height: 1.3;
  letter-spacing: 0;
  color: var(--chatsr-text);
}

.rail-title-icon {
  color: var(--chatsr-faint);
}

.rail-count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 20px;
  height: 17px;
  padding: 0 5px;
  border: 1px solid var(--chatsr-line);
  border-radius: 2px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  font-weight: 400;
  color: var(--chatsr-muted);
}

.rail-tools {
  gap: 2px;
}

.rail-search {
  margin-bottom: 12px;
}

.rail-batch {
  padding: 7px 8px;
  margin-bottom: 9px;
  border: 1px solid rgba(161, 70, 60, 0.24);
  border-radius: var(--chatsr-r-control);
  background: #fbf4f1;
}

.batch-count {
  font-size: 12.5px;
  color: var(--chatsr-danger);
}

.rail-foot {
  margin-top: 12px;
  padding-top: 11px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.scope-entry {
  gap: 9px;
  padding: 9px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 10px;
  background: #ffffff;
  transition:
    border-color 0.16s ease,
    background 0.16s ease;
}

.scope-entry:hover {
  border-color: var(--chatsr-line-strong);
  background: #ffffff;
}

.scope-entry-icon {
  width: 25px;
  height: 25px;
  border: 1px solid var(--chatsr-line);
  border-radius: 8px;
  background: #f3f4f6;
  color: #374151;
  font-size: 0;
}

.scope-entry-label {
  font-family: var(--chatsr-font-display);
  font-size: 13px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.scope-entry-meta {
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.scope-entry-arrow {
  display: inline-flex;
  align-items: center;
  color: var(--chatsr-muted);
  font-size: 13px;
}

.session-list {
  gap: 0;
  padding-right: 2px;
}

.session-item {
  padding: 9px 52px 8px 10px;
  border-radius: 8px;
  box-shadow: none;
}

.session-item:last-child {
  box-shadow: none;
}

.session-item:hover {
  background: #f3f4f6;
}

.session-item.active {
  background: rgba(0, 0, 0, 0.035);
  box-shadow: none;
}

.session-item.managing {
  padding-left: 35px;
  padding-right: 10px;
}

.session-item.selected {
  background: var(--chatsr-accent-soft);
}

.session-check {
  width: 15px;
  height: 15px;
  left: 11px;
  border: 1px solid var(--chatsr-line-strong);
  border-radius: 2px;
  background: var(--chatsr-surface-raised);
}

.session-check.checked {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent);
}

.session-title {
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--chatsr-text);
}

.session-item.active .session-title {
  color: var(--chatsr-accent);
  font-weight: 600;
}

.session-config,
.session-delete {
  top: 50%;
  width: 19px;
  height: 19px;
  border-radius: 3px;
}

.session-config {
  right: 29px;
  color: var(--chatsr-muted);
}

.session-delete {
  right: 6px;
  color: var(--chatsr-faint);
}

.session-item.active .session-config {
  opacity: 0.8;
  color: var(--chatsr-accent);
}

.session-config:hover,
.session-config:focus-visible {
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-accent);
}

.session-delete:hover,
.session-delete:focus-visible {
  background: #f8ede9;
  color: var(--chatsr-danger);
}

.rail-empty {
  margin-top: 34px;
}

@media (max-width: 900px) {
  .rail {
    padding: 8px 10px 9px;
    border-radius: 10px;
  }

  .rail-head {
    align-items: center;
    padding: 0 2px 8px;
    margin-bottom: 8px;
  }

  .rail-kicker {
    display: none;
  }

  .rail-title {
    font-size: 15px;
  }

  .rail-search {
    display: none;
  }

  .rail-foot {
    margin-top: 8px;
    padding-top: 8px;
  }

  .scope-entry {
    padding: 6px 8px;
    border-radius: 4px;
  }

  .scope-entry-icon {
    width: 22px;
    height: 22px;
  }

  .session-list {
    flex-direction: row;
    overflow-x: auto;
    overflow-y: hidden;
    gap: 6px;
    padding-right: 0;
    padding-bottom: 2px;
    scrollbar-width: none;
  }

  .session-list::-webkit-scrollbar {
    display: none;
  }

  .session-item {
    min-width: 170px;
    max-width: 210px;
    padding: 8px 46px 8px 10px;
    border: 1px solid var(--chatsr-line-soft);
    background: var(--chatsr-surface-raised);
    box-shadow: none;
  }

  .session-item.managing {
    min-width: 150px;
    padding-left: 32px;
    padding-right: 10px;
  }

  .session-config,
  .session-delete {
    opacity: 0.55;
  }

  .session-config {
    right: 27px;
  }

  .session-delete {
    right: 5px;
  }

  .rail-empty {
    margin: 8px 0;
  }
}

/* Drawer keeps the archive in a vertical, full-height list at every viewport */
.rail--drawer {
  height: 100%;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
  box-shadow: none;
}

.rail--drawer .rail-head {
  align-items: flex-end;
  padding: 0 4px 11px;
  margin-bottom: 12px;
}

.rail--drawer .rail-kicker {
  display: block;
}

.rail--drawer .rail-search {
  display: block;
}

.rail--drawer .rail-foot {
  margin-top: 12px;
  padding-top: 11px;
}

.rail--drawer .scope-entry {
  padding: 9px 10px;
  border-radius: 13px;
}

.rail--drawer .scope-entry-icon {
  width: 25px;
  height: 25px;
}

.rail--drawer .session-list {
  flex-direction: column;
  overflow-x: hidden;
  overflow-y: auto;
  gap: 0;
  padding-right: 2px;
  padding-bottom: 0;
  scrollbar-width: thin;
}

.rail--drawer .session-list::-webkit-scrollbar {
  display: block;
}

.rail--drawer .session-item {
  min-width: 0;
  max-width: none;
  padding: 9px 52px 8px 10px;
  border: 0;
  border-radius: 12px;
  background: transparent;
  box-shadow: inset 0 -1px 0 var(--chatsr-line-soft);
}

.rail--drawer .session-item.managing {
  min-width: 0;
  padding-left: 35px;
  padding-right: 10px;
}

.rail--drawer .session-config,
.rail--drawer .session-delete {
  opacity: 0.55;
}

.rail--drawer .session-config {
  right: 29px;
}

.rail--drawer .session-delete {
  right: 6px;
}

.rail--drawer .rail-empty {
  margin: 34px 0;
}
</style>
