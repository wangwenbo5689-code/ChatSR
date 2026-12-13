<script setup lang="ts">
import { NButton, NCard, NPopconfirm, NTag } from "naive-ui";
import { PlusIcon, RectangleStackIcon } from "@heroicons/vue/24/outline";

export interface ModelProfileCardItem {
  id: string;
  name: string;
  is_active?: boolean;
  subtitle: string;
  baseUrl?: string;
  meta: string;
  deleteConfirm: string;
}

defineProps<{
  items: ModelProfileCardItem[];
  editingId: string | null;
  applyingId: string | null;
  deletingId: string | null;
}>();

const emit = defineEmits<{
  (e: "create"): void;
  (e: "edit", id: string): void;
  (e: "apply", id: string): void;
  (e: "delete", id: string): void;
}>();
</script>

<template>
  <NCard size="small" class="profiles-card">
    <template #header>
      <div class="card-head card-head--spread">
        <RectangleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        <span class="card-title">已保存的配置</span>
        <span class="profile-count">{{ items.length }}</span>
        <NButton size="small" type="primary" secondary @click="emit('create')">
          <template #icon><PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
          新建配置
        </NButton>
      </div>
    </template>

    <div v-if="items.length" class="profile-list">
      <div
        v-for="item in items"
        :key="item.id"
        class="profile-item"
        :class="{
          'profile-item--active': item.is_active,
          'profile-item--editing': editingId === item.id,
        }"
      >
        <div class="profile-main">
          <div class="profile-title-row">
            <span class="profile-name">{{ item.name }}</span>
            <NTag v-if="item.is_active" size="tiny" type="success" :bordered="false">使用中</NTag>
          </div>
          <div class="profile-meta">{{ item.subtitle }}</div>
          <div v-if="item.baseUrl" class="profile-meta profile-meta--mono">{{ item.baseUrl }}</div>
          <div class="profile-meta">{{ item.meta }}</div>
        </div>

        <div class="profile-actions">
          <NButton size="tiny" quaternary @click="emit('edit', item.id)">编辑</NButton>
          <NButton
            size="tiny"
            type="primary"
            :secondary="!item.is_active"
            :loading="applyingId === item.id"
            :disabled="applyingId !== null || deletingId !== null"
            @click="emit('apply', item.id)"
            >应用</NButton
          >
          <NPopconfirm
            positive-text="删除"
            negative-text="取消"
            @positive-click="emit('delete', item.id)"
          >
            <template #trigger>
              <NButton
                size="tiny"
                quaternary
                type="error"
                :loading="deletingId === item.id"
                :disabled="deletingId !== null || applyingId !== null"
                >删除</NButton
              >
            </template>
            {{ item.deleteConfirm }}
          </NPopconfirm>
        </div>
      </div>
    </div>
    <div v-else class="profile-empty">暂无已保存配置，点击右上角「新建配置」添加。</div>
  </NCard>
</template>

<style scoped>
.card-head {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.card-head--spread {
  justify-content: space-between;
  width: 100%;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 16.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.profile-count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 24px;
  height: 22px;
  margin-right: auto;
  padding: 0 8px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  color: var(--chatsr-text-secondary);
}

.profile-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.profile-item {
  padding: 16px 18px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 16px;
  background: var(--chatsr-surface-subtle);
  transition: border-color 0.16s ease, background 0.16s ease;
}

.profile-item:hover {
  border-color: var(--chatsr-line-strong);
}

.profile-item--active {
  border-color: #a8c7fa;
  background: var(--chatsr-accent-wash);
}

.profile-item--editing {
  box-shadow: inset 0 0 0 1.5px var(--chatsr-accent);
}

.profile-main {
  min-width: 0;
}

.profile-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 6px;
}

.profile-name {
  word-break: break-all;
  font-family: var(--chatsr-font-display);
  font-size: 15.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.profile-meta {
  word-break: break-all;
  font-size: 13.5px;
  line-height: 1.65;
  color: var(--chatsr-muted);
}

.profile-meta--mono {
  font-family: var(--chatsr-font-mono);
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.profile-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 6px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.profile-empty {
  text-align: center;
  padding: 32px 12px;
  font-size: 14px;
  line-height: 1.8;
  color: var(--chatsr-faint);
}

@media (max-width: 760px) {
  .profile-actions {
    justify-content: flex-start;
  }
}
</style>
