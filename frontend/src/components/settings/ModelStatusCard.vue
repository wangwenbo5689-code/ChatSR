<script setup lang="ts">
import { NCard, NTag } from "naive-ui";
import { SignalIcon } from "@heroicons/vue/24/outline";
import InfoTip from "../InfoTip.vue";

export interface ModelStatusRow {
  label: string;
  value: string;
  mono?: boolean;
  muted?: string;
}

defineProps<{
  badgeText: string;
  badgeType: "success" | "warning" | "default";
  tip: string;
  rows: ModelStatusRow[];
}>();
</script>

<template>
  <NCard size="small" class="status-card">
    <template #header>
      <div class="card-head">
        <SignalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        <span class="card-title">当前运行状态</span>
        <NTag size="small" :bordered="false" :type="badgeType">{{ badgeText }}</NTag>
        <InfoTip :text="tip" />
      </div>
    </template>

    <div class="status-list">
      <div v-for="row in rows" :key="row.label" class="status-row">
        <span class="status-label">{{ row.label }}</span>
        <span class="status-value" :class="{ mono: row.mono }">
          {{ row.value }}
          <span v-if="row.muted" class="muted">{{ row.muted }}</span>
        </span>
      </div>
    </div>
  </NCard>
</template>

<style scoped>
.card-head {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 16.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.status-list {
  display: flex;
  flex-direction: column;
  gap: 0;
}

.status-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 14px;
  padding: 9px 0;
  border-bottom: 1px solid var(--chatsr-line-soft);
  font-size: 14px;
}

.status-row:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.status-label {
  flex: 0 0 auto;
  font-family: var(--chatsr-font-body);
  font-size: 13.5px;
  font-weight: 500;
  color: var(--chatsr-muted);
}

.status-value {
  min-width: 0;
  text-align: right;
  word-break: break-all;
  font-size: 14px;
  color: var(--chatsr-text-secondary);
}

.status-value.mono {
  font-family: var(--chatsr-font-mono);
  font-size: 13px;
  color: var(--chatsr-text);
}

.muted {
  color: var(--chatsr-faint);
}
</style>
