<script setup lang="ts">
import { NAlert, NButton, NCard, NSpin } from "naive-ui";
import type { Component } from "vue";
import { XMarkIcon } from "@heroicons/vue/24/outline";
import InfoTip from "../InfoTip.vue";

defineProps<{
  icon: Component;
  title: string;
  tip: string;
  loading: boolean;
  presets: { label: string }[];
  showTest?: boolean;
  testing?: boolean;
  saving?: boolean;
  savingApply?: boolean;
  testResult?: { ok: boolean; message: string; latency_ms?: number } | null;
}>();

const emit = defineEmits<{
  (e: "close"): void;
  (e: "preset", label: string): void;
  (e: "test"): void;
  (e: "save", apply: boolean): void;
}>();
</script>

<template>
  <NCard size="small" class="config-card">
    <template #header>
      <div class="card-head card-head--spread">
        <div class="card-head">
          <component :is="icon" class="ow-icon ow-icon-sm" aria-hidden="true" />
          <span class="card-title">{{ title }}</span>
          <InfoTip :text="tip" />
        </div>
        <NButton size="small" quaternary @click="emit('close')">
          <template #icon><XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          收起
        </NButton>
      </div>
    </template>

    <NSpin :show="loading">
      <slot name="alerts" />

      <div class="preset-row">
        <span class="field-label">常用服务</span>
        <div class="preset-buttons">
          <NButton
            v-for="preset in presets"
            :key="preset.label"
            size="tiny"
            secondary
            @click="emit('preset', preset.label)"
          >
            {{ preset.label }}
          </NButton>
        </div>
      </div>

      <slot />

      <div class="form-actions">
        <NButton v-if="showTest !== false" :loading="testing" :disabled="loading" @click="emit('test')">
          测试连接
        </NButton>
        <NButton :loading="saving && !savingApply" :disabled="loading" @click="emit('save', false)">
          保存配置
        </NButton>
        <NButton
          type="primary"
          :loading="saving && savingApply"
          :disabled="loading"
          @click="emit('save', true)"
        >
          保存并应用
        </NButton>
      </div>

      <NAlert
        v-if="testResult"
        :type="testResult.ok ? 'success' : 'error'"
        :bordered="false"
        class="test-result"
      >
        {{ testResult.message }}
        <span v-if="testResult.ok && testResult.latency_ms">（{{ testResult.latency_ms }} ms）</span>
      </NAlert>
    </NSpin>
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

.preset-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 0 0 16px;
  padding: 0 0 14px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.preset-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.field-label {
  font-family: var(--chatsr-font-body);
  font-size: 13.5px;
  font-weight: 500;
  color: var(--chatsr-muted);
  flex: none;
}

.form-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.test-result {
  margin-top: 14px;
}

@media (max-width: 760px) {
  .preset-row {
    align-items: flex-start;
    flex-direction: column;
    gap: 8px;
  }

  .form-actions {
    justify-content: flex-start;
  }
}
</style>
