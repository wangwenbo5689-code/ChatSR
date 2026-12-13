<script setup lang="ts">
import { ref } from "vue";
import { ChevronDownIcon, SparklesIcon } from "@heroicons/vue/24/outline";
import type { ChatMessage } from "../../types";

type TrajectoryStep = NonNullable<ChatMessage["trajectory"]>[number];

defineProps<{
  steps: TrajectoryStep[];
  modeLabel?: string;
  skillLabel?: string;
}>();

const expanded = ref(false);
</script>

<template>
  <div v-if="steps.length" class="trajectory-panel">
    <button
      type="button"
      class="trajectory-toggle"
      :aria-expanded="expanded"
      @click="expanded = !expanded"
    >
      <SparklesIcon class="ow-icon ow-icon-xs trajectory-icon" aria-hidden="true" />
      <span>思考与取证轨迹（{{ steps.length }} 步）</span>
      <span v-if="modeLabel" class="trajectory-mode-pill">{{ modeLabel }}</span>
      <span v-if="skillLabel" class="trajectory-skill-pill">{{ skillLabel }}</span>
      <ChevronDownIcon
        class="ow-icon ow-icon-xs trajectory-chevron"
        :class="{ 'is-open': expanded }"
        aria-hidden="true"
      />
    </button>
    <ol v-if="expanded" class="trajectory-list">
      <li
        v-for="(step, idx) in steps"
        :key="idx"
        class="trajectory-step"
        :class="`is-${step.status || 'ok'}`"
      >
        <span class="trajectory-dot" aria-hidden="true"></span>
        <div class="trajectory-content">
          <span class="trajectory-label">{{ step.label }}</span>
          <span v-if="step.detail" class="trajectory-detail">{{ step.detail }}</span>
        </div>
      </li>
    </ol>
  </div>
</template>

<style scoped>
.trajectory-panel {
  margin-bottom: 14px;
}

.trajectory-toggle {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 32px;
  padding: 0 13px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 999px;
  background: var(--chatsr-surface-subtle);
  color: var(--chatsr-text-secondary);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.trajectory-toggle:hover {
  background: var(--chatsr-surface-muted);
  border-color: var(--chatsr-line-strong);
  color: var(--chatsr-text);
}

.trajectory-icon {
  color: var(--chatsr-accent);
}

.trajectory-mode-pill {
  padding: 1px 8px;
  border-radius: 999px;
  background: var(--chatsr-accent-soft, rgba(26, 115, 232, 0.1));
  color: var(--chatsr-accent);
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.5;
}

.trajectory-skill-pill {
  padding: 1px 8px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.12);
  color: #047857;
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.5;
}

.trajectory-chevron {
  transition: transform 0.16s ease;
}

.trajectory-chevron.is-open {
  transform: rotate(180deg);
}

.trajectory-list {
  list-style: none;
  margin: 10px 0 0;
  padding: 12px 16px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 14px;
  background: var(--chatsr-surface-subtle);
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.trajectory-step {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  font-size: 13.5px;
  line-height: 1.55;
}

.trajectory-dot {
  flex: none;
  width: 7px;
  height: 7px;
  margin-top: 7px;
  border-radius: 50%;
  background: var(--chatsr-accent);
}

.trajectory-step.is-warn .trajectory-dot {
  background: #d97706;
}

.trajectory-step.is-error .trajectory-dot {
  background: #dc2626;
}

.trajectory-content {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 10px;
  min-width: 0;
}

.trajectory-label {
  font-weight: 600;
  color: var(--chatsr-text);
}

.trajectory-detail {
  color: var(--chatsr-text-secondary);
}
</style>
