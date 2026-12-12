<script setup lang="ts">
import { NTooltip } from "naive-ui";
import { InformationCircleIcon } from "@heroicons/vue/24/outline";

withDefaults(
  defineProps<{
    text: string;
    placement?: "top" | "bottom" | "left" | "right";
  }>(),
  {
    placement: "top",
  },
);
</script>

<template>
  <NTooltip :placement="placement" trigger="hover" :style="{ maxWidth: '300px' }">
    <template #trigger>
      <span class="info-tip-trigger" tabindex="0" role="img" :aria-label="text" @click.stop>
        <InformationCircleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      </span>
    </template>
    {{ text }}
  </NTooltip>
</template>

<style scoped>
.info-tip-trigger {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  border-radius: 999px;
  color: var(--chatsr-faint);
  cursor: help;
  flex: none;
  transition: color 0.15s ease, background 0.15s ease;
}

.info-tip-trigger:hover,
.info-tip-trigger:focus-visible {
  color: var(--chatsr-accent);
  background: var(--chatsr-accent-wash);
  outline: none;
}
</style>
