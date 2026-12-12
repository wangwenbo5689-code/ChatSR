<script setup lang="ts">
import type { Component } from "vue";
import InfoTip from "./InfoTip.vue";

defineProps<{
  kicker: string;
  title: string;
  icon: Component;
  tip?: string;
}>();
</script>

<template>
  <header class="page-head">
    <div class="page-heading">
      <p class="page-kicker">
        <component :is="icon" class="ow-icon ow-icon-xs" aria-hidden="true" />
        {{ kicker }}
      </p>
      <div class="page-title-row">
        <h1 class="page-title">{{ title }}</h1>
        <InfoTip v-if="tip" :text="tip" />
        <slot name="title-extra" />
      </div>
    </div>
    <div v-if="$slots.actions" class="page-actions">
      <slot name="actions" />
    </div>
  </header>
</template>
