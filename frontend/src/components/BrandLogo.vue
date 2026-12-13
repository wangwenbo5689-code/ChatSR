<script lang="ts">
let logoUid = 0;
</script>

<script setup lang="ts">
withDefaults(
  defineProps<{
    size?: number | string;
  }>(),
  {
    size: 28,
  },
);

const instanceId = ++logoUid;
const primaryGradId = `chatsr-rosette-pri-${instanceId}`;
const accentGradId = `chatsr-rosette-acc-${instanceId}`;
const petalPath =
  "M 31.2 6.4 C 42.2 6.8 48.8 14.8 45.8 23.4 C 44.2 28 39.2 29.6 34.8 27.6 C 37.8 22.2 35.8 14.2 30.2 8.2 C 29.5 7.4 30.1 6.3 31.2 6.4 Z";
</script>

<template>
  <svg
    viewBox="0 0 64 64"
    fill="none"
    :width="size"
    :height="size"
    aria-hidden="true"
  >
    <defs>
      <linearGradient :id="primaryGradId" x1="30" y1="6" x2="46" y2="29" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#1D4ED8" />
        <stop offset="100%" stop-color="#4F46E5" />
      </linearGradient>
      <linearGradient :id="accentGradId" x1="30" y1="6" x2="46" y2="29" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#38BDF8" />
        <stop offset="100%" stop-color="#1A73E8" />
      </linearGradient>
    </defs>
    <path :d="petalPath" :fill="`url(#${primaryGradId})`" />
    <path :d="petalPath" :fill="`url(#${accentGradId})`" transform="rotate(90 32 32)" />
    <path :d="petalPath" :fill="`url(#${primaryGradId})`" transform="rotate(180 32 32)" />
    <path :d="petalPath" :fill="`url(#${accentGradId})`" transform="rotate(270 32 32)" />
  </svg>
</template>
