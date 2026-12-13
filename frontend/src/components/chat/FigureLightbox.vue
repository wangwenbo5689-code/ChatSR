<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import {
  ArrowPathIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  MinusIcon,
  PlusIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";
import type { ChatMessage } from "../../types";

type ChatImage = NonNullable<ChatMessage["images"]>[number];

const props = defineProps<{
  images: ChatImage[];
  index: number | null;
}>();

const emit = defineEmits<{
  (e: "update:index", value: number | null): void;
}>();

const zoom = ref(1);
const pan = ref({ x: 0, y: 0 });
const dragging = ref(false);
const viewRef = ref<HTMLElement | null>(null);
let panOrigin: { x: number; y: number; ox: number; oy: number } | null = null;

const ZOOM_MIN = 1;
const ZOOM_MAX = 4;

const previewFigure = computed(() => {
  if (props.index === null) return null;
  return props.images[props.index] ?? null;
});

const previewCaption = computed(() => {
  const img = previewFigure.value;
  if (!img) return "";
  return img.caption || (img.page ? `第 ${img.page} 页配图` : "文献配图");
});

const viewStyle = computed(() => ({
  transform: `translate(${pan.value.x}px, ${pan.value.y}px) scale(${zoom.value})`,
}));

function resetView() {
  zoom.value = 1;
  pan.value = { x: 0, y: 0 };
  dragging.value = false;
  panOrigin = null;
}

function closePreview() {
  emit("update:index", null);
  resetView();
}

function clampPan() {
  const el = viewRef.value;
  if (!el || zoom.value <= 1) {
    pan.value = { x: 0, y: 0 };
    return;
  }
  const boundX = ((zoom.value - 1) * el.clientWidth) / 2;
  const boundY = ((zoom.value - 1) * el.clientHeight) / 2;
  pan.value = {
    x: Math.max(-boundX, Math.min(boundX, pan.value.x)),
    y: Math.max(-boundY, Math.min(boundY, pan.value.y)),
  };
}

function setZoom(next: number) {
  const rounded = Math.round(next * 100) / 100;
  zoom.value = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, rounded));
  clampPan();
}

function onWheel(event: WheelEvent) {
  if (!previewFigure.value) return;
  const step = event.deltaY < 0 ? 1.15 : 1 / 1.15;
  setZoom(zoom.value * step);
}

function toggleZoom() {
  if (zoom.value > 1) resetView();
  else setZoom(2);
}

function onPanStart(event: PointerEvent) {
  if (zoom.value <= 1) return;
  const el = event.currentTarget as HTMLElement;
  el.setPointerCapture?.(event.pointerId);
  panOrigin = { x: event.clientX, y: event.clientY, ox: pan.value.x, oy: pan.value.y };
  dragging.value = true;
}

function onPanMove(event: PointerEvent) {
  if (!panOrigin || !dragging.value) return;
  pan.value = {
    x: panOrigin.ox + (event.clientX - panOrigin.x),
    y: panOrigin.oy + (event.clientY - panOrigin.y),
  };
  clampPan();
}

function onPanEnd(event: PointerEvent) {
  if (!panOrigin) return;
  const el = event.currentTarget as HTMLElement;
  try {
    el.releasePointerCapture?.(event.pointerId);
  } catch {
    /* 指针已释放 */
  }
  panOrigin = null;
  dragging.value = false;
}

function stepFigure(delta: number) {
  const total = props.images.length;
  if (total < 2 || props.index === null) return;
  emit("update:index", (props.index + delta + total) % total);
  resetView();
}

function onPreviewKey(event: KeyboardEvent) {
  if (props.index === null) return;
  if (event.key === "Escape") {
    closePreview();
    return;
  }
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    stepFigure(event.key === "ArrowLeft" ? -1 : 1);
    return;
  }
  if (event.key === "+" || event.key === "=" || event.key === "-") {
    setZoom(zoom.value * (event.key === "-" ? 1 / 1.2 : 1.2));
    return;
  }
  if (event.key === "0") resetView();
}

watch(
  () => props.index,
  (val) => {
    if (val !== null) {
      resetView();
      window.addEventListener("keydown", onPreviewKey);
      document.body.style.overflow = "hidden";
    } else {
      window.removeEventListener("keydown", onPreviewKey);
      document.body.style.overflow = "";
    }
  },
);

onBeforeUnmount(() => {
  window.removeEventListener("keydown", onPreviewKey);
  document.body.style.overflow = "";
});
</script>

<template>
  <Teleport to="body">
    <div
      v-if="previewFigure"
      class="figure-lightbox"
      role="dialog"
      aria-modal="true"
      @click.self="closePreview"
      @wheel.prevent="onWheel"
    >
      <button
        v-if="images.length > 1"
        type="button"
        class="lightbox-nav lightbox-nav--prev"
        aria-label="上一张配图"
        @click.stop="stepFigure(-1)"
      >
        <ChevronLeftIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      </button>

      <div class="lightbox-stage">
        <div class="lightbox-canvas">
          <div
            ref="viewRef"
            class="lightbox-view"
            :class="{ 'lightbox-view--zoom': zoom > 1, 'lightbox-view--dragging': dragging }"
            :style="viewStyle"
            @pointerdown="onPanStart"
            @pointermove="onPanMove"
            @pointerup="onPanEnd"
            @pointercancel="onPanEnd"
            @dblclick="toggleZoom"
          >
            <img :src="previewFigure.url" :alt="previewCaption" draggable="false" />
          </div>
        </div>

        <div class="lightbox-foot">
          <figcaption>{{ previewCaption }}</figcaption>
          <div class="lightbox-tools">
            <span v-if="images.length > 1" class="lightbox-count">
              {{ (index ?? 0) + 1 }} / {{ images.length }}
            </span>
            <button
              type="button"
              class="lightbox-tool"
              title="缩小"
              aria-label="缩小"
              :disabled="zoom <= 1"
              @click="setZoom(zoom / 1.25)"
            >
              <MinusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
            <span class="lightbox-zoom">{{ Math.round(zoom * 100) }}%</span>
            <button
              type="button"
              class="lightbox-tool"
              title="放大"
              aria-label="放大"
              :disabled="zoom >= 4"
              @click="setZoom(zoom * 1.25)"
            >
              <PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
            <button
              type="button"
              class="lightbox-tool"
              title="复位（双击图片亦可）"
              aria-label="复位"
              @click="resetView"
            >
              <ArrowPathIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>

      <button
        v-if="images.length > 1"
        type="button"
        class="lightbox-nav lightbox-nav--next"
        aria-label="下一张配图"
        @click.stop="stepFigure(1)"
      >
        <ChevronRightIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      </button>

      <button type="button" class="lightbox-close" aria-label="关闭预览" @click="closePreview">
        <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      </button>
    </div>
  </Teleport>
</template>

<style scoped>
.figure-lightbox {
  position: fixed;
  inset: 0;
  z-index: 4000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 32px;
  background: rgba(15, 23, 42, 0.84);
  backdrop-filter: blur(4px);
}

.lightbox-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  max-width: min(96vw, 1560px);
  max-height: 90vh;
  padding: 12px;
  border-radius: 20px;
  background: #ffffff;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.42);
}

.lightbox-canvas {
  display: flex;
  justify-content: center;
  overflow: hidden;
  max-width: min(96vw, 1500px);
  max-height: calc(90vh - 96px);
  border-radius: 12px;
}

.lightbox-view {
  transform-origin: center center;
  will-change: transform;
  touch-action: none;
  user-select: none;
}

.lightbox-view--zoom {
  cursor: grab;
}

.lightbox-view--dragging {
  cursor: grabbing;
}

.lightbox-view img {
  display: block;
  max-width: min(96vw, 1500px);
  max-height: calc(90vh - 96px);
  object-fit: contain;
  user-select: none;
  -webkit-user-drag: none;
}

.lightbox-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  width: 100%;
}

.lightbox-stage figcaption {
  flex: 1;
  min-width: 0;
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.lightbox-tools {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
}

.lightbox-tool {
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
}

.lightbox-tool:hover:not(:disabled) {
  background: #dfe5ee;
}

.lightbox-tool:disabled {
  opacity: 0.4;
  cursor: default;
}

.lightbox-zoom,
.lightbox-count {
  font-family: var(--chatsr-font-mono);
  font-size: 12px;
  color: var(--chatsr-muted);
  padding: 0 4px;
}

.lightbox-nav,
.lightbox-close {
  position: fixed;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 40px;
  height: 40px;
  padding: 0;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
  cursor: pointer;
  transition: background 0.15s ease;
}

.lightbox-nav:hover,
.lightbox-close:hover {
  background: rgba(255, 255, 255, 0.28);
}

.lightbox-nav {
  top: 50%;
  transform: translateY(-50%);
}

.lightbox-nav--prev {
  left: 20px;
}

.lightbox-nav--next {
  right: 20px;
}

.lightbox-close {
  top: 18px;
  right: 20px;
}
</style>
