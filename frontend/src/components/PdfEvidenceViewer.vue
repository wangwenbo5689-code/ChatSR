<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  ChatBubbleLeftRightIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ClipboardDocumentIcon,
  MinusIcon,
  PlusIcon,
} from "@heroicons/vue/24/outline";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";

import { copyToClipboard } from "../lib/clipboard";
import { bboxToViewportRect, filterPageBboxes } from "../lib/pdfBbox";
import type { ViewportRect } from "../lib/pdfBbox";
import type { ChatSourceBbox } from "../types";

const props = withDefaults(
  defineProps<{
    pdfUrl: string;
    page?: number | null;
    bboxes?: ChatSourceBbox[];
    allowAsk?: boolean;
    fillContainer?: boolean;
  }>(),
  {
    allowAsk: false,
    fillContainer: false,
  },
);

const emit = defineEmits<{
  (e: "ask-selection", payload: { text: string; page: number }): void;
}>();

const scrollContainerRef = ref<HTMLElement | null>(null);
const pageShellRef = ref<HTMLElement | null>(null);
const canvasRef = ref<HTMLCanvasElement | null>(null);
const textLayerRef = ref<HTMLElement | null>(null);

const loading = ref(false);
const errorText = ref("");
const pageCount = ref(0);
const currentPage = ref(1);
const pageInput = ref("1");
const zoomFactor = ref(1);
const currentCssScale = ref(1);
const canvasCssWidth = ref(0);
const canvasCssHeight = ref(0);
const highlightRects = ref<ViewportRect[]>([]);

const selectionText = ref("");
const selectionBarPos = ref<{ left: number; top: number } | null>(null);
const selectionCopied = ref(false);

let pdfjsModule: typeof import("pdfjs-dist") | null = null;
let loadedUrl = "";
let activeLoadingTask: import("pdfjs-dist").PDFDocumentLoadingTask | null = null;
let pdfDoc: import("pdfjs-dist").PDFDocumentProxy | null = null;
let activeRenderTask: import("pdfjs-dist").RenderTask | null = null;
let activeTextLayer: import("pdfjs-dist").TextLayer | null = null;
let renderSerial = 0;
let copiedTimer: number | null = null;
let resizeTimer: number | null = null;
let resizeObserver: ResizeObserver | null = null;
let lastObservedWidth = 0;

const targetInitialPage = computed(() => {
  const fromBbox = props.bboxes?.find((b) => typeof b.page === "number" && b.page > 0)?.page;
  const candidate = props.page && props.page > 0 ? props.page : fromBbox || 1;
  return Math.max(1, Math.floor(candidate));
});

const externalPageUrl = computed(() => {
  if (!props.pdfUrl) return "";
  return `${props.pdfUrl}#page=${currentPage.value}`;
});

async function ensurePdfjs() {
  if (!pdfjsModule) {
    pdfjsModule = await import("pdfjs-dist");
    pdfjsModule.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
  }
  return pdfjsModule;
}

function clearSelectionBar() {
  selectionText.value = "";
  selectionBarPos.value = null;
  selectionCopied.value = false;
}

function cancelActiveRender() {
  if (activeTextLayer) {
    try {
      activeTextLayer.cancel();
    } catch {
      /* 忽略取消过程中的竞争错误 */
    }
    activeTextLayer = null;
  }
  if (activeRenderTask) {
    try {
      activeRenderTask.cancel();
    } catch {
      /* 忽略取消过程中的竞争错误 */
    }
    activeRenderTask = null;
  }
}

async function destroyLoadedDoc() {
  cancelActiveRender();
  if (pdfDoc) {
    try {
      await pdfDoc.cleanup();
    } catch {
      /* 忽略清理异常 */
    }
    pdfDoc = null;
  }
  if (activeLoadingTask) {
    try {
      await activeLoadingTask.destroy();
    } catch {
      /* 忽略清理异常 */
    }
    activeLoadingTask = null;
  }
  loadedUrl = "";
  pageCount.value = 0;
}

function scrollToFirstHighlight() {
  const container = scrollContainerRef.value;
  const first = highlightRects.value[0];
  if (!container || !first) return;
  const targetTop = Math.max(0, first.top + first.height / 2 - container.clientHeight / 2 + 12);
  container.scrollTo({ top: targetTop, behavior: "smooth" });
}

async function renderCurrentPage(autoScrollHighlight = false) {
  const doc = pdfDoc;
  const canvas = canvasRef.value;
  if (!doc || !canvas) return;

  const serial = ++renderSerial;
  cancelActiveRender();
  clearSelectionBar();
  errorText.value = "";

  const clamped = Math.max(1, Math.min(currentPage.value, doc.numPages));
  if (clamped !== currentPage.value) {
    currentPage.value = clamped;
  }

  try {
    const page = await doc.getPage(clamped);
    if (serial !== renderSerial) return;

    const baseViewport = page.getViewport({ scale: 1 });
    const containerWidth = Math.max(320, (scrollContainerRef.value?.clientWidth || 640) - 24);
    const fitScale = containerWidth / baseViewport.width;
    const cssScale = Math.max(0.5, Math.min(3.0, fitScale * zoomFactor.value));
    const cssViewport = page.getViewport({ scale: cssScale });
    currentCssScale.value = cssScale;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const renderViewport = page.getViewport({ scale: cssScale * dpr });

    canvas.width = Math.floor(renderViewport.width);
    canvas.height = Math.floor(renderViewport.height);
    canvasCssWidth.value = Math.floor(cssViewport.width);
    canvasCssHeight.value = Math.floor(cssViewport.height);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const task = page.render({
      canvasContext: ctx,
      viewport: renderViewport,
      canvas,
    });
    activeRenderTask = task;
    await task.promise;
    if (serial !== renderSerial) return;
    activeRenderTask = null;

    // 渲染 pdf.js 原生 TextLayer，支持直接在 PDF 原文上划词复制与追问
    const textLayerEl = textLayerRef.value;
    if (textLayerEl && pdfjsModule?.TextLayer) {
      textLayerEl.innerHTML = "";
      try {
        const textContent = await page.getTextContent();
        if (serial !== renderSerial) return;
        const layer = new pdfjsModule.TextLayer({
          textContentSource: textContent,
          container: textLayerEl,
          viewport: cssViewport,
        });
        activeTextLayer = layer;
        await layer.render();
        if (serial !== renderSerial) return;
        activeTextLayer = null;
      } catch {
        /* 扫描页或无文本层时忽略，不影响 Canvas 渲染 */
      }
    }

    const pageBoxes = filterPageBboxes(props.bboxes, clamped);
    highlightRects.value = pageBoxes
      .map((box) => bboxToViewportRect(box, cssViewport, 3))
      .filter((rect): rect is ViewportRect => rect !== null);

    if (autoScrollHighlight && highlightRects.value.length) {
      await nextTick();
      scrollToFirstHighlight();
    }
  } catch (err: unknown) {
    const name = err instanceof Error ? err.name : "";
    if (name === "RenderingCancelledException") return;
    errorText.value = err instanceof Error ? err.message : "PDF 页面渲染失败";
  }
}

async function loadDocument() {
  if (!props.pdfUrl) {
    await destroyLoadedDoc();
    return;
  }
  const serial = ++renderSerial;
  errorText.value = "";

  if (loadedUrl === props.pdfUrl && pdfDoc) {
    currentPage.value = Math.max(1, Math.min(targetInitialPage.value, pdfDoc.numPages));
    await nextTick();
    await renderCurrentPage(true);
    return;
  }

  loading.value = true;
  highlightRects.value = [];
  await destroyLoadedDoc();

  try {
    const pdfjs = await ensurePdfjs();
    const loadingTask = pdfjs.getDocument({
      url: props.pdfUrl,
      withCredentials: false,
    });
    activeLoadingTask = loadingTask;
    const doc = await loadingTask.promise;
    if (serial !== renderSerial) {
      await doc.cleanup();
      await loadingTask.destroy();
      return;
    }
    pdfDoc = doc;
    loadedUrl = props.pdfUrl;
    pageCount.value = doc.numPages;
    currentPage.value = Math.max(1, Math.min(targetInitialPage.value, doc.numPages));
    loading.value = false;
    await nextTick();
    await renderCurrentPage(true);
  } catch (err: unknown) {
    if (serial !== renderSerial) return;
    loading.value = false;
    errorText.value = err instanceof Error ? err.message : "PDF 加载失败，请尝试新窗口打开";
  }
}

function goPage(delta: number) {
  if (!pageCount.value) return;
  const next = Math.max(1, Math.min(currentPage.value + delta, pageCount.value));
  if (next === currentPage.value) return;
  currentPage.value = next;
  renderCurrentPage(true);
}

function jumpToInputPage() {
  if (!pageCount.value) {
    pageInput.value = String(currentPage.value);
    return;
  }
  const parsed = Number.parseInt(pageInput.value, 10);
  if (!Number.isFinite(parsed)) {
    pageInput.value = String(currentPage.value);
    return;
  }
  const next = Math.max(1, Math.min(parsed, pageCount.value));
  pageInput.value = String(next);
  if (next === currentPage.value) return;
  currentPage.value = next;
  renderCurrentPage(true);
}

function changeZoom(delta: number) {
  const next = Math.round(Math.max(0.6, Math.min(2.2, zoomFactor.value + delta)) * 10) / 10;
  if (next === zoomFactor.value) return;
  zoomFactor.value = next;
  renderCurrentPage(false);
}

function updateSelectionToolbar() {
  const layerEl = textLayerRef.value;
  const shellEl = pageShellRef.value;
  if (!layerEl || !shellEl) {
    clearSelectionBar();
    return;
  }
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
    clearSelectionBar();
    return;
  }
  const range = sel.getRangeAt(0);
  if (!layerEl.contains(range.commonAncestorContainer)) {
    clearSelectionBar();
    return;
  }
  const text = sel.toString().replace(/\s+/g, " ").trim();
  if (text.length < 2) {
    clearSelectionBar();
    return;
  }
  const rect = range.getBoundingClientRect();
  const shellRect = shellEl.getBoundingClientRect();
  if (!rect.width && !rect.height) {
    clearSelectionBar();
    return;
  }
  const centerX = rect.left - shellRect.left + rect.width / 2;
  const rawTop = rect.top - shellRect.top - 40;
  const clampedLeft = Math.max(84, Math.min(shellRect.width - 84, centerX));
  const clampedTop = rawTop < 8 ? rect.bottom - shellRect.top + 8 : rawTop;
  selectionText.value = text;
  selectionBarPos.value = { left: clampedLeft, top: clampedTop };
  selectionCopied.value = false;
}

async function copySelection() {
  if (!selectionText.value) return;
  const ok = await copyToClipboard(selectionText.value);
  if (!ok) return;
  selectionCopied.value = true;
  if (copiedTimer) window.clearTimeout(copiedTimer);
  copiedTimer = window.setTimeout(() => {
    selectionCopied.value = false;
    copiedTimer = null;
  }, 1400);
}

function askAboutSelection() {
  const text = selectionText.value.trim();
  if (!text) return;
  emit("ask-selection", { text, page: currentPage.value });
  window.getSelection()?.removeAllRanges();
  clearSelectionBar();
}

function resetZoom() {
  zoomFactor.value = 1;
  renderCurrentPage(true);
}

watch(currentPage, (val) => {
  pageInput.value = String(val);
});

watch(
  () => [props.pdfUrl, props.page, props.bboxes] as const,
  () => {
    loadDocument();
  },
  { deep: true },
);

onMounted(() => {
  loadDocument();
  const container = scrollContainerRef.value;
  if (container && typeof ResizeObserver !== "undefined") {
    lastObservedWidth = container.clientWidth;
    resizeObserver = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect?.width ?? 0;
      if (!pdfDoc || Math.abs(width - lastObservedWidth) < 18) return;
      lastObservedWidth = width;
      if (resizeTimer) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        resizeTimer = null;
        void renderCurrentPage(false);
      }, 120);
    });
    resizeObserver.observe(container);
  }
});

onBeforeUnmount(() => {
  if (copiedTimer) window.clearTimeout(copiedTimer);
  if (resizeTimer) window.clearTimeout(resizeTimer);
  resizeObserver?.disconnect();
  resizeObserver = null;
  renderSerial += 1;
  destroyLoadedDoc();
});
</script>

<template>
  <div class="pdf-viewer" :class="{ 'is-fill': fillContainer }">
    <div class="pdf-toolbar">
      <div class="pdf-nav">
        <button
          type="button"
          class="pdf-tool-btn"
          :disabled="loading || currentPage <= 1"
          aria-label="上一页"
          @click="goPage(-1)"
        >
          <ChevronLeftIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
        <span v-if="pageCount" class="pdf-page-jump">
          <input
            v-model="pageInput"
            type="number"
            class="pdf-page-input"
            :min="1"
            :max="pageCount"
            aria-label="跳转到页码"
            @keydown.enter.prevent="jumpToInputPage"
            @blur="jumpToInputPage"
          />
          <span class="pdf-page-total">/ {{ pageCount }} 页</span>
        </span>
        <span v-else class="pdf-page-indicator">加载中…</span>
        <button
          type="button"
          class="pdf-tool-btn"
          :disabled="loading || currentPage >= pageCount"
          aria-label="下一页"
          @click="goPage(1)"
        >
          <ChevronRightIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
      </div>

      <button
        v-if="highlightRects.length"
        type="button"
        class="pdf-highlight-pill"
        title="滚回高亮证据位置"
        @click="scrollToFirstHighlight"
      >
        已高亮 {{ highlightRects.length }} 处原文
      </button>

      <div class="pdf-zoom-group">
        <button
          type="button"
          class="pdf-tool-btn"
          :disabled="loading || zoomFactor <= 0.6"
          aria-label="缩小"
          @click="changeZoom(-0.2)"
        >
          <MinusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
        <button
          type="button"
          class="pdf-zoom-reset"
          title="恢复适应宽度"
          @click="resetZoom"
        >
          {{ Math.round(zoomFactor * 100) }}%
        </button>
        <button
          type="button"
          class="pdf-tool-btn"
          :disabled="loading || zoomFactor >= 2.2"
          aria-label="放大"
          @click="changeZoom(0.2)"
        >
          <PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
        <a
          v-if="externalPageUrl"
          :href="externalPageUrl"
          target="_blank"
          rel="noopener"
          class="pdf-tool-btn"
          title="新窗口打开 PDF"
          aria-label="新窗口打开 PDF"
        >
          <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </a>
      </div>
    </div>

    <div ref="scrollContainerRef" class="pdf-stage">
      <div v-if="loading" class="pdf-state">
        <ArrowPathIcon class="ow-icon ow-icon-sm pdf-spin" aria-hidden="true" />
        正在加载 PDF 原文…
      </div>
      <div v-else-if="errorText" class="pdf-state pdf-state--error">
        <p>{{ errorText }}</p>
        <a v-if="externalPageUrl" :href="externalPageUrl" target="_blank" rel="noopener">
          在新窗口中打开 PDF ↗
        </a>
      </div>
      <div
        v-show="!loading && !errorText"
        ref="pageShellRef"
        class="pdf-page-shell"
        :style="{
          width: canvasCssWidth ? `${canvasCssWidth}px` : 'auto',
          height: canvasCssHeight ? `${canvasCssHeight}px` : 'auto',
        }"
        @mouseup="updateSelectionToolbar"
      >
        <canvas
          ref="canvasRef"
          class="pdf-canvas"
          :style="{
            width: canvasCssWidth ? `${canvasCssWidth}px` : 'auto',
            height: canvasCssHeight ? `${canvasCssHeight}px` : 'auto',
          }"
        />
        <div v-if="highlightRects.length" class="pdf-highlight-layer" aria-hidden="true">
          <div
            v-for="(rect, idx) in highlightRects"
            :key="idx"
            class="pdf-highlight-box"
            :style="{
              left: `${rect.left}px`,
              top: `${rect.top}px`,
              width: `${rect.width}px`,
              height: `${rect.height}px`,
            }"
          />
        </div>
        <div
          ref="textLayerRef"
          class="textLayer pdf-text-layer"
          :style="{ '--total-scale-factor': String(currentCssScale) }"
        />
        <div
          v-if="selectionText && selectionBarPos"
          class="pdf-selection-bar"
          :style="{ left: `${selectionBarPos.left}px`, top: `${selectionBarPos.top}px` }"
          @mousedown.prevent
        >
          <button type="button" class="pdf-selection-btn" @click="copySelection">
            <CheckIcon v-if="selectionCopied" class="ow-icon ow-icon-xs" aria-hidden="true" />
            <ClipboardDocumentIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
            <span>{{ selectionCopied ? "已复制" : "复制" }}</span>
          </button>
          <button
            v-if="allowAsk"
            type="button"
            class="pdf-selection-btn pdf-selection-btn--primary"
            @click="askAboutSelection"
          >
            <ChatBubbleLeftRightIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            <span>追问选中内容</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pdf-viewer {
  display: flex;
  flex-direction: column;
  height: calc(100vh - 208px);
  min-height: 440px;
  border: 1px solid var(--chatsr-line);
  border-radius: 10px;
  background: #f3f4f6;
  overflow: hidden;
}

.pdf-viewer.is-fill {
  height: 100%;
  min-height: 0;
  border: 0;
  border-radius: 0;
}

.pdf-page-jump {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-text-secondary);
}

.pdf-page-input {
  width: 44px;
  height: 24px;
  padding: 0 4px;
  border: 1px solid var(--chatsr-line);
  border-radius: 5px;
  background: #ffffff;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-text);
  text-align: center;
  outline: none;
}

.pdf-page-input:focus {
  border-color: var(--chatsr-accent);
}

.pdf-page-input::-webkit-outer-spin-button,
.pdf-page-input::-webkit-inner-spin-button {
  -webkit-appearance: none;
  margin: 0;
}

.pdf-page-total {
  white-space: nowrap;
}

.pdf-toolbar {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 7px 10px;
  border-bottom: 1px solid var(--chatsr-line);
  background: #ffffff;
}

.pdf-nav,
.pdf-zoom-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.pdf-page-indicator {
  min-width: 84px;
  text-align: center;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-text-secondary);
}

.pdf-tool-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  padding: 0;
  border: 1px solid var(--chatsr-line);
  border-radius: 6px;
  background: #ffffff;
  color: var(--chatsr-muted);
  cursor: pointer;
  text-decoration: none;
}

.pdf-tool-btn:hover:not(:disabled) {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text);
}

.pdf-tool-btn:disabled {
  opacity: 0.45;
  cursor: default;
}

.pdf-zoom-reset {
  height: 26px;
  padding: 0 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: 6px;
  background: var(--chatsr-surface-sunken);
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.pdf-zoom-reset:hover {
  color: var(--chatsr-text);
  border-color: var(--chatsr-line-strong);
}

.pdf-highlight-pill {
  padding: 2px 9px;
  border: 1px solid rgba(217, 119, 6, 0.35);
  border-radius: 999px;
  background: rgba(254, 243, 199, 0.85);
  color: #92400e;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
}

.pdf-highlight-pill:hover {
  background: rgba(253, 230, 138, 0.95);
}

.pdf-stage {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: 12px;
  display: flex;
  justify-content: center;
  align-items: flex-start;
}

.pdf-page-shell {
  position: relative;
  flex: none;
  background: #ffffff;
  box-shadow: 0 4px 18px rgba(15, 23, 42, 0.14);
  border-radius: 4px;
  overflow: hidden;
}

.pdf-canvas {
  display: block;
}

.pdf-highlight-layer {
  position: absolute;
  inset: 0;
  z-index: 2;
  pointer-events: none;
}

.pdf-text-layer {
  position: absolute;
  inset: 0;
  z-index: 3;
  overflow: clip;
  line-height: 1;
  text-align: initial;
  transform-origin: 0 0;
  --min-font-size: 1;
  --text-scale-factor: calc(var(--total-scale-factor, 1) * var(--min-font-size));
  --min-font-size-inv: calc(1 / var(--min-font-size));
}

.pdf-text-layer :deep(span),
.pdf-text-layer :deep(br) {
  color: transparent;
  position: absolute;
  white-space: pre;
  cursor: text;
  transform-origin: 0% 0%;
  user-select: text;
}

.pdf-text-layer :deep(> :not(.markedContent)),
.pdf-text-layer :deep(.markedContent span:not(.markedContent)) {
  --font-height: 0;
  font-size: calc(var(--text-scale-factor) * var(--font-height));
  --scale-x: 1;
  --rotate: 0deg;
  transform: rotate(var(--rotate)) scaleX(var(--scale-x)) scale(var(--min-font-size-inv));
}

.pdf-text-layer :deep(.markedContent) {
  display: contents;
}

.pdf-text-layer :deep(::selection) {
  background: rgba(37, 99, 235, 0.28);
  color: transparent;
}

.pdf-selection-bar {
  position: absolute;
  z-index: 10;
  transform: translateX(-50%);
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 6px;
  border-radius: 8px;
  background: #0f172a;
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.28);
  white-space: nowrap;
}

.pdf-selection-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 8px;
  border: 0;
  border-radius: 5px;
  background: transparent;
  color: #e2e8f0;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

.pdf-selection-btn:hover {
  background: rgba(255, 255, 255, 0.12);
  color: #ffffff;
}

.pdf-selection-btn--primary {
  background: rgba(59, 130, 246, 0.28);
  color: #bfdbfe;
}

.pdf-selection-btn--primary:hover {
  background: rgba(59, 130, 246, 0.45);
  color: #ffffff;
}

.pdf-highlight-box {
  position: absolute;
  border-radius: 3px;
  background: rgba(250, 204, 21, 0.34);
  border: 1.5px solid rgba(217, 119, 6, 0.72);
  box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.16);
  animation: pdf-bbox-pulse 1.2s ease-out 1;
}

@keyframes pdf-bbox-pulse {
  0% {
    background: rgba(250, 204, 21, 0.62);
    box-shadow: 0 0 0 6px rgba(250, 204, 21, 0.35);
  }
  100% {
    background: rgba(250, 204, 21, 0.34);
    box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.16);
  }
}

.pdf-state {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  margin: auto;
  padding: 24px;
  font-size: 13px;
  color: var(--chatsr-muted);
}

.pdf-state--error {
  color: var(--chatsr-danger);
}

.pdf-spin {
  animation: pdf-spin-rot 1.1s linear infinite;
}

@keyframes pdf-spin-rot {
  to {
    transform: rotate(360deg);
  }
}
</style>
