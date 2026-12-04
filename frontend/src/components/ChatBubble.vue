<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import {
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  ArrowsPointingOutIcon,
  BookOpenIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ChevronUpIcon,
  ClipboardDocumentIcon,
  DocumentTextIcon,
  MinusIcon,
  PhotoIcon,
  PlusIcon,
  SparklesIcon,
  TrashIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import { md } from "../lib/markdown";
import type { ChatMessage, ChatSource } from "../types";

const props = defineProps<{ message: ChatMessage; canDelete?: boolean }>();
const emit = defineEmits<{
  (event: "open-source", source: ChatSource): void;
  (event: "delete-turn"): void;
}>();

const CITATION_MARK = /\n{2,}(回答引用内容|参考来源)\s*[：:]/;

const parts = computed(() => {
  const text = props.message.content || "";
  if (props.message.role !== "assistant") return { body: text, citations: [] as string[] };
  const match = text.match(CITATION_MARK);
  if (!match || match.index === undefined) return { body: text, citations: [] as string[] };
  const body = text.slice(0, match.index);
  const tail = text
    .slice(match.index)
    .replace(CITATION_MARK, "")
    .trim();
  const citations = tail
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);
  return { body, citations };
});

const html = computed(() => md.render(parts.value.body));

const COLLAPSE_MIN_CHARS = 260;
const collapsed = ref(false);

const bodyLength = computed(() => parts.value.body.trim().length);

const canCollapse = computed(
  () =>
    !props.message.pending &&
    (bodyLength.value >= COLLAPSE_MIN_CHARS ||
      parts.value.citations.length >= 4 ||
      (props.message.images?.length ?? 0) >= 2),
);

/** 本轮回答用到的表格来源，用于“表格数据来源”表与折叠摘要 */
const tableSources = computed(() =>
  (props.message.sources || []).filter((source) => source.element_type === "table"),
);

const collapsedMeta = computed(() => {
  const items = ["已收起", `共 ${bodyLength.value} 字`];
  if (parts.value.citations.length) items.push(`${parts.value.citations.length} 条引用`);
  if (tableSources.value.length) items.push(`${tableSources.value.length} 条表格数据`);
  if (props.message.images?.length) items.push(`${props.message.images.length} 张配图`);
  return items.join(" · ");
});

const collapsedPreview = computed(() => {
  const plain = parts.value.body
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/^[ \t]*#{1,6}\s+/gm, "")
    .replace(/^[ \t]*[-+]\s+/gm, "")
    .replace(/[>*_`~|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return plain.length > 140 ? `${plain.slice(0, 140)}…` : plain;
});

function toggleCollapse() {
  collapsed.value = !collapsed.value;
}

/** 文献配图点击放大预览：支持缩放、拖拽平移、同轮多图左右切换 */
const previewImages = computed(() => props.message.images || []);
const previewIndex = ref<number | null>(null);
const previewFigure = computed(() => {
  if (previewIndex.value === null) return null;
  return previewImages.value[previewIndex.value] ?? null;
});
const previewCaption = computed(() => (previewFigure.value ? figureCaption(previewFigure.value) : ""));

const zoom = ref(1);
const pan = ref({ x: 0, y: 0 });
const dragging = ref(false);
const viewRef = ref<HTMLElement | null>(null);
let panOrigin: { x: number; y: number; ox: number; oy: number } | null = null;

const ZOOM_MIN = 1;
const ZOOM_MAX = 4;

const viewStyle = computed(() => ({
  transform: `translate(${pan.value.x}px, ${pan.value.y}px) scale(${zoom.value})`,
}));

function figureCaption(img: { caption?: string; page?: number | null }) {
  return img.caption || (img.page ? `第 ${img.page} 页配图` : "文献配图");
}

function openPreview(index: number) {
  previewIndex.value = index;
  resetView();
}

function closePreview() {
  previewIndex.value = null;
  resetView();
}

function resetView() {
  zoom.value = 1;
  pan.value = { x: 0, y: 0 };
  dragging.value = false;
  panOrigin = null;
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
  const next = {
    x: panOrigin.ox + (event.clientX - panOrigin.x),
    y: panOrigin.oy + (event.clientY - panOrigin.y),
  };
  pan.value = next;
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
  const total = previewImages.value.length;
  if (total < 2 || previewIndex.value === null) return;
  previewIndex.value = (previewIndex.value + delta + total) % total;
  resetView();
}

function onPreviewKey(event: KeyboardEvent) {
  if (previewIndex.value === null) return;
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

watch(previewIndex, (value) => {
  if (value === null) {
    window.removeEventListener("keydown", onPreviewKey);
    document.body.style.overflow = "";
  } else {
    window.addEventListener("keydown", onPreviewKey);
    document.body.style.overflow = "hidden";
  }
});

onBeforeUnmount(() => {
  window.removeEventListener("keydown", onPreviewKey);
  document.body.style.overflow = "";
});

// 同一位置的消息被替换（切换会话、删除本轮后列表前移）时，折叠状态不应沿用
watch(
  () => [props.message.role, props.message.content],
  () => {
    if (!props.message.pending) collapsed.value = false;
  },
);

const citationItems = computed(() =>
  parts.value.citations.map((line) => {
    const numbered = line.match(/^\[(\d+)\]\s*(.*)$/);
    return numbered
      ? { key: `${numbered[1]}-${line}`, index: numbered[1], text: numbered[2] }
      : { key: line, index: "", text: line };
  }),
);

const sourcesByIndex = computed(() => {
  const map = new Map<string, ChatSource>();
  for (const source of props.message.sources || []) {
    map.set(String(source.index), source);
  }
  return map;
});

function mdCell(value: unknown): string {
  const text = String(value ?? "").trim() || "—";
  return text.replace(/\|/g, "\\|").replace(/\n+/g, " ");
}

const tableSourcesHtml = computed(() => {
  const rows = tableSources.value;
  if (!rows.length) return "";
  const lines = [
    "| 编号 | 文献 | 表格位置 | 页码 |",
    "| --- | --- | --- | --- |",
    ...rows.map(
      (source) =>
        `| ${mdCell(source.index)} | ${mdCell(source.doc_title)} | ${mdCell(
          source.section_title,
        )} | ${mdCell(source.page ? `第 ${source.page} 页` : "")} |`,
    ),
  ];
  return md.render(lines.join("\n"));
});

function openSource(item: { index: string }) {
  const source = sourcesByIndex.value.get(item.index);
  if (source) emit("open-source", source);
}

const copied = ref(false);

async function copyMarkdown() {
  const text = props.message.content || "";
  let ok = false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      ok = true;
    }
  } catch {
    ok = false;
  }
  if (!ok) {
    // 非安全上下文或权限被拒时回退到 execCommand
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.top = "-1000px";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    document.body.removeChild(area);
  }
  copied.value = ok;
  if (ok) {
    window.setTimeout(() => {
      copied.value = false;
    }, 1500);
  }
}
</script>

<template>
  <div class="bubble-row" :class="message.role">
    <div v-if="message.role === 'assistant'" class="bubble-avatar" aria-hidden="true">
      <SparklesIcon class="ow-icon ow-icon-md" />
    </div>
    <div class="bubble" :class="[message.role, { error: message.error }]">
      <div v-if="message.pending && !message.content" class="typing">
        <span></span><span></span><span></span>
        <span v-if="message.status" class="typing-status">{{ message.status }}</span>
      </div>

      <template v-else>
        <div v-if="message.attachment" class="bubble-attachment">
          <span class="bubble-attachment-icon" aria-hidden="true">
            <DocumentTextIcon class="ow-icon ow-icon-sm" />
          </span>
          <div class="bubble-attachment-text">
            <p class="bubble-attachment-name">{{ message.attachment.filename }}</p>
            <p class="bubble-attachment-meta">
              {{ message.attachment.type_label }} · {{ message.attachment.char_count }} 字符
            </p>
          </div>
        </div>
        <div v-if="collapsed" class="bubble-collapsed">
          <p class="bubble-collapsed-text">{{ collapsedPreview }}</p>
          <p class="bubble-collapsed-meta">{{ collapsedMeta }}</p>
        </div>

        <template v-else>
          <div class="md-body" v-html="html"></div>

          <div v-if="citationItems.length" class="citations">
            <p class="citations-title">
              <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              <span class="block-label">REFERENCES</span> 引用来源
            </p>
            <ul>
              <li
                v-for="item in citationItems"
                :key="item.key"
                :class="{ clickable: !!sourcesByIndex.get(item.index) }"
                :title="sourcesByIndex.get(item.index) ? '查看原文段' : ''"
                @click="openSource(item)"
              >
                <span v-if="item.index" class="cite-index">{{ item.index }}</span>
                <span class="cite-text">{{ item.text }}</span>
                <span v-if="sourcesByIndex.get(item.index)" class="cite-hint">
                  查看原文
                  <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                </span>
              </li>
            </ul>
          </div>

          <div v-if="tableSources.length" class="data-sources">
            <p class="citations-title">
              <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              <span class="block-label">DATA SOURCES</span> 表格数据来源
            </p>
            <!-- 表格来源用 Markdown 表格渲染，与正文表格形状一致 -->
            <div class="md-body" v-html="tableSourcesHtml"></div>
          </div>
        </template>

        <div
          v-if="!collapsed && message.role === 'assistant' && message.images?.length"
          class="figure-list"
        >
          <p class="figures-title">
            <PhotoIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            <span class="block-label">FIGURES</span> 文献配图
          </p>
          <figure
            v-for="(img, index) in message.images"
            :key="img.url"
            class="figure-item"
          >
            <button
              type="button"
              class="figure-thumb"
              :aria-label="`放大预览：${figureCaption(img)}`"
              @click="openPreview(index)"
            >
              <img :src="img.url" :alt="img.caption || '文献配图'" loading="lazy" />
              <span class="figure-zoom">
                <ArrowsPointingOutIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                点击放大
              </span>
            </button>
            <figcaption>{{ figureCaption(img) }}</figcaption>
          </figure>
        </div>

        <div
          v-if="message.content && (message.role === 'assistant' || canCollapse)"
          class="bubble-tools"
        >
          <button
            v-if="canCollapse"
            type="button"
            class="collapse-btn"
            :aria-expanded="!collapsed"
            :title="collapsed ? '展开全文' : '收起内容'"
            @click="toggleCollapse"
          >
            <ChevronDownIcon v-if="collapsed" class="ow-icon ow-icon-xs" aria-hidden="true" />
            <ChevronUpIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
            {{ collapsed ? "展开全文" : "收起" }}
          </button>
          <button
            v-if="message.role === 'assistant'"
            type="button"
            class="copy-btn"
            @click="copyMarkdown"
          >
            <CheckIcon v-if="copied" class="ow-icon ow-icon-xs" aria-hidden="true" />
            <ClipboardDocumentIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
            {{ copied ? "已复制" : "复制全文" }}
          </button>
          <button
            v-if="props.canDelete && message.role === 'assistant'"
            type="button"
            class="delete-btn"
            title="删除这一轮问答"
            @click="emit('delete-turn')"
          >
            <TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            删除本轮
          </button>
        </div>
      </template>
    </div>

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
          v-if="previewImages.length > 1"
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
              <span v-if="previewImages.length > 1" class="lightbox-count">
                {{ (previewIndex ?? 0) + 1 }} / {{ previewImages.length }}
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
          v-if="previewImages.length > 1"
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
  </div>
</template>

<style>
/* Markdown 由 v-html 渲染，子节点不带 scoped 属性，故此处使用全局样式（类名均为本组件专属） */
.bubble-row {
  display: flex;
  gap: 10px;
  margin-bottom: 18px;
}

.bubble-row.user {
  justify-content: flex-end;
}

.bubble-avatar {
  flex: none;
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: #0f766e;
  color: #fff;
  font-size: 12.5px;
  font-weight: 600;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-top: 2px;
}

.bubble {
  position: relative;
  max-width: 780px;
  border-radius: 12px;
  padding: 12px 16px;
  font-size: 14px;
  line-height: 1.75;
  word-break: break-word;
}

.bubble.user {
  background: #0f766e;
  color: #f8fbfa;
  border-radius: 12px 12px 4px 12px;
  box-shadow: 0 1px 2px rgba(15, 118, 110, 0.18);
}

.bubble.assistant {
  background: #fff;
  border: 1px solid #e6ecf0;
  border-radius: 4px 12px 12px 12px;
  color: #111827;
}

.bubble.error {
  border-color: #f0c4c4;
  background: #fdf6f6;
  color: #b91c1c;
}

.bubble-tools {
  display: flex;
  justify-content: flex-end;
  gap: 2px;
  margin-top: 8px;
}

.copy-btn {
  border: none;
  background: transparent;
  color: #4b5563;
  font-size: 12.5px;
  line-height: 1;
  padding: 5px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.copy-btn:hover,
.copy-btn:focus-visible {
  background: #f3f4f6;
  color: #111827;
  outline: none;
}

.delete-btn {
  border: none;
  background: transparent;
  color: #6b7280;
  font-size: 12.5px;
  line-height: 1;
  padding: 5px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.delete-btn:hover,
.delete-btn:focus-visible {
  background: #fdf2f2;
  color: #b91c1c;
  outline: none;
}

.collapse-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  border: none;
  background: transparent;
  color: #6b7280;
  font-size: 12.5px;
  line-height: 1;
  padding: 5px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.collapse-btn:hover,
.collapse-btn:focus-visible {
  background: #f3f4f6;
  color: #374151;
  outline: none;
}

.typing {
  display: inline-flex;
  gap: 4px;
  align-items: center;
  height: 20px;
}

.typing span {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #a9babf;
  animation: blink 1.2s infinite ease-in-out;
}

.typing span:nth-child(2) {
  animation-delay: 0.2s;
}

.typing span:nth-child(3) {
  animation-delay: 0.4s;
}

.typing .typing-status {
  width: auto;
  height: auto;
  border-radius: 0;
  background: none;
  animation: none;
  margin-left: 6px;
  font-size: 12px;
  color: #6b7f86;
  white-space: nowrap;
}

@keyframes blink {
  0%,
  80%,
  100% {
    opacity: 0.3;
    transform: translateY(0);
  }
  40% {
    opacity: 1;
    transform: translateY(-2px);
  }
}

.md-body {
  font-size: 14px;
  line-height: 1.78;
  overflow-wrap: anywhere;
}

.md-body p {
  margin: 0 0 0.7em;
}

.md-body p:last-child {
  margin-bottom: 0;
}

.md-body h1,
.md-body h2,
.md-body h3,
.md-body h4,
.md-body h5,
.md-body h6 {
  margin: 1.05em 0 0.5em;
  font-weight: 650;
  color: #0f3d3a;
  line-height: 1.45;
}

.md-body h1 {
  font-size: 17px;
}

.md-body h2 {
  font-size: 16px;
  padding-bottom: 4px;
  border-bottom: 1px solid #edf2f2;
}

.md-body h3 {
  font-size: 15px;
}

.md-body h4,
.md-body h5,
.md-body h6 {
  font-size: 14px;
}

.md-body strong {
  font-weight: 650;
  color: #0b3d39;
}

.md-body em {
  font-style: italic;
}

.md-body ul,
.md-body ol {
  margin: 0.3em 0 0.75em;
  padding-left: 1.5em;
}

.md-body li {
  margin-bottom: 0.25em;
}

.md-body li > p {
  margin: 0;
}

.md-body code {
  background: #f1f5f6;
  border-radius: 4px;
  padding: 1px 5px;
  font-size: 13px;
  font-family: "JetBrains Mono", Consolas, monospace;
}

.md-body pre {
  background: #f6f8f9;
  border: 1px solid #e6ecf0;
  border-radius: 8px;
  padding: 10px 12px;
  overflow-x: auto;
  margin: 0.6em 0;
  line-height: 1.6;
}

.md-body pre code {
  background: transparent;
  padding: 0;
  font-size: 13px;
}

.md-body blockquote {
  margin: 0.6em 0;
  padding: 4px 12px;
  border-left: 3px solid #cfe3df;
  background: #f8fbfa;
  color: #4a5b64;
  border-radius: 0 6px 6px 0;
}

.md-body hr {
  border: none;
  border-top: 1px solid #edf2f2;
  margin: 1em 0;
}

.md-body a {
  color: #0f766e;
  text-decoration: none;
  border-bottom: 1px solid rgba(15, 118, 110, 0.35);
}

.md-body a:hover {
  color: #0b5f58;
}

.md-body img {
  max-width: 100%;
  border-radius: 8px;
  display: block;
  margin: 0.6em 0;
}

.md-table {
  overflow-x: auto;
  margin: 0.6em 0;
}

.md-body table {
  border-collapse: collapse;
  min-width: 100%;
  font-size: 13px;
}

.md-body th,
.md-body td {
  border: 1px solid #e6ecf0;
  padding: 6px 10px;
  text-align: left;
}

.md-body th {
  background: #f6f9fa;
  color: #374151;
  font-weight: 600;
  white-space: nowrap;
}

.citations {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed #e2eaea;
}

.citations-title {
  margin: 0 0 6px;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: #6b7280;
}

.citations ul {
  margin: 0;
  padding: 0;
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.citations li {
  display: flex;
  align-items: baseline;
  gap: 8px;
  font-size: 13px;
  color: #52646d;
  background: #f7faf9;
  border-radius: 6px;
  padding: 5px 9px;
}

.citations li.clickable {
  cursor: pointer;
  transition: background 0.15s ease, box-shadow 0.15s ease;
}

.citations li.clickable:hover {
  background: #eef7f4;
  box-shadow: inset 2px 0 0 #0f766e;
}

.cite-hint {
  flex: none;
  margin-left: auto;
  font-size: 12.5px;
  color: #0f766e;
  opacity: 0.75;
}

.cite-index {
  flex: none;
  min-width: 16px;
  height: 16px;
  border-radius: 4px;
  background: #e8f4f1;
  color: #0f766e;
  font-size: 12.5px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.figure-list {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed #e2eaea;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.data-sources {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed #e2eaea;
}

.figures-title {
  margin: 0;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: #6b7280;
}

.figure-item {
  margin: 0;
  background: #fbfdfc;
  border: 1px solid #e6eeeb;
  border-radius: 8px;
  padding: 8px;
}

.figure-item img {
  display: block;
  width: 100%;
  max-height: 360px;
  object-fit: contain;
  border-radius: 5px;
  background: #fff;
}

.figure-item figcaption {
  margin-top: 6px;
  font-size: 13px;
  line-height: 1.5;
  color: #5a6c75;
}

.cite-text {
  min-width: 0;
  line-height: 1.6;
}

/* 用户气泡：深色底上的 Markdown 元素配色 */
.bubble.user .md-body {
  color: #f8fbfa;
}

.bubble.user .md-body strong {
  color: #ffffff;
}

.bubble.user .md-body code {
  background: rgba(255, 255, 255, 0.16);
  color: #f1fffb;
}

.bubble.user .md-body pre {
  background: rgba(255, 255, 255, 0.14);
  border-color: rgba(255, 255, 255, 0.25);
}

.bubble.user .md-body pre code {
  background: transparent;
  color: #f1fffb;
}

.bubble.user .md-body a {
  color: #d7fff7;
  border-bottom-color: rgba(215, 255, 247, 0.4);
}

.bubble.user .md-body h1,
.bubble.user .md-body h2,
.bubble.user .md-body h3,
.bubble.user .md-body h4 {
  color: #ffffff;
}

.bubble.user .md-body h2 {
  border-bottom-color: rgba(255, 255, 255, 0.18);
}

.bubble.user .md-body blockquote {
  background: rgba(255, 255, 255, 0.1);
  border-left-color: rgba(255, 255, 255, 0.32);
  color: #eaf6f3;
}

.bubble.user .md-body th,
.bubble.user .md-body td {
  border-color: rgba(255, 255, 255, 0.28);
  font-size: 13px;
}

.bubble.user .md-body th {
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
}

.bubble.user .md-body hr {
  border-top-color: rgba(255, 255, 255, 0.18);
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.bubble-row {
  gap: 12px;
  margin-bottom: 24px;
}

.bubble-avatar {
  width: 29px;
  height: 31px;
  margin-top: 3px;
  border: 1px solid var(--chatsr-accent);
  border-radius: 2px;
  background: var(--chatsr-surface);
  color: var(--chatsr-accent);
  font-family: var(--chatsr-font-display);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.05em;
  box-shadow: inset 0 0 0 3px var(--chatsr-surface), inset 0 0 0 4px rgba(46, 90, 68, 0.15);
}

.bubble {
  max-width: 780px;
  padding: 14px 18px;
  border-radius: var(--chatsr-r-control);
  font-size: 14.5px;
  line-height: 1.85;
}

.bubble.user {
  max-width: 640px;
  border: 1px solid var(--chatsr-accent);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-accent);
  color: var(--chatsr-on-accent);
  box-shadow: none;
}

.bubble.assistant {
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-raised);
  color: var(--chatsr-text);
  box-shadow: var(--chatsr-shadow-card);
}

.bubble.error {
  border-color: rgba(161, 70, 60, 0.34);
  background: #fbf5f1;
  color: var(--chatsr-danger);
}

.bubble-tools {
  margin-top: 12px;
  gap: 4px;
}

.bubble-collapsed {
  margin-top: 2px;
  padding: 10px 12px;
  border: 1px dashed var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-sunken);
}

.bubble-collapsed-text {
  margin: 0;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
  color: var(--chatsr-text-secondary);
  font-size: 13.5px;
  line-height: 1.75;
}

.bubble-collapsed-meta {
  margin: 6px 0 0;
  color: var(--chatsr-faint);
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.03em;
}

.bubble.user .bubble-collapsed {
  border-color: rgba(255, 255, 255, 0.28);
  background: rgba(255, 255, 255, 0.1);
}

.bubble.user .bubble-collapsed-text {
  color: rgba(255, 255, 255, 0.82);
}

.bubble.user .bubble-collapsed-meta {
  color: rgba(255, 255, 255, 0.58);
}

.bubble.user .collapse-btn {
  color: rgba(255, 255, 255, 0.72);
}

.bubble.user .collapse-btn:hover,
.bubble.user .collapse-btn:focus-visible {
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
}

.copy-btn,
.delete-btn,
.collapse-btn {
  padding: 4px 7px;
  border-radius: 8px;
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  letter-spacing: 0;
}

.collapse-btn {
  color: var(--chatsr-faint);
}

.collapse-btn:hover,
.collapse-btn:focus-visible {
  background: #f3f4f6;
  color: var(--chatsr-text);
}

.copy-btn {
  color: var(--chatsr-faint);
}

.copy-btn:hover,
.copy-btn:focus-visible {
  background: #f3f4f6;
  color: var(--chatsr-text);
}

.delete-btn {
  color: var(--chatsr-faint);
}

.delete-btn:hover,
.delete-btn:focus-visible {
  background: #f8ede9;
  color: var(--chatsr-danger);
}

.typing span {
  background: var(--chatsr-accent);
}

.md-body {
  font-size: 14.5px;
  line-height: 1.88;
}

.md-math {
  white-space: nowrap;
  vertical-align: baseline;
}

.md-math-block {
  display: block;
  margin: 0.7em 0;
  padding: 2px 0;
  overflow-x: auto;
  overflow-y: hidden;
  text-align: center;
}

.md-math-block .katex-display {
  margin: 0.4em 0;
}

.md-tex {
  white-space: nowrap;
}

.md-tex-radicand {
  border-top: 1px solid currentColor;
}

.md-body p {
  margin: 0 0 0.78em;
}

.md-body h1,
.md-body h2,
.md-body h3,
.md-body h4,
.md-body h5,
.md-body h6 {
  margin: 1.15em 0 0.55em;
  font-family: var(--chatsr-font-display);
  font-weight: 600;
  line-height: 1.45;
  letter-spacing: 0;
  color: var(--chatsr-text);
}

.md-body h1 {
  font-size: 19px;
}

.md-body h2 {
  font-size: 17px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.md-body h3 {
  font-size: 15.5px;
}

.md-body h4,
.md-body h5,
.md-body h6 {
  font-size: 14.5px;
}

.md-body strong {
  font-weight: 650;
  color: var(--chatsr-accent);
}

.md-body code {
  padding: 1px 5px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 2px;
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text-secondary);
  font-size: 13px;
}

.md-body pre {
  padding: 11px 13px;
  margin: 0.7em 0;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-sunken);
}

.md-body pre code {
  border: none;
  background: transparent;
  padding: 0;
  font-size: 13px;
}

.md-body blockquote {
  margin: 0.7em 0;
  padding: 5px 13px;
  border-left: 2px solid var(--chatsr-line-strong);
  border-radius: 0;
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-muted);
}

.md-body hr {
  border-top: 1px solid var(--chatsr-line);
  margin: 1.1em 0;
}

.md-body a {
  color: var(--chatsr-accent);
  text-decoration: none;
  border-bottom: 1px solid rgba(46, 90, 68, 0.35);
}

.md-body a:hover {
  color: var(--chatsr-accent-hover);
}

.md-body img {
  border-radius: 4px;
}

.md-body table {
  font-size: 13px;
}

.md-body th,
.md-body td {
  border: 1px solid var(--chatsr-line);
  padding: 7px 10px;
}

.md-body th {
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text-secondary);
}

.citations {
  margin-top: 15px;
  padding-top: 12px;
  border-top: 1px solid var(--chatsr-line);
}

.block-label {
  margin-right: 5px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  font-weight: 500;
  letter-spacing: 0.12em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.citations-title,
.figures-title {
  margin: 0 0 7px;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: var(--chatsr-muted);
}

.citations ul {
  gap: 0;
}

.citations li {
  align-items: flex-start;
  gap: 8px;
  padding: 7px 4px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  border-radius: 0;
  background: transparent;
  font-size: 13px;
  line-height: 1.65;
  color: var(--chatsr-text-secondary);
}

.citations li:last-child {
  border-bottom: 0;
}

.citations li.clickable:hover {
  background: var(--chatsr-accent-wash);
  box-shadow: none;
}

.cite-index {
  min-width: 17px;
  height: 18px;
  margin-top: 1px;
  border: 1px solid rgba(154, 97, 40, 0.32);
  border-radius: 2px;
  background: var(--chatsr-citation-soft);
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-display);
  font-size: 12px;
  font-weight: 500;
}

.cite-hint {
  margin-left: auto;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.03em;
  color: var(--chatsr-accent);
  opacity: 0.75;
}

.figure-list {
  margin-top: 15px;
  padding-top: 12px;
  border-top: 1px solid var(--chatsr-line);
  gap: 12px;
}

.data-sources {
  margin-top: 15px;
  padding-top: 12px;
  border-top: 1px solid var(--chatsr-line);
}

.figure-item {
  padding: 8px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface);
}

.figure-item img {
  border-radius: 2px;
}

.figure-item figcaption {
  margin-top: 7px;
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--chatsr-muted);
}

/* 配图点击放大 */
.figure-thumb {
  position: relative;
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  border-radius: 2px;
  background: transparent;
  cursor: zoom-in;
  overflow: hidden;
}

.figure-thumb:focus-visible {
  outline: 2px solid var(--chatsr-accent);
  outline-offset: 2px;
}

.figure-zoom {
  position: absolute;
  right: 8px;
  bottom: 8px;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 8px;
  border-radius: 999px;
  border: 1px solid rgba(15, 23, 32, 0.12);
  background: rgba(255, 255, 255, 0.9);
  color: #3f4a52;
  font-size: 11.5px;
  line-height: 1.5;
  opacity: 0;
  transition: opacity 0.15s ease;
  pointer-events: none;
}

.figure-thumb:hover .figure-zoom,
.figure-thumb:focus-visible .figure-zoom {
  opacity: 1;
}

.figure-lightbox {
  position: fixed;
  inset: 0;
  z-index: 4000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 32px 32px 26px;
  background: rgba(15, 19, 23, 0.84);
  animation: lightbox-in 0.16s ease;
}

.lightbox-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  margin: 0;
  width: fit-content;
  max-width: min(96vw, 1560px);
  max-height: 90vh;
  padding: 10px;
  border-radius: 10px;
  background: #ffffff;
  box-shadow: 0 18px 60px rgba(0, 0, 0, 0.45);
}

.lightbox-canvas {
  display: flex;
  justify-content: center;
  overflow: hidden;
  max-width: min(96vw, 1500px);
  max-height: calc(90vh - 96px);
  border-radius: 3px;
}

.lightbox-view {
  display: block;
  transform-origin: center center;
  will-change: transform;
  touch-action: none;
  user-select: none;
  cursor: default;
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
  border-radius: 3px;
  user-select: none;
  -webkit-user-drag: none;
}

.lightbox-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  width: 100%;
  min-width: 0;
}

.lightbox-stage figcaption {
  flex: 1 1 auto;
  min-width: 0;
  max-width: 700px;
  padding: 0 6px 2px;
  font-size: 12.5px;
  line-height: 1.6;
  color: #47525a;
  text-align: left;
}

.lightbox-tools {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border: 1px solid #e3e8ec;
  border-radius: 999px;
  background: #f7f9fa;
}

.lightbox-tool {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: #4a565e;
  cursor: pointer;
}

.lightbox-tool:hover:not(:disabled) {
  background: #e8edf1;
}

.lightbox-tool:disabled {
  color: #bcc4ca;
  cursor: default;
}

.lightbox-zoom,
.lightbox-count {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: #6b7680;
}

.lightbox-zoom {
  min-width: 34px;
  text-align: center;
}

.lightbox-count {
  min-width: 32px;
  padding-left: 6px;
  text-align: center;
}

.lightbox-nav {
  position: fixed;
  top: 50%;
  transform: translateY(-50%);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  padding: 0;
  border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.12);
  color: #ffffff;
  cursor: pointer;
  transition: background 0.15s ease;
}

.lightbox-nav:hover {
  background: rgba(255, 255, 255, 0.26);
}

.lightbox-nav--prev {
  left: 18px;
}

.lightbox-nav--next {
  right: 18px;
}

.lightbox-close {
  position: fixed;
  top: 16px;
  right: 18px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  padding: 0;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
  cursor: pointer;
  transition:
    background 0.15s ease,
    border-color 0.15s ease;
}

.lightbox-close:hover {
  background: rgba(255, 255, 255, 0.26);
  border-color: rgba(255, 255, 255, 0.4);
}

@keyframes lightbox-in {
  from {
    opacity: 0;
  }
  to {
    opacity: 1;
  }
}

.bubble.user .md-body {
  color: var(--chatsr-on-accent);
}

.bubble.user .md-body strong {
  color: #ffffff;
}

.bubble.user .md-body code {
  border-color: rgba(255, 255, 255, 0.2);
  background: rgba(255, 255, 255, 0.13);
  color: #f5fbf7;
}

.bubble.user .md-body pre {
  border-color: rgba(255, 255, 255, 0.22);
  background: rgba(255, 255, 255, 0.1);
}

.bubble.user .md-body h1,
.bubble.user .md-body h2,
.bubble.user .md-body h3,
.bubble.user .md-body h4 {
  color: #ffffff;
}

.bubble.user .md-body blockquote {
  border-left-color: rgba(255, 255, 255, 0.32);
  background: rgba(255, 255, 255, 0.09);
  color: rgba(255, 255, 255, 0.78);
}

.bubble-attachment {
  display: flex;
  align-items: center;
  gap: 9px;
  margin-bottom: 10px;
  padding: 7px 9px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.1);
}

.bubble-attachment-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.14);
  flex: none;
}

.bubble-attachment-text {
  min-width: 0;
}

.bubble-attachment-name {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.5;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.bubble-attachment-meta {
  margin: 1px 0 0;
  font-size: 12.5px;
  line-height: 1.5;
  opacity: 0.72;
}

@media (max-width: 900px) {
  .bubble-row {
    gap: 8px;
    margin-bottom: 20px;
  }

  .bubble-avatar {
    width: 25px;
    height: 27px;
    font-size: 11.5px;
  }

  .bubble {
    max-width: 100%;
    padding: 12px 14px;
    font-size: 14px;
  }

  .bubble.user {
    max-width: 92%;
  }

  .md-body {
    font-size: 14px;
  }

  .md-body h1 {
    font-size: 17px;
  }

  .md-body h2 {
    font-size: 16px;
  }

  .md-body h3 {
    font-size: 14.5px;
  }
}
</style>
