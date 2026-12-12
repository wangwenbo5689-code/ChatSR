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

import ComparisonMatrixCard from "./ComparisonMatrixCard.vue";
import { copyToClipboard } from "../lib/clipboard";
import { md, renderMarkdownCached } from "../lib/markdown";
import { ui } from "../state";
import type { ChatMessage, ChatSource } from "../types";

const props = defineProps<{ message: ChatMessage; canDelete?: boolean }>();
const emit = defineEmits<{
  (event: "open-source", source: ChatSource): void;
  (event: "delete-turn"): void;
  (event: "ask-followup", question: string): void;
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

function decorateInlineCitations(renderedHtml: string, validIndexes: Set<string>): string {
  if (!validIndexes.size || !renderedHtml.includes("[")) return renderedHtml;
  const segments = renderedHtml.split(/(<[^>]+>)/g);
  let skipDepth = 0;
  let mathDepth = 0;
  return segments
    .map((segment) => {
      if (segment.startsWith("<")) {
        const lower = segment.toLowerCase();
        if (/^<(code|pre|a|button)(\s|>)/.test(lower)) {
          skipDepth += 1;
        } else if (/^<\/(code|pre|a|button)>/.test(lower)) {
          skipDepth = Math.max(0, skipDepth - 1);
        } else if (mathDepth > 0) {
          if (/^<(span|div)(\s|>)/.test(lower) && !/\/>$/.test(lower)) {
            mathDepth += 1;
          } else if (/^<\/(span|div)>/.test(lower)) {
            mathDepth = Math.max(0, mathDepth - 1);
          }
        } else if (/^<(span|div)\b[^>]*class="[^"]*\bmd-math(?:-block)?\b/.test(lower)) {
          mathDepth = 1;
        }
        return segment;
      }
      if (skipDepth > 0 || mathDepth > 0) return segment;
      return segment.replace(/\[(\d{1,3})\]/g, (match, num: string) => {
        if (!validIndexes.has(num)) return match;
        return `<button type="button" class="inline-cite-chip" data-cite-index="${num}" title="查看来源 [${num}]">${num}</button>`;
      });
    })
    .join("");
}

const inlineSourcesByIndex = computed(() => {
  const map = new Map<string, ChatSource>();
  for (const source of props.message.sources || []) {
    if (Array.isArray(source.ref_indexes) && source.ref_indexes.length) {
      for (const orig of source.ref_indexes) {
        map.set(String(orig), source);
      }
    }
    if (!map.has(String(source.index))) {
      map.set(String(source.index), source);
    }
  }
  return map;
});

const html = computed(() => {
  const rendered = renderMarkdownCached(parts.value.body, {
    cacheTail: !props.message.pending,
  });
  if (props.message.role !== "assistant") return rendered;
  const keys = new Set<string>(inlineSourcesByIndex.value.keys());
  return decorateInlineCitations(rendered, keys);
});

function onMarkdownClick(event: MouseEvent) {
  const target = event.target as HTMLElement | null;
  const chip = target?.closest<HTMLElement>(".inline-cite-chip");
  if (!chip) return;
  const idx = chip.dataset.citeIndex;
  if (!idx) return;
  const source = inlineSourcesByIndex.value.get(idx) ?? sourcesByIndex.value.get(idx);
  if (source) emit("open-source", source);
}

const COLLAPSE_MIN_CHARS = 260;
const collapsed = ref(false);
const trajectoryExpanded = ref(false);
const trajectorySteps = computed(() => props.message.trajectory || []);
const MODE_LABELS: Record<string, string> = {
  reading: "深度精读",
  comparison: "多文献对比",
  kb_qa: "知识库检索",
  personal_kb: "个人知识库",
  attachment: "附件问答",
  direct: "直接对话",
};
const modeLabel = computed(() => {
  const key = props.message.mode_id;
  return key ? MODE_LABELS[key] || "" : "";
});
const FALLBACK_SKILL_LABELS: Record<string, string> = {
  "related-work-writer": "综述起草",
  "ccf-paper-reviewer": "顶会审稿",
  "academic-polish": "学术润色",
  "research-idea-gap": "选题挖掘",
};
const skillLabel = computed(() => {
  const key = props.message.skill_id;
  if (!key) return "";
  const dynamic = ui.skills.find((s) => s.id === key)?.short_label;
  return dynamic || FALLBACK_SKILL_LABELS[key] || key;
});

const bodyLength = computed(() => parts.value.body.trim().length);

const canCollapse = computed(
  () =>
    !props.message.pending &&
    (bodyLength.value >= COLLAPSE_MIN_CHARS ||
      parts.value.citations.length >= 4 ||
      (props.message.images?.length ?? 0) >= 2),
);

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
  const ok = await copyToClipboard(props.message.content || "");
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
    <div
      v-if="message.role === 'assistant'"
      class="bubble-avatar"
      :class="{ 'is-thinking': message.pending }"
      aria-hidden="true"
    >
      <svg class="gemini-avatar-spark" viewBox="0 0 28 28" fill="none">
        <defs>
          <linearGradient id="chatsr-msg-spark" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#4285F4" />
            <stop offset="50%" stop-color="#9B72CB" />
            <stop offset="100%" stop-color="#D96570" />
          </linearGradient>
        </defs>
        <path
          d="M14 2C14.8 9.2 18.8 13.2 26 14C18.8 14.8 14.8 18.8 14 26C13.2 18.8 9.2 14.8 2 14C9.2 13.2 13.2 9.2 14 2Z"
          fill="url(#chatsr-msg-spark)"
        />
      </svg>
    </div>

    <div class="bubble" :class="[message.role, { error: message.error }]">
      <div v-if="message.pending && !message.content && !message.comparison" class="typing">
        <span class="typing-dots"><span></span><span></span><span></span></span>
        <span class="typing-status">{{ message.status || "正在思考并检索文献…" }}</span>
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
          <ComparisonMatrixCard
            v-if="message.role === 'assistant' && message.comparison"
            :comparison="message.comparison"
            @open-source="emit('open-source', $event)"
            @ask-followup="emit('ask-followup', $event)"
          />
          <div v-if="message.pending && !message.content && message.comparison" class="typing">
            <span class="typing-dots"><span></span><span></span><span></span></span>
            <span class="typing-status">矩阵已就绪，正在流式归纳横向对比结论…</span>
          </div>

          <div
            v-if="message.role === 'assistant' && trajectorySteps.length"
            class="trajectory-panel"
          >
            <button
              type="button"
              class="trajectory-toggle"
              :aria-expanded="trajectoryExpanded"
              @click="trajectoryExpanded = !trajectoryExpanded"
            >
              <SparklesIcon class="ow-icon ow-icon-xs trajectory-icon" aria-hidden="true" />
              <span>思考与取证轨迹（{{ trajectorySteps.length }} 步）</span>
              <span v-if="modeLabel" class="trajectory-mode-pill">{{ modeLabel }}</span>
              <span v-if="skillLabel" class="trajectory-skill-pill">{{ skillLabel }}</span>
              <ChevronDownIcon
                class="ow-icon ow-icon-xs trajectory-chevron"
                :class="{ 'is-open': trajectoryExpanded }"
                aria-hidden="true"
              />
            </button>
            <ol v-if="trajectoryExpanded" class="trajectory-list">
              <li
                v-for="(step, idx) in trajectorySteps"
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

          <div v-if="parts.body" class="md-body" v-html="html" @click="onMarkdownClick"></div>

          <div v-if="citationItems.length" class="citations">
            <p class="citations-title">
              <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              <span>引用来源</span>
              <span class="citations-count">{{ citationItems.length }}</span>
            </p>
            <ul>
              <li
                v-for="item in citationItems"
                :key="item.key"
                :class="{ clickable: !!sourcesByIndex.get(item.index) }"
                :title="sourcesByIndex.get(item.index) ? '查看原文与 PDF 高亮' : ''"
                @click="openSource(item)"
              >
                <span v-if="item.index" class="cite-index">{{ item.index }}</span>
                <span class="cite-text">{{ item.text }}</span>
                <span v-if="sourcesByIndex.get(item.index)" class="cite-hint">
                  原文
                  <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                </span>
              </li>
            </ul>
          </div>

          <div v-if="tableSources.length" class="data-sources">
            <p class="citations-title">
              <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              <span>表格数据来源</span>
            </p>
            <div class="md-body" v-html="tableSourcesHtml"></div>
          </div>
        </template>

        <div
          v-if="!collapsed && message.role === 'assistant' && message.images?.length"
          class="figure-list"
        >
          <p class="figures-title">
            <PhotoIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            <span>文献配图</span>
          </p>
          <div class="figure-grid">
            <figure v-for="(img, index) in message.images" :key="img.url" class="figure-item">
              <button
                type="button"
                class="figure-thumb"
                :aria-label="`放大预览：${figureCaption(img)}`"
                @click="openPreview(index)"
              >
                <img :src="img.url" :alt="img.caption || '文献配图'" loading="lazy" />
                <span class="figure-zoom">
                  <ArrowsPointingOutIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                  放大
                </span>
              </button>
              <figcaption>{{ figureCaption(img) }}</figcaption>
            </figure>
          </div>
        </div>

        <div
          v-if="message.content && (message.role === 'assistant' || canCollapse)"
          class="bubble-tools"
        >
          <button
            v-if="canCollapse"
            type="button"
            class="tool-btn"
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
            class="tool-btn"
            @click="copyMarkdown"
          >
            <CheckIcon v-if="copied" class="ow-icon ow-icon-xs" aria-hidden="true" />
            <ClipboardDocumentIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
            {{ copied ? "已复制" : "复制" }}
          </button>
          <button
            v-if="props.canDelete && message.role === 'assistant'"
            type="button"
            class="tool-btn is-danger"
            title="删除这一轮问答"
            @click="emit('delete-turn')"
          >
            <TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            删除本轮
          </button>
        </div>

        <div
          v-if="
            !collapsed &&
            !message.pending &&
            message.role === 'assistant' &&
            message.followups?.length
          "
          class="followup-list"
        >
          <p class="followup-title">
            <SparklesIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            继续追问
          </p>
          <div class="followup-chips">
            <button
              v-for="q in message.followups"
              :key="q"
              type="button"
              class="followup-chip"
              @click="emit('ask-followup', q)"
            >
              {{ q }}
            </button>
          </div>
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

.bubble-row {
  position: relative;
  display: flex;
  align-items: flex-start;
  gap: 0;
  margin-bottom: 42px;
}

.bubble-row.user {
  justify-content: flex-end;
  margin-bottom: 30px;
}

.bubble-avatar {
  position: absolute;
  left: -44px;
  top: 2px;
  flex: none;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  border-radius: 50%;
}

.gemini-avatar-spark {
  width: 28px;
  height: 28px;
}

.bubble-avatar.is-thinking .gemini-avatar-spark {
  animation: gemini-pulse 1.8s ease-in-out infinite;
}

@keyframes gemini-pulse {
  0%,
  100% {
    transform: scale(1) rotate(0deg);
    opacity: 0.9;
  }
  50% {
    transform: scale(1.14) rotate(45deg);
    opacity: 1;
  }
}

.bubble {
  position: relative;
  min-width: 0;
  word-break: break-word;
}

.bubble.user {
  max-width: min(760px, 84%);
  padding: 14px 22px;
  border: 0;
  border-radius: 26px 26px 6px 26px;
  background: var(--chatsr-surface-hover);
  color: var(--chatsr-text);
  font-size: 16.5px;
  line-height: 1.72;
}

.bubble.user .md-body {
  font-size: 16.5px;
  line-height: 1.72;
  color: var(--chatsr-text);
}

.bubble.user .md-body :deep(p:last-child) {
  margin-bottom: 0;
}

.bubble.assistant {
  flex: 1;
  width: 100%;
  max-width: 100%;
  padding: 2px 0 0;
  background: transparent;
  color: var(--chatsr-text);
}

.bubble.error {
  padding: 14px 18px;
  border: 1px solid #f6aea9;
  border-radius: 16px;
  background: #fce8e6;
  color: var(--chatsr-danger);
}

.bubble-attachment {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
  padding: 8px 12px;
  border: 1px solid var(--chatsr-line);
  border-radius: 14px;
  background: #ffffff;
}

.bubble-attachment-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 10px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  flex: none;
}

.bubble-attachment-text {
  min-width: 0;
}

.bubble-attachment-name {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  color: var(--chatsr-text);
  line-height: 1.4;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.bubble-attachment-meta {
  margin: 1px 0 0;
  font-size: 12px;
  color: var(--chatsr-muted);
  line-height: 1.4;
}

.typing {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  min-height: 28px;
  padding: 4px 0;
}

.typing-dots {
  display: inline-flex;
  gap: 4px;
  align-items: center;
}

.typing-dots span {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--chatsr-accent);
  animation: gemini-blink 1.2s infinite ease-in-out;
}

.typing-dots span:nth-child(2) {
  animation-delay: 0.18s;
  background: #9b72cb;
}

.typing-dots span:nth-child(3) {
  animation-delay: 0.36s;
  background: #d96570;
}

.typing-status {
  font-size: 13.5px;
  color: var(--chatsr-muted);
}

@keyframes gemini-blink {
  0%,
  80%,
  100% {
    opacity: 0.35;
    transform: translateY(0);
  }
  40% {
    opacity: 1;
    transform: translateY(-2px);
  }
}

.bubble-collapsed {
  margin-top: 2px;
  padding: 12px 16px;
  border-radius: 16px;
  background: var(--chatsr-surface-muted);
}

.bubble-collapsed-text {
  margin: 0;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
  color: var(--chatsr-text-secondary);
  font-size: 14px;
  line-height: 1.65;
}

.bubble-collapsed-meta {
  margin: 6px 0 0;
  color: var(--chatsr-muted);
  font-size: 12px;
}

/* Inline citation pills */
.md-body :deep(.inline-cite-chip) {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin: 0 2px;
  padding: 0 6px;
  min-width: 20px;
  height: 19px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  font-size: 11px;
  font-weight: 600;
  line-height: 1;
  vertical-align: 1px;
  cursor: pointer;
  transition: background 0.15s ease, transform 0.12s ease;
}

.md-body :deep(.inline-cite-chip:hover) {
  background: var(--chatsr-accent-soft);
  transform: translateY(-1px);
}

/* References & Data Sources */
.citations,
.data-sources {
  margin-top: 22px;
  padding: 18px 20px;
  border-radius: 18px;
  background: var(--chatsr-surface-subtle);
  border: 1px solid var(--chatsr-line-soft);
}

.citations-title,
.figures-title {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0 0 12px;
  font-size: 14px;
  font-weight: 600;
  color: var(--chatsr-text-secondary);
}

.citations-count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 20px;
  height: 18px;
  padding: 0 6px;
  border-radius: 999px;
  background: var(--chatsr-surface-hover);
  color: var(--chatsr-text-secondary);
  font-size: 11px;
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
  align-items: flex-start;
  gap: 12px;
  padding: 9px 12px;
  border-radius: 12px;
  font-size: 14.5px;
  line-height: 1.65;
  color: var(--chatsr-text-secondary);
  transition: background 0.15s ease, color 0.15s ease;
}

.citations li.clickable {
  cursor: pointer;
}

.citations li.clickable:hover {
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-text);
}

.cite-index {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 20px;
  height: 20px;
  margin-top: 1px;
  border-radius: 999px;
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-size: 11px;
  font-weight: 600;
}

.cite-text {
  min-width: 0;
  flex: 1;
}

.cite-hint {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  margin-left: auto;
  font-size: 12px;
  font-weight: 500;
  color: var(--chatsr-accent-hover);
}

/* Figures */
.figure-list {
  margin-top: 18px;
}

.figure-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 12px;
}

.figure-item {
  margin: 0;
  padding: 10px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 16px;
  background: var(--chatsr-surface-subtle);
}

.figure-thumb {
  position: relative;
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  border-radius: 10px;
  background: #ffffff;
  cursor: zoom-in;
  overflow: hidden;
}

.figure-item img {
  display: block;
  width: 100%;
  max-height: 320px;
  object-fit: contain;
  background: #ffffff;
}

.figure-item figcaption {
  margin-top: 8px;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--chatsr-muted);
}

.figure-zoom {
  position: absolute;
  right: 8px;
  bottom: 8px;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(31, 31, 31, 0.72);
  color: #ffffff;
  font-size: 11.5px;
  opacity: 0;
  transition: opacity 0.15s ease;
  pointer-events: none;
}

.figure-thumb:hover .figure-zoom,
.figure-thumb:focus-visible .figure-zoom {
  opacity: 1;
}

/* Action bar under assistant prose (Gemini subtle left-aligned icons) */
.bubble-tools {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 16px;
}

.bubble.user .bubble-tools {
  justify-content: flex-end;
  margin-top: 8px;
}

.tool-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 36px;
  padding: 0 13px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.tool-btn:hover {
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text);
}

.tool-btn.is-danger:hover {
  background: #fce8e6;
  color: var(--chatsr-danger);
}

/* Follow-up chips */
.followup-list {
  margin-top: 20px;
}

.followup-title {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin: 0 0 10px;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--chatsr-muted);
}

.followup-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.followup-chip {
  padding: 10px 16px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text);
  font-size: 14px;
  line-height: 1.45;
  text-align: left;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.followup-chip:hover {
  background: var(--chatsr-accent-wash);
  border-color: #a8c7fa;
  color: var(--chatsr-accent-hover);
}

/* Lightbox */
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

@media (max-width: 720px) {
  .bubble-row {
    gap: 10px;
    margin-bottom: 24px;
  }

  .bubble-avatar {
    position: static;
    width: 24px;
    height: 24px;
    margin-top: 2px;
  }

  .gemini-avatar-spark {
    width: 20px;
    height: 20px;
  }

  .bubble.user {
    max-width: 90%;
    padding: 10px 15px;
    font-size: 14.5px;
  }
}
</style>
