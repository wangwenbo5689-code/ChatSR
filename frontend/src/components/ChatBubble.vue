<script setup lang="ts">
import { useMessage } from "naive-ui";
import { computed, ref, watch } from "vue";
import {
  ArrowDownTrayIcon,
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  ArrowsPointingOutIcon,
  BookOpenIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  ClipboardDocumentIcon,
  DocumentTextIcon,
  FolderPlusIcon,
  PhotoIcon,
  SparklesIcon,
  TrashIcon,
} from "@heroicons/vue/24/outline";

import BrandLogo from "./BrandLogo.vue";
import ComparisonMatrixCard from "./ComparisonMatrixCard.vue";
import FigureLightbox from "./chat/FigureLightbox.vue";
import TrajectoryPanel from "./chat/TrajectoryPanel.vue";
import { exportDocumentFile } from "../api/export";
import { createPersonalNote } from "../api/personalKb";
import { copyToClipboard } from "../lib/clipboard";
import { md, renderMarkdownCached } from "../lib/markdown";
import { ui } from "../state";
import type { ChatMessage, ChatSource } from "../types";

const props = defineProps<{ message: ChatMessage; canDelete?: boolean; canRegenerate?: boolean }>();
const messageApi = useMessage();
const exportingFmt = ref<"" | "md" | "docx">("");
const savingNote = ref(false);

async function saveToPersonalKb() {
  if (!props.message.content || savingNote.value) return;
  savingNote.value = true;
  try {
    const firstLine = (parts.value.body || "")
      .split(/\r?\n/)
      .map((l) => l.replace(/^#+\s*/, "").trim())
      .find(Boolean);
    const title = (firstLine ? firstLine.slice(0, 60) : "") || "问答沉淀";
    await createPersonalNote({
      title,
      content: props.message.content,
      category: "问答沉淀",
      tags: ["ChatSR"],
    });
    messageApi.success("已存入个人知识库");
  } catch (error) {
    messageApi.error((error as Error)?.message || "存入个人知识库失败");
  } finally {
    savingNote.value = false;
  }
}

async function exportReply(format: "md" | "docx") {
  if (!props.message.content || exportingFmt.value) return;
  exportingFmt.value = format;
  try {
    const firstLine = (parts.value.body || "")
      .split(/\r?\n/)
      .map((l) => l.replace(/^#+\s*/, "").trim())
      .find(Boolean);
    const baseName = firstLine ? firstLine.slice(0, 36) : "chatsr-reply";
    await exportDocumentFile(props.message.content, format, { filename: baseName });
    messageApi.success(format === "md" ? "已导出 Markdown 文件" : "已导出 Word 文件");
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出失败");
  } finally {
    exportingFmt.value = "";
  }
}
const emit = defineEmits<{
  (event: "open-source", source: ChatSource): void;
  (event: "delete-turn"): void;
  (event: "regenerate"): void;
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

function figureCaption(img: { caption?: string; page?: number | null }) {
  return img.caption || (img.page ? `第 ${img.page} 页配图` : "文献配图");
}

function openPreview(index: number) {
  previewIndex.value = index;
}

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
      <BrandLogo class="gemini-avatar-spark" :size="28" />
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

          <TrajectoryPanel
            v-if="message.role === 'assistant' && trajectorySteps.length"
            :steps="trajectorySteps"
            :mode-label="modeLabel"
            :skill-label="skillLabel"
          />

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
            v-if="!message.pending && message.role === 'assistant'"
            type="button"
            class="tool-btn"
            :disabled="Boolean(exportingFmt)"
            title="导出为 Markdown (.md)"
            @click="exportReply('md')"
          >
            <ArrowDownTrayIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            导出 MD
          </button>
          <button
            v-if="!message.pending && message.role === 'assistant'"
            type="button"
            class="tool-btn"
            :disabled="Boolean(exportingFmt)"
            title="导出为 Word (.docx)"
            @click="exportReply('docx')"
          >
            <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            {{ exportingFmt === "docx" ? "导出中…" : "导出 Word" }}
          </button>
          <button
            v-if="!message.pending && message.role === 'assistant'"
            type="button"
            class="tool-btn"
            :disabled="savingNote"
            title="将本条回答存入个人知识库"
            @click="saveToPersonalKb"
          >
            <FolderPlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            {{ savingNote ? "保存中…" : "存入个人库" }}
          </button>
          <button
            v-if="props.canRegenerate && !message.pending && message.role === 'assistant'"
            type="button"
            class="tool-btn"
            title="重新生成本轮回答"
            @click="emit('regenerate')"
          >
            <ArrowPathIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            重新生成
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

    <FigureLightbox v-model:index="previewIndex" :images="previewImages" />
  </div>
</template>

<style scoped>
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
