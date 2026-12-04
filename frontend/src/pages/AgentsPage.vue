<script setup lang="ts">
import { NButton, NCard, NDrawer, NDrawerContent, NEmpty, NInput, NInputNumber, NTag, useMessage } from "naive-ui";
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  BookOpenIcon,
  CheckIcon,
  ChevronDownIcon,
  ClipboardDocumentIcon,
  DocumentTextIcon,
  ExclamationTriangleIcon,
  MagnifyingGlassIcon,
  PhotoIcon,
  RectangleStackIcon,
  SparklesIcon,
  Squares2X2Icon,
  TableCellsIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import {
  fetchAgentAspects,
  runComparisonAgent,
  runReadingAgent,
} from "../api/agents";
import type {
  AgentAspect,
  ComparisonCell,
  ComparisonResult,
  ComparisonRow,
  ReadingImage,
  ReadingNote,
  ReadingResult,
  ReadingTraceStep,
} from "../api/agents";
import { fetchDocuments } from "../api/kb";
import type { KbDocument } from "../api/kb";
import { md } from "../lib/markdown";

const messageApi = useMessage();

type Mode = "reading" | "comparison";

const CATEGORY_ORDER = ["contributions", "method", "experiments", "limitations"] as const;
const CATEGORY_LABELS: Record<string, string> = {
  contributions: "贡献与主张",
  method: "方法与机制",
  experiments: "实验与结果",
  limitations: "局限与不足",
};
const STATUS_LABELS: Record<string, string> = {
  complete: "覆盖完整",
  partial: "部分覆盖",
  insufficient: "证据不足",
};
const ROW_STATUS_LABELS: Record<string, string> = {
  supported: "跨篇支持",
  partial: "单篇支持",
  insufficient: "均未报告",
  conflict: "跨篇冲突",
};
const CELL_STATUS_LABELS: Record<string, string> = {
  supported: "有证据",
  not_reported: "未报告",
  conflict: "内部冲突",
};

const mode = ref<Mode>("comparison");
const docs = ref<KbDocument[]>([]);
const docsLoading = ref(false);
const keyword = ref("");
const readingDocId = ref("");
const comparisonDocIds = ref<string[]>([]);

const focus = ref("");
const maxSections = ref(8);
const question = ref("");
const aspects = ref<AgentAspect[]>([]);
const selectedAspects = ref<string[]>([]);

const running = ref(false);
const reading = ref<ReadingResult | null>(null);
const comparison = ref<ComparisonResult | null>(null);

const focusOptions = [
  { label: "不限", value: "" },
  { label: "贡献", value: "贡献" },
  { label: "方法", value: "方法" },
  { label: "实验", value: "实验" },
  { label: "局限", value: "局限" },
];

const filteredDocs = computed(() => {
  const key = keyword.value.trim().toLowerCase();
  if (!key) return docs.value;
  return docs.value.filter((doc) =>
    `${doc.title} ${doc.file_name}`.toLowerCase().includes(key),
  );
});

const canRun = computed(() =>
  mode.value === "reading"
    ? Boolean(readingDocId.value) && !running.value
    : comparisonDocIds.value.length >= 2 && comparisonDocIds.value.length <= 5 && !running.value,
);

const noteGroups = computed(() => {
  const source = reading.value?.notes ?? {};
  const summaries = reading.value?.summaries ?? {};
  return CATEGORY_ORDER.map((key) => ({
    key,
    label: CATEGORY_LABELS[key] ?? key,
    items: source[key] ?? [],
    summary: summaries[key] ?? null,
  }));
});

const evidenceIndex = computed(() => {
  const map = new Map<string, { note: ReadingNote; label: string }>();
  for (const key of CATEGORY_ORDER) {
    for (const note of reading.value?.notes?.[key] ?? []) {
      if (note.evidence_id) map.set(note.evidence_id, { note, label: CATEGORY_LABELS[key] ?? key });
    }
  }
  return map;
});

const synthesisHtml = computed(() => md.render(comparison.value?.synthesis_markdown || ""));

const expandedNotes = ref<Record<string, boolean>>({});
const assetsOpen = ref(false);
const traceOpen = ref(false);
const activeCell = ref<{ row: ComparisonRow; cell: ComparisonCell; docTitle: string } | null>(null);
const previewImage = ref<ReadingImage | null>(null);
const copied = ref("");
const evidenceOpen = ref<Record<string, boolean>>({});
const sourceOpen = ref(false);
const activeSource = ref<{ id: string; note: ReadingNote; label: string } | null>(null);

function summaryHtml(category: string) {
  const text = reading.value?.summaries?.[category]?.text || "";
  if (!text) return "";
  // 先把 [E#] 换成占位符，避免 Markdown 把相邻引用当成引用式链接
  const marked = text.replace(/\[(E\d+)\]/g, (_match, id: string) => `⟦${id}⟧`);
  return md
    .render(marked)
    .replace(
      /⟦(E\d+)⟧/g,
      (_match, id: string) =>
        `<button type="button" class="cite-chip" data-cite="${id}" title="查看原文段">${id}</button>`,
    );
}

function onSummaryClick(event: MouseEvent) {
  const target = (event.target as HTMLElement | null)?.closest?.("[data-cite]") as HTMLElement | null;
  const id = target?.dataset.cite;
  if (id) openEvidence(id);
}

function evidenceRefText(id: string) {
  const entry = evidenceIndex.value.get(id);
  if (!entry) return "该引用在当前索引中已不可用";
  return `${entry.label} · ${sectionLabel(entry.note)} · ${pageLabel(entry.note)}`;
}

function openEvidence(id: string) {
  const entry = evidenceIndex.value.get(id);
  if (!entry) return;
  activeSource.value = { id, note: entry.note, label: entry.label };
  sourceOpen.value = true;
}

function toggleEvidence(category: string) {
  evidenceOpen.value[category] = !evidenceOpen.value[category];
}

function isEvidenceOpen(category: string) {
  return Boolean(evidenceOpen.value[category]);
}

function closeSource() {
  sourceOpen.value = false;
}

function isSelected(doc: KbDocument) {
  return mode.value === "reading"
    ? readingDocId.value === doc.doc_id
    : comparisonDocIds.value.includes(doc.doc_id);
}

function toggleDoc(doc: KbDocument) {
  if (!doc.indexed) {
    messageApi.warning("该文献尚未完成索引，暂不能运行 Agent");
    return;
  }
  if (mode.value === "reading") {
    readingDocId.value = doc.doc_id;
    return;
  }
  const index = comparisonDocIds.value.indexOf(doc.doc_id);
  if (index >= 0) {
    comparisonDocIds.value.splice(index, 1);
    return;
  }
  if (comparisonDocIds.value.length >= 5) {
    messageApi.warning("单次最多对比 5 篇文献");
    return;
  }
  comparisonDocIds.value.push(doc.doc_id);
}

function toggleAspect(key: string) {
  const index = selectedAspects.value.indexOf(key);
  if (index >= 0) selectedAspects.value.splice(index, 1);
  else selectedAspects.value.push(key);
}

async function loadDocs() {
  docsLoading.value = true;
  try {
    const data = await fetchDocuments({ page_size: 200, sort: "title" });
    docs.value = data.items;
    const firstIndexed = data.items.find((doc) => doc.indexed);
    if (firstIndexed && !readingDocId.value) readingDocId.value = firstIndexed.doc_id;
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "文献列表加载失败");
  } finally {
    docsLoading.value = false;
  }
}

async function loadAspects() {
  try {
    aspects.value = await fetchAgentAspects();
  } catch {
    aspects.value = [];
  }
}

async function run() {
  if (!canRun.value) return;
  running.value = true;
  try {
    if (mode.value === "reading") {
      comparison.value = null;
      reading.value = null;
      expandedNotes.value = {};
      evidenceOpen.value = {};
      assetsOpen.value = false;
      traceOpen.value = false;
      reading.value = await runReadingAgent({
        doc_id: readingDocId.value,
        focus: focus.value,
        max_sections: maxSections.value,
      });
    } else {
      reading.value = null;
      comparison.value = null;
      activeCell.value = null;
      comparison.value = await runComparisonAgent({
        doc_ids: [...comparisonDocIds.value],
        aspects: selectedAspects.value.length ? [...selectedAspects.value] : undefined,
        question: question.value.trim(),
      });
    }
  } catch (error) {
    messageApi.error(error instanceof Error ? error.message : "Agent 运行失败");
  } finally {
    running.value = false;
  }
}

function noteKey(category: string, index: number) {
  return `${category}-${index}`;
}

function toggleNote(category: string, index: number) {
  const key = noteKey(category, index);
  expandedNotes.value[key] = !expandedNotes.value[key];
}

function isNoteExpanded(category: string, index: number) {
  return Boolean(expandedNotes.value[noteKey(category, index)]);
}

function pageLabel(item: { page_start: number | null; page_end: number | null }) {
  if (!item.page_start) return "页码未知";
  return item.page_end && item.page_end !== item.page_start
    ? `第 ${item.page_start}–${item.page_end} 页`
    : `第 ${item.page_start} 页`;
}

function sectionLabel(item: { section_number: string; section_title: string }) {
  return `${item.section_number} ${item.section_title}`.trim();
}

function percent(value: number | null | undefined) {
  return `${Math.round((value ?? 0) * 100)}%`;
}

function isActiveCell(row: ComparisonRow, cell: ComparisonCell) {
  return activeCell.value?.row.aspect === row.aspect && activeCell.value?.cell.doc_hash === cell.doc_hash;
}

function selectCell(row: ComparisonRow, cell: ComparisonCell) {
  const docTitle =
    comparison.value?.documents.find((doc) => doc.doc_hash === cell.doc_hash)?.title ||
    cell.doc_hash.slice(0, 8);
  activeCell.value = { row, cell, docTitle };
}

function conflictLabels(result: ComparisonResult | null) {
  if (!result) return [];
  return result.conflict_aspects
    .map((item) => (item?.label as string) || (item?.aspect as string) || "")
    .filter(Boolean);
}

function traceText(step: ReadingTraceStep) {
  if (step.action === "get_outline") {
    return `读取大纲：${step.sections ?? 0} 个章节、${step.tables ?? 0} 个表格、${step.images ?? 0} 张配图`;
  }
  if (step.action === "read_table_or_figure") {
    return `扫描素材：取回 ${step.tables ?? 0} 个表格、${step.images ?? 0} 张配图`;
  }
  if (step.action === "read_section") {
    const category = step.category ? `（${CATEGORY_LABELS[step.category] ?? step.category}）` : "";
    return `读取「${step.section_title ?? step.section_id ?? ""}」${category} · 命中 ${step.snippets ?? 0} 段 · 第 ${step.page_start ?? "?"} 页`;
  }
  return step.action;
}

async function copyText(text: string, label: string) {
  if (!text) return;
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
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.top = "-1000px";
    document.body.appendChild(area);
    area.select();
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    document.body.removeChild(area);
  }
  if (ok) {
    copied.value = label;
    window.setTimeout(() => {
      if (copied.value === label) copied.value = "";
    }, 1500);
  } else {
    messageApi.error("复制失败，请手动选择文本");
  }
}

function closePreview() {
  previewImage.value = null;
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === "Escape" && previewImage.value) closePreview();
}

watch(previewImage, (value) => {
  document.body.style.overflow = value ? "hidden" : "";
});

watch(mode, () => {
  keyword.value = "";
  activeCell.value = null;
});

onMounted(() => {
  loadDocs();
  loadAspects();
  window.addEventListener("keydown", onKeydown);
});

onBeforeUnmount(() => {
  window.removeEventListener("keydown", onKeydown);
  document.body.style.overflow = "";
});
</script>

<template>
  <div class="page agents-page">
    <div class="page-head">
      <div class="page-heading">
        <p class="page-kicker">
          <SparklesIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          LITERATURE COMPARISON · 文献对比
        </p>
        <h1 class="page-title">文献对比</h1>
        <p class="page-desc">
          选 2–5 篇已索引文献，按六个维度逐篇抽取证据，填成对比矩阵；
          单元格只放已核验的原文证据，综合结论沿用抽取式归纳，不用模型常识补写。
          单篇精读已移到问答页：在问答里选中一篇文献后直接说「请精读这篇论文」即可。
        </p>
      </div>
    </div>

    <div class="agent-shell">
      <aside class="agent-side">
        <NCard size="small" class="side-card">
          <template #header>
            <div class="card-head">
              <BookOpenIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              <span class="card-title">{{ mode === "reading" ? "选择文献" : "选择 2–5 篇文献" }}</span>
              <span class="head-hint">仅已索引文献</span>
            </div>
          </template>
          <template #header-extra>
            <NTag size="small" :bordered="false">
              {{
                mode === "reading"
                  ? readingDocId
                    ? "已选 1 篇"
                    : "未选"
                  : `${comparisonDocIds.length} / 5`
              }}
            </NTag>
          </template>

          <NInput v-model:value="keyword" size="small" clearable placeholder="按标题或文件名筛选">
            <template #prefix>
              <MagnifyingGlassIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </template>
          </NInput>

          <div class="doc-list">
            <p v-if="docsLoading" class="doc-empty">文献加载中…</p>
            <p v-else-if="!filteredDocs.length" class="doc-empty">没有匹配的文献</p>
            <template v-else>
              <button
                v-for="doc in filteredDocs"
                :key="doc.doc_id"
                type="button"
                class="doc-row"
                :class="{ selected: isSelected(doc), muted: !doc.indexed }"
                @click="toggleDoc(doc)"
              >
                <span class="doc-check" aria-hidden="true">
                  <CheckIcon v-if="isSelected(doc)" class="ow-icon ow-icon-xs" />
                </span>
                <span class="doc-copy">
                  <span class="doc-title">{{ doc.title }}</span>
                  <span class="doc-meta">
                    {{ doc.year ?? "年份未知" }} · {{ doc.section_count }} 章节 · {{ doc.chunk_count }} 片段
                    <span v-if="!doc.indexed"> · 未索引</span>
                  </span>
                </span>
              </button>
            </template>
          </div>
        </NCard>

        <NCard size="small" class="side-card">
          <template #header>
            <div class="card-head">
              <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              <span class="card-title">运行参数</span>
            </div>
          </template>

          <template v-if="mode === 'reading'">
            <div class="field-block">
              <span class="field-label">精读侧重</span>
              <div class="chip-row">
                <button
                  v-for="option in focusOptions"
                  :key="option.value"
                  type="button"
                  class="chip"
                  :class="{ active: focus === option.value }"
                  @click="focus = option.value"
                >
                  {{ option.label }}
                </button>
              </div>
              <p class="field-hint">侧重类别优先分配章节预算，其余类别按剩余预算均分。</p>
            </div>
            <div class="field-block">
              <span class="field-label">章节上限</span>
              <NInputNumber v-model:value="maxSections" size="small" :min="1" :max="20" />
            </div>
          </template>

          <template v-else>
            <div class="field-block">
              <span class="field-label">对比维度</span>
              <div class="chip-row">
                <button
                  v-for="aspect in aspects"
                  :key="aspect.key"
                  type="button"
                  class="chip"
                  :class="{ active: selectedAspects.includes(aspect.key) }"
                  @click="toggleAspect(aspect.key)"
                >
                  {{ aspect.label }}
                </button>
              </div>
              <p class="field-hint">{{ selectedAspects.length ? `已选 ${selectedAspects.length} 个维度` : "不选表示六个维度全对比" }}</p>
            </div>
            <div class="field-block">
              <span class="field-label">关注问题</span>
              <NInput
                v-model:value="question"
                type="textarea"
                size="small"
                :autosize="{ minRows: 2, maxRows: 3 }"
                placeholder="例如：这两篇论文的方法差异主要体现在哪里"
              />
            </div>
          </template>

          <NButton class="run-btn" type="primary" size="small" block :loading="running" :disabled="!canRun" @click="run">
            <template #icon>
              <SparklesIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </template>
            {{ running ? "运行中…" : mode === "reading" ? "开始精读" : "开始对比" }}
          </NButton>
        </NCard>
      </aside>

      <section class="agent-main">
        <div v-if="running" class="agent-empty">
          <p class="loading-line">
            <ArrowPathIcon class="ow-icon ow-icon-sm spin" aria-hidden="true" />
            {{ mode === "reading" ? "正在读取章节与表格，生成精读笔记…" : "正在逐篇抽取六个维度的证据…" }}
          </p>
          <p class="doc-empty">只读本地索引，通常在一秒内完成。</p>
        </div>

        <div
          v-else-if="mode === 'reading' ? !reading : !comparison"
          class="agent-empty"
        >
          <NEmpty
            :description="
              mode === 'reading'
                ? '左侧选一篇已索引文献，开始结构化精读'
                : '左侧勾选 2–5 篇文献，生成六维证据矩阵'
            "
          >
            <template #icon>
              <SparklesIcon class="ow-icon ow-icon-xl" aria-hidden="true" />
            </template>
          </NEmpty>
          <ul class="empty-points">
            <li v-if="mode === 'reading'">按章节角色抽取贡献 / 方法 / 实验 / 局限</li>
            <li v-else>单元格区分有证据 / 未报告 / 内部冲突</li>
            <li>每条结论带章节、页码与原文</li>
            <li>{{ mode === "reading" ? "实验证据不足时补读实验章节表格" : "结果维度跨文献比对方向" }}</li>
          </ul>
        </div>

        <template v-else-if="mode === 'reading' && reading">
          <div class="result-head">
            <div class="result-title-row">
              <h2 class="result-title">{{ reading.title }}</h2>
              <span class="status-tag" :class="`is-${reading.status}`">
                {{ STATUS_LABELS[reading.status] ?? reading.status }}
              </span>
              <NTag v-if="reading.year" size="small" :bordered="false">{{ reading.year }}</NTag>
            </div>
            <p class="result-sub">
              精读侧重：{{ reading.focus || "不限" }} · 已读 {{ reading.budget.sections_read }} /
              {{ reading.budget.max_sections }} 章节 · 大纲 {{ reading.outline.sections.length }} 节 ·
              素材 {{ reading.tables.length }} 表 / {{ reading.images.length }} 图
            </p>
            <div class="stat-row">
              <span class="stat"><span class="stat-label">覆盖</span><span class="stat-value">{{ percent(reading.coverage_ratio) }}</span></span>
              <span class="stat"><span class="stat-label">证据</span><span class="stat-value">{{ reading.evidence_count }}</span></span>
              <span class="stat"><span class="stat-label">关键术语</span><span class="stat-value">{{ reading.key_terms.length }}</span></span>
              <span class="stat"><span class="stat-label">缺失类别</span><span class="stat-value">{{ reading.missing_notes.length }}</span></span>
            </div>
            <div class="result-actions">
              <button type="button" class="tool-btn" @click="copyText(reading.note_markdown, 'note')">
                <CheckIcon v-if="copied === 'note'" class="ow-icon ow-icon-xs" aria-hidden="true" />
                <ClipboardDocumentIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
                {{ copied === "note" ? "已复制" : "复制 Markdown" }}
              </button>
              <button type="button" class="tool-btn" :disabled="running" @click="run">
                <ArrowPathIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                重新精读
              </button>
            </div>
          </div>

          <div v-if="reading.key_terms.length" class="key-terms">
            <span class="field-label">关键术语</span>
            <span v-for="term in reading.key_terms" :key="term" class="term-chip">{{ term }}</span>
          </div>

          <div v-if="reading.missing_notes.length" class="missing-line">
            <ExclamationTriangleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            未取到证据的类别：{{ reading.missing_notes.map((key) => CATEGORY_LABELS[key] ?? key).join("、") }}
          </div>

          <div class="note-groups">
            <section v-for="group in noteGroups" :key="group.key" class="note-group">
              <header class="note-head">
                <span class="note-label">{{ group.label }}</span>
                <span class="note-count">{{ group.items.length }} 条</span>
              </header>
              <p v-if="!group.items.length" class="note-empty">该类别在当前索引中没有直接证据。</p>
              <template v-else>
                <p v-if="!group.summary" class="summary-fallback">
                  模型判定该模块证据不足以归纳，以下直接列出原文证据。
                </p>
                <div v-if="group.summary" class="note-summary">
                  <p class="summary-kicker">
                    <SparklesIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                    AI 归纳
                  </p>
                  <div
                    class="md-body summary-body"
                    v-html="summaryHtml(group.key)"
                    @click="onSummaryClick"
                  ></div>
                  <div v-if="group.summary.citations.length" class="summary-refs">
                    <p class="summary-refs-title">
                      <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                      <span class="block-label">REFERENCES</span> 引用来源
                    </p>
                    <ul>
                      <li
                        v-for="id in group.summary.citations"
                        :key="id"
                        class="clickable"
                        title="查看原文段"
                        @click="openEvidence(id)"
                      >
                        <span class="cite-index">{{ id }}</span>
                        <span class="cite-text">{{ evidenceRefText(id) }}</span>
                        <span class="cite-hint">
                          查看原文
                          <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                        </span>
                      </li>
                    </ul>
                  </div>
                </div>
                <div v-if="group.summary" class="evidence-head">
                  <span class="evidence-label">证据原文</span>
                  <span class="note-count">{{ group.items.length }} 条</span>
                  <button type="button" class="link-btn" @click="toggleEvidence(group.key)">
                    {{ isEvidenceOpen(group.key) ? "收起" : "展开" }}
                    <ChevronDownIcon
                      class="ow-icon ow-icon-xs toggle-caret"
                      :class="{ open: isEvidenceOpen(group.key) }"
                      aria-hidden="true"
                    />
                  </button>
                </div>
                <div v-show="!group.summary || isEvidenceOpen(group.key)" class="note-list">
                  <article
                    v-for="(note, index) in group.items"
                    :key="`${group.key}-${index}`"
                    class="note-item"
                    :class="{ 'is-expanded': isNoteExpanded(group.key, index) }"
                    @click="toggleNote(group.key, index)"
                  >
                    <p class="note-text">
                      <span v-if="note.evidence_id && group.summary" class="note-id">{{ note.evidence_id }}</span>
                      {{ note.text }}
                    </p>
                    <p class="note-meta">
                      <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                      {{ sectionLabel(note) }}
                      <span class="meta-sep">·</span>
                      {{ pageLabel(note) }}
                      <span v-if="note.matched_terms.length" class="note-terms">
                        匹配：{{ note.matched_terms.join("、") }}
                      </span>
                    </p>
                  </article>
                </div>
              </template>
            </section>
          </div>

          <section v-if="reading.tables.length || reading.images.length" class="asset-block">
            <button type="button" class="block-toggle" :aria-expanded="assetsOpen" @click="assetsOpen = !assetsOpen">
              <TableCellsIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              结果素材 · {{ reading.tables.length }} 个表格 / {{ reading.images.length }} 张配图
              <ChevronDownIcon class="ow-icon ow-icon-xs toggle-caret" :class="{ open: assetsOpen }" aria-hidden="true" />
            </button>
            <div v-if="assetsOpen" class="asset-body">
              <div v-if="reading.images.length" class="image-grid">
                <button
                  v-for="image in reading.images"
                  :key="image.url"
                  type="button"
                  class="thumb"
                  @click="previewImage = image"
                >
                  <img :src="image.url" :alt="image.caption || '配图'" loading="lazy" />
                  <span class="thumb-cap">
                    <PhotoIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                    {{ image.caption || (image.page ? `第 ${image.page} 页配图` : "配图") }}
                  </span>
                </button>
              </div>
              <article v-for="table in reading.tables" :key="table.element_id" class="table-item">
                <p class="table-meta">{{ table.section_title }} · 第 {{ table.page ?? "?" }} 页</p>
                <pre class="table-text">{{ table.text }}</pre>
              </article>
            </div>
          </section>

          <section class="trace-block">
            <button type="button" class="block-toggle" :aria-expanded="traceOpen" @click="traceOpen = !traceOpen">
              <RectangleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              执行轨迹 · {{ reading.trace.length }} 步
              <ChevronDownIcon class="ow-icon ow-icon-xs toggle-caret" :class="{ open: traceOpen }" aria-hidden="true" />
            </button>
            <ol v-if="traceOpen" class="trace-list">
              <li v-for="(step, index) in reading.trace" :key="index">{{ traceText(step) }}</li>
            </ol>
          </section>
        </template>

        <template v-else-if="mode === 'comparison' && comparison">
          <div class="result-head">
            <div class="result-title-row">
              <h2 class="result-title">多文献对比</h2>
              <span class="status-tag" :class="`is-${comparison.status}`">
                {{ STATUS_LABELS[comparison.status] ?? comparison.status }}
              </span>
              <span class="result-sub-inline">{{ comparison.documents.length }} 篇 · {{ comparison.rows.length }} 维度</span>
            </div>
            <p v-if="comparison.question" class="result-sub">关注问题：{{ comparison.question }}</p>
            <div class="stat-row">
              <span class="stat"><span class="stat-label">覆盖</span><span class="stat-value">{{ percent(comparison.coverage_ratio) }}</span></span>
              <span class="stat"><span class="stat-label">证据</span><span class="stat-value">{{ comparison.evidence_count }}</span></span>
              <span class="stat"><span class="stat-label">有证据</span><span class="stat-value">{{ comparison.coverage.supported }}</span></span>
              <span class="stat"><span class="stat-label">未报告</span><span class="stat-value">{{ comparison.coverage.not_reported }}</span></span>
              <span class="stat"><span class="stat-label">内部冲突</span><span class="stat-value">{{ comparison.coverage.conflict }}</span></span>
            </div>
            <div v-if="conflictLabels(comparison).length" class="conflict-banner">
              <ExclamationTriangleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              跨文献冲突：{{ conflictLabels(comparison).join("、") }}
            </div>
            <div class="result-actions">
              <button type="button" class="tool-btn" @click="copyText(comparison.synthesis_markdown, 'synthesis')">
                <CheckIcon v-if="copied === 'synthesis'" class="ow-icon ow-icon-xs" aria-hidden="true" />
                <ClipboardDocumentIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
                {{ copied === "synthesis" ? "已复制" : "复制结论" }}
              </button>
              <button type="button" class="tool-btn" :disabled="running" @click="run">
                <ArrowPathIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                重新对比
              </button>
            </div>
          </div>

          <div class="matrix-wrap">
            <table class="matrix">
              <thead>
                <tr>
                  <th class="mx-aspect">维度</th>
                  <th v-for="doc in comparison.documents" :key="doc.doc_hash" class="mx-doc">
                    <span class="mx-doc-title">{{ doc.title }}</span>
                    <span class="mx-year">{{ doc.year ?? "年份未知" }} · {{ doc.section_count }} 章节</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in comparison.rows" :key="row.aspect">
                  <th class="mx-aspect">
                    <span class="mx-aspect-label">{{ row.label }}</span>
                    <span class="mx-row-status" :class="`is-${row.status}`">
                      {{ ROW_STATUS_LABELS[row.status] ?? row.status }}
                    </span>
                  </th>
                  <td
                    v-for="cell in row.cells"
                    :key="cell.doc_hash"
                    class="mx-cell"
                    :class="[`is-${cell.status}`, { active: isActiveCell(row, cell) }]"
                  >
                    <button type="button" class="mx-cell-btn" @click="selectCell(row, cell)">
                      <span class="cell-badge">{{ CELL_STATUS_LABELS[cell.status] ?? cell.status }}</span>
                      <span class="cell-summary">
                        {{ cell.summary || "当前索引中没有该维度的直接证据" }}
                      </span>
                      <span class="cell-foot">{{ cell.evidence_count }} 条证据</span>
                    </button>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <section v-if="activeCell" class="cell-detail">
            <header class="cell-detail-head">
              <span class="cell-detail-title">
                {{ activeCell.row.label }} <span class="meta-sep">·</span> {{ activeCell.docTitle }}
                <span class="cell-detail-status" :class="`is-${activeCell.cell.status}`">
                  {{ CELL_STATUS_LABELS[activeCell.cell.status] ?? activeCell.cell.status }}
                </span>
              </span>
              <button type="button" class="icon-btn" aria-label="关闭证据详情" @click="activeCell = null">
                <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              </button>
            </header>
            <p v-if="!activeCell.cell.evidence.length" class="note-empty">
              该文献在这一维度没有直接证据，不做推测。
            </p>
            <article
              v-for="(item, index) in activeCell.cell.evidence"
              :key="`${activeCell.cell.doc_hash}-${index}`"
              class="note-item is-expanded"
            >
              <p class="note-text">{{ item.text }}</p>
              <p class="note-meta">
                <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                {{ sectionLabel(item) }}
                <span class="meta-sep">·</span>
                {{ pageLabel(item) }}
                <span v-if="item.kind === 'table'" class="kind-chip">表格</span>
                <span v-if="item.matched_terms.length" class="note-terms">
                  匹配：{{ item.matched_terms.join("、") }}
                </span>
              </p>
            </article>
          </section>

          <section v-if="comparison.synthesis_markdown" class="synthesis">
            <header class="synthesis-head">
              <span class="block-label-row">
                <RectangleStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                SYNTHESIS 综合结论
              </span>
              <span class="head-hint">抽取式拼接，不改写证据</span>
            </header>
            <div class="md-body" v-html="synthesisHtml"></div>
          </section>
        </template>
      </section>
    </div>

    <Teleport to="body">
      <div v-if="previewImage" class="agent-lightbox" @click.self="closePreview">
        <figure class="agent-lightbox-stage">
          <img :src="previewImage.url" :alt="previewImage.caption || '配图'" />
          <figcaption>{{ previewImage.caption || (previewImage.page ? `第 ${previewImage.page} 页配图` : "配图") }}</figcaption>
        </figure>
        <button type="button" class="agent-lightbox-close" aria-label="关闭预览" @click="closePreview">
          <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
        </button>
      </div>
    </Teleport>

    <NDrawer
      v-model:show="sourceOpen"
      placement="right"
      :width="440"
      :z-index="1300"
      :auto-focus="false"
    >
      <NDrawerContent v-if="activeSource" closable @close="closeSource">
        <template #header>
          <div class="source-drawer-head">
            <p class="source-drawer-kicker">REFERENCE · 引用原文</p>
            <p class="source-drawer-number">{{ activeSource.id }}</p>
          </div>
        </template>
        <h2 class="source-drawer-title">{{ activeSource.note.citation.split("（")[0] }}</h2>
        <p class="source-drawer-meta">
          {{ activeSource.label }} · {{ sectionLabel(activeSource.note) }}
          <span v-if="activeSource.note.page_start"> · {{ pageLabel(activeSource.note) }}</span>
        </p>
        <div class="source-drawer-body">
          <p class="source-drawer-text">{{ activeSource.note.text }}</p>
          <p v-if="activeSource.note.matched_terms.length" class="source-drawer-terms">
            命中关键词：{{ activeSource.note.matched_terms.join("、") }}
          </p>
        </div>
      </NDrawerContent>
    </NDrawer>
  </div>
</template>

<style scoped>
.agents-page {
  padding-bottom: 44px;
}

.mode-switch {
  display: inline-flex;
  flex: none;
  gap: 2px;
  padding: 3px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
  white-space: nowrap;
}

.mode-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 12.5px;
  line-height: 1.5;
  cursor: pointer;
}

.mode-btn:hover {
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text);
}

.mode-btn.active {
  background: var(--chatsr-accent);
  color: #ffffff;
}

.mode-btn.active:hover {
  background: var(--chatsr-accent-hover);
  color: #ffffff;
}

.agent-shell {
  display: grid;
  grid-template-columns: 318px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.agent-side {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.side-card:deep(.n-card__content) {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px;
}

.card-head {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
}

.card-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.head-hint {
  font-size: 11.5px;
  color: var(--chatsr-faint);
  white-space: nowrap;
}

.doc-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 404px;
  overflow-y: auto;
  padding-right: 2px;
}

.doc-empty {
  margin: 8px 0;
  font-size: 12px;
  color: var(--chatsr-faint);
  text-align: center;
}

.doc-row {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 7px 8px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  text-align: left;
  cursor: pointer;
}

.doc-row:hover {
  border-color: var(--chatsr-line);
  background: var(--chatsr-surface-sunken);
}

.doc-row.selected {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-accent-wash);
}

.doc-row.muted {
  opacity: 0.6;
  cursor: not-allowed;
}

.doc-check {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: none;
  width: 15px;
  height: 15px;
  margin-top: 2px;
  border: 1px solid var(--chatsr-line-strong);
  border-radius: 4px;
  background: #ffffff;
  color: transparent;
}

.doc-row.selected .doc-check {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent);
  color: #ffffff;
}

.doc-copy {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.doc-title {
  display: -webkit-box;
  overflow: hidden;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.45;
  color: var(--chatsr-text);
}

.doc-meta {
  font-size: 11.5px;
  color: var(--chatsr-faint);
}

.field-block {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.field-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--chatsr-text-secondary);
}

.field-hint {
  margin: 0;
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--chatsr-faint);
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.chip {
  padding: 4px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  background: #ffffff;
  color: var(--chatsr-muted);
  font-size: 12px;
  line-height: 1.5;
  cursor: pointer;
}

.chip:hover {
  border-color: var(--chatsr-line-strong);
  color: var(--chatsr-text);
}

.chip.active {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent);
  color: #ffffff;
}

.run-btn {
  margin-top: 2px;
}

.agent-main {
  min-width: 0;
}

.agent-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 16px;
  padding: 46px 24px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.empty-points {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.empty-points li {
  padding: 4px 10px;
  border: 1px dashed var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  font-size: 12px;
  color: var(--chatsr-muted);
}

.loading-line {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.spin {
  animation: agent-spin 1.4s linear infinite;
}

@keyframes agent-spin {
  to {
    transform: rotate(360deg);
  }
}

.result-head {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding: 14px 16px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.result-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 9px;
}

.result-title {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 19px;
  font-weight: 600;
  line-height: 1.35;
  color: var(--chatsr-text);
}

.result-sub-inline {
  font-size: 12px;
  color: var(--chatsr-faint);
}

.result-sub {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.7;
  color: var(--chatsr-muted);
}

.status-tag {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.6;
}

.status-tag.is-complete {
  border-color: #bbf7d0;
  background: #f0fdf4;
  color: #15803d;
}

.status-tag.is-partial {
  border-color: #fde68a;
  background: #fffbeb;
  color: #b45309;
}

.status-tag.is-insufficient {
  border-color: var(--chatsr-line);
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-faint);
}

.stat-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.stat {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  padding: 3px 9px;
  border: 1px solid var(--chatsr-line);
  border-radius: 8px;
  background: var(--chatsr-surface-sunken);
  font-size: 12px;
}

.stat-label {
  color: var(--chatsr-faint);
}

.stat-value {
  font-family: var(--chatsr-font-mono);
  font-weight: 600;
  color: var(--chatsr-text);
}

.result-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.tool-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 8px;
  background: #ffffff;
  color: var(--chatsr-muted);
  font-size: 12px;
  line-height: 1.6;
  cursor: pointer;
}

.tool-btn:hover:not(:disabled) {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text);
}

.tool-btn:disabled {
  opacity: 0.6;
  cursor: default;
}

.key-terms {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-top: 12px;
}

.term-chip {
  padding: 2px 8px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  background: #ffffff;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.missing-line {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 10px;
  padding: 7px 10px;
  border: 1px solid #fde68a;
  border-radius: 9px;
  background: #fffbeb;
  font-size: 12px;
  color: #b45309;
}

.note-groups {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 12px;
}

.note-group {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.note-head {
  display: flex;
  align-items: center;
  gap: 8px;
}

.note-label {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.note-count {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-faint);
}

.note-empty {
  margin: 0;
  font-size: 12px;
  color: var(--chatsr-faint);
}

.note-summary {
  padding: 10px 12px 8px;
  border: 1px solid var(--chatsr-line);
  border-left: 2px solid var(--chatsr-accent);
  border-radius: 0 8px 8px 0;
  background: var(--chatsr-accent-wash);
}

.summary-fallback {
  margin: 0;
  padding-left: 2px;
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--chatsr-faint);
}

.summary-kicker {
  display: flex;
  align-items: center;
  gap: 5px;
  margin: 0 0 6px;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: var(--chatsr-accent);
}

.summary-body {
  font-size: 13px;
  line-height: 1.85;
  color: var(--chatsr-text);
}

.summary-body :deep(p) {
  margin: 0 0 7px;
}

.summary-body :deep(p:last-child) {
  margin-bottom: 0;
}

.summary-body :deep(strong) {
  font-weight: 600;
}

.cite-chip {
  display: inline-flex;
  align-items: center;
  min-width: 19px;
  height: 17px;
  margin: 0 1px;
  padding: 0 4px;
  border: 1px solid rgba(154, 97, 40, 0.32);
  border-radius: 2px;
  background: var(--chatsr-citation-soft);
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  line-height: 1;
  vertical-align: baseline;
  cursor: pointer;
}

.cite-chip:hover {
  border-color: var(--chatsr-citation);
  background: #ffffff;
}

.summary-refs {
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px dashed var(--chatsr-line);
}

.summary-refs-title {
  display: flex;
  align-items: center;
  gap: 5px;
  margin: 0 0 4px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: var(--chatsr-muted);
}

.block-label {
  margin-right: 4px;
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  font-weight: 500;
  letter-spacing: 0.1em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.summary-refs ul {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 0;
  list-style: none;
}

.summary-refs li {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 5px 4px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--chatsr-text-secondary);
}

.summary-refs li:last-child {
  border-bottom: 0;
}

.summary-refs li.clickable {
  cursor: pointer;
}

.summary-refs li.clickable:hover {
  background: #ffffff;
}

.cite-index {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 22px;
  height: 17px;
  margin-top: 1px;
  padding: 0 4px;
  border: 1px solid rgba(154, 97, 40, 0.32);
  border-radius: 2px;
  background: var(--chatsr-citation-soft);
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
}

.cite-text {
  flex: 1;
}

.cite-hint {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  margin-left: auto;
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  letter-spacing: 0.02em;
  color: var(--chatsr-accent);
  opacity: 0.8;
}

.evidence-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 2px;
}

.evidence-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--chatsr-muted);
}

.link-btn {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  margin-left: auto;
  padding: 0;
  border: 0;
  background: transparent;
  font-size: 11.5px;
  color: var(--chatsr-accent);
  cursor: pointer;
}

.link-btn:hover {
  text-decoration: underline;
}

.note-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.note-id {
  display: inline-block;
  margin-right: 5px;
  padding: 0 4px;
  border: 1px solid rgba(154, 97, 40, 0.32);
  border-radius: 2px;
  background: var(--chatsr-citation-soft);
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-mono);
  font-size: 10.5px;
  vertical-align: 1px;
}

.note-item {
  padding: 9px 11px;
  border-left: 2px solid var(--chatsr-line-strong);
  border-radius: 0 8px 8px 0;
  background: var(--chatsr-surface-sunken);
  cursor: pointer;
}

.note-group .note-item + .note-item,
.cell-detail .note-item + .note-item {
  margin-top: 8px;
}

.note-text {
  display: -webkit-box;
  overflow: hidden;
  margin: 0;
  -webkit-line-clamp: 4;
  -webkit-box-orient: vertical;
  font-size: 13px;
  line-height: 1.7;
  color: var(--chatsr-text-secondary);
}

.note-item.is-expanded .note-text {
  display: block;
  -webkit-line-clamp: unset;
  overflow: visible;
}

.note-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  margin: 7px 0 0;
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--chatsr-faint);
}

.meta-sep {
  color: var(--chatsr-line-strong);
}

.note-terms {
  padding-left: 6px;
  border-left: 1px solid var(--chatsr-line);
  color: var(--chatsr-faint);
}

.kind-chip {
  padding: 1px 6px;
  border: 1px solid var(--chatsr-line);
  border-radius: 6px;
  background: #ffffff;
  color: var(--chatsr-muted);
}

.asset-block,
.trace-block {
  margin-top: 12px;
}

.block-toggle {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 9px 12px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: #ffffff;
  font-size: 12.5px;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.block-toggle:hover {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface-sunken);
}

.toggle-caret {
  margin-left: auto;
  transition: transform 0.15s ease;
}

.toggle-caret.open {
  transform: rotate(180deg);
}

.asset-body {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 10px;
}

.image-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(178px, 1fr));
  gap: 10px;
}

.thumb {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: #ffffff;
  cursor: zoom-in;
  text-align: left;
}

.thumb:hover {
  border-color: var(--chatsr-line-strong);
}

.thumb img {
  width: 100%;
  max-height: 172px;
  object-fit: contain;
  border-radius: 4px;
  background: var(--chatsr-surface-sunken);
}

.thumb-cap {
  display: flex;
  align-items: flex-start;
  gap: 4px;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--chatsr-muted);
}

.table-item {
  padding: 9px 11px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: #ffffff;
}

.table-meta {
  margin: 0 0 6px;
  font-size: 11.5px;
  color: var(--chatsr-faint);
}

.table-text {
  max-height: 178px;
  margin: 0;
  padding: 8px;
  overflow: auto;
  border-radius: 6px;
  background: var(--chatsr-surface-sunken);
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  line-height: 1.7;
  color: var(--chatsr-text-secondary);
  white-space: pre-wrap;
}

.trace-list {
  margin: 10px 0 0;
  padding-left: 18px;
  font-size: 12px;
  line-height: 1.9;
  color: var(--chatsr-muted);
}

.matrix-wrap {
  margin-top: 12px;
  overflow: auto;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.matrix {
  width: 100%;
  min-width: 860px;
  border-collapse: separate;
  border-spacing: 0;
}

.matrix thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  padding: 10px 12px;
  border-bottom: 1px solid var(--chatsr-line);
  background: #ffffff;
  text-align: left;
  vertical-align: top;
}

.mx-aspect {
  position: sticky;
  left: 0;
  z-index: 1;
  width: 156px;
  min-width: 156px;
  padding: 10px 12px;
  border-right: 1px solid var(--chatsr-line);
  border-bottom: 1px solid var(--chatsr-line-soft);
  background: #ffffff;
  text-align: left;
  vertical-align: top;
}

thead .mx-aspect {
  z-index: 3;
}

.mx-aspect-label {
  display: block;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.mx-doc-title {
  display: block;
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.45;
  color: var(--chatsr-text-secondary);
}

.mx-year {
  display: block;
  margin-top: 2px;
  font-size: 11px;
  font-weight: 400;
  color: var(--chatsr-faint);
}

.mx-row-status {
  display: inline-block;
  margin-top: 5px;
  padding: 1px 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  font-size: 10.5px;
  font-weight: 600;
  line-height: 1.6;
  color: var(--chatsr-faint);
  background: var(--chatsr-surface-sunken);
}

.mx-row-status.is-supported {
  border-color: #bbf7d0;
  background: #f0fdf4;
  color: #15803d;
}

.mx-row-status.is-partial {
  border-color: #fde68a;
  background: #fffbeb;
  color: #b45309;
}

.mx-row-status.is-conflict {
  border-color: #fecaca;
  background: #fef2f2;
  color: #b91c1c;
}

.mx-cell {
  padding: 8px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  vertical-align: top;
}

.mx-cell-btn {
  display: flex;
  flex-direction: column;
  gap: 5px;
  width: 100%;
  min-height: 84px;
  padding: 8px 9px;
  border: 1px solid var(--chatsr-line);
  border-radius: 9px;
  background: #ffffff;
  text-align: left;
  cursor: pointer;
}

.mx-cell-btn:hover {
  border-color: var(--chatsr-line-strong);
  background: var(--chatsr-surface-sunken);
}

.mx-cell.active .mx-cell-btn {
  border-color: var(--chatsr-accent);
  box-shadow: 0 0 0 2px var(--chatsr-accent-soft);
}

.cell-badge {
  width: fit-content;
  padding: 1px 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  font-size: 10.5px;
  font-weight: 600;
  line-height: 1.6;
  color: var(--chatsr-faint);
  background: var(--chatsr-surface-sunken);
}

.mx-cell.is-supported .cell-badge {
  border-color: #bbf7d0;
  background: #f0fdf4;
  color: #15803d;
}

.mx-cell.is-conflict .cell-badge {
  border-color: #fecaca;
  background: #fef2f2;
  color: #b91c1c;
}

.cell-summary {
  display: -webkit-box;
  overflow: hidden;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  font-size: 12px;
  line-height: 1.6;
  color: var(--chatsr-text-secondary);
}

.mx-cell.is-not_reported .cell-summary {
  color: var(--chatsr-faint);
  font-style: italic;
}

.cell-foot {
  font-family: var(--chatsr-font-mono);
  font-size: 10.5px;
  color: var(--chatsr-faint);
}

.cell-detail {
  margin-top: 12px;
  padding: 12px 14px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.cell-detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
}

.cell-detail-title {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.cell-detail-status {
  padding: 1px 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-pill);
  font-size: 10.5px;
  font-weight: 600;
  color: var(--chatsr-faint);
  background: var(--chatsr-surface-sunken);
}

.cell-detail-status.is-supported {
  border-color: #bbf7d0;
  background: #f0fdf4;
  color: #15803d;
}

.cell-detail-status.is-conflict {
  border-color: #fecaca;
  background: #fef2f2;
  color: #b91c1c;
}

.icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  padding: 0;
  border: 1px solid var(--chatsr-line);
  border-radius: 50%;
  background: #ffffff;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.icon-btn:hover {
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text);
}

.conflict-banner {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 7px 10px;
  border: 1px solid #fde68a;
  border-radius: 9px;
  background: #fffbeb;
  font-size: 12px;
  color: #b45309;
}

.synthesis {
  margin-top: 12px;
  padding: 14px 16px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-card);
  background: #ffffff;
  box-shadow: var(--chatsr-shadow-card);
}

.synthesis-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
}

.block-label-row {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--chatsr-muted);
}

.agent-lightbox {
  position: fixed;
  inset: 0;
  z-index: 4000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 32px;
  background: rgba(15, 19, 23, 0.84);
}

.agent-lightbox-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  margin: 0;
  max-width: min(96vw, 1500px);
}

.agent-lightbox-stage img {
  max-width: 100%;
  max-height: calc(90vh - 60px);
  padding: 8px;
  border-radius: 8px;
  background: #ffffff;
  object-fit: contain;
}

.agent-lightbox-stage figcaption {
  max-width: 900px;
  font-size: 12.5px;
  line-height: 1.6;
  color: #e5e7eb;
  text-align: center;
}

.agent-lightbox-close {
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
}

.agent-lightbox-close:hover {
  background: rgba(255, 255, 255, 0.26);
}

.source-drawer-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.source-drawer-kicker {
  margin: 0;
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  letter-spacing: 0.1em;
  color: var(--chatsr-citation);
}

.source-drawer-number {
  margin: 0;
  padding: 1px 7px;
  border: 1px solid rgba(154, 97, 40, 0.32);
  border-radius: 2px;
  background: var(--chatsr-citation-soft);
  color: var(--chatsr-citation);
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
}

.source-drawer-title {
  margin: 0 0 6px;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.5;
  color: var(--chatsr-text);
}

.source-drawer-meta {
  margin: 0 0 14px;
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--chatsr-muted);
}

.source-drawer-body {
  padding-top: 12px;
  border-top: 1px dashed var(--chatsr-line);
}

.source-drawer-text {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.9;
  white-space: pre-wrap;
  color: var(--chatsr-text-secondary);
}

.source-drawer-terms {
  margin: 12px 0 0;
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--chatsr-faint);
}

@media (max-width: 1180px) {
  .agent-shell {
    grid-template-columns: minmax(0, 1fr);
  }

  .doc-list {
    max-height: 236px;
  }

  .note-groups {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (max-width: 760px) {
  .agents-page :deep(.page-head) {
    flex-direction: column;
    align-items: stretch;
    gap: 10px;
  }

  .mode-switch {
    align-self: flex-start;
  }

  .summary-refs li {
    flex-wrap: wrap;
  }

  .cite-hint {
    display: none;
  }
}
</style>
