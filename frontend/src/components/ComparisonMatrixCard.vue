<script setup lang="ts">
import { useMessage } from "naive-ui";
import { computed, ref } from "vue";
import {
  ArrowDownTrayIcon,
  ArrowTopRightOnSquareIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  DocumentTextIcon,
  ExclamationTriangleIcon,
  RectangleStackIcon,
  SparklesIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import type {
  ComparisonCell,
  ComparisonEvidence,
  ComparisonResult,
  ComparisonRow,
} from "../api/agents";
import { exportDocumentFile } from "../api/export";
import type { ChatSource } from "../types";

const props = defineProps<{
  comparison: ComparisonResult;
}>();

const emit = defineEmits<{
  (event: "open-source", source: ChatSource): void;
  (event: "ask-followup", question: string): void;
}>();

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

const expanded = ref(true);
const activeCell = ref<{ row: ComparisonRow; cell: ComparisonCell; docTitle: string } | null>(null);

const conflictLabels = computed(() =>
  (props.comparison.conflict_aspects || [])
    .map((item) => (item?.label as string) || (item?.aspect as string) || "")
    .filter(Boolean),
);

function percent(value: number | null | undefined) {
  return `${Math.round((value ?? 0) * 100)}%`;
}

function isActiveCell(row: ComparisonRow, cell: ComparisonCell) {
  return (
    activeCell.value?.row.aspect === row.aspect &&
    activeCell.value?.cell.doc_hash === cell.doc_hash
  );
}

function selectCell(row: ComparisonRow, cell: ComparisonCell) {
  if (isActiveCell(row, cell)) {
    activeCell.value = null;
    return;
  }
  const docTitle =
    props.comparison.documents.find((doc) => doc.doc_hash === cell.doc_hash)?.title ||
    cell.doc_hash.slice(0, 8);
  activeCell.value = { row, cell, docTitle };
}

function openEvidencePdf(item: ComparisonEvidence, index: number) {
  if (!activeCell.value) return;
  const docHash = item.doc_hash || activeCell.value.cell.doc_hash;
  if (!docHash) return;
  emit("open-source", {
    index: index + 1,
    source: "comparison_agent",
    doc_hash: docHash,
    doc_title: activeCell.value.docTitle,
    section_title: `${item.section_number} ${item.section_title}`.trim() || item.section_title,
    page: item.page_start,
    element_type: item.kind === "table" ? "table" : "text",
    text: item.text,
    bboxes: item.bboxes,
  });
}

function askAboutActiveCell() {
  if (!activeCell.value) return;
  const { row, docTitle } = activeCell.value;
  emit(
    "ask-followup",
    `请结合《${docTitle}》原文，详细展开说明它在「${row.label}」维度上的具体内容与其他论文的差异。`,
  );
}

const messageApi = useMessage();
const exportingWord = ref(false);

function buildMarkdownReport(): string {
  const result = props.comparison;
  const headerCols = ["维度", ...result.documents.map((doc) => doc.title.replace(/\|/g, "\\|"))];
  const sepCols = headerCols.map(() => "---");
  const matrixLines = [
    `| ${headerCols.join(" | ")} |`,
    `| ${sepCols.join(" | ")} |`,
    ...result.rows.map((row) => {
      const cells = row.cells.map((cell) => {
        const text = (cell.summary || "未报告").replace(/\|/g, "\\|").replace(/\s+/g, " ");
        return text.length > 140 ? `${text.slice(0, 140)}…` : text;
      });
      return `| ${row.label} | ${cells.join(" | ")} |`;
    }),
  ];
  return [
    result.synthesis_markdown || "# 多文献对比报告",
    "",
    "## 六维证据矩阵",
    ...matrixLines,
    "",
  ].join("\n");
}

async function exportReport(format: "md" | "docx") {
  if (format === "docx" && exportingWord.value) return;
  if (format === "docx") exportingWord.value = true;
  try {
    const filename = `chatsr-comparison-${new Date().toISOString().slice(0, 10)}`;
    await exportDocumentFile(buildMarkdownReport(), format, {
      title: "多文献六维对比报告",
      filename,
    });
    messageApi.success(format === "md" ? "已导出 Markdown 报告" : "已导出 Word 报告");
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出失败");
  } finally {
    if (format === "docx") exportingWord.value = false;
  }
}
</script>

<template>
  <section class="cmp-card">
    <header class="cmp-head">
      <div class="cmp-title-wrap">
        <RectangleStackIcon class="ow-icon ow-icon-sm cmp-icon" aria-hidden="true" />
        <span class="cmp-title">六维对比证据矩阵</span>
        <span class="cmp-tag" :class="`is-${comparison.status}`">
          {{ STATUS_LABELS[comparison.status] ?? comparison.status }}
        </span>
        <span v-if="comparison.cached" class="cmp-tag is-cached">已命中缓存</span>
        <span class="cmp-meta">
          {{ comparison.documents.length }} 篇 · {{ comparison.rows.length }} 维度 · 覆盖
          {{ percent(comparison.coverage_ratio) }} · {{ comparison.evidence_count }} 条证据
        </span>
      </div>
      <div class="cmp-actions">
        <button
          type="button"
          class="cmp-btn"
          title="导出对比报告为 Markdown"
          @click="exportReport('md')"
        >
          <ArrowDownTrayIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          导出 MD
        </button>
        <button
          type="button"
          class="cmp-btn"
          :disabled="exportingWord"
          title="导出对比报告为 Word (.docx)"
          @click="exportReport('docx')"
        >
          <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          {{ exportingWord ? "导出中…" : "导出 Word" }}
        </button>
        <button
          type="button"
          class="cmp-btn"
          :aria-expanded="expanded"
          @click="expanded = !expanded"
        >
          <ChevronUpIcon v-if="expanded" class="ow-icon ow-icon-xs" aria-hidden="true" />
          <ChevronDownIcon v-else class="ow-icon ow-icon-xs" aria-hidden="true" />
          {{ expanded ? "收起矩阵" : "展开矩阵" }}
        </button>
      </div>
    </header>

    <div v-if="conflictLabels.length" class="cmp-conflict">
      <ExclamationTriangleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      跨文献冲突维度：{{ conflictLabels.join("、") }}
    </div>

    <template v-if="expanded">
      <div class="cmp-table-wrap">
        <table class="cmp-table">
          <thead>
            <tr>
              <th class="cmp-th-aspect">维度</th>
              <th v-for="doc in comparison.documents" :key="doc.doc_hash" class="cmp-th-doc">
                <span class="cmp-doc-title">{{ doc.title }}</span>
                <span class="cmp-doc-sub">{{ doc.year ?? "年份未知" }} · {{ doc.section_count }} 节</span>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in comparison.rows" :key="row.aspect">
              <th class="cmp-td-aspect">
                <span class="cmp-aspect-name">{{ row.label }}</span>
                <span class="cmp-row-badge" :class="`is-${row.status}`">
                  {{ ROW_STATUS_LABELS[row.status] ?? row.status }}
                </span>
              </th>
              <td
                v-for="cell in row.cells"
                :key="cell.doc_hash"
                class="cmp-cell"
                :class="[`is-${cell.status}`, { active: isActiveCell(row, cell) }]"
              >
                <button type="button" class="cmp-cell-btn" @click="selectCell(row, cell)">
                  <span class="cmp-cell-badge">{{ CELL_STATUS_LABELS[cell.status] ?? cell.status }}</span>
                  <span class="cmp-cell-summary">
                    {{ cell.summary || "未在当前索引中报告" }}
                  </span>
                  <span class="cmp-cell-foot">{{ cell.evidence_count }} 条证据 · 点击查看</span>
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div v-if="activeCell" class="cmp-detail">
        <header class="cmp-detail-head">
          <span class="cmp-detail-title">
            {{ activeCell.row.label }} · {{ activeCell.docTitle }}
            <span class="cmp-cell-badge" :class="`is-${activeCell.cell.status}`">
              {{ CELL_STATUS_LABELS[activeCell.cell.status] ?? activeCell.cell.status }}
            </span>
          </span>
          <div class="cmp-detail-actions">
            <button type="button" class="cmp-ask-btn" @click="askAboutActiveCell">
              <SparklesIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              追问此维度
            </button>
            <button type="button" class="cmp-close-btn" aria-label="关闭详情" @click="activeCell = null">
              <XMarkIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
          </div>
        </header>

        <p v-if="!activeCell.cell.evidence.length" class="cmp-detail-empty">
          该文献在当前维度没有直接证据，不做模型推测。
        </p>
        <article
          v-for="(item, idx) in activeCell.cell.evidence"
          :key="`${activeCell.cell.doc_hash}-${idx}`"
          class="cmp-ev-item"
        >
          <p class="cmp-ev-text">{{ item.text }}</p>
          <p class="cmp-ev-meta">
            <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            <span>{{ `${item.section_number} ${item.section_title}`.trim() }}</span>
            <span v-if="item.page_start">· 第 {{ item.page_start }} 页</span>
            <span v-if="item.kind === 'table'" class="cmp-kind-chip">表格</span>
            <button
              type="button"
              class="cmp-pdf-btn"
              @click="openEvidencePdf(item, idx)"
            >
              定位 PDF 原文
              <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
            </button>
          </p>
        </article>
      </div>
    </template>
  </section>
</template>

<style scoped>
.cmp-card {
  margin-bottom: 18px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 18px;
  background: var(--chatsr-surface);
  overflow: hidden;
}

.cmp-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  background: var(--chatsr-surface-muted);
}

.cmp-title-wrap {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.cmp-icon {
  color: var(--chatsr-accent);
}

.cmp-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--chatsr-text);
}

.cmp-meta {
  font-size: 13px;
  color: var(--chatsr-muted);
}

.cmp-tag {
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid var(--chatsr-line);
  background: #ffffff;
  color: var(--chatsr-text-secondary);
}

.cmp-tag.is-complete {
  border-color: #bbf7d0;
  background: #f0fdf4;
  color: #15803d;
}

.cmp-tag.is-partial {
  border-color: #fde68a;
  background: #fffbeb;
  color: #b45309;
}

.cmp-tag.is-cached {
  border-color: #bfdbfe;
  background: #eff6ff;
  color: #1d4ed8;
}

.cmp-actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.cmp-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 11px;
  border: 1px solid var(--chatsr-line);
  border-radius: 999px;
  background: #ffffff;
  color: var(--chatsr-text-secondary);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.cmp-btn:hover {
  border-color: #a8c7fa;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
}

.cmp-conflict {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  background: #fef2f2;
  border-bottom: 1px solid #fecaca;
  color: #b91c1c;
  font-size: 12px;
  font-weight: 500;
}

.cmp-table-wrap {
  overflow-x: auto;
}

.cmp-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
  line-height: 1.6;
}

.cmp-table th,
.cmp-table td {
  border-bottom: 1px solid var(--chatsr-line);
  border-right: 1px solid var(--chatsr-line);
  vertical-align: top;
}

.cmp-table tr:last-child th,
.cmp-table tr:last-child td {
  border-bottom: 0;
}

.cmp-table th:last-child,
.cmp-table td:last-child {
  border-right: 0;
}

.cmp-th-aspect,
.cmp-td-aspect {
  width: 82px;
  min-width: 78px;
  padding: 8px;
  text-align: left;
  background: var(--chatsr-surface-sunken);
}

.cmp-th-doc {
  min-width: 180px;
  padding: 8px 10px;
  text-align: left;
  background: var(--chatsr-surface-sunken);
}

.cmp-doc-title {
  display: block;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--chatsr-text);
  line-height: 1.35;
}

.cmp-doc-sub {
  display: block;
  margin-top: 2px;
  font-size: 11px;
  font-weight: 400;
  color: var(--chatsr-faint);
}

.cmp-aspect-name {
  display: block;
  font-weight: 600;
  color: var(--chatsr-text);
}

.cmp-row-badge {
  display: inline-block;
  margin-top: 4px;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 10.5px;
  font-weight: 500;
  background: #f1f5f9;
  color: var(--chatsr-muted);
}

.cmp-row-badge.is-supported {
  background: #dcfce7;
  color: #166534;
}

.cmp-row-badge.is-conflict {
  background: #fee2e2;
  color: #991b1b;
}

.cmp-cell {
  padding: 0;
  background: #ffffff;
}

.cmp-cell.is-not_reported {
  background: #fafafa;
}

.cmp-cell.active {
  background: var(--chatsr-accent-wash);
  box-shadow: inset 0 0 0 1.5px var(--chatsr-accent);
}

.cmp-cell-btn {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  width: 100%;
  min-height: 86px;
  padding: 12px 14px;
  border: 0;
  background: transparent;
  text-align: left;
  cursor: pointer;
  transition: background 0.14s ease;
}

.cmp-cell-btn:hover {
  background: rgba(26, 115, 232, 0.05);
}

.cmp-cell-badge {
  display: inline-block;
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
}

.cmp-cell.is-not_reported .cmp-cell-badge,
.cmp-cell-badge.is-not_reported {
  background: #f3f4f6;
  color: #6b7280;
}

.cmp-cell.is-conflict .cmp-cell-badge,
.cmp-cell-badge.is-conflict {
  background: #fef2f2;
  color: #b91c1c;
}

.cmp-cell-summary {
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 3;
  overflow: hidden;
  font-size: 13.5px;
  color: var(--chatsr-text-secondary);
  line-height: 1.6;
}

.cmp-cell-foot {
  font-size: 12px;
  color: var(--chatsr-faint);
}

.cmp-detail {
  padding: 14px 16px;
  border-top: 1px solid var(--chatsr-line-soft);
  background: var(--chatsr-surface-subtle);
}

.cmp-detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.cmp-detail-title {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.cmp-detail-actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.cmp-ask-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 12px;
  border: 1px solid #a8c7fa;
  border-radius: 999px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease;
}

.cmp-ask-btn:hover {
  background: var(--chatsr-accent-soft);
}

.cmp-close-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.cmp-close-btn:hover {
  background: #f1f5f9;
  color: var(--chatsr-text);
}

.cmp-detail-empty {
  margin: 0;
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.cmp-ev-item {
  padding: 10px 12px;
  margin-top: 8px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 12px;
  background: #ffffff;
}

.cmp-ev-text {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--chatsr-text);
}

.cmp-ev-meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin: 6px 0 0;
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.cmp-kind-chip {
  padding: 0 5px;
  border-radius: 4px;
  background: #eff6ff;
  color: #1d4ed8;
  font-size: 11px;
}

.cmp-pdf-btn {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-accent-hover);
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}

.cmp-pdf-btn:hover {
  border-color: #a8c7fa;
  background: var(--chatsr-accent-wash);
}
</style>
