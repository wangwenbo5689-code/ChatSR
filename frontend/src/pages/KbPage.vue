<script setup lang="ts">
import {
  NButton,
  NCard,
  NDataTable,
  NDropdown,
  NEllipsis,
  NEmpty,
  NInput,
  NInputNumber,
  NSelect,
  NSwitch,
  NTag,
  NUpload,
  NUploadDragger,
  useDialog,
  useMessage,
} from "naive-ui";
import type { DataTableColumn, DataTableColumns, UploadCustomRequestOptions } from "naive-ui";
import { computed, h, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from "vue";
import {
  ArrowDownTrayIcon,
  ArrowPathIcon,
  BookOpenIcon,
  CircleStackIcon,
  ClockIcon,
  CloudArrowUpIcon,
  DocumentDuplicateIcon,
  DocumentTextIcon,
  ExclamationTriangleIcon,
  MagnifyingGlassIcon,
  RectangleStackIcon,
  ServerStackIcon,
  TableCellsIcon,
  WrenchScrewdriverIcon,
} from "@heroicons/vue/24/outline";

import { uploadFiles } from "../api/corpus";
import {
  dedupeEnrich,
  deleteDocument,
  exportKb,
  fetchDocument,
  fetchDocuments,
  fetchIndexReport,
  fetchOverview,
  indexPending,
  reindexDocument,
  repairIndex,
  updateDocument,
} from "../api/kb";
import type { KbDocument, KbSection } from "../api/kb";
import { refreshStatus } from "../bootstrap";
import { formatBytes, formatTime } from "../state";
import type { KbOverview } from "../types";

const messageApi = useMessage();
const dialog = useDialog();

const overview = ref<KbOverview | null>(null);
const items = ref<KbDocument[]>([]);
const loading = ref(false);
const maintenanceLoading = ref<"" | "repair" | "dedupe">("");
const total = ref(0);
const uploadCount = ref(0);
const viewportWidth = ref(typeof window === "undefined" ? 1440 : window.innerWidth);
const isCompact = computed(() => viewportWidth.value < 1120);
const isNarrow = computed(() => viewportWidth.value < 760);
const exportOptions = [
  { label: "导出 CSV 清单", key: "csv" },
  { label: "导出 JSON 清单", key: "json" },
];

const query = reactive({
  keyword: "",
  tag: "",
  status: "",
  sort: "updated_desc",
  favorite: false,
  page: 1,
  page_size: 20,
});

const tagOptions = computed(() =>
  (overview.value?.tags ?? []).map((item) => ({
    label: `${item.tag}（${item.count}）`,
    value: item.tag,
  })),
);

const statusOptions = [
  { label: "全部状态", value: "" },
  { label: "已索引", value: "indexed" },
  { label: "待索引", value: "pending" },
  { label: "文件缺失", value: "file_missing" },
];

const sortOptions = [
  { label: "最近更新", value: "updated_desc" },
  { label: "最早更新", value: "updated_asc" },
  { label: "标题升序", value: "title_asc" },
  { label: "年份最新", value: "year_desc" },
];

const pagination = computed(() => ({
  page: query.page,
  pageSize: query.page_size,
  itemCount: total.value,
  showSizePicker: true,
  pageSizes: [10, 20, 50],
}));

const detailVisible = ref(false);
const detailLoading = ref(false);
const detail = ref<KbDocument | null>(null);
const form = reactive({
  title: "",
  authors: "",
  year: null as number | null,
  venue: "",
  tagsText: "",
  note: "",
  favorite: false,
});
const deleteFile = ref(false);
const detailPanel = ref<HTMLElement | null>(null);
const mainPanel = ref<HTMLElement | null>(null);
const detailCardHeight = ref("");
let mainObserver: ResizeObserver | null = null;

function syncDetailCardHeight() {
  const main = mainPanel.value;
  const detail = detailPanel.value;
  if (!main || !detail) {
    detailCardHeight.value = "";
    return;
  }
  // 仅在两栏并排时对齐；窄屏堆叠时保持原有视口高度
  if (detail.offsetLeft <= main.offsetLeft) {
    detailCardHeight.value = "";
    return;
  }
  const mainBottom = main.offsetTop + main.offsetHeight;
  const viewportCap = window.innerHeight - detail.getBoundingClientRect().top - 20;
  const height = Math.round(Math.min(mainBottom - detail.offsetTop, viewportCap));
  detailCardHeight.value = height > 0 ? `${height}px` : "";
}

watch(detailVisible, async (visible) => {
  if (!visible) {
    detailCardHeight.value = "";
    return;
  }
  await nextTick();
  syncDetailCardHeight();
});

function statusType(status: KbDocument["status"]) {
  if (status === "indexed") return "success";
  if (status === "pending") return "warning";
  return "error";
}

function statusLabel(status: KbDocument["status"]) {
  if (status === "indexed") return "已索引";
  if (status === "pending") return "待索引";
  return "文件缺失";
}

function sectionLabel(section: KbSection) {
  if (section.section_title) return section.section_title;
  if (section.section_number) return `第 ${section.section_number} 节`;
  return "未命名章节";
}

function sectionPages(section: KbSection) {
  if (section.start_page && section.end_page) return `p.${section.start_page}–${section.end_page}`;
  if (section.start_page) return `p.${section.start_page}`;
  return "";
}

const columnMap: Record<string, DataTableColumn<KbDocument>> = {
  title: {
    title: "文献",
    key: "title",
    width: 360,
    minWidth: 360,
    maxWidth: 360,
    align: "left",
    render: (row) => {
      const displayTitle = row.title || row.file_name || row.doc_id;
      return h(
        "div",
        { class: ["cell-title", isCompact.value ? "cell-title--stack" : ""] },
        [
          h("div", { class: "cell-title-row" }, [
            h(NEllipsis, { class: "title-text", tooltip: true }, { default: () => displayTitle }),
            row.favorite
              ? h(NTag, { size: "tiny", type: "warning", bordered: false }, { default: () => "收藏" })
              : null,
            isNarrow.value
              ? h(NTag, { size: "tiny", bordered: false, type: statusType(row.status) }, {
                  default: () => statusLabel(row.status),
                })
              : null,
          ]),
          isCompact.value && row.file_name && row.file_name !== row.title
            ? h("span", { class: "cell-sub", title: row.file_name }, row.file_name)
            : null,
        ],
      );
    },
  },
  file_name: {
    title: "文件",
    key: "file_name",
    width: 160,
    minWidth: 160,
    ellipsis: { tooltip: true },
    render: (row) => row.file_name || "—",
  },
  authors: {
    title: "作者",
    key: "authors",
    width: 160,
    minWidth: 160,
    ellipsis: { tooltip: true },
    render: (row) => row.authors || "—",
  },
  venue: {
    title: "期刊 / 会议",
    key: "venue",
    width: 150,
    minWidth: 150,
    ellipsis: { tooltip: true },
    render: (row) => row.venue || "—",
  },
  year: {
    title: "年份",
    key: "year",
    width: 64,
    render: (row) => row.year ?? "—",
  },
  page_count: {
    title: "页数",
    key: "page_count",
    width: 64,
    render: (row) => row.page_count ?? "—",
  },
  has_abstract: {
    title: "摘要",
    key: "has_abstract",
    width: 64,
    render: (row) => (row.has_abstract ? "有" : "—"),
  },
  tags: {
    title: "标签",
    key: "tags",
    width: 140,
    minWidth: 140,
    render: (row) =>
      row.tags.length
        ? h(
            "div",
            { class: "tag-cell" },
            row.tags
              .slice(0, 3)
              .map((tag) => h(NTag, { size: "tiny", bordered: false, type: "info" }, { default: () => tag })),
          )
        : "—",
  },
  status: {
    title: "状态",
    key: "status",
    width: 88,
    render: (row) =>
      h(NTag, { size: "small", bordered: false, type: statusType(row.status) }, {
        default: () => statusLabel(row.status),
      }),
  },
  section_count: { title: "章节", key: "section_count", width: 58 },
  chunk_count: { title: "片段", key: "chunk_count", width: 58 },
  size_bytes: {
    title: "大小",
    key: "size_bytes",
    width: 78,
    render: (row) => formatBytes(row.size_bytes),
  },
  updated_at: {
    title: "文件更新",
    key: "updated_at",
    width: 106,
    render: (row) => formatTime(row.updated_at),
  },
  metadata_updated_at: {
    title: "元数据更新",
    key: "metadata_updated_at",
    width: 106,
    render: (row) => formatTime(row.metadata_updated_at),
  },
  actions: {
    title: "操作",
    key: "actions",
    width: 66,
    fixed: "right" as const,
    render: (row) =>
      h(
        NButton,
        {
          size: "tiny",
          quaternary: true,
          type: "primary",
          onClick: (event: MouseEvent) => {
            event.stopPropagation();
            openDetail(row.doc_id);
          },
        },
        { default: () => "详情" },
      ),
  },
};

const columns = computed<DataTableColumns<KbDocument>>(() => {
  const keys = isNarrow.value
    ? ["title", "actions"]
    : isCompact.value
      ? ["title", "authors", "tags", "year", "status", "updated_at", "actions"]
      : [
          "title",
          "file_name",
          "authors",
          "venue",
          "year",
          "page_count",
          "has_abstract",
          "tags",
          "status",
          "section_count",
          "chunk_count",
          "size_bytes",
          "updated_at",
          "metadata_updated_at",
          "actions",
        ];
  const titleWidth = isCompact.value ? 360 : 360;
  return keys.map((key) =>
    key === "title"
      ? { ...columnMap[key], width: titleWidth, minWidth: titleWidth, maxWidth: titleWidth }
      : columnMap[key],
  );
});

const tableScrollX = computed(() => (isNarrow.value ? 460 : isCompact.value ? 980 : 1700));

async function loadOverview() {
  try {
    overview.value = await fetchOverview();
  } catch (error) {
    overview.value = null;
    messageApi.error((error as Error)?.message || "读取文献库概览失败");
  }
}

async function loadDocuments() {
  loading.value = true;
  try {
    const data = await fetchDocuments({ ...query });
    items.value = data.items;
    total.value = data.total;
  } catch (error) {
    items.value = [];
    total.value = 0;
    messageApi.error((error as Error)?.message || "读取文献列表失败");
  } finally {
    loading.value = false;
  }
}

async function refreshAll() {
  await Promise.all([loadOverview(), loadDocuments()]);
}

function applyFilters() {
  query.page = 1;
  loadDocuments();
}

function resetFilters() {
  query.keyword = "";
  query.tag = "";
  query.status = "";
  query.sort = "updated_desc";
  query.favorite = false;
  query.page = 1;
  loadDocuments();
}

function onPageChange(page: number) {
  query.page = page;
  loadDocuments();
}

function onPageSizeChange(size: number) {
  query.page_size = size;
  query.page = 1;
  loadDocuments();
}

function onRowProps(row: KbDocument) {
  return {
    style: "cursor: pointer",
    onClick: () => openDetail(row.doc_id),
  };
}

async function openDetail(docId: string) {
  detailVisible.value = true;
  detailLoading.value = true;
  try {
    const doc = await fetchDocument(docId);
    detail.value = doc;
    form.title = doc.title ?? "";
    form.authors = doc.authors ?? "";
    form.year = doc.year ?? null;
    form.venue = doc.venue ?? "";
    form.tagsText = (doc.tags ?? []).join(", ");
    form.note = doc.note ?? "";
    form.favorite = Boolean(doc.favorite);
    deleteFile.value = false;
    detailLoading.value = false;
    // 等详情内容渲染完再滚动，避免内容撑高打断平滑滚动导致停在中途
    if (window.innerWidth <= 1180) {
      await nextTick();
      detailPanel.value?.scrollIntoView({ block: "start" });
    }
  } catch (error) {
    messageApi.error((error as Error)?.message || "读取文献详情失败");
    detailVisible.value = false;
  } finally {
    detailLoading.value = false;
  }
}

function closeDetail() {
  detailVisible.value = false;
  detail.value = null;
}

async function saveMetadata() {
  if (!detail.value) return;
  const tags = form.tagsText
    .split(/[,，、]+/)
    .map((tag) => tag.trim())
    .filter(Boolean);
  try {
    await updateDocument(detail.value.doc_id, {
      title: form.title,
      authors: form.authors,
      year: form.year,
      venue: form.venue,
      tags,
      note: form.note,
      favorite: form.favorite,
    });
    messageApi.success("元数据已保存");
    await loadDocuments();
  } catch (error) {
    messageApi.error((error as Error)?.message || "保存失败");
  }
}

function confirmDelete() {
  if (!detail.value) return;
  const doc = detail.value;
  dialog.warning({
    title: "删除文献",
    content: deleteFile.value
      ? `将删除「${doc.title}」的索引记录，并从语料目录移除源文件。该操作不可撤销。`
      : `将从索引中删除「${doc.title}」，源文件保留在语料目录。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        await deleteDocument(doc.doc_id, deleteFile.value);
        messageApi.success("文献已删除");
        closeDetail();
        await refreshAll();
      } catch (error) {
        messageApi.error((error as Error)?.message || "删除失败");
      }
    },
  });
}

async function reindex() {
  if (!detail.value) return;
  try {
    const result = await reindexDocument(detail.value.doc_id);
    const nextId = result?.doc_id || detail.value.doc_id;
    const mode = result?.mode === "reembed" ? "（复用已入库分块）" : "";
    messageApi.success(`已重建索引${mode}`);
    await refreshAll();
    await openDetail(nextId);
  } catch (error) {
    messageApi.error((error as Error)?.message || "重建索引失败");
  }
}

async function batchIndex() {
  try {
    const result = await indexPending();
    messageApi.success(`已补齐索引${result?.indexed ? `，处理 ${result.indexed} 篇` : ""}`);
    await refreshAll();
  } catch (error) {
    messageApi.error((error as Error)?.message || "补齐索引失败");
  }
}

async function runRepairIndex() {
  maintenanceLoading.value = "repair";
  try {
    const result = await repairIndex();
    const report = await fetchIndexReport();
    const counts = report.counts;
    const remaining = [
      `待索引 ${counts.pending}`,
      `半残索引 ${counts.broken}`,
      `哈希变化 ${counts.hash_changed}`,
      `源文件缺失 ${counts.missing_source}`,
      `孤立向量 ${counts.orphan_vectors}`,
      `登记表孤立 ${counts.orphan_registry}`,
      `重名副本 ${counts.renamed_copies}`,
    ].join(" · ");
    const summary = [
      `补齐待索引 ${result.indexed_pending ?? 0} 篇`,
      `重建索引 ${result.reindexed ?? 0} 篇`,
      `清理孤立向量 ${result.removed_orphan_vector_docs ?? 0} 组`,
      `扫描后仍余：${remaining}`,
    ].join("；");
    dialog.info({
      title: "索引修复完成",
      content: summary,
      positiveText: "知道了",
    });
    await refreshAll();
  } catch (error) {
    messageApi.error((error as Error)?.message || "修复索引失败");
  } finally {
    maintenanceLoading.value = "";
  }
}

function confirmRepairIndex() {
  dialog.warning({
    title: "修复缺失索引",
    content:
      "将扫描全库：补齐本地存在但尚未索引的文件，重建章节/元素层缺失或源文件哈希已变化的文献，清理论文层已不存在的孤立向量。源文件缺失的文献只报告、不删除。是否开始？",
    positiveText: "开始修复",
    negativeText: "取消",
    onPositiveClick: () => {
      void runRepairIndex();
    },
  });
}

async function runDedupeEnrich() {
  maintenanceLoading.value = "dedupe";
  try {
    const result = await dedupeEnrich(true);
    const summary = [
      `识别重复组 ${result.duplicate_groups} 组`,
      `删除可安全清理的重复索引 ${result.duplicates_removed} 条`,
      `合并元数据 ${result.metadata_merged} 项`,
      `回填 ${result.enriched_documents} 篇文献`,
      `LLM 生成标签 ${result.tags_generated} 篇`,
      `文献数 ${result.before_total} → ${result.after_total}`,
      result.conflicts.length ? `待人工确认 ${result.conflicts.length} 条` : "无冲突",
      result.tag_generation?.error ? `标签生成异常：${result.tag_generation.error}` : "",
    ]
      .filter(Boolean)
      .join("；");
    dialog.info({
      title: "去重与元数据回填完成",
      content: summary,
      positiveText: "知道了",
    });
    await refreshAll();
  } catch (error) {
    messageApi.error((error as Error)?.message || "去重并补元数据失败");
  } finally {
    maintenanceLoading.value = "";
  }
}

function confirmDedupeEnrich() {
  dialog.warning({
    title: "去重并补元数据",
    content:
      "将按规范化标题识别重复文献，合并作者、年份、期刊、标签与备注等缺失元数据；仅当重复条目的文件名相同且能确认是同一源文件的旧索引时，才删除重复索引，源文件始终保留。是否开始？",
    positiveText: "开始处理",
    negativeText: "取消",
    onPositiveClick: () => {
      void runDedupeEnrich();
    },
  });
}

async function doExport(format: "csv" | "json") {
  try {
    await exportKb(format);
    messageApi.success(`已导出 ${format.toUpperCase()} 清单`);
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出失败");
  }
}

function onExportSelect(key: string | number) {
  if (key === "csv" || key === "json") void doExport(key);
}

async function handleUpload(options: UploadCustomRequestOptions) {
  const files = Array.isArray(options.file.file) ? options.file.file : [options.file.file];
  uploadCount.value += 1;
  try {
    const result = await uploadFiles(files as File[]);
    options.onFinish();
    messageApi.success(result?.detail ?? `已上传 ${files.length} 个文件`);
    query.page = 1;
    await Promise.all([refreshAll(), refreshStatus()]);
  } catch (error) {
    options.onError();
    messageApi.error((error as Error)?.message || "上传失败");
  } finally {
    uploadCount.value = Math.max(0, uploadCount.value - 1);
  }
}

function handleViewportChange() {
  viewportWidth.value = window.innerWidth;
  syncDetailCardHeight();
}

onMounted(() => {
  viewportWidth.value = window.innerWidth;
  refreshAll();
  window.addEventListener("resize", handleViewportChange);
  if (typeof ResizeObserver !== "undefined") {
    mainObserver = new ResizeObserver(syncDetailCardHeight);
    if (mainPanel.value) mainObserver.observe(mainPanel.value);
  }
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", handleViewportChange);
  mainObserver?.disconnect();
  mainObserver = null;
});
</script>

<template>
  <div class="page kb-page">
    <div class="page-head">
      <div class="page-heading">
        <p class="page-kicker">
          <BookOpenIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          LIBRARY · 本地文献库
        </p>
        <h1 class="page-title">文献库</h1>
        <p class="page-desc">
          上传、索引与元数据维护都集中在这里。检索链路只使用「已索引」文献，上传后会自动解析、切分并建立索引。
        </p>
      </div>
      <div class="head-buttons">
        <NButton class="head-btn" size="small" secondary :loading="loading" @click="refreshAll">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新
        </NButton>
        <NButton class="head-btn" size="small" secondary @click="batchIndex">
          <template #icon><CircleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          补齐索引
        </NButton>
        <NButton
          class="head-btn"
          size="small"
          secondary
          :loading="maintenanceLoading === 'repair'"
          :disabled="Boolean(maintenanceLoading) && maintenanceLoading !== 'repair'"
          @click="confirmRepairIndex"
        >
          <template #icon><WrenchScrewdriverIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          修复索引
        </NButton>
        <NButton
          class="head-btn"
          size="small"
          secondary
          :loading="maintenanceLoading === 'dedupe'"
          :disabled="Boolean(maintenanceLoading) && maintenanceLoading !== 'dedupe'"
          @click="confirmDedupeEnrich"
        >
          <template #icon><DocumentDuplicateIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          去重并补元数据
        </NButton>
        <NDropdown trigger="click" :options="exportOptions" @select="onExportSelect">
          <NButton class="head-btn" size="small" secondary>
            <template #icon><ArrowDownTrayIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
            导出
          </NButton>
        </NDropdown>
      </div>
    </div>

    <NCard size="small" class="ingest-card">
      <div class="ingest-grid">
        <div class="ingest-copy">
          <span class="ingest-icon" aria-hidden="true">
            <CloudArrowUpIcon class="ow-icon ow-icon-lg" />
          </span>
          <div class="ingest-text">
            <div class="ingest-title-row">
              <span class="ingest-title">导入文献</span>
              <span v-if="uploadCount" class="ingest-state">正在解析并建立索引…</span>
            </div>
            <p class="ingest-desc">
              把新论文加入本地语料库。解析、切分和索引在后台完成，完成后可直接在问答页引用。
            </p>
            <div class="ingest-formats">
              <span>PDF</span>
              <span>DOCX</span>
            </div>
          </div>
        </div>

        <div class="ingest-upload">
          <NUpload
            multiple
            directory-dnd
            :show-file-list="true"
            :custom-request="handleUpload"
            accept=".pdf,.docx"
          >
            <NUploadDragger>
              <div class="ingest-drop">
                <span class="ingest-drop-icon" aria-hidden="true">
                  <CloudArrowUpIcon class="ow-icon ow-icon-md" />
                </span>
                <span class="ingest-drop-copy">
                  <span class="ingest-drop-title">
                    拖入文献，或<strong>选择本地文件</strong>
                  </span>
                  <span class="ingest-drop-hint">PDF / DOCX · 支持多选与文件夹拖入 · 自动重建索引</span>
                </span>
              </div>
            </NUploadDragger>
          </NUpload>
        </div>
      </div>
    </NCard>

    <div class="kb-layout" :class="{ 'with-detail': detailVisible }">
      <div ref="mainPanel" class="kb-main">
        <NCard size="small" class="metric-ledger">
          <div class="metric-grid">
            <div class="metric-cell">
              <span class="metric-label"><DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />已索引文献</span>
              <span class="metric-value">{{ overview?.indexed_documents ?? 0 }}</span>
            </div>
            <div class="metric-cell">
              <span class="metric-label"><RectangleStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />章节</span>
              <span class="metric-value">{{ overview?.sections ?? 0 }}</span>
            </div>
            <div class="metric-cell">
              <span class="metric-label"><CircleStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />检索片段</span>
              <span class="metric-value">{{ overview?.elements ?? 0 }}</span>
            </div>
            <div class="metric-cell">
              <span class="metric-label"><ClockIcon class="ow-icon ow-icon-xs" aria-hidden="true" />待索引</span>
              <span class="metric-value">{{ overview?.pending_documents ?? 0 }}</span>
            </div>
            <div class="metric-cell">
              <span class="metric-label"><ExclamationTriangleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />文件缺失</span>
              <span class="metric-value">{{ overview?.missing_documents ?? 0 }}</span>
            </div>
            <div class="metric-cell metric-cell--storage">
              <span class="metric-label"><ServerStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />存储占用</span>
              <span class="metric-value metric-value--small">
                {{ formatBytes((overview?.storage?.corpus_size_bytes ?? 0) + (overview?.storage?.chroma_size_bytes ?? 0)) }}
              </span>
              <span class="metric-sub">
                语料 {{ formatBytes(overview?.storage?.corpus_size_bytes ?? 0) }} · 向量
                {{ formatBytes(overview?.storage?.chroma_size_bytes ?? 0) }}
              </span>
            </div>
          </div>
        </NCard>

        <NCard size="small" class="table-card">
          <template #header>
            <div class="table-card-head">
              <div class="table-heading">
                <TableCellsIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
                <span class="card-title">文献清单</span>
                <span class="table-count">{{ total }} 篇</span>
              </div>
              <span class="table-hint">点击任意行查看元数据、章节与重建索引</span>
            </div>
          </template>

          <div class="filters">
            <NInput
              v-model:value="query.keyword"
              size="small"
              clearable
              placeholder="搜索标题 / 文件名 / 作者 / 标签"
              class="filter-keyword"
              @keydown.enter.prevent="applyFilters"
            >
              <template #prefix>
                <MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
              </template>
            </NInput>
            <div class="filter-selects">
              <NSelect
                v-if="tagOptions.length"
                v-model:value="query.tag"
                size="small"
                clearable
                placeholder="全部标签"
                :options="tagOptions"
                style="width: 140px"
              />
              <span v-else class="filter-empty">暂无标签</span>
              <NSelect v-model:value="query.status" size="small" :options="statusOptions" style="width: 118px" />
              <NSelect v-model:value="query.sort" size="small" :options="sortOptions" style="width: 118px" />
            </div>
            <label class="favorite-toggle">
              <NSwitch v-model:value="query.favorite" size="small" />
              <span>仅收藏</span>
            </label>
            <div class="filter-actions">
              <NButton size="small" type="primary" @click="applyFilters">筛选</NButton>
              <NButton size="small" quaternary @click="resetFilters">重置</NButton>
            </div>
          </div>

          <NDataTable
            remote
            size="small"
            :columns="columns"
            :data="items"
            :loading="loading"
            :pagination="pagination"
            :row-props="onRowProps"
            :scroll-x="tableScrollX"
            class="kb-table"
            @update:page="onPageChange"
            @update:page-size="onPageSizeChange"
          >
            <template #empty>
              <div class="table-empty">
                <NEmpty description="还没有文献，使用上方「导入文献」上传第一篇" size="small" />
              </div>
            </template>
          </NDataTable>
        </NCard>
      </div>

      <aside v-if="detailVisible" ref="detailPanel" class="kb-detail">
        <NCard size="small" class="detail-card" :style="detailCardHeight ? { height: detailCardHeight } : undefined">
          <template #header>
            <div class="detail-head">
              <div class="detail-heading">
                <span class="detail-kicker">
                  <RectangleStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                  DOCUMENT RECORD
                </span>
                <span class="detail-title">{{ detail?.title || "文献详情" }}</span>
              </div>
              <NButton size="tiny" quaternary @click="closeDetail">关闭</NButton>
            </div>
          </template>

          <div class="detail-scroll">
            <div v-if="detailLoading" class="detail-loading">读取中…</div>
            <div v-else-if="detail" class="detail-body">
              <div class="detail-row">
                <span class="detail-label">文件</span>
                <span class="detail-value">{{ detail.file_name || "—" }}</span>
              </div>
              <div class="detail-row">
                <span class="detail-label">状态</span>
                <NTag size="small" :bordered="false" :type="statusType(detail.status)">
                  {{ statusLabel(detail.status) }}
                </NTag>
                <span class="detail-meta">
                  {{ detail.section_count }} 章节 · {{ detail.chunk_count }} 片段 ·
                  {{ formatBytes(detail.size_bytes) }}
                </span>
              </div>
              <div class="detail-row">
                <span class="detail-label">索引元数据</span>
                <span class="detail-value">
                  {{ detail.page_count ?? "—" }} 页 · 元数据更新 {{ formatTime(detail.metadata_updated_at) }}
                </span>
              </div>

              <section class="detail-form">
                <label class="detail-label">标题</label>
                <NInput v-model:value="form.title" size="small" />

                <div class="form-grid">
                  <div>
                    <label class="detail-label">作者</label>
                    <NInput v-model:value="form.authors" size="small" placeholder="多个作者用逗号分隔" />
                  </div>
                  <div>
                    <label class="detail-label">年份</label>
                    <NInputNumber
                      v-model:value="form.year"
                      size="small"
                      :min="1900"
                      :max="2100"
                      style="width: 100%"
                    />
                  </div>
                </div>

                <label class="detail-label">期刊 / 会议</label>
                <NInput v-model:value="form.venue" size="small" />

                <label class="detail-label">标签</label>
                <NInput v-model:value="form.tagsText" size="small" placeholder="多个标签用逗号分隔" />

                <label class="detail-label">备注</label>
                <NInput
                  v-model:value="form.note"
                  type="textarea"
                  size="small"
                  :autosize="{ minRows: 2, maxRows: 4 }"
                />

                <div class="favorite-row">
                  <label class="detail-label">收藏</label>
                  <NSwitch v-model:value="form.favorite" size="small" />
                </div>
              </section>

              <section v-if="detail.has_abstract" class="detail-abstract">
                <span class="detail-label">摘要</span>
                <p>{{ detail.abstract }}</p>
              </section>

              <section v-if="detail.sections?.length" class="detail-sections">
                <span class="detail-label">章节结构（{{ detail.sections.length }} 节）</span>
                <ul>
                  <li v-for="section in detail.sections" :key="section.section_id">
                    <span class="section-title">{{ sectionLabel(section) }}</span>
                    <span class="section-meta">
                      <span v-if="sectionPages(section)" class="section-pages">{{ sectionPages(section) }}</span>
                      <span>{{ section.chunk_count }} 片段</span>
                    </span>
                  </li>
                </ul>
              </section>
            </div>
          </div>

          <template #footer>
            <div class="detail-footer">
              <label class="delete-file">
                <NSwitch v-model:value="deleteFile" size="small" />
                <span>同时删除源文件</span>
              </label>
              <div class="footer-actions">
                <NButton size="tiny" type="error" ghost @click="confirmDelete">删除</NButton>
                <NButton size="tiny" @click="reindex">重建索引</NButton>
                <NButton size="tiny" type="primary" @click="saveMetadata">保存</NButton>
              </div>
            </div>
          </template>
        </NCard>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.head-buttons {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.kb-layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.kb-layout.with-detail {
  grid-template-columns: minmax(0, 1fr) clamp(440px, 34vw, 620px);
}

.kb-main {
  min-width: 0;
}

.metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.metric {
  padding: 2px 4px;
}

.metric-sub {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: #6b7280;
}

.table-card {
  margin-bottom: 8px;
}

.filters {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.filter-keyword {
  flex: 1;
  min-width: 210px;
}

.favorite-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: #4a5b64;
  padding: 0 4px;
}

.filter-actions {
  display: flex;
  gap: 6px;
  margin-left: auto;
}

:deep(.cell-title) {
  display: flex;
  align-items: center;
  gap: 8px;
}

:deep(.title-text) {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: #111827;
  font-weight: 500;
}

:deep(.tag-cell) {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}

.kb-detail {
  position: sticky;
  top: 76px;
  scroll-margin-top: 76px;
}

.detail-card {
  height: calc(100vh - 104px);
  display: flex;
  flex-direction: column;
}

:deep(.detail-card > .n-card-content) {
  flex: 1;
  min-height: 0;
  display: flex;
  overflow: hidden;
}

.detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.detail-title {
  font-size: 14px;
  font-weight: 600;
  color: #111827;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.detail-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding-right: 10px;
  scrollbar-width: thin;
  scrollbar-color: #c6d6d3 #f4f7f7;
}

.detail-scroll::-webkit-scrollbar {
  width: 8px;
}

.detail-scroll::-webkit-scrollbar-track {
  background: #f4f7f7;
  border-radius: 8px;
}

.detail-scroll::-webkit-scrollbar-thumb {
  background: #c6d6d3;
  border-radius: 8px;
}

.detail-scroll::-webkit-scrollbar-thumb:hover {
  background: #a9c4bf;
}

.detail-loading {
  padding: 30px 0;
  text-align: center;
  color: #6b7280;
}

.detail-body {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.detail-row {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  flex-wrap: wrap;
}

.detail-label {
  display: block;
  font-size: 13px;
  color: #4b5563;
  margin-bottom: 6px;
}

.detail-value {
  color: #111827;
  overflow: hidden;
  text-overflow: ellipsis;
}

.detail-meta {
  font-size: 13px;
  color: #6b7280;
}

.detail-form {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px;
  border: 1px solid #edf1f4;
  border-radius: 10px;
  background: #fbfcfc;
}

.form-grid {
  display: grid;
  grid-template-columns: 2fr 1fr;
  gap: 10px;
}

.favorite-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.favorite-row .detail-label {
  margin-bottom: 0;
}

.detail-abstract p {
  margin: 0;
  font-size: 13px;
  line-height: 1.75;
  color: #374151;
  white-space: pre-wrap;
}

.detail-sections ul {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.detail-sections li {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 6px 10px;
  border-radius: 8px;
  background: #f7f9fa;
  font-size: 13px;
  color: #374151;
}

.section-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.section-meta {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex: none;
  white-space: nowrap;
  color: #6b7280;
  font-size: 12.5px;
}

.section-pages {
  color: #0f766e;
}

.detail-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.delete-file {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: #6b7280;
}

.footer-actions {
  display: flex;
  gap: 8px;
}

@media (max-width: 1180px) {
  .kb-layout.with-detail {
    grid-template-columns: minmax(0, 1fr);
  }

  .kb-detail {
    position: static;
  }

  .detail-card {
    height: calc(100vh - 120px);
  }
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.head-buttons {
  gap: 6px;
}

.kb-layout,
.kb-layout.with-detail {
  gap: 18px;
}

.kb-layout.with-detail {
  grid-template-columns: minmax(0, 1fr) clamp(430px, 33vw, 590px);
}

.metric-ledger {
  margin-bottom: 18px;
  overflow: hidden;
}

.metric-ledger :deep(.n-card__content) {
  padding: 0;
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
}

.metric-cell {
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding: 15px 16px 14px;
  border-left: 1px solid var(--chatsr-line-soft);
}

.metric-cell:first-child {
  border-left: 0;
}

.metric-label {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  font-weight: 500;
  letter-spacing: 0.1em;
  color: var(--chatsr-muted);
  text-transform: uppercase;
  white-space: nowrap;
}

.metric-value {
  margin-top: 8px;
  font-family: var(--chatsr-font-display);
  font-size: 31px;
  font-weight: 600;
  line-height: 1.1;
  letter-spacing: 0;
  color: var(--chatsr-text);
  font-variant-numeric: tabular-nums;
}

.metric-value--small {
  font-size: 24px;
}

.metric-sub {
  margin: 3px 0 0;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--chatsr-faint);
}

.table-card {
  margin-bottom: 0;
}

.filters {
  gap: 8px;
  margin-bottom: 0;
  padding-bottom: 13px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.filter-keyword {
  flex: 1;
  min-width: 220px;
}

.filter-empty {
  display: inline-flex;
  align-items: center;
  width: 140px;
  height: 28px;
  padding: 0 10px;
  border: 1px dashed var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  color: var(--chatsr-faint);
  font-size: 12.5px;
  white-space: nowrap;
}

.favorite-toggle {
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.filter-actions {
  gap: 6px;
}

.kb-table :deep(.n-data-table .n-data-table-th) {
  font-size: 12.5px;
  letter-spacing: 0.04em;
}

.kb-table :deep(.n-data-table .n-data-table-td) {
  padding-top: 7px;
  padding-bottom: 7px;
}

:deep(.cell-title) {
  gap: 7px;
}

:deep(.title-text) {
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-text);
}

:deep(.tag-cell) {
  gap: 3px;
}

.kb-detail {
  top: calc(var(--app-header-h) + 14px);
  scroll-margin-top: calc(var(--app-header-h) + 14px);
}

.detail-card {
  height: calc(100vh - var(--app-header-h) - 32px);
  border-radius: var(--chatsr-r-card);
}

.detail-head {
  gap: 12px;
}

.detail-heading {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.detail-kicker {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.13em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.detail-title {
  font-family: var(--chatsr-font-display);
  font-size: 17px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.detail-scroll {
  padding-right: 8px;
  scrollbar-color: rgba(46, 90, 68, 0.25) transparent;
}

.detail-scroll::-webkit-scrollbar-track {
  background: transparent;
}

.detail-scroll::-webkit-scrollbar-thumb {
  background: rgba(46, 90, 68, 0.24);
}

.detail-scroll::-webkit-scrollbar-thumb:hover {
  background: rgba(46, 90, 68, 0.4);
}

.detail-loading {
  padding: 36px 0;
  font-size: 12.5px;
  color: var(--chatsr-faint);
}

.detail-body {
  gap: 16px;
}

.detail-row {
  gap: 9px;
  font-size: 13px;
}

.detail-label {
  margin-bottom: 5px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.06em;
  color: var(--chatsr-muted);
  text-transform: uppercase;
}

.detail-value {
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.detail-meta {
  font-size: 12.5px;
  color: var(--chatsr-faint);
}

.detail-form {
  gap: 9px;
  padding: 12px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-sunken);
}

.detail-abstract p {
  font-size: 13px;
  line-height: 1.85;
  color: var(--chatsr-text-secondary);
}

.detail-sections ul {
  gap: 0;
}

.detail-sections li {
  padding: 7px 2px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  border-radius: 0;
  background: transparent;
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.detail-sections li:last-child {
  border-bottom: 0;
}

.section-meta {
  gap: 8px;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-faint);
}

.section-pages {
  color: var(--chatsr-citation);
}

.detail-footer {
  gap: 12px;
  padding-top: 2px;
}

.delete-file {
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.footer-actions {
  gap: 6px;
}

@media (max-width: 1180px) {
  .kb-layout.with-detail {
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
  }

  .kb-detail {
    position: static;
    scroll-margin-top: 16px;
  }

  .detail-card {
    height: calc(100vh - 136px);
  }
}

@media (max-width: 1100px) {
  .metric-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }

  .metric-cell:nth-child(4) {
    border-left: 0;
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-cell:nth-child(5),
  .metric-cell:nth-child(6) {
    border-top: 1px solid var(--chatsr-line-soft);
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
  }

  .head-buttons {
    width: 100%;
  }

  .metric-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .metric-cell {
    padding: 13px 14px;
  }

  .metric-cell:nth-child(3),
  .metric-cell:nth-child(5) {
    border-left: 0;
  }

  .metric-cell:nth-child(n + 3) {
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-value {
    font-size: 27px;
  }

  .metric-value--small {
    font-size: 21px;
  }

  .filters {
    gap: 7px;
  }

  .filter-keyword {
    min-width: 100%;
  }

  .filter-actions {
    margin-left: 0;
  }

  .detail-card {
    height: calc(100vh - 128px);
  }

  .detail-footer {
    align-items: flex-start;
    flex-direction: column;
  }
}
/* ── Library workspace layout ───────────────────────────────────────────── */
.page-heading {
  flex: 1 1 auto;
  min-width: 0;
}

.head-buttons {
  display: flex;
  flex: none;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.head-btn :deep(.n-button__content) {
  gap: 6px;
}

.ingest-card {
  margin-bottom: 16px;
  overflow: hidden;
}

.ingest-card :deep(.n-card__content) {
  padding: 0;
}

.ingest-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(300px, 0.9fr);
  gap: 18px;
  align-items: center;
  padding: 18px 20px;
}

.ingest-copy {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  min-width: 0;
}

.ingest-icon {
  display: grid;
  place-items: center;
  flex: 0 0 42px;
  width: 42px;
  height: 42px;
  border: 1px solid var(--chatsr-line);
  border-radius: 10px;
  background: var(--chatsr-surface-sunken);
  color: var(--chatsr-text);
}

.ingest-text {
  min-width: 0;
}

.ingest-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.ingest-title {
  font-family: var(--chatsr-font-display);
  font-size: 17px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.ingest-state {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12.5px;
  color: var(--chatsr-citation);
}

.ingest-state::before {
  content: "";
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
}

.ingest-desc {
  max-width: 560px;
  margin: 5px 0 10px;
  font-size: 13px;
  line-height: 1.7;
  color: var(--chatsr-muted);
}

.ingest-formats {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.ingest-formats span {
  padding: 2px 6px;
  border: 1px solid var(--chatsr-line);
  border-radius: 4px;
  background: var(--chatsr-surface);
  font-size: 11.5px;
  line-height: 1.4;
  letter-spacing: 0.03em;
  color: var(--chatsr-muted);
}

.ingest-upload {
  min-width: 0;
}

.ingest-upload :deep(.n-upload) {
  width: 100%;
}

.ingest-upload :deep(.n-upload-trigger) {
  width: 100%;
}

.ingest-upload :deep(.n-upload-dragger) {
  width: 100%;
  padding: 0;
  overflow: hidden;
  border: 1px dashed var(--chatsr-line-strong);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-sunken);
  transition:
    border-color 0.16s ease,
    background 0.16s ease;
}

.ingest-upload :deep(.n-upload-dragger:hover),
.ingest-upload :deep(.n-upload-dragger:focus),
.ingest-upload :deep(.n-upload-dragger:focus-within) {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-surface);
}

.ingest-drop {
  display: flex;
  align-items: center;
  gap: 12px;
  min-height: 76px;
  padding: 14px 16px;
  text-align: left;
}

.ingest-drop-icon {
  display: grid;
  place-items: center;
  flex: 0 0 34px;
  width: 34px;
  height: 34px;
  border: 1px solid var(--chatsr-line);
  border-radius: 9px;
  background: var(--chatsr-surface);
  color: var(--chatsr-text-secondary);
}

.ingest-drop-copy {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
}

.ingest-drop-title {
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-text);
}

.ingest-drop-title strong {
  color: var(--chatsr-accent);
  font-weight: 600;
}

.ingest-drop-hint {
  overflow: hidden;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--chatsr-faint);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.ingest-upload :deep(.n-upload-file-list) {
  margin: 10px 0 0;
  padding: 0;
}

.ingest-upload :deep(.n-upload-file) {
  border: 1px solid var(--chatsr-line);
  border-radius: 8px;
  background: var(--chatsr-surface);
}

.metric-ledger {
  margin-bottom: 16px;
  overflow: hidden;
}

.metric-ledger :deep(.n-card__content) {
  padding: 0;
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
}

.metric-cell {
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding: 15px 17px 14px;
  border-left: 1px solid var(--chatsr-line-soft);
}

.metric-cell:first-child {
  border-left: 0;
}

.metric-label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--chatsr-muted);
  text-transform: none;
  white-space: nowrap;
}

.metric-label .ow-icon {
  color: var(--chatsr-faint);
}

.metric-value {
  margin-top: 7px;
  font-family: var(--chatsr-font-display);
  font-size: 28px;
  font-weight: 600;
  line-height: 1.1;
  letter-spacing: -0.01em;
  color: var(--chatsr-text);
  font-variant-numeric: tabular-nums;
}

.metric-value--small {
  font-size: 22px;
}

.metric-sub {
  margin: 3px 0 0;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--chatsr-faint);
}

.table-card {
  margin-bottom: 0;
}

.table-card :deep(.n-card__content) {
  padding-top: 14px;
}

.table-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  min-width: 0;
}

.table-heading {
  display: flex;
  align-items: center;
  gap: 9px;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 16px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.table-count {
  padding: 1px 7px;
  border: 1px solid var(--chatsr-line);
  border-radius: 999px;
  background: var(--chatsr-surface-sunken);
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--chatsr-muted);
  font-variant-numeric: tabular-nums;
}

.table-hint {
  font-size: 12.5px;
  color: var(--chatsr-faint);
  text-align: right;
}

.filters {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0 0 0;
  padding: 0 0 13px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.filter-keyword {
  flex: 1 1 260px;
  min-width: 200px;
}

.filter-selects {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.filter-empty {
  display: inline-flex;
  align-items: center;
  width: 140px;
  height: 28px;
  padding: 0 10px;
  border: 1px dashed var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  color: var(--chatsr-faint);
  font-size: 12.5px;
  white-space: nowrap;
}

.favorite-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 28px;
  padding: 0 2px;
  font-size: 12.5px;
  color: var(--chatsr-muted);
  white-space: nowrap;
}

.filter-actions {
  display: flex;
  gap: 6px;
  margin-left: auto;
}

.table-empty {
  padding: 24px 0 18px;
}

.kb-table :deep(.n-data-table .n-data-table-th) {
  font-size: 12.5px;
  letter-spacing: 0.03em;
}

.kb-table :deep(.n-data-table .n-data-table-td) {
  padding-top: 8px;
  padding-bottom: 8px;
}

:deep(.cell-title) {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  min-width: 0;
}

:deep(.cell-title-row) {
  display: flex;
  align-items: center;
  gap: 7px;
  width: 100%;
  min-width: 0;
}

:deep(.title-text) {
  flex: 1 1 0;
  width: 0;
  min-width: 0;
  overflow: hidden;
  color: var(--chatsr-text);
  font-size: 13px;
  font-weight: 500;
  text-overflow: ellipsis;
  white-space: nowrap;
}

:deep(.cell-title-row > .n-tag) {
  flex: none;
}

:deep(.cell-sub) {
  width: 100%;
  overflow: hidden;
  color: var(--chatsr-faint);
  font-size: 12px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

:deep(.tag-cell) {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
}

.kb-detail {
  position: sticky;
  top: calc(var(--app-header-h) + 14px);
  scroll-margin-top: calc(var(--app-header-h) + 14px);
}

.detail-card {
  display: flex;
  flex-direction: column;
  height: calc(100vh - var(--app-header-h) - 32px);
  border-radius: var(--chatsr-r-card);
}

:deep(.detail-card > .n-card-content) {
  display: flex;
  flex: 1;
  min-height: 0;
  overflow: hidden;
}

.detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.detail-heading {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.detail-kicker {
  font-family: var(--chatsr-font-body);
  font-size: 11.5px;
  letter-spacing: 0.06em;
  color: var(--chatsr-faint);
  text-transform: none;
}

.detail-title {
  overflow: hidden;
  font-family: var(--chatsr-font-display);
  font-size: 16px;
  font-weight: 600;
  color: var(--chatsr-text);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.detail-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding-right: 8px;
  scrollbar-color: rgba(17, 24, 39, 0.18) transparent;
  scrollbar-width: thin;
}

.detail-scroll::-webkit-scrollbar-track {
  background: transparent;
}

.detail-scroll::-webkit-scrollbar-thumb {
  background: rgba(17, 24, 39, 0.16);
  border-radius: 8px;
}

.detail-scroll::-webkit-scrollbar-thumb:hover {
  background: rgba(17, 24, 39, 0.28);
}

.detail-loading {
  padding: 36px 0;
  font-size: 12.5px;
  color: var(--chatsr-faint);
  text-align: center;
}

.detail-body {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.detail-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 9px;
  font-size: 13px;
}

.detail-label {
  display: block;
  margin-bottom: 5px;
  font-family: var(--chatsr-font-body);
  font-size: 12px;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--chatsr-muted);
  text-transform: none;
}

.detail-value {
  overflow: hidden;
  font-size: 13px;
  color: var(--chatsr-text-secondary);
  text-overflow: ellipsis;
}

.detail-meta {
  font-size: 12.5px;
  color: var(--chatsr-faint);
}

.detail-form {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding: 12px;
  border: 1px solid var(--chatsr-line);
  border-radius: var(--chatsr-r-control);
  background: var(--chatsr-surface-sunken);
}

.form-grid {
  display: grid;
  grid-template-columns: 2fr 1fr;
  gap: 10px;
}

.favorite-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.favorite-row .detail-label {
  margin-bottom: 0;
}

.detail-abstract p {
  margin: 0;
  font-size: 13px;
  line-height: 1.85;
  color: var(--chatsr-text-secondary);
  white-space: pre-wrap;
}

.detail-sections ul {
  display: flex;
  flex-direction: column;
  gap: 0;
  margin: 0;
  padding: 0;
  list-style: none;
}

.detail-sections li {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 7px 2px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.detail-sections li:last-child {
  border-bottom: 0;
}

.section-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.section-meta {
  display: inline-flex;
  align-items: center;
  flex: none;
  gap: 8px;
  font-size: 11.5px;
  color: var(--chatsr-faint);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.section-pages {
  color: var(--chatsr-citation);
}

.detail-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-top: 2px;
}

.delete-file {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.footer-actions {
  display: flex;
  gap: 6px;
}

@media (max-width: 1120px) {
  .filter-keyword {
    flex-basis: 100%;
  }

  .table-hint {
    display: none;
  }
}

@media (max-width: 1180px) {
  .kb-layout.with-detail {
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
  }

  .kb-detail {
    position: static;
    scroll-margin-top: 16px;
  }

  .detail-card {
    height: auto;
    max-height: calc(100vh - var(--app-header-h) - 24px);
  }
}

@media (max-width: 1100px) {
  .metric-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }

  .metric-cell:nth-child(4) {
    border-left: 0;
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-cell:nth-child(5),
  .metric-cell:nth-child(6) {
    border-top: 1px solid var(--chatsr-line-soft);
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
  }

  .head-buttons {
    width: 100%;
  }

  .ingest-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
    padding: 15px 14px 16px;
  }

  .ingest-copy {
    gap: 11px;
  }

  .ingest-icon {
    flex-basis: 36px;
    width: 36px;
    height: 36px;
  }

  .ingest-title {
    font-size: 15px;
  }

  .ingest-desc {
    font-size: 12.5px;
  }

  .ingest-drop {
    min-height: 68px;
    padding: 12px 13px;
  }

  .ingest-drop-hint {
    white-space: normal;
  }

  .metric-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .metric-cell {
    padding: 13px 14px;
  }

  .metric-cell:nth-child(3),
  .metric-cell:nth-child(5) {
    border-left: 0;
  }

  .metric-cell:nth-child(n + 3) {
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-value {
    font-size: 25px;
  }

  .metric-value--small {
    font-size: 20px;
  }

  .filter-keyword {
    flex-basis: 100%;
    min-width: 0;
  }

  .filter-actions {
    width: 100%;
    margin-left: 0;
    justify-content: flex-end;
  }

  .detail-card {
    max-height: none;
  }

  .detail-footer {
    align-items: flex-start;
    flex-direction: column;
  }
}

</style>
