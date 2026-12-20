<script setup lang="ts">
import {
  NButton,
  NCard,
  NCheckbox,
  NCheckboxGroup,
  NDataTable,
  NDropdown,
  NEllipsis,
  NEmpty,
  NInput,
  NInputNumber,
  NModal,
  NProgress,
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
  GlobeAltIcon,
  MagnifyingGlassIcon,
  RectangleStackIcon,
  ServerStackIcon,
  TableCellsIcon,
  TrashIcon,
  WrenchScrewdriverIcon,
} from "@heroicons/vue/24/outline";

import { fetchUploadJob, uploadFilesAsync, type AsyncUploadJob } from "../api/corpus";
import {
  batchDeleteDocuments,
  dedupeEnrich,
  deleteDocument,
  exportKb,
  fetchBibtex,
  fetchDocument,
  fetchDocuments,
  fetchIndexReport,
  fetchOverview,
  importOnlinePaper,
  indexPending,
  repairIndex,
  searchOnlinePapers,
} from "../api/kb";
import type { KbDocument, OnlinePaperItem } from "../api/kb";
import InfoTip from "../components/InfoTip.vue";
import KbDeleteModal from "../components/kb/KbDeleteModal.vue";
import KbDetailPanel from "../components/kb/KbDetailPanel.vue";
import PageHeader from "../components/PageHeader.vue";
import { copyToClipboard, downloadTextFile } from "../lib/clipboard";
import { refreshStatus } from "../bootstrap";
import { formatBytes, formatTime, isAdmin } from "../state";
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
  { label: "导出 BibTeX (.bib)", key: "bibtex" },
];

const query = reactive({
  keyword: "",
  tag: null as string | null,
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
  { label: "标题升序", value: "title" },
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
const detailPanelComp = ref<InstanceType<typeof KbDetailPanel> | null>(null);
const mainPanel = ref<HTMLElement | null>(null);
const detailCardHeight = ref("");
let mainObserver: ResizeObserver | null = null;

function syncDetailCardHeight() {
  const main = mainPanel.value;
  const detailEl = detailPanelComp.value?.rootEl ?? null;
  if (!main || !detailEl) {
    detailCardHeight.value = "";
    return;
  }
  // 仅在两栏并排时对齐；窄屏堆叠时保持原有视口高度
  if (detailEl.offsetLeft <= main.offsetLeft) {
    detailCardHeight.value = "";
    return;
  }
  const mainBottom = main.offsetTop + main.offsetHeight;
  const viewportCap = window.innerHeight - detailEl.getBoundingClientRect().top - 20;
  const height = Math.round(Math.min(mainBottom - detailEl.offsetTop, viewportCap));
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
    width: 112,
    fixed: "right" as const,
    render: (row) =>
      h("div", { class: "row-actions" }, [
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
        ...(isAdmin()
          ? [
              h(
                NButton,
                {
                  size: "tiny",
                  quaternary: true,
                  type: "error",
                  onClick: (event: MouseEvent) => {
                    event.stopPropagation();
                    openDeleteModal([row]);
                  },
                },
                { default: () => "删除" },
              ),
            ]
          : []),
      ]),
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
  return [
    { type: "selection", width: 40 },
    ...keys.map((key) =>
      key === "title"
        ? { ...columnMap[key], width: titleWidth, minWidth: titleWidth, maxWidth: titleWidth }
        : columnMap[key],
    ),
  ];
});

const selectedDocIds = ref<string[]>([]);
const selectedDocs = computed(() => {
  const idSet = new Set(selectedDocIds.value);
  return items.value.filter((item) => idSet.has(item.doc_id));
});

const deleteModalVisible = ref(false);
const deleteTargets = ref<KbDocument[]>([]);
const deleteSubmitting = ref(false);

const onlineModalOpen = ref(false);
const onlineQuery = ref("");
const onlineSources = ref<string[]>(["arxiv", "openalex", "crossref"]);
const onlineYearFrom = ref<number | null>(null);
const onlineSearching = ref(false);
const onlineResults = ref<OnlinePaperItem[]>([]);
const onlineUsedSources = ref<string[]>([]);
const onlineImportingId = ref("");

async function runOnlineSearch() {
  const q = onlineQuery.value.trim();
  if (!q) {
    messageApi.warning("请输入文献检索关键词");
    return;
  }
  onlineSearching.value = true;
  try {
    const res = await searchOnlinePapers({
      q,
      sources: onlineSources.value,
      limit: 10,
      yearFrom: onlineYearFrom.value,
    });
    onlineResults.value = res.items || [];
    onlineUsedSources.value = res.sources_used || [];
    if (!onlineResults.value.length) {
      messageApi.info("未检索到匹配的公开学术文献");
    }
  } catch (error) {
    messageApi.error((error as Error)?.message || "联网检索失败");
  } finally {
    onlineSearching.value = false;
  }
}

async function handleImportOnlinePaper(item: OnlinePaperItem) {
  if (!item.pdf_url) return;
  onlineImportingId.value = item.id;
  try {
    const res = await importOnlinePaper({
      pdf_url: item.pdf_url,
      title: item.title,
    });
    messageApi.success(`已加入后台入库队列：${res.filename}`);
    if (res.job_id) {
      let latest: AsyncUploadJob | null = null;
      for (let i = 0; i < 60; i += 1) {
        await new Promise((r) => setTimeout(r, 1000));
        latest = await fetchUploadJob(res.job_id);
        if (latest.status !== "running") break;
      }
      await refreshAll();
      if (latest?.status === "done") {
        messageApi.success(`已入库并完成索引：${res.filename}`);
      } else if (latest?.status === "error") {
        messageApi.error(latest.error || "入库建索引失败");
      }
    }
  } catch (error) {
    messageApi.error((error as Error)?.message || "下载入库失败");
  } finally {
    onlineImportingId.value = "";
  }
}

function openDeleteModal(targets: KbDocument[]) {
  if (!targets.length) return;
  deleteTargets.value = targets;
  deleteModalVisible.value = true;
}

async function submitDeleteModal(withLocal: boolean) {
  if (!deleteTargets.value.length || deleteSubmitting.value) return;
  deleteSubmitting.value = true;
  const targets = [...deleteTargets.value];
  try {
    if (targets.length === 1) {
      const target = targets[0];
      const res = await deleteDocument(target.doc_id, withLocal);
      messageApi.success(res.deleted_file ? "已删除文献索引与本地源文件" : "已删除文献索引");
      if (detail.value?.doc_id === target.doc_id) closeDetail();
    } else {
      const ids = targets.map((item) => item.doc_id);
      const res = await batchDeleteDocuments(ids, withLocal);
      const filePart = res.deleted_file_count ? `（含 ${res.deleted_file_count} 个本地源文件）` : "";
      if (res.failed?.length) {
        messageApi.warning(`已删除 ${res.deleted_count} 篇${filePart}，${res.failed.length} 篇失败`);
      } else {
        messageApi.success(`已删除 ${res.deleted_count} 篇文献${filePart}`);
      }
      if (detail.value && res.deleted_ids.includes(detail.value.doc_id)) closeDetail();
    }
    selectedDocIds.value = selectedDocIds.value.filter(
      (id) => !targets.some((item) => item.doc_id === id),
    );
    deleteModalVisible.value = false;
    await Promise.all([refreshAll(), refreshStatus()]);
  } catch (error) {
    messageApi.error((error as Error)?.message || "删除失败");
  } finally {
    deleteSubmitting.value = false;
  }
}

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
    const data = await fetchDocuments({ ...query, tag: query.tag ?? "" });
    items.value = data.items;
    total.value = data.total;
    const validIds = new Set(data.items.map((item) => item.doc_id));
    selectedDocIds.value = selectedDocIds.value.filter((id) => validIds.has(id));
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
  query.tag = null;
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
    detail.value = await fetchDocument(docId);
    detailLoading.value = false;
    // 等详情内容渲染完再滚动，避免内容撑高打断平滑滚动导致停在中途
    if (window.innerWidth <= 1180) {
      await nextTick();
      detailPanelComp.value?.rootEl?.scrollIntoView({ block: "start" });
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

async function onDetailSaved() {
  await Promise.all([loadDocuments(), loadOverview()]);
}

async function onDetailDeleted() {
  closeDetail();
  await Promise.all([refreshAll(), refreshStatus()]);
}

async function onDetailReindexed(nextId: string) {
  await refreshAll();
  await openDetail(nextId);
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
    const report = result.report ?? (await fetchIndexReport());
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

async function doExportBibtex() {
  try {
    const res = await fetchBibtex();
    if (!res.bibtex) {
      messageApi.warning("知识库暂无可导出的文献");
      return;
    }
    downloadTextFile("chatsr-literature.bib", res.bibtex, "application/x-bibtex;charset=utf-8");
    const copied = await copyToClipboard(res.bibtex);
    messageApi.success(
      copied ? `已导出并复制 ${res.count} 篇文献的 BibTeX` : `已导出 ${res.count} 篇文献的 BibTeX`,
    );
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出 BibTeX 失败");
  }
}

function onExportSelect(key: string | number) {
  if (key === "csv" || key === "json") void doExport(key);
  else if (key === "bibtex") void doExportBibtex();
}

const uploadJob = ref<AsyncUploadJob | null>(null);
const uploadProgress = computed(() => {
  const job = uploadJob.value;
  if (!job || !job.total) return 0;
  return Math.min(100, Math.round((job.processed / job.total) * 100));
});

async function handleUpload(options: UploadCustomRequestOptions) {
  const files = Array.isArray(options.file.file) ? options.file.file : [options.file.file];
  uploadCount.value += 1;
  try {
    const start = await uploadFilesAsync(files as File[]);
    let latest: AsyncUploadJob | null = null;
    while (true) {
      latest = await fetchUploadJob(start.job_id);
      uploadJob.value = latest;
      if (latest.status !== "running") break;
      await new Promise((resolve) => setTimeout(resolve, 900));
    }
    if (latest.status === "error") {
      throw new Error(latest.error || "上传解析失败");
    }
    options.onFinish();
    const failPart = latest.failed.length ? `，${latest.failed.length} 个失败` : "";
    const skipPart = latest.skipped ? `，跳过 ${latest.skipped} 个` : "";
    messageApi.success(`上传完成：新增 ${latest.added} 篇${skipPart}${failPart}`);
    query.page = 1;
    await Promise.all([refreshAll(), refreshStatus()]);
  } catch (error) {
    options.onError();
    messageApi.error((error as Error)?.message || "上传失败");
  } finally {
    uploadCount.value = Math.max(0, uploadCount.value - 1);
    if (uploadCount.value === 0) uploadJob.value = null;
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
    mainObserver = new ResizeObserver(() => {
      window.requestAnimationFrame(syncDetailCardHeight);
    });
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
    <PageHeader
      :icon="BookOpenIcon"
      kicker="LIBRARY · 本地文献库"
      title="文献库"
      tip="集中管理文献上传、索引与元数据。检索链路仅使用「已索引」文献，上传后将自动解析、切分并建立索引。"
    >
      <template #actions>
        <NButton class="head-btn" size="small" secondary :loading="loading" @click="refreshAll">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新
        </NButton>
        <NButton class="head-btn" size="small" type="primary" secondary @click="onlineModalOpen = true">
          <template #icon><GlobeAltIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          联网检索
        </NButton>
        <NButton class="head-btn" size="small" secondary @click="batchIndex">
          <template #icon><CircleStackIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          补齐索引
        </NButton>
        <NButton
          v-if="isAdmin()"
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
          v-if="isAdmin()"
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
      </template>
    </PageHeader>

    <NCard size="small" class="ingest-card">
      <div class="ingest-grid">
        <div class="ingest-copy">
          <span class="ingest-icon" aria-hidden="true">
            <CloudArrowUpIcon class="ow-icon ow-icon-lg" />
          </span>
          <div class="ingest-text">
            <div class="ingest-title-row">
              <span class="ingest-title">导入文献</span>
              <InfoTip text="把新论文加入本地语料库，后台自动解析、切分并建立索引，完成后可直接在问答页引用。" />
              <span v-if="uploadCount" class="ingest-state">
                <template v-if="uploadJob && uploadJob.total">
                  正在解析 {{ uploadJob.processed }}/{{ uploadJob.total }}
                  <template v-if="uploadJob.current_file"> · {{ uploadJob.current_file }}</template>
                </template>
                <template v-else>正在解析并建立索引…</template>
              </span>
            </div>
            <NProgress
              v-if="uploadJob && uploadJob.status === 'running'"
              type="line"
              :percentage="uploadProgress"
              :show-indicator="false"
              :height="5"
              style="margin-top: 6px; max-width: 260px"
            />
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
                  <span class="ingest-drop-hint">PDF / DOCX · 支持多选与文件夹拖入</span>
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
                <InfoTip text="点击任意行查看元数据、章节结构与重建索引" />
              </div>
              <div v-if="selectedDocIds.length && isAdmin()" class="batch-bar">
                <span class="batch-count">已选 {{ selectedDocIds.length }} 篇</span>
                <NButton
                  size="tiny"
                  type="error"
                  secondary
                  @click="openDeleteModal(selectedDocs)"
                >
                  <template #icon><TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
                  删除所选
                </NButton>
                <NButton size="tiny" quaternary @click="selectedDocIds = []">取消</NButton>
              </div>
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
            v-model:checked-row-keys="selectedDocIds"
            :row-key="(row: KbDocument) => row.doc_id"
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

      <KbDetailPanel
        v-if="detailVisible"
        ref="detailPanelComp"
        :detail="detail"
        :loading="detailLoading"
        :height="detailCardHeight"
        @close="closeDetail"
        @saved="onDetailSaved"
        @deleted="onDetailDeleted"
        @reindexed="onDetailReindexed"
      />
    </div>

    <KbDeleteModal
      v-model:show="deleteModalVisible"
      :targets="deleteTargets"
      :submitting="deleteSubmitting"
      @confirm="submitDeleteModal"
    />

    <NModal
      v-model:show="onlineModalOpen"
      preset="card"
      title="联网检索公开学术文献（arXiv / OpenAlex / Crossref）"
      style="width: min(860px, 94vw)"
    >
      <div class="online-search-bar">
        <NInput
          v-model:value="onlineQuery"
          placeholder="输入论文标题、作者或研究关键词（支持中英文）"
          clearable
          @keydown.enter.prevent="runOnlineSearch"
        />
        <NInputNumber
          v-model:value="onlineYearFrom"
          :min="1990"
          :max="2030"
          placeholder="起始年份"
          clearable
          style="width: 120px"
        />
        <NButton type="primary" :loading="onlineSearching" @click="runOnlineSearch">
          检索
        </NButton>
      </div>
      <div class="online-source-row">
        <NCheckboxGroup v-model:value="onlineSources">
          <NCheckbox value="arxiv" label="arXiv" />
          <NCheckbox value="openalex" label="OpenAlex" />
          <NCheckbox value="crossref" label="Crossref" />
        </NCheckboxGroup>
        <span v-if="onlineUsedSources.length" class="online-source-hint">
          本次响应源：{{ onlineUsedSources.join(" / ") }}
        </span>
      </div>
      <div class="online-results-list">
        <NEmpty
          v-if="!onlineSearching && onlineResults.length === 0"
          description="输入关键词后点击检索，支持将开放 PDF 一键下载并入库建索引"
        />
        <div v-for="item in onlineResults" :key="item.id" class="online-result-card">
          <div class="online-result-head">
            <a
              v-if="item.url"
              :href="item.url"
              target="_blank"
              rel="noopener noreferrer"
              class="online-result-title"
            >
              {{ item.title }}
            </a>
            <span v-else class="online-result-title">{{ item.title }}</span>
            <div class="online-result-actions">
              <NTag size="small" round>{{ item.source }}</NTag>
              <NButton
                v-if="item.pdf_url"
                size="tiny"
                type="primary"
                secondary
                :loading="onlineImportingId === item.id"
                :disabled="Boolean(onlineImportingId) && onlineImportingId !== item.id"
                @click="handleImportOnlinePaper(item)"
              >
                下载入库
              </NButton>
            </div>
          </div>
          <div class="online-result-meta">
            <span v-if="item.authors">{{ item.authors }}</span>
            <span v-if="item.year">· {{ item.year }}</span>
            <span v-if="item.venue">· {{ item.venue }}</span>
            <span v-if="item.citation_count !== null">· 被引 {{ item.citation_count }}</span>
          </div>
          <p v-if="item.abstract" class="online-result-abs">{{ item.abstract }}</p>
        </div>
      </div>
    </NModal>
  </div>
</template>

<style scoped>
.row-actions {
  display: inline-flex;
  align-items: center;
  gap: 2px;
}

.batch-bar {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.batch-count {
  font-size: 12.5px;
  color: var(--chatsr-text-secondary);
}

.head-buttons {
  display: flex;
  flex: none;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.kb-layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  align-items: start;
  gap: 18px;
}

.kb-layout.with-detail {
  gap: 18px;
  grid-template-columns: minmax(0, 1fr) clamp(430px, 33vw, 590px);
}

.kb-main {
  min-width: 0;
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

:deep(.cell-title) {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  min-width: 0;
}

:deep(.title-text) {
  flex: 1 1 0;
  width: 0;
  min-width: 0;
  overflow: hidden;
  color: var(--chatsr-text);
  font-size: 14.5px;
  font-weight: 500;
  text-overflow: ellipsis;
  white-space: nowrap;
}

:deep(.tag-cell) {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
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
  padding: 20px 22px 18px;
  border-left: 1px solid var(--chatsr-line-soft);
}

.metric-cell:first-child {
  border-left: 0;
}

.metric-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--chatsr-font-body);
  font-size: 13.5px;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--chatsr-muted);
  text-transform: none;
  white-space: nowrap;
}

.metric-value {
  margin-top: 10px;
  font-family: var(--chatsr-font-display);
  font-size: 32px;
  font-weight: 600;
  line-height: 1.1;
  letter-spacing: -0.01em;
  color: var(--chatsr-text);
  font-variant-numeric: tabular-nums;
}

.metric-value--small {
  font-size: 25px;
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

.kb-table :deep(.n-data-table .n-data-table-th) {
  font-size: 13.5px;
  padding-top: 12px;
  padding-bottom: 12px;
  letter-spacing: 0.02em;
}

.kb-table :deep(.n-data-table .n-data-table-td) {
  padding-top: 12px;
  padding-bottom: 12px;
  font-size: 14px;
}

.kb-table :deep(.n-data-table-th--fixed-right),
.kb-table :deep(.n-data-table-td--fixed-right) {
  border-left: 1px solid var(--chatsr-line-soft);
  box-shadow: -6px 0 12px -8px rgba(15, 23, 42, 0.14);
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

.detail-sections li:last-child {
  border-bottom: 0;
}

.page-heading {
  flex: 1 1 auto;
  min-width: 0;
}

.head-btn :deep(.n-button__content) {
  gap: 6px;
}

.ingest-card {
  margin-bottom: 18px;
  overflow: hidden;
  background: var(--chatsr-surface-subtle) !important;
}

.ingest-card :deep(.n-card__content) {
  padding: 0;
}

.ingest-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(300px, 0.9fr);
  gap: 20px;
  align-items: center;
  padding: 20px 24px;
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
  flex: 0 0 44px;
  width: 44px;
  height: 44px;
  border: 0;
  border-radius: 14px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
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
  padding: 3px 10px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-surface-hover);
  font-size: 11.5px;
  font-weight: 500;
  line-height: 1.4;
  letter-spacing: 0.03em;
  color: var(--chatsr-text-secondary);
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
  border: 1.5px dashed #a8c7fa;
  border-radius: 18px;
  background: #ffffff;
  transition: border-color 0.16s ease, background 0.16s ease;
}

.ingest-upload :deep(.n-upload-dragger:hover) {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent-wash);
}

.ingest-upload :deep(.n-upload-dragger:focus) {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-surface);
}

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

.metric-label .ow-icon {
  color: var(--chatsr-faint);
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
  font-size: 18px;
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

.filter-selects {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.table-empty {
  padding: 24px 0 18px;
}

:deep(.cell-title-row) {
  display: flex;
  align-items: center;
  gap: 7px;
  width: 100%;
  min-width: 0;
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
    max-height: calc(100dvh - 40px);
  }
}

@media (max-width: 1100px) {
  .metric-cell:nth-child(4) {
    border-left: 0;
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-cell:nth-child(5) {
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-cell:nth-child(6) {
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .metric-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
  }

  .head-buttons {
    width: 100%;
  }

  .metric-cell:nth-child(3) {
    border-left: 0;
  }

  .metric-cell:nth-child(5) {
    border-left: 0;
  }

  .metric-cell:nth-child(n + 3) {
    border-top: 1px solid var(--chatsr-line-soft);
  }

  .detail-footer {
    align-items: flex-start;
    flex-direction: column;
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
}

.online-search-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}

.online-source-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
}

.online-source-hint {
  font-size: 12px;
  color: var(--chatsr-muted);
}

.online-results-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-height: 58vh;
  overflow-y: auto;
  padding-right: 4px;
}

.online-result-card {
  padding: 12px 14px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 10px;
  background: var(--chatsr-surface-muted);
}

.online-result-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
}

.online-result-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--chatsr-text);
  text-decoration: none;
}

.online-result-title:hover {
  color: var(--chatsr-accent);
  text-decoration: underline;
}

.online-result-actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex: none;
}

.online-result-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 4px;
  font-size: 12px;
  color: var(--chatsr-muted);
}

.online-result-abs {
  margin: 8px 0 0;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--chatsr-text-secondary);
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
</style>
