<script setup lang="ts">
import {
  NButton,
  NCard,
  NCheckbox,
  NDataTable,
  NEmpty,
  NInput,
  NInputNumber,
  NSlider,
  NSwitch,
  NTag,
  useMessage,
} from "naive-ui";
import type { DataTableColumns } from "naive-ui";
import { computed, h, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowLeftIcon,
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  ChatBubbleLeftRightIcon,
  DocumentTextIcon,
  FunnelIcon,
  MagnifyingGlassIcon,
} from "@heroicons/vue/24/outline";

import { fetchCorpusFiles } from "../api/corpus";
import { fetchDocuments } from "../api/kb";
import { loadSession, saveSessionScope, createSession } from "../api/sessions";
import { fetchMcpInfo, type McpServerInfo } from "../api/system";
import InfoTip from "../components/InfoTip.vue";
import PageHeader from "../components/PageHeader.vue";
import { copyToClipboard } from "../lib/clipboard";
import { loadGenerationLimits, refreshSessions } from "../bootstrap";
import { navigate, persistSettings, resetScopeToDefault, scopeTags, ui } from "../state";
import type { SessionScopeMemory } from "../types";

const messageApi = useMessage();
const mcpInfo = ref<McpServerInfo | null>(null);
async function copyMcpConfig(mode: "http" | "stdio") {
  const endpoint = mcpInfo.value?.endpoint || "http://127.0.0.1:8000/mcp";
  const cfg =
    mode === "http"
      ? { mcpServers: { chatsr: { type: "http", url: endpoint } } }
      : {
          mcpServers: {
            chatsr: {
              command: "python",
              args: ["scripts/chatsr_mcp_stdio.py"],
              env: { CHATSR_MCP_URL: endpoint },
            },
          },
        };
  const ok = await copyToClipboard(JSON.stringify(cfg, null, 2));
  if (ok) messageApi.success(mode === "http" ? "已复制 Streamable HTTP MCP 配置" : "已复制 Stdio 桥接 MCP 配置");
  else messageApi.error("复制失败");
}
const keyword = ref("");
const docLoading = ref(false);
const docMeta = ref<
  Record<string, { title: string; year: number | null; tags: string[]; favorite: boolean }>
>({});

function metaOf(name: string) {
  return docMeta.value[name.trim().toLowerCase()] ?? null;
}

const filteredDocs = computed(() => {
  const key = keyword.value.trim().toLowerCase();
  const files = [...ui.docs].sort((a, b) => b.updated_at - a.updated_at);
  if (!key) return files;
  return files.filter((file) => {
    const title = (metaOf(file.name)?.title ?? "").toLowerCase();
    return file.name.toLowerCase().includes(key) || title.includes(key);
  });
});

const docRows = computed(() =>
  filteredDocs.value.map((file) => ({
    ...file,
    title: metaOf(file.name)?.title || file.name.replace(/\.(pdf|docx|doc|md|txt|html)$/i, ""),
    year: metaOf(file.name)?.year ?? null,
    tags: metaOf(file.name)?.tags ?? [],
    favorite: metaOf(file.name)?.favorite ?? false,
  })),
);

type DocRow = (typeof docRows.value)[number];

const docColumns = computed<DataTableColumns<DocRow>>(() => [
  {
    title: "",
    key: "selected",
    width: 44,
    render: (row) =>
      h(NCheckbox, {
        checked: isSelected(row.path),
        "onUpdate:checked": (checked: boolean) => toggleDoc(row.path, checked),
        onClick: (event: MouseEvent) => event.stopPropagation(),
      }),
  },
  {
    title: "文献",
    key: "title",
    minWidth: 280,
    render: (row) =>
      h("div", { class: "doc-cell" }, [
        h("span", { class: "doc-title" }, row.title),
        h("span", { class: "doc-file" }, row.name),
      ]),
  },
  {
    title: "年份",
    key: "year",
    width: 64,
    render: (row) => row.year ?? "—",
  },
  {
    title: "标签",
    key: "tags",
    minWidth: 120,
    render: (row) =>
      row.tags.length
        ? h(
            "div",
            { class: "tag-cell" },
            row.tags
              .slice(0, 3)
              .map((tag) =>
                h(NTag, { size: "tiny", bordered: false, type: "info" }, { default: () => tag }),
              ),
          )
        : "—",
  },
]);

function onDocRowProps(row: DocRow) {
  return {
    class: isSelected(row.path) ? "doc-row-selected" : "",
    style: "cursor: pointer;",
    onClick: () => toggleDoc(row.path, !isSelected(row.path)),
  };
}

const allSelected = computed(
  () => ui.docs.length > 0 && ui.selectedPaths.length === ui.docs.length,
);

const selectionHint = computed(() => {
  if (allSelected.value) return "当前为全库检索";
  if (!ui.selectedPaths.length) return "未勾选文档 = 检索全部文献";
  return `仅检索勾选的 ${ui.selectedPaths.length} 篇`;
});

const docPage = ref(1);
const docPageSize = ref(10);
const docPagination = computed(() => ({
  page: docPage.value,
  pageSize: docPageSize.value,
  itemCount: docRows.value.length,
  showSizePicker: true,
  pageSizes: [10, 20, 50],
}));

function onDocPageChange(page: number) {
  docPage.value = page;
}

function onDocPageSizeChange(size: number) {
  docPage.value = 1;
  docPageSize.value = size;
}

watch(docRows, () => {
  const maxPage = Math.max(1, Math.ceil(docRows.value.length / docPageSize.value));
  if (docPage.value > maxPage) docPage.value = maxPage;
});

watch(keyword, () => {
  docPage.value = 1;
});

const limits = computed(() => ui.limits);
const editingSessionId = computed(() => ui.settingsSessionId || ui.currentSessionId);
const editingTitle = computed(
  () => ui.sessions.find((item) => item.id === editingSessionId.value)?.title || "当前会话",
);
/** 会话标识：标题易重复，附上短 ID 便于确认改的是哪一条会话 */
const editingSessionShortId = computed(() => editingSessionId.value.slice(0, 8));
const hydrated = ref(false);
let scopeDirty = false;
let saveTimer: ReturnType<typeof setTimeout> | undefined;

function applyScope(scope: SessionScopeMemory | undefined) {
  if (!scope || !Object.keys(scope).length) {
    resetScopeToDefault();
    return;
  }
  ui.selectedPaths = [...(scope.selected_doc_paths ?? [])];
  ui.scopeTagsText = (scope.tags ?? []).join("，");
  ui.yearFrom = scope.year_from ?? null;
  ui.yearTo = scope.year_to ?? null;
  ui.favoriteOnly = Boolean(scope.favorite_only);
}

function currentScope(): SessionScopeMemory {
  return {
    selected_doc_paths: [...ui.selectedPaths],
    doc_titles: ui.selectedPaths.map((path) => path.split(/[\\/]/).pop() || path),
    tags: scopeTags(),
    year_from: ui.yearFrom,
    year_to: ui.yearTo,
    favorite_only: ui.favoriteOnly,
  };
}

async function saveScopeNow() {
  if (!editingSessionId.value) return;
  scopeDirty = false;
  try {
    await saveSessionScope(editingSessionId.value, currentScope());
  } catch {
    scopeDirty = true;
    messageApi.error("保存该会话的检索配置失败");
  }
}

function scheduleScopeSave() {
  if (!hydrated.value) return;
  scopeDirty = true;
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = undefined;
    void saveScopeNow();
  }, 500);
}

async function backToChat() {
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = undefined;
  }
  if (scopeDirty) {
    await saveScopeNow();
  }
  navigate("chat");
}

function goLibrary() {
  navigate("kb");
}

function isSelected(path: string) {
  return ui.selectedPaths.includes(path);
}

function toggleDoc(path: string, checked: boolean) {
  if (checked) {
    if (!ui.selectedPaths.includes(path)) ui.selectedPaths = [...ui.selectedPaths, path];
  } else {
    ui.selectedPaths = ui.selectedPaths.filter((item) => item !== path);
  }
}

function selectAll() {
  ui.selectedPaths = ui.docs.map((file) => file.path);
}

function clearSelection() {
  ui.selectedPaths = [];
}

function selectLatest() {
  const latest = [...ui.docs].sort((a, b) => b.updated_at - a.updated_at)[0];
  if (latest) ui.selectedPaths = [latest.path];
}

async function reloadDocs() {
  docLoading.value = true;
  try {
    const files = await fetchCorpusFiles();
    ui.docs = files;
    ui.status.corpusCount = files.length;
    await loadDocMeta();
    messageApi.success(`语料目录共 ${files.length} 篇文献`);
  } catch {
    messageApi.error("读取语料目录失败");
  } finally {
    docLoading.value = false;
  }
}

async function loadDocMeta() {
  const rows: Record<string, { title: string; year: number | null; tags: string[]; favorite: boolean }> = {};
  try {
    let page = 1;
    for (let guard = 0; guard < 10; guard += 1) {
      const data = await fetchDocuments({ page, page_size: 100 });
      const items = data.items ?? [];
      items.forEach((item) => {
        const key = (item.file_name || "").trim().toLowerCase();
        if (!key) return;
        rows[key] = {
          title: item.title ?? "",
          year: item.year ?? null,
          tags: item.tags ?? [],
          favorite: Boolean(item.favorite),
        };
      });
      if (items.length < 100) break;
      page += 1;
    }
  } catch {
    /* 元数据读取失败时退化为仅文件名展示 */
  }
  docMeta.value = rows;
}

function applyFilter() {
  const tags = scopeTags().map((tag) => tag.toLowerCase());
  const from = ui.yearFrom;
  const to = ui.yearTo;
  if (!tags.length && from === null && to === null && !ui.favoriteOnly) {
    messageApi.warning("还没有筛选条件，请填写标签、年份或勾选「仅收藏文献」");
    return;
  }
  const matched = ui.docs.filter((file) => {
    const meta = metaOf(file.name);
    if (!meta) return false;
    if (tags.length) {
      const ownTags = meta.tags.map((tag) => tag.toLowerCase());
      if (!tags.some((tag) => ownTags.includes(tag))) return false;
    }
    if (from !== null && (meta.year === null || meta.year < from)) return false;
    if (to !== null && (meta.year === null || meta.year > to)) return false;
    if (ui.favoriteOnly && !meta.favorite) return false;
    return true;
  });
  ui.selectedPaths = matched.map((file) => file.path);
  if (!matched.length) messageApi.warning("没有符合条件的文献，已清空选中");
  else messageApi.success(`筛选命中 ${matched.length} 篇，已勾选到参与检索的文档`);
}

function resetFilter() {
  ui.scopeTagsText = "";
  ui.yearFrom = null;
  ui.yearTo = null;
  ui.favoriteOnly = false;
  ui.selectedPaths = ui.docs.map((file) => file.path);
  messageApi.success("已清空筛选，恢复全库检索");
}

function resetParams() {
  const base = limits.value;
  if (!base) return;
  ui.maxLength = base.max_length_default;
  ui.contextLen = base.context_len_default;
  ui.temperature = base.temperature_default;
  messageApi.success("已恢复默认生成参数");
}

watch(
  () => [
    ui.selectedPaths,
    ui.scopeTagsText,
    ui.yearFrom,
    ui.yearTo,
    ui.favoriteOnly,
  ],
  scheduleScopeSave,
  { deep: true },
);

watch(
  () => [ui.maxLength, ui.contextLen, ui.temperature],
  persistSettings,
);

onMounted(async () => {
  fetchMcpInfo()
    .then((info) => {
      mcpInfo.value = info;
    })
    .catch(() => {
      mcpInfo.value = null;
    });
  if (!ui.docs.length) await reloadDocs();
  else await loadDocMeta();
  if (!ui.limits) await loadGenerationLimits();

  let targetId = ui.settingsSessionId || ui.currentSessionId;
  if (!targetId) {
    try {
      targetId = await createSession();
      ui.currentSessionId = targetId;
      ui.settingsSessionId = targetId;
      await refreshSessions();
    } catch {
      targetId = "";
    }
  }
  if (targetId) {
    ui.settingsSessionId = targetId;
    try {
      const payload = await loadSession(targetId);
      applyScope(payload.memory?.scope);
    } catch {
      resetScopeToDefault();
      messageApi.error("读取该会话的检索配置失败");
    }
  } else {
    resetScopeToDefault();
  }
  await nextTick();
  hydrated.value = true;
});

onBeforeUnmount(() => {
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = undefined;
  }
  if (scopeDirty) {
    void saveScopeNow();
  }
});
</script>

<template>
  <div class="page settings-page">
    <PageHeader
      :icon="AdjustmentsHorizontalIcon"
      kicker="SESSION SCOPE · 会话级检索"
      title="检索配置"
      :tip="`仅作用于会话「${editingTitle}」：文档勾选决定召回范围，标签 / 年份 / 收藏在检索前做元数据过滤；修改会自动保存到该会话。`"
    >
      <template #title-extra>
        <div class="session-badge" :class="{ 'session-badge--empty': !editingSessionId }">
          <ChatBubbleLeftRightIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          <span class="session-badge-label">正在修改会话</span>
          <span class="session-badge-title">{{ editingTitle }}</span>
          <span v-if="editingSessionShortId" class="session-badge-id">#{{ editingSessionShortId }}</span>
        </div>
      </template>
      <template #actions>
        <NButton class="head-btn" size="small" secondary @click="backToChat">
          <template #icon><ArrowLeftIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          返回问答
        </NButton>
      </template>
    </PageHeader>

    <div class="config-grid">
      <NCard size="small" class="scope-card">
        <template #header>
          <div class="card-head">
            <FunnelIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            <span class="card-title">检索范围</span>
            <InfoTip text="只在这些文献上做检索与引用" />
          </div>
        </template>
        <template #header-extra>
          <NTag size="small" :bordered="false" :type="ui.selectedPaths.length ? 'success' : 'default'">
            {{ ui.selectedPaths.length ? `已选 ${ui.selectedPaths.length} / ${ui.docs.length}` : "全库检索" }}
          </NTag>
        </template>

        <div class="scope-grid">
          <div class="scope-field scope-field--wide">
            <div class="label-with-tip">
              <label class="field-label">标签</label>
              <InfoTip text="命中任一标签即可保留；留空表示不按标签过滤。" />
            </div>
            <NInput
              v-model:value="ui.scopeTagsText"
              size="small"
              placeholder="多个标签用逗号分隔，如 RAG, 检索"
            />
          </div>
          <div class="scope-field">
            <label class="field-label">起始年份</label>
            <NInputNumber
              v-model:value="ui.yearFrom"
              size="small"
              placeholder="起"
              :min="1900"
              :max="2100"
              style="width: 100%"
            />
          </div>
          <div class="scope-field">
            <label class="field-label">截止年份</label>
            <NInputNumber
              v-model:value="ui.yearTo"
              size="small"
              placeholder="止"
              :min="1900"
              :max="2100"
              style="width: 100%"
            />
          </div>
          <div class="scope-field scope-field--wide scope-switch">
            <div class="label-with-tip label-with-tip--flush">
              <label class="field-label">仅收藏文献</label>
              <InfoTip text="只保留在文献库中标记为收藏的文献。" />
            </div>
            <NSwitch v-model:value="ui.favoriteOnly" size="small" />
          </div>
        </div>

        <div class="scope-actions">
          <NButton size="small" quaternary @click="resetFilter">清空筛选</NButton>
          <NButton size="small" type="primary" @click="applyFilter">筛选并勾选</NButton>
        </div>
      </NCard>

      <NCard size="small" class="params-card">
        <template #header>
          <div class="card-head">
            <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            <span class="card-title">生成参数</span>
            <InfoTip text="浏览器本地保存的全局偏好，所有会话共享，下一次提问时生效。" />
          </div>
        </template>
        <template #header-extra>
          <NButton size="tiny" quaternary @click="resetParams">恢复默认</NButton>
        </template>

        <div class="slider-field">
          <div class="slider-head">
            <label class="field-label">回答长度上限</label>
            <span class="slider-value">{{ ui.maxLength }} tokens</span>
          </div>
          <NSlider
            v-model:value="ui.maxLength"
            :min="limits?.max_length_min ?? 128"
            :max="limits?.max_length_max ?? 4096"
            :step="64"
          />
        </div>
        <div class="slider-field">
          <div class="slider-head">
            <label class="field-label">检索上下文长度</label>
            <span class="slider-value">{{ ui.contextLen }}</span>
          </div>
          <NSlider
            v-model:value="ui.contextLen"
            :min="limits?.context_len_min ?? 1024"
            :max="limits?.context_len_max ?? 32768"
            :step="512"
          />
        </div>
        <div class="slider-field">
          <div class="slider-head">
            <label class="field-label">温度</label>
            <span class="slider-value">{{ ui.temperature.toFixed(2) }}</span>
          </div>
          <NSlider
            v-model:value="ui.temperature"
            :min="limits?.temperature_min ?? 0"
            :max="limits?.temperature_max ?? 1"
            :step="0.05"
          />
        </div>
      </NCard>
    </div>

    <NCard size="small" class="docs-card">
      <template #header>
        <div class="card-head">
          <DocumentTextIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
          <span class="card-title">参与检索的文档</span>
          <NTag size="small" :bordered="false" :type="ui.selectedPaths.length ? 'success' : 'default'">
            已选 {{ ui.selectedPaths.length }} / {{ ui.docs.length }}
          </NTag>
          <InfoTip :text="selectionHint" />
        </div>
      </template>
      <template #header-extra>
        <NButton class="head-btn" size="tiny" quaternary @click="goLibrary">
          去文献库
          <ArrowTopRightOnSquareIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </NButton>
      </template>

      <div class="docs-toolbar">
        <NInput
          v-model:value="keyword"
          size="small"
          clearable
          placeholder="按标题或文件名筛选"
          class="doc-search"
        >
          <template #prefix>
            <MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
          </template>
        </NInput>
        <div class="toolbar-actions">
          <NButton class="head-btn" size="tiny" quaternary :loading="docLoading" @click="reloadDocs">
            <template #icon><ArrowPathIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
            刷新
          </NButton>
          <NButton size="tiny" quaternary :disabled="!ui.docs.length" @click="selectAll">全选</NButton>
          <NButton size="tiny" quaternary :disabled="!ui.docs.length" @click="clearSelection">清空</NButton>
          <NButton size="tiny" quaternary :disabled="!ui.docs.length" @click="selectLatest">选最新</NButton>
        </div>
      </div>

      <div class="doc-table">
        <NDataTable
          size="small"
          :bordered="false"
          :single-line="false"
          :columns="docColumns"
          :data="docRows"
          :row-key="(row: DocRow) => row.path"
          :row-props="onDocRowProps"
          :pagination="docPagination"
          :max-height="440"
          :scroll-x="520"
          @update:page="onDocPageChange"
          @update:page-size="onDocPageSizeChange"
        >
          <template #empty>
            <div class="docs-empty">
              <NEmpty size="small" description="语料目录里还没有文献" />
              <NButton size="small" type="primary" @click="goLibrary">去文献库上传</NButton>
            </div>
          </template>
        </NDataTable>
      </div>
    </NCard>

    <NCard size="small" class="docs-card">
      <template #header>
        <div class="card-head">
          <AdjustmentsHorizontalIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
          <span class="card-title">外部 Agent 接入（MCP Server）</span>
          <NTag size="small" :bordered="false" type="info">
            {{ mcpInfo?.tools?.length ?? 8 }} 个工具就绪
          </NTag>
          <InfoTip text="供 Claude Code / Cursor / Codex 直接检索、精读与对比本地文献库" />
        </div>
      </template>
      <template #header-extra>
        <div class="toolbar-actions">
          <NButton size="tiny" secondary @click="copyMcpConfig('http')">复制 HTTP 配置</NButton>
          <NButton size="tiny" quaternary @click="copyMcpConfig('stdio')">复制 Stdio 桥接配置</NButton>
        </div>
      </template>
      <p class="params-note" style="margin-top: 0">
        Streamable HTTP 端点：<code>{{ mcpInfo?.endpoint || "http://127.0.0.1:8000/mcp" }}</code>
        · Stdio 桥接：<code>{{ mcpInfo?.stdio_bridge || "python scripts/chatsr_mcp_stdio.py" }}</code>
      </p>
      <div class="tag-cell" style="margin-top: 8px; flex-wrap: wrap; gap: 6px; display: flex">
        <NTag v-for="t in mcpInfo?.tools || []" :key="t" size="small" :bordered="false">{{ t }}</NTag>
      </div>
    </NCard>
  </div>
</template>

<style scoped>
.card-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  min-width: 0;
}

.head-hint {
  font-weight: 400;
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 12.5px;
  line-height: 1.45;
  color: var(--chatsr-faint);
  white-space: normal;
}

.card-title {
  font-family: var(--chatsr-font-display);
  font-size: 18px;
  font-weight: 600;
  letter-spacing: 0;
  color: var(--chatsr-text);
}

.doc-table {
  padding-top: 0;
}

.doc-table :deep(.n-data-table .n-data-table-th) {
  padding: 12px 10px;
  font-size: 13.5px;
  letter-spacing: 0.02em;
  color: var(--chatsr-muted);
}

.doc-table :deep(.n-data-table .n-data-table-td) {
  padding: 12px 10px;
  font-size: 14px;
}

.doc-table :deep(tr.doc-row-selected td) {
  background: var(--chatsr-accent-wash);
}

.tag-cell {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
}

.label-with-tip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}

.label-with-tip--flush {
  margin-bottom: 0;
}

.label-with-tip .field-label {
  margin-bottom: 0;
}

.field-label {
  display: block;
  margin-bottom: 8px;
  font-family: var(--chatsr-font-body);
  font-size: 14px;
  font-weight: 500;
  letter-spacing: 0;
  color: var(--chatsr-text-secondary);
  text-transform: none;
}

.field-hint {
  margin: 6px 0 0;
  font-size: 13.5px;
  line-height: 1.65;
  color: var(--chatsr-faint);
}

.slider-field {
  margin: 0;
  padding: 0 0 15px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.slider-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 2px;
}

.slider-value {
  letter-spacing: 0.02em;
  font-family: var(--chatsr-font-body);
  font-size: 12.5px;
  color: var(--chatsr-text-secondary);
  font-variant-numeric: tabular-nums;
}

:deep(.n-upload-file-list) {
  margin-top: 12px;
}

.doc-table :deep(.n-data-table .n-data-table-tr:hover .n-data-table-td) {
  background: var(--chatsr-surface-sunken);
}

.slider-field:last-of-type {
  border-bottom: 0;
  padding-bottom: 0;
}

.page-head {
  position: relative;
}

.page-heading {
  flex: 1 1 auto;
  min-width: 0;
}

.title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  min-width: 0;
}

.title-row .page-title {
  flex: none;
  min-width: 0;
  margin: 0;
}

.page-head .head-btn {
  flex: none;
}

.page-heading :deep(.scope-desc) {
  display: block;
  width: 100%;
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.session-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  flex: 0 1 auto;
  max-width: min(100%, 460px);
  padding: 5px 12px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-on-accent-soft);
  font-size: 12.5px;
  line-height: 1.5;
}

.session-badge .ow-icon {
  flex: none;
  color: var(--chatsr-muted);
}

.session-badge-label {
  flex: none;
  color: var(--chatsr-faint);
}

.session-badge-title {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 600;
  color: var(--chatsr-text);
}

.session-badge-id {
  flex: none;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.02em;
  color: var(--chatsr-faint);
}

.session-badge--empty .session-badge-title {
  color: var(--chatsr-faint);
}

.session-badge--empty .session-badge-label {
  color: var(--chatsr-faint);
}

.head-btn :deep(.n-button__content) {
  gap: 6px;
}

.config-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.42fr) minmax(350px, 0.88fr);
  gap: 24px;
  align-items: stretch;
  margin-bottom: 24px;
}

.scope-card {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.params-card {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.scope-card :deep(.n-card__content) {
  display: flex;
  flex: 1;
  flex-direction: column;
}

.params-card :deep(.n-card__content) {
  display: flex;
  flex: 1;
  flex-direction: column;
}

.scope-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.scope-field {
  min-width: 0;
}

.scope-field--wide {
  grid-column: 1 / -1;
}

.scope-switch {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 16px;
  border: 0;
  border-radius: 16px;
  background: var(--chatsr-surface-muted);
}

.scope-switch .label-with-tip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}

.label-with-tip--flush {
  margin-bottom: 0;
}

.label-with-tip .field-label {
  margin-bottom: 0;
}

.field-label {
  margin-bottom: 2px;
}

.scope-actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  margin-top: auto;
  padding-top: 14px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.slider-head .label-with-tip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}

.label-with-tip--flush {
  margin-bottom: 0;
}

.label-with-tip .field-label {
  margin-bottom: 0;
}

.field-label {
  margin-bottom: 0;
}

.params-note {
  margin: auto 0 0;
  padding-top: 12px;
  border-top: 1px solid var(--chatsr-line-soft);
  font-size: 12.5px;
  line-height: 1.65;
  color: var(--chatsr-faint);
}

.docs-card {
  margin-bottom: 0;
}

.docs-card :deep(.n-card__content) {
  padding-top: 14px;
}

.docs-toolbar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 12px;
}

.doc-search {
  flex: 1 1 260px;
  min-width: 200px;
}

.toolbar-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 3px;
  margin-left: auto;
}

:deep(.doc-cell) {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

:deep(.doc-title) {
  overflow: hidden;
  color: var(--chatsr-text);
  font-size: 14.5px;
  font-weight: 500;
  text-overflow: ellipsis;
  white-space: nowrap;
}

:deep(.doc-file) {
  overflow: hidden;
  color: var(--chatsr-faint);
  font-size: 13px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.docs-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  padding: 24px 0 18px;
}

@media (max-width: 1000px) {
  .head-hint {
    display: none;
  }

  .config-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
  }
}

@media (max-width: 760px) {
  .page-head {
    flex-wrap: wrap;
  }

  .scope-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
  }

  .scope-field--wide {
    grid-column: auto;
  }

  .scope-switch {
    align-items: flex-start;
  }

  .doc-search {
    flex-basis: 100%;
    min-width: 0;
  }

  .toolbar-actions {
    width: 100%;
    margin-left: 0;
  }
}
</style>
