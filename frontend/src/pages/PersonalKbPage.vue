<script setup lang="ts">
import {
  NButton,
  NCard,
  NDropdown,
  NEmpty,
  NInput,
  NModal,
  NSelect,
  NTag,
  NUpload,
  NUploadDragger,
  useDialog,
  useMessage,
} from "naive-ui";
import type { UploadCustomRequestOptions } from "naive-ui";
import { computed, onMounted, reactive, ref } from "vue";
import {
  ArrowDownTrayIcon,
  ArrowPathIcon,
  CloudArrowUpIcon,
  DocumentTextIcon,
  FolderOpenIcon,
  MagnifyingGlassIcon,
  PlusIcon,
  SparklesIcon,
  TrashIcon,
} from "@heroicons/vue/24/outline";

import {
  createPersonalNote,
  deletePersonalDocument,
  fetchPersonalDocument,
  fetchPersonalDocuments,
  fetchPersonalOverview,
  reindexPersonalDocument,
  searchPersonalKb,
  updatePersonalDocument,
  uploadPersonalFiles,
  type PersonalKbDocument,
  type PersonalKbOverview,
  type PersonalKbSearchHit,
} from "../api/personalKb";
import { exportDocumentFile } from "../api/export";
import InfoTip from "../components/InfoTip.vue";
import PageHeader from "../components/PageHeader.vue";
import { renderMarkdownCached } from "../lib/markdown";
import { formatTime } from "../state";

const messageApi = useMessage();
const dialog = useDialog();

const overview = ref<PersonalKbOverview | null>(null);
const docs = ref<PersonalKbDocument[]>([]);
const activeDoc = ref<PersonalKbDocument | null>(null);
const loading = ref(false);
const saving = ref(false);
const uploadCount = ref(0);
const keyword = ref("");
const categoryFilter = ref<string | null>(null);

const editMode = ref<"edit" | "preview" | "chunks">("preview");
const editTitle = ref("");
const editCategory = ref("通用笔记");
const editTags = ref("");
const editContent = ref("");

const newNoteOpen = ref(false);
const newNote = reactive({
  title: "",
  category: "科研笔记",
  tags: "",
  content: "",
});

const searchQuery = ref("");
const searchHits = ref<PersonalKbSearchHit[]>([]);
const searching = ref(false);

const categoryOptions = computed(() =>
  (overview.value?.categories ?? []).map((c) => ({
    label: `${c.name} (${c.count})`,
    value: c.name,
  })),
);

const renderedPreview = computed(() => renderMarkdownCached(editContent.value || ""));

async function refreshAll(selectDocId?: string) {
  loading.value = true;
  try {
    const [ov, list] = await Promise.all([
      fetchPersonalOverview(),
      fetchPersonalDocuments({
        keyword: keyword.value.trim(),
        category: categoryFilter.value || "",
      }),
    ]);
    overview.value = ov;
    docs.value = list.items || [];
    const targetId = selectDocId || activeDoc.value?.doc_id || docs.value[0]?.doc_id;
    if (targetId && docs.value.some((d) => d.doc_id === targetId)) {
      await openDoc(targetId);
    } else if (docs.value.length) {
      await openDoc(docs.value[0].doc_id);
    } else {
      activeDoc.value = null;
    }
  } catch (error) {
    messageApi.error((error as Error)?.message || "加载个人知识库失败");
  } finally {
    loading.value = false;
  }
}

async function openDoc(docId: string) {
  try {
    const doc = await fetchPersonalDocument(docId);
    activeDoc.value = doc;
    editTitle.value = doc.title;
    editCategory.value = doc.category;
    editTags.value = (doc.tags || []).join(", ");
    editContent.value = doc.content || "";
  } catch (error) {
    messageApi.error((error as Error)?.message || "读取文稿详情失败");
  }
}

async function handleCreateNote() {
  if (!newNote.title.trim() || !newNote.content.trim()) {
    messageApi.warning("请填写笔记标题和正文");
    return;
  }
  saving.value = true;
  try {
    const tags = newNote.tags
      .split(/[,，]/)
      .map((t) => t.trim())
      .filter(Boolean);
    const res = await createPersonalNote({
      title: newNote.title.trim(),
      content: newNote.content,
      category: newNote.category.trim() || "通用笔记",
      tags,
    });
    newNoteOpen.value = false;
    newNote.title = "";
    newNote.tags = "";
    newNote.content = "";
    messageApi.success("已新建并建立向量 + 全文索引");
    await refreshAll(res.document.doc_id);
  } catch (error) {
    messageApi.error((error as Error)?.message || "创建笔记失败");
  } finally {
    saving.value = false;
  }
}

async function handleUpload(options: UploadCustomRequestOptions) {
  const files = Array.isArray(options.file.file) ? options.file.file : [options.file.file];
  uploadCount.value += 1;
  try {
    const res = await uploadPersonalFiles(files as File[], categoryFilter.value || "个人资料");
    options.onFinish();
    messageApi.success(`已导入 ${res.created.length} 份个人资料并建立独立索引`);
    await refreshAll(res.created[0]?.doc_id);
  } catch (error) {
    options.onError();
    messageApi.error((error as Error)?.message || "导入个人资料失败");
  } finally {
    uploadCount.value = Math.max(0, uploadCount.value - 1);
  }
}

async function saveCurrentDoc() {
  if (!activeDoc.value) return;
  saving.value = true;
  try {
    const tags = editTags.value
      .split(/[,，]/)
      .map((t) => t.trim())
      .filter(Boolean);
    const res = await updatePersonalDocument(activeDoc.value.doc_id, {
      title: editTitle.value.trim(),
      category: editCategory.value.trim() || "通用笔记",
      tags,
      content: editContent.value,
    });
    messageApi.success("已保存并更新分块与向量索引");
    await refreshAll(res.document.doc_id);
  } catch (error) {
    messageApi.error((error as Error)?.message || "保存失败");
  } finally {
    saving.value = false;
  }
}

async function reindexCurrentDoc() {
  if (!activeDoc.value) return;
  saving.value = true;
  try {
    const res = await reindexPersonalDocument(activeDoc.value.doc_id);
    messageApi.success("已完成结构化分块与向量重建");
    await openDoc(res.document.doc_id);
  } catch (error) {
    messageApi.error((error as Error)?.message || "重建索引失败");
  } finally {
    saving.value = false;
  }
}

function confirmDeleteDoc() {
  if (!activeDoc.value) return;
  const target = activeDoc.value;
  dialog.warning({
    title: "删除个人资料",
    content: `确定删除「${target.title}」及其向量/全文索引吗？删除后不可恢复。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      await deletePersonalDocument(target.doc_id);
      messageApi.success("已删除");
      activeDoc.value = null;
      await refreshAll();
    },
  });
}

async function runHybridSearch() {
  const q = searchQuery.value.trim();
  if (!q) {
    searchHits.value = [];
    return;
  }
  searching.value = true;
  try {
    const res = await searchPersonalKb(q, 6, categoryFilter.value || "");
    searchHits.value = res.hits || [];
  } catch (error) {
    messageApi.error((error as Error)?.message || "检索失败");
  } finally {
    searching.value = false;
  }
}

const exportOptions = [
  { label: "导出 Markdown (.md)", key: "md" },
  { label: "导出 Word (.docx)", key: "docx" },
];

async function handleExport(key: string | number) {
  if (!activeDoc.value) return;
  const fmt = key === "docx" ? "docx" : "md";
  try {
    await exportDocumentFile(editContent.value || "", fmt, {
      title: editTitle.value.trim() || activeDoc.value.title,
      filename: editTitle.value.trim() || activeDoc.value.title,
    });
    messageApi.success(fmt === "md" ? "已导出 Markdown 文件" : "已导出 Word 文件");
  } catch (error) {
    messageApi.error((error as Error)?.message || "导出失败");
  }
}

onMounted(() => {
  void refreshAll();
});
</script>

<template>
  <div class="page pkb-page">
    <PageHeader
      :icon="FolderOpenIcon"
      kicker="PERSONAL KB · 个人知识库"
      title="个人知识库"
      tip="独立存储你的笔记、技术文稿、实验记录与资料。采用 Markdown 标题面包屑分块、代码/表格原子保护，以及独立 Chroma 与 FTS5 混合索引。"
    >
      <template #actions>
        <NButton class="head-btn" size="small" secondary :loading="loading" @click="refreshAll()">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新
        </NButton>
        <NButton class="head-btn" size="small" type="primary" @click="newNoteOpen = true">
          <template #icon><PlusIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          新建笔记
        </NButton>
      </template>
    </PageHeader>

    <div class="pkb-body">
    <div class="pkb-stats">
      <div class="stat-box">
        <span class="stat-label">个人文稿 / 笔记</span>
        <span class="stat-val">{{ overview?.documents ?? 0 }}</span>
      </div>
      <div class="stat-box">
        <span class="stat-label">结构化分块</span>
        <span class="stat-val">{{ overview?.chunks ?? 0 }}</span>
      </div>
      <div class="stat-box">
        <span class="stat-label">独立向量分块</span>
        <span class="stat-val">{{ overview?.vector_chunks ?? 0 }}</span>
      </div>
      <div class="stat-box">
        <span class="stat-label">知识分类</span>
        <span class="stat-val">{{ overview?.categories?.length ?? 0 }}</span>
      </div>
    </div>

    <div class="pkb-top-tools">
      <NCard size="small" class="pkb-upload-card">
        <NUpload
          multiple
          :show-file-list="false"
          :custom-request="handleUpload"
          accept=".md,.markdown,.txt,.pdf,.docx,.tex,.py,.json,.yaml,.yml,.csv"
        >
          <NUploadDragger class="pkb-dragger">
            <CloudArrowUpIcon class="ow-icon ow-icon-md" aria-hidden="true" />
            <span>拖拽或点击导入文稿</span>
            <InfoTip text="支持 .md / .txt / .pdf / .docx / .tex 及常见代码与配置文件" />
            <span v-if="uploadCount" class="uploading-badge">正在分块建库…</span>
          </NUploadDragger>
        </NUpload>
      </NCard>

      <NCard size="small" class="pkb-search-card">
        <div class="search-row">
          <NInput
            v-model:value="searchQuery"
            size="small"
            clearable
            placeholder="检索个人知识库…"
            @keydown.enter.prevent="runHybridSearch"
          >
            <template #prefix><MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          </NInput>
          <NButton size="small" type="primary" :loading="searching" @click="runHybridSearch">
            检索测试
          </NButton>
          <InfoTip text="向量 + FTS5 全文 + 重排混合检索" />
        </div>
        <div v-if="searchHits.length" class="hit-list">
          <button
            v-for="hit in searchHits"
            :key="hit.chunk_id"
            type="button"
            class="hit-item"
            @click="openDoc(hit.doc_id)"
          >
            <div class="hit-head">
              <strong>{{ hit.doc_title }}</strong>
              <span class="hit-path">{{ hit.category }} · {{ hit.heading_path }}</span>
              <span class="hit-score">score {{ hit.score }}</span>
            </div>
            <p class="hit-snippet">{{ hit.text }}</p>
          </button>
        </div>
      </NCard>
    </div>

    <div class="pkb-workspace">
      <aside class="pkb-list-pane">
        <div class="list-filters">
          <NInput
            v-model:value="keyword"
            size="small"
            clearable
            placeholder="筛选标题/正文"
            @update:value="() => refreshAll()"
          />
          <NSelect
            v-model:value="categoryFilter"
            size="small"
            clearable
            placeholder="全部分类"
            :options="categoryOptions"
            @update:value="() => refreshAll()"
          />
        </div>
        <div v-if="docs.length" class="doc-items">
          <button
            v-for="doc in docs"
            :key="doc.doc_id"
            type="button"
            class="doc-item"
            :class="{ active: activeDoc?.doc_id === doc.doc_id }"
            @click="openDoc(doc.doc_id)"
          >
            <div class="doc-item-top">
              <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              <span class="doc-item-title">{{ doc.title }}</span>
            </div>
            <div class="doc-item-meta">
              <NTag size="tiny" :bordered="false" type="info">{{ doc.category }}</NTag>
              <span>{{ doc.chunk_count }} 块 · {{ formatTime(doc.updated_at) }}</span>
            </div>
          </button>
        </div>
        <NEmpty v-else size="small" description="暂无个人文稿或笔记" style="margin-top: 32px" />
      </aside>

      <section class="pkb-detail-pane">
        <template v-if="activeDoc">
          <div class="detail-toolbar">
            <div class="detail-inputs">
              <NInput v-model:value="editTitle" size="small" placeholder="标题" class="input-title" />
              <NInput v-model:value="editCategory" size="small" placeholder="分类" class="input-cat" />
              <NInput v-model:value="editTags" size="small" placeholder="标签（逗号分隔）" class="input-tags" />
            </div>
            <div class="detail-btns">
              <NButton
                size="tiny"
                :type="editMode === 'preview' ? 'primary' : 'default'"
                secondary
                @click="editMode = 'preview'"
              >
                预览
              </NButton>
              <NButton
                size="tiny"
                :type="editMode === 'edit' ? 'primary' : 'default'"
                secondary
                @click="editMode = 'edit'"
              >
                编辑
              </NButton>
              <NButton
                size="tiny"
                :type="editMode === 'chunks' ? 'primary' : 'default'"
                secondary
                @click="editMode = 'chunks'"
              >
                分块 ({{ activeDoc.chunks?.length ?? 0 }})
              </NButton>
              <NButton size="tiny" secondary :loading="saving" @click="reindexCurrentDoc">重建索引</NButton>
              <NDropdown trigger="click" :options="exportOptions" @select="handleExport">
                <NButton size="tiny" secondary>
                  <template #icon><ArrowDownTrayIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
                  导出
                </NButton>
              </NDropdown>
              <NButton size="tiny" type="primary" :loading="saving" @click="saveCurrentDoc">保存</NButton>
              <NButton size="tiny" type="error" ghost @click="confirmDeleteDoc">
                <template #icon><TrashIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
              </NButton>
            </div>
          </div>

          <div v-if="editMode === 'edit'" class="detail-editor">
            <NInput
              v-model:value="editContent"
              type="textarea"
              :autosize="{ minRows: 18, maxRows: 32 }"
              placeholder="支持 Markdown、LaTeX 公式与代码块..."
            />
          </div>
          <div
            v-else-if="editMode === 'preview'"
            class="detail-preview md-body"
            v-html="renderedPreview"
          ></div>
          <div v-else class="detail-chunks">
            <div v-for="chunk in activeDoc.chunks || []" :key="chunk.chunk_id" class="chunk-card">
              <div class="chunk-head">
                <span class="chunk-idx">#{{ chunk.chunk_index + 1 }}</span>
                <span class="chunk-path">{{ chunk.heading_path }}</span>
                <span class="chunk-len">{{ chunk.char_count }} 字</span>
              </div>
              <pre class="chunk-body">{{ chunk.text }}</pre>
            </div>
          </div>
        </template>
        <div v-else class="detail-empty">
          <SparklesIcon class="ow-icon ow-icon-lg" aria-hidden="true" />
          <p>选择左侧笔记或点击「新建笔记」</p>
        </div>
      </section>
    </div>
    </div>

    <NModal v-model:show="newNoteOpen" preset="card" title="新建个人笔记" style="max-width: 680px">
      <div class="modal-form">
        <div class="modal-row">
          <NInput v-model:value="newNote.title" placeholder="笔记标题（如：Transformer 显存优化实战）" />
          <NInput v-model:value="newNote.category" placeholder="分类（如：科研笔记 / 实验记录）" style="max-width: 180px" />
        </div>
        <NInput v-model:value="newNote.tags" placeholder="标签，逗号分隔（可选）" />
        <NInput
          v-model:value="newNote.content"
          type="textarea"
          :autosize="{ minRows: 10, maxRows: 20 }"
          placeholder="支持 Markdown、LaTeX 与代码块…"
        />
        <div class="modal-footer">
          <NButton @click="newNoteOpen = false">取消</NButton>
          <NButton type="primary" :loading="saving" @click="handleCreateNote">保存并建库</NButton>
        </div>
      </div>
    </NModal>
  </div>
</template>

<style scoped>
.pkb-body {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.pkb-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

.stat-box {
  padding: 12px 16px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 12px;
  background: var(--chatsr-surface);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.stat-label {
  font-size: 12px;
  color: var(--chatsr-muted);
}

.stat-val {
  font-size: 20px;
  font-weight: 700;
  color: var(--chatsr-text);
}

.pkb-top-tools {
  display: grid;
  grid-template-columns: 1fr 1.2fr;
  gap: 12px;
}

.pkb-dragger {
  padding: 14px 16px !important;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.uploading-badge {
  color: var(--chatsr-accent);
  font-weight: 600;
}

.search-row {
  display: flex;
  gap: 8px;
}

.hit-list {
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 180px;
  overflow-y: auto;
}

.hit-item {
  text-align: left;
  padding: 8px 10px;
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 8px;
  background: var(--chatsr-surface-subtle);
  cursor: pointer;
}

.hit-item:hover {
  border-color: var(--chatsr-accent);
}

.hit-head {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}

.hit-path {
  color: var(--chatsr-accent);
}

.hit-score {
  margin-left: auto;
  color: var(--chatsr-muted);
}

.hit-snippet {
  margin: 4px 0 0;
  font-size: 12px;
  color: var(--chatsr-text-secondary);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.pkb-workspace {
  display: grid;
  grid-template-columns: 320px minmax(0, 1fr);
  gap: 14px;
  min-height: 520px;
}

.pkb-list-pane,
.pkb-detail-pane {
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 14px;
  background: var(--chatsr-surface);
  padding: 14px;
}

.list-filters {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-bottom: 10px;
}

.doc-items {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 560px;
  overflow-y: auto;
}

.doc-item {
  width: 100%;
  text-align: left;
  padding: 10px 12px;
  border: 1px solid transparent;
  border-radius: 10px;
  background: var(--chatsr-surface-subtle);
  cursor: pointer;
}

.doc-item:hover {
  background: var(--chatsr-surface-muted);
}

.doc-item.active {
  border-color: var(--chatsr-accent);
  background: rgba(26, 115, 232, 0.06);
}

.doc-item-top {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  font-size: 13.5px;
  color: var(--chatsr-text);
}

.doc-item-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.doc-item-meta {
  margin-top: 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.detail-toolbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--chatsr-line-soft);
  margin-bottom: 12px;
}

.detail-inputs {
  display: flex;
  gap: 8px;
  flex: 1;
  min-width: 260px;
}

.input-title {
  flex: 2;
}

.input-cat {
  flex: 1;
  max-width: 120px;
}

.input-tags {
  flex: 1.4;
}

.detail-btns {
  display: flex;
  align-items: center;
  gap: 6px;
}

.detail-preview {
  max-height: 580px;
  overflow-y: auto;
  padding: 4px 6px;
}

.detail-chunks {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-height: 580px;
  overflow-y: auto;
}

.chunk-card {
  border: 1px solid var(--chatsr-line-soft);
  border-radius: 10px;
  padding: 10px 12px;
  background: var(--chatsr-surface-subtle);
}

.chunk-head {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  margin-bottom: 6px;
}

.chunk-idx {
  font-weight: 700;
  color: var(--chatsr-accent);
}

.chunk-path {
  color: var(--chatsr-text);
  font-weight: 500;
}

.chunk-len {
  margin-left: auto;
  color: var(--chatsr-muted);
}

.chunk-body {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: inherit;
  font-size: 13px;
  line-height: 1.55;
  color: var(--chatsr-text-secondary);
}

.detail-empty {
  height: 100%;
  min-height: 360px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  color: var(--chatsr-muted);
}

.modal-form {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.modal-row {
  display: flex;
  gap: 8px;
}

.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 4px;
}

@media (max-width: 960px) {
  .pkb-stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .pkb-top-tools,
  .pkb-workspace {
    grid-template-columns: 1fr;
  }
}
</style>
