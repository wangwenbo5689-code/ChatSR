<script setup lang="ts">
import {
  NButton,
  NCard,
  NInput,
  NInputNumber,
  NSwitch,
  NTag,
  useDialog,
  useMessage,
} from "naive-ui";
import { reactive, ref, watch } from "vue";
import type { Component } from "vue";
import { RectangleStackIcon } from "@heroicons/vue/24/outline";
import {
  deleteDocument,
  fetchBibtex,
  reindexDocument,
  updateDocument,
  type KbDocument,
  type KbSection,
} from "../../api/kb";
import { copyToClipboard } from "../../lib/clipboard";
import { formatBytes, formatTime } from "../../state";

const props = defineProps<{
  detail: KbDocument | null;
  loading: boolean;
  height: string;
}>();

const emit = defineEmits<{
  (e: "close"): void;
  (e: "saved"): void;
  (e: "deleted"): void;
  (e: "reindexed", nextId: string): void;
}>();

const messageApi = useMessage();
const dialog = useDialog();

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
const rootEl = ref<HTMLElement | null>(null);

defineExpose({ rootEl });

watch(
  () => props.detail,
  (doc) => {
    if (!doc) return;
    form.title = doc.title ?? "";
    form.authors = doc.authors ?? "";
    form.year = doc.year ?? null;
    form.venue = doc.venue ?? "";
    form.tagsText = (doc.tags ?? []).join(", ");
    form.note = doc.note ?? "";
    form.favorite = Boolean(doc.favorite);
    deleteFile.value = false;
  },
  { immediate: true },
);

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

async function saveMetadata() {
  if (!props.detail) return;
  const tags = form.tagsText
    .split(/[,，、]+/)
    .map((tag) => tag.trim())
    .filter(Boolean);
  try {
    await updateDocument(props.detail.doc_id, {
      title: form.title,
      authors: form.authors,
      year: form.year,
      venue: form.venue,
      tags,
      note: form.note,
      favorite: form.favorite,
    });
    messageApi.success("元数据已保存");
    emit("saved");
  } catch (error) {
    messageApi.error((error as Error)?.message || "保存失败");
  }
}

function confirmDelete() {
  if (!props.detail) return;
  const doc = props.detail;
  dialog.warning({
    title: "删除文献",
    content: deleteFile.value
      ? `将删除「${doc.title}」的索引记录，并从语料目录移除源文件。该操作不可撤销。`
      : `将从索引中删除「${doc.title}」，源文件保留在语料目录。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        const res = await deleteDocument(doc.doc_id, deleteFile.value);
        messageApi.success(res.deleted_file ? "已删除文献索引与本地源文件" : "已删除文献索引");
        emit("deleted");
      } catch (error) {
        messageApi.error((error as Error)?.message || "删除失败");
      }
    },
  });
}

async function reindex() {
  if (!props.detail) return;
  try {
    const result = await reindexDocument(props.detail.doc_id);
    const nextId = result?.doc_id || props.detail.doc_id;
    const mode = result?.mode === "reembed" ? "（复用已入库分块）" : "";
    messageApi.success(`已重建索引${mode}`);
    emit("reindexed", nextId);
  } catch (error) {
    messageApi.error((error as Error)?.message || "重建索引失败");
  }
}

async function copyActiveBibtex() {
  if (!props.detail) return;
  try {
    const res = await fetchBibtex([props.detail.doc_id]);
    if (!res.bibtex) {
      messageApi.warning("未能生成该文献的 BibTeX");
      return;
    }
    const ok = await copyToClipboard(res.bibtex);
    if (ok) messageApi.success("已复制该文献的 BibTeX");
    else messageApi.error("复制失败");
  } catch (error) {
    messageApi.error((error as Error)?.message || "复制 BibTeX 失败");
  }
}

const _stackIcon: Component = RectangleStackIcon;
</script>

<template>
  <aside ref="rootEl" class="kb-detail">
    <NCard size="small" class="detail-card" :style="height ? { height } : undefined">
      <template #header>
        <div class="detail-head">
          <div class="detail-heading">
            <span class="detail-kicker">
              <component :is="_stackIcon" class="ow-icon ow-icon-xs" aria-hidden="true" />
              DOCUMENT RECORD
            </span>
            <span class="detail-title">{{ detail?.title || "文献详情" }}</span>
          </div>
          <NButton size="tiny" quaternary @click="emit('close')">关闭</NButton>
        </div>
      </template>

      <div class="detail-scroll">
        <div v-if="loading" class="detail-loading">读取中…</div>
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
            <NButton size="tiny" quaternary @click="copyActiveBibtex">复制 BibTeX</NButton>
            <NButton size="tiny" type="error" ghost @click="confirmDelete">删除</NButton>
            <NButton size="tiny" @click="reindex">重建索引</NButton>
            <NButton size="tiny" type="primary" @click="saveMetadata">保存</NButton>
          </div>
        </div>
      </template>
    </NCard>
  </aside>
</template>

<style scoped>
.kb-detail {
  position: sticky;
  top: 20px;
  scroll-margin-top: 20px;
}

.detail-card {
  display: flex;
  flex-direction: column;
  height: calc(100dvh - 48px);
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
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--chatsr-font-mono);
  font-size: 10.5px;
  letter-spacing: 0.06em;
  color: var(--chatsr-faint);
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
  font-family: var(--chatsr-font-mono);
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

@media (max-width: 1180px) {
  .kb-detail {
    position: static;
  }

  .detail-card {
    height: auto;
    max-height: 75vh;
  }
}

@media (max-width: 760px) {
  .detail-footer {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
