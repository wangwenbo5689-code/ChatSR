<script setup lang="ts">
import { computed, ref, watch } from "vue";
import {
  BookOpenIcon,
  DocumentTextIcon,
  MagnifyingGlassIcon,
  PlusIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import { fetchDocuments, type KbDocument } from "../../api/kb";
import { renderMarkdownCached } from "../../lib/markdown";
import { closePreviewTab, openPreviewTab, ui } from "../../state";
import PdfEvidenceViewer from "../PdfEvidenceViewer.vue";

const emit = defineEmits<{
  (e: "ask-selection", payload: { text: string; page: number; title: string }): void;
}>();

const pickerOpen = ref(false);
const pickerLoading = ref(false);
const pickerKeyword = ref("");
const pickerDocs = ref<KbDocument[]>([]);
const pickerError = ref("");
let searchTimer: number | null = null;

const activeTab = computed(
  () =>
    ui.previewPane.tabs.find((tab) => tab.docHash === ui.previewPane.activeDocHash) ??
    ui.previewPane.tabs[0] ??
    null,
);

const activePdfUrl = computed(() => {
  if (!activeTab.value?.docHash) return "";
  return `/api/kb/documents/${encodeURIComponent(activeTab.value.docHash)}/pdf`;
});

const activeSourceHtml = computed(() =>
  activeTab.value?.sourceText ? renderMarkdownCached(activeTab.value.sourceText) : "",
);

async function loadPickerDocuments(keyword = "") {
  pickerLoading.value = true;
  pickerError.value = "";
  try {
    const res = await fetchDocuments({ keyword, page: 1, page_size: 40 });
    pickerDocs.value = res.items || [];
  } catch (err) {
    pickerError.value = err instanceof Error ? err.message : "加载文献列表失败";
  } finally {
    pickerLoading.value = false;
  }
}

function togglePicker() {
  pickerOpen.value = !pickerOpen.value;
  if (pickerOpen.value) {
    void loadPickerDocuments(pickerKeyword.value);
  }
}

watch(pickerKeyword, (val) => {
  if (!pickerOpen.value) return;
  if (searchTimer) window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(() => {
    searchTimer = null;
    void loadPickerDocuments(val.trim());
  }, 180);
});

function selectDocument(doc: KbDocument) {
  openPreviewTab({
    docHash: doc.doc_id,
    title: doc.title || doc.file_name || doc.doc_id,
    page: 1,
    viewMode: "pdf",
  });
  pickerOpen.value = false;
}

function closePane() {
  pickerOpen.value = false;
  ui.previewPane.open = false;
}
</script>

<template>
  <section class="preview-pane" aria-label="文献原文预览工作区">
    <header class="preview-tabbar">
      <div class="preview-tabs" role="tablist">
        <div
          v-for="tab in ui.previewPane.tabs"
          :key="tab.docHash"
          class="preview-tab"
          :class="{ 'is-active': activeTab?.docHash === tab.docHash }"
          role="tab"
          :aria-selected="activeTab?.docHash === tab.docHash"
          :title="tab.title"
          @click="ui.previewPane.activeDocHash = tab.docHash"
        >
          <DocumentTextIcon class="ow-icon ow-icon-xs preview-tab-icon" aria-hidden="true" />
          <span class="preview-tab-title">{{ tab.title }}</span>
          <span v-if="tab.page > 1" class="preview-tab-page">p.{{ tab.page }}</span>
          <button
            type="button"
            class="preview-tab-close"
            :aria-label="`关闭 ${tab.title}`"
            @click.stop="closePreviewTab(tab.docHash)"
          >
            <XMarkIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
          </button>
        </div>

        <button
          type="button"
          class="preview-add-btn"
          :class="{ 'is-open': pickerOpen }"
          title="打开更多文献"
          aria-label="打开更多文献"
          @click="togglePicker"
        >
          <PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </button>
      </div>

      <button
        type="button"
        class="preview-pane-close"
        title="收起文献预览"
        aria-label="收起文献预览"
        @click="closePane"
      >
        <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
      </button>
    </header>

    <div v-if="pickerOpen" class="preview-picker">
      <div class="preview-picker-search">
        <MagnifyingGlassIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        <input
          v-model="pickerKeyword"
          type="text"
          class="preview-picker-input"
          placeholder="搜索论文标题或文件名打开…"
        />
      </div>
      <div v-if="pickerLoading" class="preview-picker-state">正在加载文献库…</div>
      <div v-else-if="pickerError" class="preview-picker-state is-error">{{ pickerError }}</div>
      <div v-else-if="!pickerDocs.length" class="preview-picker-state">未找到匹配的文献</div>
      <ul v-else class="preview-picker-list">
        <li v-for="doc in pickerDocs" :key="doc.doc_id">
          <button
            type="button"
            class="preview-picker-item"
            :disabled="!doc.file_exists"
            @click="selectDocument(doc)"
          >
            <span class="preview-picker-title">{{ doc.title || doc.file_name }}</span>
            <span class="preview-picker-meta">
              {{ doc.file_exists ? (doc.page_count ? `${doc.page_count} 页` : "PDF") : "缺失原文" }}
            </span>
          </button>
        </li>
      </ul>
    </div>

    <div v-if="activeTab" class="preview-body">
      <div v-if="activeTab.sourceText" class="preview-subbar">
        <span v-if="activeTab.sectionTitle" class="preview-section-label" :title="activeTab.sectionTitle">
          {{ activeTab.sectionTitle }}
        </span>
        <div class="preview-mode-switch">
          <button
            type="button"
            class="preview-mode-btn"
            :class="{ active: (activeTab.viewMode ?? 'pdf') === 'pdf' }"
            @click="activeTab.viewMode = 'pdf'"
          >
            PDF 原文
          </button>
          <button
            type="button"
            class="preview-mode-btn"
            :class="{ active: activeTab.viewMode === 'text' }"
            @click="activeTab.viewMode = 'text'"
          >
            原文摘录
          </button>
        </div>
      </div>

      <div v-if="activeTab.viewMode === 'text' && activeTab.sourceText" class="preview-excerpt-wrap">
        <div class="md-body preview-excerpt-body" v-html="activeSourceHtml"></div>
      </div>
      <div v-else class="preview-pdf-host">
        <KeepAlive :max="6">
          <PdfEvidenceViewer
            :key="activeTab.docHash"
            :pdf-url="activePdfUrl"
            :page="activeTab.page"
            :bboxes="activeTab.bboxes"
            :allow-ask="true"
            :fill-container="true"
            @ask-selection="
              emit('ask-selection', {
                text: $event.text,
                page: $event.page,
                title: activeTab.title,
              })
            "
          />
        </KeepAlive>
      </div>
    </div>

    <div v-else class="preview-empty">
      <BookOpenIcon class="ow-icon ow-icon-lg preview-empty-icon" aria-hidden="true" />
      <p class="preview-empty-title">暂未打开任何文献</p>
      <p class="preview-empty-hint">点击上方“+”选择论文，或直接对 AI 说“打开某篇论文”</p>
      <button type="button" class="preview-empty-btn" @click="togglePicker">
        <PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        <span>选择文献打开</span>
      </button>
    </div>
  </section>
</template>

<style scoped>
.preview-pane {
  position: relative;
  display: flex;
  flex-direction: column;
  width: 100%;
  height: 100%;
  min-width: 0;
  min-height: 0;
  background: #ffffff;
  border-left: 1px solid var(--chatsr-line);
}

.preview-tabbar {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  height: 44px;
  padding: 0 10px;
  border-bottom: 1px solid var(--chatsr-line);
  background: #f8fafd;
}

.preview-tabs {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 4px;
  overflow-x: auto;
  scrollbar-width: none;
}

.preview-tabs::-webkit-scrollbar {
  display: none;
}

.preview-tab {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 200px;
  height: 30px;
  padding: 0 6px 0 10px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  color: var(--chatsr-muted);
  font-size: 12.5px;
  cursor: pointer;
  flex: none;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

.preview-tab:hover {
  background: rgba(15, 23, 42, 0.05);
  color: var(--chatsr-text);
}

.preview-tab.is-active {
  background: #ffffff;
  border-color: var(--chatsr-line);
  color: var(--chatsr-text);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}

.preview-tab-icon {
  flex: none;
}

.preview-tab-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.preview-tab-page {
  flex: none;
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
  color: var(--chatsr-accent);
}

.preview-tab-close {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  padding: 0;
  border: 0;
  border-radius: 4px;
  background: transparent;
  color: var(--chatsr-muted);
  cursor: pointer;
  flex: none;
}

.preview-tab-close:hover {
  background: rgba(15, 23, 42, 0.08);
  color: var(--chatsr-text);
}

.preview-add-btn,
.preview-pane-close {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: var(--chatsr-muted);
  cursor: pointer;
  flex: none;
}

.preview-add-btn:hover,
.preview-add-btn.is-open,
.preview-pane-close:hover {
  background: rgba(15, 23, 42, 0.07);
  color: var(--chatsr-text);
}

.preview-picker {
  position: absolute;
  top: 46px;
  left: 10px;
  right: 10px;
  z-index: 25;
  display: flex;
  flex-direction: column;
  max-height: 340px;
  padding: 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 12px;
  background: #ffffff;
  box-shadow: 0 12px 32px rgba(15, 23, 42, 0.14);
}

.preview-picker-search {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 8px;
  background: #f8fafd;
  color: var(--chatsr-muted);
}

.preview-picker-input {
  flex: 1;
  min-width: 0;
  border: 0;
  background: transparent;
  font-size: 13px;
  color: var(--chatsr-text);
  outline: none;
}

.preview-picker-state {
  padding: 16px 8px;
  text-align: center;
  font-size: 13px;
  color: var(--chatsr-muted);
}

.preview-picker-state.is-error {
  color: #dc2626;
}

.preview-picker-list {
  list-style: none;
  margin: 8px 0 0;
  padding: 0;
  overflow-y: auto;
}

.preview-picker-item {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 10px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  text-align: left;
  cursor: pointer;
}

.preview-picker-item:hover:not(:disabled) {
  background: var(--chatsr-surface-muted);
}

.preview-picker-item:disabled {
  opacity: 0.48;
  cursor: not-allowed;
}

.preview-picker-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 13px;
  color: var(--chatsr-text);
}

.preview-picker-meta {
  flex: none;
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.preview-body {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
}

.preview-subbar {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 12px;
  border-bottom: 1px solid var(--chatsr-line);
  background: #ffffff;
}

.preview-section-label {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 12px;
  color: var(--chatsr-muted);
}

.preview-mode-switch {
  flex: none;
  display: inline-flex;
  gap: 4px;
}

.preview-mode-btn {
  padding: 3px 10px;
  border: 1px solid var(--chatsr-line);
  border-radius: 999px;
  background: #ffffff;
  font-size: 12px;
  color: var(--chatsr-muted);
  cursor: pointer;
}

.preview-mode-btn.active {
  border-color: var(--chatsr-accent);
  background: var(--chatsr-accent-wash);
  color: var(--chatsr-accent-hover);
  font-weight: 600;
}

.preview-pdf-host {
  flex: 1;
  min-height: 0;
}

.preview-excerpt-wrap {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 16px;
}

.preview-excerpt-body {
  font-size: 14px;
  line-height: 1.75;
}

.preview-empty {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 24px;
  text-align: center;
  color: var(--chatsr-muted);
}

.preview-empty-icon {
  color: #94a3b8;
}

.preview-empty-title {
  margin: 4px 0 0;
  font-size: 15px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.preview-empty-hint {
  margin: 0;
  font-size: 13px;
}

.preview-empty-btn {
  margin-top: 8px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 34px;
  padding: 0 14px;
  border: 1px solid var(--chatsr-line);
  border-radius: 999px;
  background: #ffffff;
  color: var(--chatsr-text);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
}

.preview-empty-btn:hover {
  background: var(--chatsr-surface-muted);
}
</style>
