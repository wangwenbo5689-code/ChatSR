<script setup lang="ts">
import { NDrawer, NDrawerContent } from "naive-ui";
import { computed, ref, watch } from "vue";
import PdfEvidenceViewer from "../PdfEvidenceViewer.vue";
import { renderMarkdownCached } from "../../lib/markdown";
import type { ChatSource } from "../../types";

const props = defineProps<{
  show: boolean;
  source: ChatSource | null;
  viewportWidth: number;
}>();

const emit = defineEmits<{
  (e: "update:show", value: boolean): void;
  (e: "ask-selection", payload: { text: string; page: number }): void;
}>();

const sourceDrawerTab = ref<"text" | "pdf">("text");

watch(
  () => props.source,
  (next) => {
    if (!next?.doc_hash) {
      sourceDrawerTab.value = "text";
    }
  },
);

const activeSourceHtml = computed(() =>
  props.source?.text ? renderMarkdownCached(props.source.text) : "",
);

const pdfBaseUrl = computed(() => {
  const hash = props.source?.doc_hash;
  if (!hash) return "";
  return `/api/kb/documents/${encodeURIComponent(hash)}/pdf`;
});

const pdfViewerUrl = computed(() => {
  if (!pdfBaseUrl.value) return "";
  const page = props.source?.page && props.source.page > 0 ? props.source.page : 1;
  return `${pdfBaseUrl.value}#page=${page}`;
});

const sourceDrawerWidth = computed(() => {
  if (sourceDrawerTab.value === "pdf" && pdfViewerUrl.value) {
    return Math.min(820, Math.max(540, props.viewportWidth - 80));
  }
  return Math.min(480, Math.max(340, props.viewportWidth - 40));
});
</script>

<template>
  <NDrawer
    :show="show"
    placement="right"
    :width="sourceDrawerWidth"
    :z-index="1300"
    :auto-focus="false"
    @update:show="emit('update:show', $event)"
  >
    <NDrawerContent v-if="source" closable>
      <template #header>
        <div class="source-drawer-head">
          <span class="source-drawer-badge">[{{ source.index }}]</span>
          <span class="source-drawer-kicker">引用原文核验</span>
        </div>
      </template>
      <h2 class="source-drawer-title">{{ source.doc_title }}</h2>
      <p class="source-drawer-meta">
        {{ source.section_title }}
        <span v-if="source.page"> · 第 {{ source.page }} 页</span>
      </p>
      <div v-if="pdfViewerUrl" class="source-drawer-tabs">
        <button
          type="button"
          class="source-tab-btn"
          :class="{ active: sourceDrawerTab === 'text' }"
          @click="sourceDrawerTab = 'text'"
        >
          原文摘录
        </button>
        <button
          type="button"
          class="source-tab-btn"
          :class="{ active: sourceDrawerTab === 'pdf' }"
          @click="sourceDrawerTab = 'pdf'"
        >
          PDF 原文{{ source.page ? `（第 ${source.page} 页）` : "" }}
        </button>
        <a :href="pdfViewerUrl" target="_blank" rel="noopener" class="source-tab-open">
          新窗口打开 ↗
        </a>
      </div>
      <div v-if="sourceDrawerTab === 'pdf' && pdfBaseUrl" class="source-pdf-wrap">
        <PdfEvidenceViewer
          :pdf-url="pdfBaseUrl"
          :page="source.page"
          :bboxes="source.bboxes"
          :allow-ask="true"
          @ask-selection="emit('ask-selection', $event)"
        />
      </div>
      <div v-else class="source-drawer-body">
        <div v-if="source.text" class="md-body source-drawer-text" v-html="activeSourceHtml"></div>
        <p v-else class="source-drawer-empty">该来源没有可展示的原文段。</p>
      </div>
    </NDrawerContent>
  </NDrawer>
</template>

<style scoped>
.source-drawer-head {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.source-drawer-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 2px 9px;
  border-radius: 999px;
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-size: 12px;
  font-weight: 600;
}

.source-drawer-kicker {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.source-drawer-title {
  margin: 0;
  font-family: var(--chatsr-font-display);
  font-size: 18px;
  font-weight: 600;
  line-height: 1.4;
  color: var(--chatsr-text);
}

.source-drawer-meta {
  margin: 6px 0 0;
  font-size: 13.5px;
  color: var(--chatsr-muted);
}

.source-drawer-tabs {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 14px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--chatsr-line-soft);
}

.source-tab-btn {
  padding: 6px 14px;
  border: 0;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-text-secondary);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.source-tab-btn.active {
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-weight: 600;
}

.source-tab-open {
  margin-left: auto;
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-accent-hover);
  text-decoration: none;
}

.source-tab-open:hover {
  text-decoration: underline;
}

.source-drawer-body {
  margin-top: 14px;
}

.source-drawer-text {
  margin: 0;
  font-size: 15px;
  line-height: 1.82;
  color: var(--chatsr-text);
}

.source-drawer-empty {
  color: var(--chatsr-muted);
  font-size: 14px;
}

.source-pdf-wrap {
  margin-top: 12px;
}
</style>
