<script setup lang="ts">
import { NConfigProvider, NDialogProvider, NMessageProvider, zhCN, dateZhCN } from "naive-ui";
import { defineAsyncComponent, onBeforeUnmount, onMounted, watch } from "vue";
import type { Component } from "vue";
import {
  AdjustmentsHorizontalIcon,
  AcademicCapIcon,
  BookOpenIcon,
  ChatBubbleOvalLeftEllipsisIcon,
  CircleStackIcon,
  CpuChipIcon,
  DocumentTextIcon,
  SparklesIcon,
} from "@heroicons/vue/24/outline";

import ChatPage from "./pages/ChatPage.vue";
import { loadGenerationLimits, refreshSessions, refreshStatus } from "./bootstrap";
import { ui, navigate } from "./state";
import { themeOverrides } from "./theme";
import type { PageKey } from "./state";

// 问答页是首屏，保持同步加载；其余页面按需拉取，避免首屏打进全部页面代码。
const KbPage = defineAsyncComponent(() => import("./pages/KbPage.vue"));
const AgentsPage = defineAsyncComponent(() => import("./pages/AgentsPage.vue"));
const LlmSettingsPage = defineAsyncComponent(() => import("./pages/LlmSettingsPage.vue"));
const SettingsPage = defineAsyncComponent(() => import("./pages/SettingsPage.vue"));

const navItems: { key: PageKey; label: string; icon: Component }[] = [
  { key: "chat", label: "问答", icon: ChatBubbleOvalLeftEllipsisIcon },
  { key: "kb", label: "文献库", icon: BookOpenIcon },
  { key: "agents", label: "文献对比", icon: SparklesIcon },
  { key: "settings", label: "检索配置", icon: AdjustmentsHorizontalIcon },
  { key: "llm", label: "LLM 设置", icon: CpuChipIcon },
];

let timer: number | undefined;

onMounted(() => {
  refreshStatus();
  refreshSessions();
  loadGenerationLimits();
  timer = window.setInterval(refreshStatus, 60000);
});

onBeforeUnmount(() => {
  if (timer) window.clearInterval(timer);
});

watch(
  () => ui.page,
  () => {
    window.scrollTo(0, 0);
  },
);
</script>

<template>
  <NConfigProvider :theme-overrides="themeOverrides" :locale="zhCN" :date-locale="dateZhCN">
    <NDialogProvider>
      <NMessageProvider>
        <div class="app-shell">
          <header class="app-header">
            <div class="brand">
              <span class="brand-seal" aria-hidden="true"><AcademicCapIcon class="ow-icon ow-icon-md" /></span>
              <span class="brand-copy">
                <span class="brand-name">ChatSR</span>
                <span class="brand-sub">科研文献工作台</span>
              </span>
            </div>

            <nav class="app-nav" aria-label="主导航">
              <button
                v-for="item in navItems"
                :key="item.key"
                class="nav-item"
                :class="{ active: ui.page === item.key }"
                type="button"
                :aria-label="item.label"
                :title="item.label"
                @click="navigate(item.key)"
              >
                <component :is="item.icon" class="ow-icon ow-icon-sm" aria-hidden="true" />
                <span class="nav-label">{{ item.label }}</span>
              </button>
            </nav>

            <div class="header-status">
              <span class="status-pill" :class="{ 'is-ready': ui.status.modelLoaded }">
                <CpuChipIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                模型{{ ui.status.modelLoaded ? "已加载" : "加载中" }}
              </span>
              <span class="status-pill" :class="{ 'is-ready': ui.status.indexPersisted }">
                <CircleStackIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                索引{{ ui.status.indexPersisted ? "已落盘" : "未落盘" }}
              </span>
              <span class="status-pill is-ready">
                <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                语料 {{ ui.status.corpusCount }} 篇
              </span>
            </div>
          </header>

          <main class="app-main">
            <ChatPage v-if="ui.page === 'chat'" />
            <AgentsPage v-else-if="ui.page === 'agents'" />
            <SettingsPage v-else-if="ui.page === 'settings'" />
            <LlmSettingsPage v-else-if="ui.page === 'llm'" />
            <KbPage v-else />
          </main>
        </div>
      </NMessageProvider>
    </NDialogProvider>
  </NConfigProvider>
</template>
