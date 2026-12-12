<script setup lang="ts">
import { NConfigProvider, NDialogProvider, NMessageProvider, zhCN, dateZhCN } from "naive-ui";
import { defineAsyncComponent, onBeforeUnmount, onMounted, watch } from "vue";
import type { Component } from "vue";
import {
  AdjustmentsHorizontalIcon,
  Bars3Icon,
  BookOpenIcon,
  CpuChipIcon,
  FolderOpenIcon,
  PlusIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import ChatPage from "./pages/ChatPage.vue";
import SidebarSessions from "./components/SidebarSessions.vue";
import { loadGenerationLimits, refreshStatus } from "./bootstrap";
import { ui, navigate } from "./state";
import { themeOverrides } from "./theme";
import type { PageKey } from "./state";

// 问答页是首屏，保持同步加载；其余页面按需拉取，避免首屏打进全部页面代码。
const KbPage = defineAsyncComponent(() => import("./pages/KbPage.vue"));
const PersonalKbPage = defineAsyncComponent(() => import("./pages/PersonalKbPage.vue"));
const LlmSettingsPage = defineAsyncComponent(() => import("./pages/LlmSettingsPage.vue"));
const SettingsPage = defineAsyncComponent(() => import("./pages/SettingsPage.vue"));

const navItems: { key: PageKey; label: string; icon: Component }[] = [
  { key: "kb", label: "文献库", icon: BookOpenIcon },
  { key: "personal_kb", label: "个人知识库", icon: FolderOpenIcon },
  { key: "settings", label: "检索配置", icon: AdjustmentsHorizontalIcon },
  { key: "llm", label: "模型 API 设置", icon: CpuChipIcon },
];

let timer: number | undefined;
let fastTimer: number | undefined;

function syncBootstrapPolling() {
  const running = ui.status.bootstrap?.state === "running";
  if (running && !fastTimer) {
    fastTimer = window.setInterval(refreshStatus, 4000);
  } else if (!running && fastTimer) {
    window.clearInterval(fastTimer);
    fastTimer = undefined;
  }
}

function toggleSidebar() {
  if (window.innerWidth <= 960) {
    ui.mobileSidebarOpen = !ui.mobileSidebarOpen;
  } else {
    ui.sidebarCollapsed = !ui.sidebarCollapsed;
  }
}

function closeMobileSidebar() {
  ui.mobileSidebarOpen = false;
}

function requestNewChat() {
  ui.mobileSidebarOpen = false;
  if (ui.page !== "chat") {
    navigate("chat");
  }
  ui.newChatSignal += 1;
}

function handleResize() {
  if (window.innerWidth > 960 && ui.mobileSidebarOpen) {
    ui.mobileSidebarOpen = false;
  }
}

onMounted(() => {
  refreshStatus().then(syncBootstrapPolling);
  loadGenerationLimits();
  timer = window.setInterval(refreshStatus, 60000);
  window.addEventListener("resize", handleResize);
});

onBeforeUnmount(() => {
  if (timer) window.clearInterval(timer);
  if (fastTimer) window.clearInterval(fastTimer);
  window.removeEventListener("resize", handleResize);
});

watch(
  () => ui.status.bootstrap?.state,
  () => {
    syncBootstrapPolling();
  },
);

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
        <div
          class="gemini-shell"
          :class="{
            'is-collapsed': ui.sidebarCollapsed,
            'is-mobile-open': ui.mobileSidebarOpen,
          }"
        >
          <div
            v-if="ui.mobileSidebarOpen"
            class="gemini-backdrop"
            aria-hidden="true"
            @click="closeMobileSidebar"
          ></div>

          <aside class="gemini-sidebar" aria-label="主导航与会话">
            <div class="sidebar-top">
              <button
                type="button"
                class="sidebar-icon-btn"
                :aria-label="ui.sidebarCollapsed ? '展开侧边栏' : '收起侧边栏'"
                :title="ui.sidebarCollapsed ? '展开侧边栏' : '收起侧边栏'"
                @click="toggleSidebar"
              >
                <Bars3Icon class="ow-icon ow-icon-md" aria-hidden="true" />
              </button>

              <button
                v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                type="button"
                class="sidebar-brand"
                @click="navigate('chat')"
              >
                <svg
                  class="gemini-spark"
                  viewBox="0 0 28 28"
                  fill="none"
                  aria-hidden="true"
                >
                  <defs>
                    <linearGradient id="chatsr-gem-grad" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">
                      <stop offset="0%" stop-color="#4285F4" />
                      <stop offset="50%" stop-color="#9B72CB" />
                      <stop offset="100%" stop-color="#D96570" />
                    </linearGradient>
                  </defs>
                  <path
                    d="M14 2C14.8 9.2 18.8 13.2 26 14C18.8 14.8 14.8 18.8 14 26C13.2 18.8 9.2 14.8 2 14C9.2 13.2 13.2 9.2 14 2Z"
                    fill="url(#chatsr-gem-grad)"
                  />
                </svg>
                <span class="sidebar-brand-name">ChatSR</span>
              </button>

              <div
                v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                class="sidebar-top-actions"
              >
                <button
                  type="button"
                  class="sidebar-icon-btn sidebar-new-chat-btn"
                  aria-label="发起新对话"
                  title="发起新对话"
                  :disabled="ui.streaming"
                  @click="requestNewChat"
                >
                  <PlusIcon class="ow-icon ow-icon-md" aria-hidden="true" />
                </button>
                <button
                  v-if="ui.mobileSidebarOpen"
                  type="button"
                  class="sidebar-icon-btn sidebar-mobile-close"
                  aria-label="关闭侧边栏"
                  @click="closeMobileSidebar"
                >
                  <XMarkIcon class="ow-icon ow-icon-md" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div class="sidebar-body">
              <div class="sidebar-sessions-slot">
                <SidebarSessions :compact="ui.sidebarCollapsed && !ui.mobileSidebarOpen" />
              </div>
            </div>

            <div class="sidebar-bottom">
              <nav class="sidebar-nav" aria-label="工作台页面">
                <button
                  v-for="item in navItems"
                  :key="item.key"
                  type="button"
                  class="sidebar-nav-item"
                  :class="{ active: ui.page === item.key }"
                  :aria-label="item.label"
                  :title="item.label"
                  @click="navigate(item.key)"
                >
                  <component :is="item.icon" class="ow-icon ow-icon-sm sidebar-nav-icon" aria-hidden="true" />
                  <span v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen" class="sidebar-nav-label">
                    {{ item.label }}
                  </span>
                </button>
              </nav>
            </div>
          </aside>

          <main class="gemini-main" :class="{ 'is-chat': ui.page === 'chat' }">
            <div v-if="ui.page !== 'chat'" class="mobile-page-bar">
              <button
                type="button"
                class="sidebar-icon-btn"
                aria-label="打开导航菜单"
                @click="ui.mobileSidebarOpen = true"
              >
                <Bars3Icon class="ow-icon ow-icon-md" aria-hidden="true" />
              </button>
              <span class="mobile-page-brand">ChatSR</span>
            </div>

            <KeepAlive include="ChatPage">
              <ChatPage v-if="ui.page === 'chat'" />
            </KeepAlive>
            <div v-if="ui.page !== 'chat'" class="page-scroll">
              <SettingsPage v-if="ui.page === 'settings'" />
              <LlmSettingsPage v-else-if="ui.page === 'llm'" />
              <KbPage v-else-if="ui.page === 'kb'" />
              <PersonalKbPage v-else-if="ui.page === 'personal_kb'" />
            </div>
          </main>
        </div>
      </NMessageProvider>
    </NDialogProvider>
  </NConfigProvider>
</template>
