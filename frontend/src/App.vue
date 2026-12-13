<script setup lang="ts">
import { NConfigProvider, NDialogProvider, NMessageProvider, zhCN, dateZhCN } from "naive-ui";
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { Component } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowRightOnRectangleIcon,
  Bars3Icon,
  BookOpenIcon,
  CpuChipIcon,
  FolderOpenIcon,
  PlusIcon,
  UsersIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import AuthGate from "./components/AuthGate.vue";
import ChatPage from "./pages/ChatPage.vue";
import BrandLogo from "./components/BrandLogo.vue";
import MemberManageModal from "./components/MemberManageModal.vue";
import SidebarSessions from "./components/SidebarSessions.vue";
import { fetchAuthStatus, logoutSession } from "./api/auth";
import { loadGenerationLimits, refreshStatus } from "./bootstrap";
import { ui, navigate, isAdmin, isCurrentSessionEmpty, isNewChatDisabled } from "./state";
import { themeOverrides } from "./theme";
import type { PageKey } from "./state";

// 问答页是首屏，保持同步加载；其余页面按需拉取，避免首屏打进全部页面代码。
const KbPage = defineAsyncComponent(() => import("./pages/KbPage.vue"));
const PersonalKbPage = defineAsyncComponent(() => import("./pages/PersonalKbPage.vue"));
const LlmSettingsPage = defineAsyncComponent(() => import("./pages/LlmSettingsPage.vue"));
const SettingsPage = defineAsyncComponent(() => import("./pages/SettingsPage.vue"));

const allNavItems: { key: PageKey; label: string; icon: Component }[] = [
  { key: "kb", label: "文献库", icon: BookOpenIcon },
  { key: "personal_kb", label: "个人知识库", icon: FolderOpenIcon },
  { key: "settings", label: "检索配置", icon: AdjustmentsHorizontalIcon },
  { key: "llm", label: "模型 API 设置", icon: CpuChipIcon },
];
const navItems = computed(() =>
  allNavItems.filter((item) => item.key !== "llm" || isAdmin()),
);
const memberModalOpen = ref(false);
const showWorkspace = computed(
  () => ui.auth.checked && (!ui.auth.enabled || Boolean(ui.auth.user)),
);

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

const newChatDisabled = computed(() => isNewChatDisabled());

function requestNewChat() {
  if (ui.streaming) return;
  ui.mobileSidebarOpen = false;
  if (ui.page !== "chat") {
    navigate("chat");
  }
  if (isCurrentSessionEmpty()) return;
  ui.newChatSignal += 1;
}

function handleResize() {
  if (window.innerWidth > 960 && ui.mobileSidebarOpen) {
    ui.mobileSidebarOpen = false;
  }
}

function initWorkspaceData() {
  refreshStatus().then(syncBootstrapPolling);
  loadGenerationLimits();
  if (ui.page === "llm" && !isAdmin()) {
    navigate("chat");
  }
}

function handleUnauthorized() {
  if (!ui.auth.enabled) return;
  ui.auth.user = null;
  ui.sessions = [];
  ui.messages = [];
  ui.currentSessionId = "";
}

async function handleLogout() {
  try {
    await logoutSession();
  } catch {
    /* 忽略退出请求异常，强制清空前端会话态 */
  }
  ui.auth.user = null;
  ui.auth.inviteCode = "";
  ui.sessions = [];
  ui.messages = [];
  ui.currentSessionId = "";
  memberModalOpen.value = false;
  navigate("chat");
}

onMounted(async () => {
  window.addEventListener("resize", handleResize);
  window.addEventListener("chatsr:unauthorized", handleUnauthorized);
  try {
    const authStatus = await fetchAuthStatus();
    ui.auth.enabled = authStatus.auth_enabled;
    ui.auth.needsSetup = authStatus.needs_setup;
    ui.auth.user = authStatus.user;
    ui.auth.inviteCode = authStatus.invite_code ?? "";
  } catch {
    ui.auth.enabled = false;
  } finally {
    ui.auth.checked = true;
  }
  if (!ui.auth.enabled || ui.auth.user) {
    initWorkspaceData();
  }
  timer = window.setInterval(() => {
    if (!ui.auth.enabled || ui.auth.user) {
      void refreshStatus();
    }
  }, 60000);
});

onBeforeUnmount(() => {
  if (timer) window.clearInterval(timer);
  if (fastTimer) window.clearInterval(fastTimer);
  window.removeEventListener("resize", handleResize);
  window.removeEventListener("chatsr:unauthorized", handleUnauthorized);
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
        <AuthGate
          v-if="ui.auth.checked && ui.auth.enabled && !ui.auth.user"
          @authenticated="initWorkspaceData"
        />
        <div
          v-else-if="showWorkspace"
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
                <BrandLogo class="gemini-spark" :size="28" />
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
                  :title="newChatDisabled && !ui.streaming ? '当前已是空白新对话' : '发起新对话'"
                  :disabled="newChatDisabled"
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
              <div
                v-if="ui.auth.enabled && ui.auth.user"
                class="sidebar-user-bar"
                :class="{ 'is-compact': ui.sidebarCollapsed && !ui.mobileSidebarOpen }"
              >
                <div
                  v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                  class="sidebar-user-meta"
                >
                  <span class="sidebar-user-name">{{ ui.auth.user.display_name }}</span>
                  <span class="sidebar-user-role">
                    {{ ui.auth.user.role === "admin" ? "管理员" : "学生" }}
                  </span>
                </div>
                <div class="sidebar-user-actions">
                  <button
                    v-if="isAdmin()"
                    type="button"
                    class="sidebar-user-btn"
                    title="课题组成员与邀请码管理"
                    aria-label="成员管理"
                    @click="memberModalOpen = true"
                  >
                    <UsersIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    class="sidebar-user-btn"
                    title="退出登录"
                    aria-label="退出登录"
                    @click="handleLogout"
                  >
                    <ArrowRightOnRectangleIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
            <MemberManageModal v-model:show="memberModalOpen" />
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
