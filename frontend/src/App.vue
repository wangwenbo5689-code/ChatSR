<script setup lang="ts">
import { NConfigProvider, NDialogProvider, NDropdown, NMessageProvider, zhCN, dateZhCN } from "naive-ui";
import { computed, defineAsyncComponent, h, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { Component } from "vue";
import {
  AdjustmentsHorizontalIcon,
  ArrowLeftIcon,
  ArrowRightIcon,
  ArrowRightOnRectangleIcon,
  Bars3Icon,
  BookOpenIcon,
  Cog6ToothIcon,
  CpuChipIcon,
  FolderOpenIcon,
  KeyIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
  SparklesIcon,
  UsersIcon,
  XMarkIcon,
} from "@heroicons/vue/24/outline";

import AuthGate from "./components/AuthGate.vue";
import ChangePasswordModal from "./components/ChangePasswordModal.vue";
import ChatPage from "./pages/ChatPage.vue";
import SidebarSessions from "./components/SidebarSessions.vue";
import SidebarToggleIcon from "./components/SidebarToggleIcon.vue";
import { fetchAuthStatus, logoutSession } from "./api/auth";
import { loadAvailableLlmModels, loadGenerationLimits, loadSkills, refreshStatus } from "./bootstrap";
import { ui, navigate, isAdmin, isCurrentSessionEmpty, isNewChatDisabled } from "./state";
import { themeOverrides } from "./theme";
import type { PageKey } from "./state";

// 问答页是首屏，保持同步加载；其余页面按需拉取，避免首屏打进全部页面代码。
const KbPage = defineAsyncComponent(() => import("./pages/KbPage.vue"));
const PersonalKbPage = defineAsyncComponent(() => import("./pages/PersonalKbPage.vue"));
const SkillsPage = defineAsyncComponent(() => import("./pages/SkillsPage.vue"));
const LlmSettingsPage = defineAsyncComponent(() => import("./pages/LlmSettingsPage.vue"));
const SettingsPage = defineAsyncComponent(() => import("./pages/SettingsPage.vue"));
const MembersPage = defineAsyncComponent(() => import("./pages/MembersPage.vue"));

const navItems: { key: PageKey; label: string; icon: Component }[] = [
  { key: "kb", label: "文献库", icon: BookOpenIcon },
  { key: "personal_kb", label: "个人知识库", icon: FolderOpenIcon },
];
const changePwdOpen = ref(false);
const sidebarSearchOpen = ref(false);
const userDisplayName = computed(() => ui.auth.user?.display_name?.trim() || "ChatSR");
const userRoleLabel = computed(() =>
  ui.auth.enabled && ui.auth.user
    ? ui.auth.user.role === "admin"
      ? "管理员"
      : "学生"
    : "单机模式",
);
const avatarInitial = computed(() => userDisplayName.value.slice(0, 1).toUpperCase());

function toggleSidebarSearch() {
  if (ui.sidebarCollapsed && window.innerWidth > 960) {
    ui.sidebarCollapsed = false;
    sidebarSearchOpen.value = true;
    return;
  }
  sidebarSearchOpen.value = !sidebarSearchOpen.value;
}
const userMenuOptions = computed(() => [
  {
    label: "检索生成设置",
    key: "settings",
    icon: () => h(AdjustmentsHorizontalIcon, { class: "ow-icon ow-icon-sm" }),
  },
  {
    label: "技能管理",
    key: "skills",
    icon: () => h(SparklesIcon, { class: "ow-icon ow-icon-sm" }),
  },
  ...(isAdmin()
    ? [
        {
          label: "模型 API 设置",
          key: "llm",
          icon: () => h(CpuChipIcon, { class: "ow-icon ow-icon-sm" }),
        },
      ]
    : []),
  ...(ui.auth.enabled && ui.auth.user
    ? [
        ...(isAdmin()
          ? [
              {
                label: "成员管理",
                key: "members",
                icon: () => h(UsersIcon, { class: "ow-icon ow-icon-sm" }),
              },
            ]
          : []),
        {
          label: "修改密码",
          key: "change-password",
          icon: () => h(KeyIcon, { class: "ow-icon ow-icon-sm" }),
        },
        { type: "divider", key: "d1" },
        {
          label: "退出登录",
          key: "logout",
          icon: () => h(ArrowRightOnRectangleIcon, { class: "ow-icon ow-icon-sm" }),
        },
      ]
    : []),
]);
function onUserMenuSelect(key: string) {
  if (key === "settings") {
    navigate("settings");
  } else if (key === "skills") {
    navigate("skills");
  } else if (key === "llm") {
    navigate("llm");
  } else if (key === "members") {
    navigate("members");
  } else if (key === "change-password") {
    changePwdOpen.value = true;
  } else if (key === "logout") {
    void handleLogout();
  }
}
const showWorkspace = computed(
  () => ui.auth.checked && (!ui.auth.enabled || Boolean(ui.auth.user)),
);
const isDesktop = Boolean(window.chatsrDesktop?.isElectron);

const navHistory = ref<PageKey[]>([ui.page]);
const navIndex = ref(0);
let isHistoryJumping = false;

watch(
  () => ui.page,
  (nextPage) => {
    if (isHistoryJumping) {
      isHistoryJumping = false;
      return;
    }
    if (navHistory.value[navIndex.value] === nextPage) return;
    const trimmed = navHistory.value.slice(0, navIndex.value + 1);
    trimmed.push(nextPage);
    navHistory.value = trimmed;
    navIndex.value = trimmed.length - 1;
  },
);

const canGoBack = computed(() => navIndex.value > 0);
const canGoForward = computed(() => navIndex.value < navHistory.value.length - 1);

function goBack() {
  if (!canGoBack.value) return;
  navIndex.value -= 1;
  isHistoryJumping = true;
  navigate(navHistory.value[navIndex.value]);
}

function goForward() {
  if (!canGoForward.value) return;
  navIndex.value += 1;
  isHistoryJumping = true;
  navigate(navHistory.value[navIndex.value]);
}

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
  loadAvailableLlmModels();
  loadSkills();
  if ((ui.page === "llm" || ui.page === "members") && !isAdmin()) {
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
  changePwdOpen.value = false;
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
        <header v-if="isDesktop" class="desktop-titlebar">
          <div class="desktop-titlebar-left">
            <button
              type="button"
              class="desktop-titlebar-brand"
              @click="showWorkspace && navigate('chat')"
            >
              <span class="desktop-titlebar-name brand-wordmark">
                Chat<span class="brand-wordmark-accent">SR</span>
              </span>
            </button>
            <button
              v-if="showWorkspace"
              type="button"
              class="desktop-titlebar-btn"
              :aria-label="ui.sidebarCollapsed ? '展开侧边栏' : '收起侧边栏'"
              :title="ui.sidebarCollapsed ? '展开侧边栏' : '收起侧边栏'"
              @click="toggleSidebar"
            >
              <SidebarToggleIcon />
            </button>
            <button
              v-if="showWorkspace"
              type="button"
              class="desktop-titlebar-btn"
              aria-label="后退"
              title="后退"
              :disabled="!canGoBack"
              @click="goBack"
            >
              <ArrowLeftIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            </button>
            <button
              v-if="showWorkspace"
              type="button"
              class="desktop-titlebar-btn"
              aria-label="前进"
              title="前进"
              :disabled="!canGoForward"
              @click="goForward"
            >
              <ArrowRightIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            </button>
            <button
              v-if="showWorkspace"
              type="button"
              class="desktop-titlebar-btn"
              :class="{ 'is-active': sidebarSearchOpen }"
              aria-label="搜索对话"
              title="搜索对话"
              @click="toggleSidebarSearch"
            >
              <MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            </button>
          </div>
        </header>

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
            'is-desktop': isDesktop,
          }"
        >
          <div
            v-if="ui.mobileSidebarOpen"
            class="gemini-backdrop"
            aria-hidden="true"
            @click="closeMobileSidebar"
          ></div>

          <aside class="gemini-sidebar" aria-label="主导航与会话">
            <div v-if="!isDesktop || ui.mobileSidebarOpen" class="sidebar-top">
              <button
                v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                type="button"
                class="sidebar-brand"
                @click="navigate('chat')"
              >
                <span class="sidebar-brand-name">
                  Chat<span class="brand-wordmark-accent">SR</span>
                </span>
              </button>

              <div
                v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                class="sidebar-top-actions"
              >
                <button
                  type="button"
                  class="sidebar-icon-btn"
                  :class="{ 'is-active': sidebarSearchOpen }"
                  aria-label="搜索对话"
                  title="搜索对话"
                  @click="toggleSidebarSearch"
                >
                  <MagnifyingGlassIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  class="sidebar-icon-btn"
                  aria-label="收起侧边栏"
                  title="收起侧边栏"
                  @click="toggleSidebar"
                >
                  <SidebarToggleIcon />
                </button>
                <button
                  v-if="ui.mobileSidebarOpen"
                  type="button"
                  class="sidebar-icon-btn sidebar-mobile-close"
                  aria-label="关闭侧边栏"
                  @click="closeMobileSidebar"
                >
                  <XMarkIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
                </button>
              </div>

              <button
                v-else
                type="button"
                class="sidebar-icon-btn"
                aria-label="展开侧边栏"
                title="展开侧边栏"
                @click="toggleSidebar"
              >
                <SidebarToggleIcon />
              </button>
            </div>

            <nav class="sidebar-nav" aria-label="主功能导航">
              <button
                type="button"
                class="sidebar-nav-item"
                aria-label="发起新对话"
                title="发起新对话"
                :disabled="newChatDisabled"
                @click="requestNewChat"
              >
                <PencilSquareIcon class="ow-icon ow-icon-sm sidebar-nav-icon" aria-hidden="true" />
                <span v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen" class="sidebar-nav-label">
                  发起新对话
                </span>
              </button>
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

            <div class="sidebar-body">
              <div class="sidebar-sessions-slot">
                <SidebarSessions
                  :compact="ui.sidebarCollapsed && !ui.mobileSidebarOpen"
                  :search-open="sidebarSearchOpen"
                  @close-search="sidebarSearchOpen = false"
                />
              </div>
            </div>

            <div class="sidebar-bottom">
              <div class="sidebar-profile-row">
                <div class="sidebar-profile-left">
                  <span class="sidebar-avatar" aria-hidden="true">{{ avatarInitial }}</span>
                  <div
                    v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen"
                    class="sidebar-profile-meta"
                  >
                    <span class="sidebar-profile-name">{{ userDisplayName }}</span>
                    <span class="sidebar-profile-role">{{ userRoleLabel }}</span>
                  </div>
                </div>
                <template v-if="!ui.sidebarCollapsed || ui.mobileSidebarOpen">
                  <NDropdown
                    trigger="click"
                    placement="top-end"
                    :options="userMenuOptions"
                    @select="onUserMenuSelect"
                  >
                    <button
                      type="button"
                      class="sidebar-icon-btn"
                      title="设置"
                      aria-label="设置"
                    >
                      <Cog6ToothIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
                    </button>
                  </NDropdown>
                </template>
              </div>
            </div>
            <ChangePasswordModal v-model:show="changePwdOpen" />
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
              <span class="mobile-page-brand brand-wordmark">
                Chat<span class="brand-wordmark-accent">SR</span>
              </span>
            </div>

            <KeepAlive include="ChatPage">
              <ChatPage v-if="ui.page === 'chat'" />
            </KeepAlive>
            <div v-if="ui.page !== 'chat'" class="page-scroll">
              <SettingsPage v-if="ui.page === 'settings'" />
              <LlmSettingsPage v-else-if="ui.page === 'llm'" />
              <KbPage v-else-if="ui.page === 'kb'" />
              <PersonalKbPage v-else-if="ui.page === 'personal_kb'" />
              <SkillsPage v-else-if="ui.page === 'skills'" />
              <MembersPage v-else-if="ui.page === 'members' && isAdmin()" />
            </div>
          </main>
        </div>
      </NMessageProvider>
    </NDialogProvider>
  </NConfigProvider>
</template>

<style scoped>
.desktop-titlebar {
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 144px 0 12px;
  background: #f0f4f9;
  border-bottom: 1px solid #e3e8ef;
  -webkit-app-region: drag;
  user-select: none;
}

.desktop-titlebar-left {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.desktop-titlebar-btn,
.desktop-titlebar-brand {
  -webkit-app-region: no-drag;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 28px;
  padding: 0 7px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease, opacity 0.14s ease;
}

.desktop-titlebar-btn:hover:not(:disabled),
.desktop-titlebar-brand:hover {
  background: rgba(31, 31, 31, 0.06);
  color: var(--chatsr-text);
}

.desktop-titlebar-btn.is-active {
  background: rgba(26, 115, 232, 0.1);
  color: var(--chatsr-accent);
}

.desktop-titlebar-btn:disabled {
  opacity: 0.36;
  cursor: default;
}

.desktop-titlebar-name {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.25px;
  color: var(--chatsr-text);
}

.gemini-shell.is-desktop {
  height: calc(100vh - 38px);
  min-height: calc(100vh - 38px);
}

.gemini-shell.is-desktop .gemini-sidebar {
  padding-top: 10px;
}
</style>
