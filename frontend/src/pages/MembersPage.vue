<script setup lang="ts">
import { NButton, NCard, NInput, NModal, NSelect, NTag, useDialog, useMessage } from "naive-ui";
import { onMounted, ref } from "vue";
import {
  ArrowPathIcon,
  ClipboardDocumentIcon,
  KeyIcon,
  PlusIcon,
  TicketIcon,
  UserPlusIcon,
  UsersIcon,
} from "@heroicons/vue/24/outline";

import InfoTip from "../components/InfoTip.vue";
import PageHeader from "../components/PageHeader.vue";
import {
  createMember,
  deleteMember,
  fetchMembers,
  updateInviteCode,
  updateMember,
  type AdminUserItem,
} from "../api/auth";
import { copyToClipboard } from "../lib/clipboard";
import { formatTime, ui } from "../state";

const messageApi = useMessage();
const dialog = useDialog();

const loading = ref(false);
const members = ref<AdminUserItem[]>([]);
const inviteCode = ref("");
const savingCode = ref(false);

const newUsername = ref("");
const newDisplayName = ref("");
const newPassword = ref("");
const newRole = ref<"member" | "admin" | null>(null);
const creating = ref(false);
const formUnlocked = ref(false);

const resetModalOpen = ref(false);
const resetTarget = ref<AdminUserItem | null>(null);
const resetPasswordValue = ref("");
const resetting = ref(false);

function unlockForm() {
  if (!formUnlocked.value) formUnlocked.value = true;
}

async function loadMembers() {
  loading.value = true;
  try {
    const data = await fetchMembers();
    members.value = data.users;
    inviteCode.value = data.invite_code;
    ui.auth.inviteCode = data.invite_code;
  } catch (error) {
    messageApi.error((error as Error)?.message || "加载课题组成员失败");
  } finally {
    loading.value = false;
  }
}

async function copyInviteCode() {
  const clean = inviteCode.value.trim();
  if (!clean) return;
  const ok = await copyToClipboard(clean);
  if (ok) {
    messageApi.success("已复制课题组邀请码");
  } else {
    messageApi.error("复制失败");
  }
}

async function saveInvite() {
  const clean = inviteCode.value.trim();
  if (clean.length < 4) {
    messageApi.warning("邀请码至少 4 个字符");
    return;
  }
  savingCode.value = true;
  try {
    const res = await updateInviteCode(clean);
    inviteCode.value = res.invite_code;
    ui.auth.inviteCode = res.invite_code;
    messageApi.success("邀请码已更新");
  } catch (error) {
    messageApi.error((error as Error)?.message || "更新邀请码失败");
  } finally {
    savingCode.value = false;
  }
}

async function addMember() {
  if (!newUsername.value.trim() || !newPassword.value) {
    messageApi.warning("请填写用户名与初始密码");
    return;
  }
  creating.value = true;
  try {
    await createMember({
      username: newUsername.value.trim(),
      password: newPassword.value,
      display_name: newDisplayName.value.trim(),
      role: newRole.value ?? "member",
    });
    newUsername.value = "";
    newDisplayName.value = "";
    newPassword.value = "";
    newRole.value = null;
    await loadMembers();
    messageApi.success("成员账号已创建");
  } catch (error) {
    messageApi.error((error as Error)?.message || "创建成员失败");
  } finally {
    creating.value = false;
  }
}

async function toggleActive(item: AdminUserItem) {
  try {
    await updateMember(item.user_id, { is_active: !item.is_active });
    await loadMembers();
    messageApi.success(item.is_active ? "已禁用该账号" : "已启用该账号");
  } catch (error) {
    messageApi.error((error as Error)?.message || "更新状态失败");
  }
}

async function toggleRole(item: AdminUserItem) {
  const nextRole = item.role === "admin" ? "member" : "admin";
  try {
    await updateMember(item.user_id, { role: nextRole });
    await loadMembers();
    messageApi.success("成员角色已更新");
  } catch (error) {
    messageApi.error((error as Error)?.message || "更新角色失败");
  }
}

function openResetPassword(item: AdminUserItem) {
  resetTarget.value = item;
  resetPasswordValue.value = "";
  resetModalOpen.value = true;
}

async function confirmResetPassword() {
  if (!resetTarget.value) return;
  if (resetPasswordValue.value.length < 6) {
    messageApi.warning("新密码至少 6 位字符");
    return;
  }
  resetting.value = true;
  try {
    await updateMember(resetTarget.value.user_id, { password: resetPasswordValue.value });
    resetModalOpen.value = false;
    messageApi.success(`已重置「${resetTarget.value.display_name}」的密码`);
  } catch (error) {
    messageApi.error((error as Error)?.message || "重置密码失败");
  } finally {
    resetting.value = false;
  }
}

function confirmDelete(item: AdminUserItem) {
  dialog.warning({
    title: "删除成员账号",
    content: `确定移除「${item.display_name} (@${item.username})」？其会话与个人笔记将不再可登录访问。`,
    positiveText: "移除",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        await deleteMember(item.user_id);
        await loadMembers();
        messageApi.success("成员已移除");
      } catch (error) {
        messageApi.error((error as Error)?.message || "移除失败");
      }
    },
  });
}

onMounted(() => {
  void loadMembers();
});
</script>

<template>
  <div class="page members-page">
    <PageHeader
      kicker="LAB MEMBERS · 课题组成员"
      title="成员管理"
      :icon="UsersIcon"
      tip="管理课题组邀请码、学生账号与角色权限"
    >
      <template #actions>
        <NButton class="head-btn" size="small" secondary :loading="loading" @click="loadMembers">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-sm" aria-hidden="true" /></template>
          刷新
        </NButton>
      </template>
    </PageHeader>

    <div class="members-top-grid">
      <NCard class="members-card" size="small">
        <template #header>
          <div class="card-head-title">
            <TicketIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            <span>学生自助注册邀请码</span>
            <InfoTip text="将邀请码发给课题组学生，学生可在登录页自助注册并隔离个人会话与笔记。" />
          </div>
        </template>
        <div class="invite-body">
          <div class="invite-row">
            <NInput
              v-model:value="inviteCode"
              placeholder="输入 4-32 位邀请码"
              :input-props="{ autocomplete: 'off', name: 'chatsr_lab_invite_code' }"
            />
            <NButton secondary @click="copyInviteCode">
              <template #icon>
                <ClipboardDocumentIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
              </template>
              复制
            </NButton>
            <NButton type="primary" :loading="savingCode" @click="saveInvite">保存</NButton>
          </div>
        </div>
      </NCard>

      <NCard class="members-card" size="small">
        <template #header>
          <div class="card-head-title">
            <UserPlusIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
            <span>快速新增成员</span>
            <InfoTip text="由管理员直接创建课题组成员账号；不选角色时默认为学生。" />
          </div>
        </template>
        <form class="add-grid" autocomplete="off" @submit.prevent="addMember">
          <NInput
            v-model:value="newUsername"
            placeholder="用户名（必填）"
            :input-props="{
              autocomplete: 'off',
              name: 'chatsr_add_member_username',
              readonly: !formUnlocked,
            }"
            @focus="unlockForm"
            @mousedown="unlockForm"
          />
          <NInput
            v-model:value="newDisplayName"
            placeholder="姓名 / 昵称（可选）"
            :input-props="{
              autocomplete: 'off',
              name: 'chatsr_add_member_display',
              readonly: !formUnlocked,
            }"
            @focus="unlockForm"
            @mousedown="unlockForm"
          />
          <NInput
            v-model:value="newPassword"
            type="password"
            show-password-on="click"
            placeholder="初始密码（>=6位）"
            :input-props="{
              autocomplete: 'new-password',
              name: 'chatsr_add_member_password',
              readonly: !formUnlocked,
            }"
            @focus="unlockForm"
            @mousedown="unlockForm"
          />
          <NSelect
            v-model:value="newRole"
            clearable
            placeholder="选择角色（默认学生）"
            :options="[
              { label: '学生 (member)', value: 'member' },
              { label: '管理员 (admin)', value: 'admin' },
            ]"
          />
          <div class="add-actions">
            <NButton type="primary" attr-type="submit" :loading="creating">
              <template #icon><PlusIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
              创建账号
            </NButton>
          </div>
        </form>
      </NCard>
    </div>

    <NCard class="members-list-card" size="small">
      <template #header>
        <div class="card-head-title">
          <UsersIcon class="ow-icon ow-icon-sm" aria-hidden="true" />
          <span>课题组成员清单</span>
          <span class="list-count">{{ members.length }} 人</span>
        </div>
      </template>

      <div v-if="loading && !members.length" class="members-empty">加载中…</div>
      <div v-else-if="!members.length" class="members-empty">暂无成员记录</div>
      <div v-else class="members-list">
        <div v-for="item in members" :key="item.user_id" class="member-row">
          <div class="member-main">
            <span class="member-avatar" aria-hidden="true">
              {{ (item.display_name || item.username).slice(0, 1).toUpperCase() }}
            </span>
            <div class="member-meta">
              <div class="member-title-row">
                <span class="member-name">{{ item.display_name }}</span>
                <span class="member-uname">@{{ item.username }}</span>
                <NTag size="small" :type="item.role === 'admin' ? 'info' : 'default'" round>
                  {{ item.role === "admin" ? "管理员" : "学生" }}
                </NTag>
                <NTag v-if="!item.is_active" size="small" type="error" round>已禁用</NTag>
              </div>
              <div class="member-time">创建于 {{ formatTime(item.created_at) }}</div>
            </div>
          </div>

          <div class="member-actions">
            <NButton
              size="tiny"
              quaternary
              :disabled="item.user_id === ui.auth.user?.user_id"
              @click="toggleRole(item)"
            >
              {{ item.role === "admin" ? "设为学生" : "设为管理员" }}
            </NButton>
            <NButton size="tiny" quaternary @click="openResetPassword(item)">
              <template #icon><KeyIcon class="ow-icon ow-icon-xs" aria-hidden="true" /></template>
              重置密码
            </NButton>
            <NButton
              size="tiny"
              quaternary
              :disabled="item.user_id === ui.auth.user?.user_id"
              @click="toggleActive(item)"
            >
              {{ item.is_active ? "禁用" : "启用" }}
            </NButton>
            <NButton
              size="tiny"
              quaternary
              type="error"
              :disabled="item.user_id === ui.auth.user?.user_id"
              @click="confirmDelete(item)"
            >
              移除
            </NButton>
          </div>
        </div>
      </div>
    </NCard>

    <NModal
      v-model:show="resetModalOpen"
      preset="card"
      style="width: 400px"
      :title="`重置密码 · ${resetTarget?.display_name || ''}`"
    >
      <NInput
        v-model:value="resetPasswordValue"
        type="password"
        show-password-on="click"
        placeholder="输入新密码（至少 6 位）"
        :input-props="{ autocomplete: 'new-password' }"
        @keydown.enter.prevent="confirmResetPassword"
      />
      <div class="modal-actions">
        <NButton size="small" quaternary @click="resetModalOpen = false">取消</NButton>
        <NButton size="small" type="primary" :loading="resetting" @click="confirmResetPassword">
          确认重置
        </NButton>
      </div>
    </NModal>
  </div>
</template>

<style scoped>
.members-top-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.45fr);
  gap: 20px;
  align-items: stretch;
  margin-bottom: 20px;
}

.members-card {
  height: 100%;
}

.card-head-title {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 15px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.invite-body {
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-height: 86px;
}

.invite-row {
  display: flex;
  gap: 8px;
  align-items: center;
}

.add-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.add-actions {
  grid-column: 1 / -1;
  display: flex;
  justify-content: flex-start;
  margin-top: 2px;
}

.list-count {
  font-size: 13px;
  font-weight: 400;
  color: var(--chatsr-text-secondary);
}

.members-empty {
  padding: 24px 0;
  text-align: center;
  font-size: 14px;
  color: var(--chatsr-text-secondary);
}

.members-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.member-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 14px;
  border-radius: 14px;
  background: #f8fafc;
  border: 1px solid #eef2f6;
}

.member-main {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.member-avatar {
  flex: none;
  width: 36px;
  height: 36px;
  border-radius: 999px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--chatsr-accent-soft);
  color: var(--chatsr-on-accent-soft);
  font-size: 14px;
  font-weight: 600;
}

.member-meta {
  min-width: 0;
}

.member-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.member-name {
  font-size: 14px;
  font-weight: 600;
  color: var(--chatsr-text);
}

.member-uname {
  font-size: 13px;
  color: var(--chatsr-text-secondary);
}

.member-time {
  margin-top: 2px;
  font-size: 12px;
  color: var(--chatsr-text-secondary);
}

.member-actions {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  flex: none;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 14px;
}

@media (max-width: 960px) {
  .members-top-grid {
    grid-template-columns: minmax(0, 1fr);
  }

  .member-row {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
