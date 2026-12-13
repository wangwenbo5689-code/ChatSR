<script setup lang="ts">
import { NButton, NInput, NModal, NSelect, NTag, useDialog, useMessage } from "naive-ui";
import { ref, watch } from "vue";

import {
  createMember,
  deleteMember,
  fetchMembers,
  updateInviteCode,
  updateMember,
  type AdminUserItem,
} from "../api/auth";
import { ui } from "../state";

const props = defineProps<{
  show: boolean;
}>();

const emit = defineEmits<{
  (e: "update:show", value: boolean): void;
}>();

const messageApi = useMessage();
const dialog = useDialog();

const loading = ref(false);
const members = ref<AdminUserItem[]>([]);
const inviteCode = ref("");
const savingCode = ref(false);

const newUsername = ref("");
const newDisplayName = ref("");
const newPassword = ref("");
const newRole = ref<"member" | "admin">("member");
const creating = ref(false);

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

watch(
  () => props.show,
  (visible) => {
    if (visible) void loadMembers();
  },
);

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
      role: newRole.value,
    });
    newUsername.value = "";
    newDisplayName.value = "";
    newPassword.value = "";
    newRole.value = "member";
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

function confirmDelete(item: AdminUserItem) {
  dialog.warning({
    title: "删除成员账号",
    content: `确定移除「${item.display_name} (${item.username})」？其会话与个人笔记将不再可登录访问。`,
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
</script>

<template>
  <NModal
    :show="show"
    preset="card"
    style="width: 640px; max-width: 94vw"
    title="课题组成员与权限管理"
    @update:show="emit('update:show', $event)"
  >
    <div class="member-section">
      <div class="section-head">学生自助注册邀请码</div>
      <div class="invite-row">
        <NInput v-model:value="inviteCode" placeholder="4-32 位邀请码" />
        <NButton type="primary" secondary :loading="savingCode" @click="saveInvite">
          保存邀请码
        </NButton>
      </div>
    </div>

    <div class="member-section">
      <div class="section-head">快速新增成员</div>
      <div class="add-grid">
        <NInput v-model:value="newUsername" placeholder="用户名" />
        <NInput v-model:value="newDisplayName" placeholder="姓名（可选）" />
        <NInput v-model:value="newPassword" type="password" placeholder="初始密码（>=6位）" />
        <NSelect
          v-model:value="newRole"
          :options="[
            { label: '学生 (member)', value: 'member' },
            { label: '管理员 (admin)', value: 'admin' },
          ]"
        />
        <NButton type="primary" :loading="creating" @click="addMember">添加</NButton>
      </div>
    </div>

    <div class="member-section">
      <div class="section-head">当前成员（{{ members.length }}）</div>
      <div v-if="loading" class="member-empty">加载中…</div>
      <div v-else class="member-list">
        <div v-for="item in members" :key="item.user_id" class="member-row">
          <div class="member-info">
            <span class="member-name">{{ item.display_name }}</span>
            <span class="member-uname">@{{ item.username }}</span>
            <NTag size="small" :type="item.role === 'admin' ? 'info' : 'default'" round>
              {{ item.role === "admin" ? "管理员" : "学生" }}
            </NTag>
            <NTag v-if="!item.is_active" size="small" type="error" round>已禁用</NTag>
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
    </div>
  </NModal>
</template>

<style scoped>
.member-section + .member-section {
  margin-top: 18px;
  padding-top: 16px;
  border-top: 1px solid #eef2f6;
}

.section-head {
  font-size: 13px;
  font-weight: 600;
  color: #444746;
  margin-bottom: 10px;
}

.invite-row {
  display: flex;
  gap: 10px;
}

.add-grid {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr 130px auto;
  gap: 8px;
}

.member-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 260px;
  overflow-y: auto;
}

.member-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 8px 12px;
  border-radius: 12px;
  background: #f8fafc;
}

.member-info {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex-wrap: wrap;
}

.member-name {
  font-weight: 600;
  color: #0f172a;
}

.member-uname {
  font-size: 13px;
  color: #64748b;
}

.member-actions {
  display: flex;
  align-items: center;
  gap: 4px;
  flex: none;
}

.member-empty {
  color: #64748b;
  font-size: 13px;
  padding: 12px 0;
}

@media (max-width: 680px) {
  .add-grid {
    grid-template-columns: 1fr 1fr;
  }
}
</style>
