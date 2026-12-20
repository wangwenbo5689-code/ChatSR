<script setup lang="ts">
import { NButton, NInput, NModal, useMessage } from "naive-ui";
import { ref, watch } from "vue";

import { changePassword } from "../api/auth";

const props = defineProps<{
  show: boolean;
}>();

const emit = defineEmits<{
  (e: "update:show", value: boolean): void;
}>();

const messageApi = useMessage();
const oldPassword = ref("");
const newPassword = ref("");
const confirmPassword = ref("");
const submitting = ref(false);

watch(
  () => props.show,
  (visible) => {
    if (visible) {
      oldPassword.value = "";
      newPassword.value = "";
      confirmPassword.value = "";
    }
  },
);

async function submit() {
  if (!oldPassword.value || !newPassword.value) {
    messageApi.warning("请输入原密码与新密码");
    return;
  }
  if (newPassword.value.length < 6) {
    messageApi.warning("新密码至少 6 位字符");
    return;
  }
  if (newPassword.value !== confirmPassword.value) {
    messageApi.warning("两次输入的新密码不一致");
    return;
  }
  submitting.value = true;
  try {
    await changePassword({
      old_password: oldPassword.value,
      new_password: newPassword.value,
    });
    emit("update:show", false);
    messageApi.success("密码修改成功");
  } catch (error) {
    messageApi.error((error as Error)?.message || "修改密码失败");
  } finally {
    submitting.value = false;
  }
}
</script>

<template>
  <NModal
    :show="show"
    preset="card"
    style="width: 400px; max-width: 92vw"
    title="修改登录密码"
    @update:show="emit('update:show', $event)"
  >
    <form class="pwd-form" @submit.prevent="submit">
      <div class="pwd-field">
        <label class="pwd-label">原密码</label>
        <NInput
          v-model:value="oldPassword"
          type="password"
          show-password-on="click"
          placeholder="输入当前密码"
          autocomplete="current-password"
        />
      </div>
      <div class="pwd-field">
        <label class="pwd-label">新密码</label>
        <NInput
          v-model:value="newPassword"
          type="password"
          show-password-on="click"
          placeholder="至少 6 位字符"
          autocomplete="new-password"
        />
      </div>
      <div class="pwd-field">
        <label class="pwd-label">确认新密码</label>
        <NInput
          v-model:value="confirmPassword"
          type="password"
          show-password-on="click"
          placeholder="再次输入新密码"
          autocomplete="new-password"
        />
      </div>
      <div class="pwd-actions">
        <NButton size="small" quaternary @click="emit('update:show', false)">取消</NButton>
        <NButton size="small" type="primary" attr-type="submit" :loading="submitting">
          保存新密码
        </NButton>
      </div>
    </form>
  </NModal>
</template>

<style scoped>
.pwd-form {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.pwd-field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.pwd-label {
  font-size: 13px;
  font-weight: 500;
  color: var(--chatsr-text-secondary);
}

.pwd-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 4px;
}
</style>
