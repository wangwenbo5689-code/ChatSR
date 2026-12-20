<script setup lang="ts">
import { NButton, NInput, useMessage } from "naive-ui";
import { ref } from "vue";

import { loginWithPassword, registerWithInvite, setupAdmin } from "../api/auth";
import { ui } from "../state";

const emit = defineEmits<{
  (e: "authenticated"): void;
}>();

const messageApi = useMessage();

const tab = ref<"login" | "register">("login");
const username = ref("");
const displayName = ref("");
const password = ref("");
const inviteCode = ref("");
const submitting = ref(false);

async function submitForm() {
  const cleanUser = username.value.trim();
  const rawPwd = password.value;
  if (!cleanUser || !rawPwd) {
    messageApi.warning("请输入用户名和密码");
    return;
  }

  submitting.value = true;
  try {
    if (ui.auth.needsSetup) {
      const res = await setupAdmin({
        username: cleanUser,
        password: rawPwd,
        display_name: displayName.value.trim(),
      });
      ui.auth.needsSetup = false;
      ui.auth.user = res.user;
      ui.auth.inviteCode = res.invite_code ?? "";
      messageApi.success("课题组管理员初始化成功");
      emit("authenticated");
      return;
    }

    if (tab.value === "register") {
      const cleanCode = inviteCode.value.trim();
      if (!cleanCode) {
        messageApi.warning("请输入课题组邀请码");
        return;
      }
      const res = await registerWithInvite({
        username: cleanUser,
        password: rawPwd,
        invite_code: cleanCode,
        display_name: displayName.value.trim(),
      });
      ui.auth.user = res.user;
      messageApi.success("注册成功，欢迎加入课题组");
      emit("authenticated");
      return;
    }

    const res = await loginWithPassword({
      username: cleanUser,
      password: rawPwd,
    });
    ui.auth.user = res.user;
    ui.auth.inviteCode = res.invite_code ?? "";
    emit("authenticated");
  } catch (error) {
    messageApi.error((error as Error)?.message || "认证失败");
  } finally {
    submitting.value = false;
  }
}
</script>

<template>
  <div class="auth-gate">
    <div class="auth-card">
      <div class="auth-brand">
        <div>
          <h1 class="auth-title brand-wordmark">
            Chat<span class="brand-wordmark-accent">SR</span>
          </h1>
          <p class="auth-subtitle">
            {{
              ui.auth.needsSetup
                ? "首次使用 · 初始化课题组管理员账号"
                : "课题组多用户科研文献工作台"
            }}
          </p>
        </div>
      </div>

      <div v-if="!ui.auth.needsSetup" class="auth-tabs" role="tablist">
        <button
          type="button"
          class="auth-tab"
          :class="{ active: tab === 'login' }"
          @click="tab = 'login'"
        >
          账号登录
        </button>
        <button
          type="button"
          class="auth-tab"
          :class="{ active: tab === 'register' }"
          @click="tab = 'register'"
        >
          学生注册
        </button>
      </div>

      <form class="auth-form" @submit.prevent="submitForm">
        <div class="auth-field">
          <label class="auth-label" for="chatsr-auth-user">用户名</label>
          <NInput
            id="chatsr-auth-user"
            v-model:value="username"
            placeholder="字母、数字或下划线（如 zhangsan）"
            autocomplete="username"
          />
        </div>

        <div v-if="ui.auth.needsSetup || tab === 'register'" class="auth-field">
          <label class="auth-label" for="chatsr-auth-name">姓名 / 昵称（可选）</label>
          <NInput
            id="chatsr-auth-name"
            v-model:value="displayName"
            placeholder="例如：张三"
          />
        </div>

        <div class="auth-field">
          <label class="auth-label" for="chatsr-auth-pwd">密码</label>
          <NInput
            id="chatsr-auth-pwd"
            v-model:value="password"
            type="password"
            show-password-on="click"
            placeholder="至少 6 位字符"
            :autocomplete="tab === 'login' && !ui.auth.needsSetup ? 'current-password' : 'new-password'"
          />
        </div>

        <div v-if="!ui.auth.needsSetup && tab === 'register'" class="auth-field">
          <label class="auth-label" for="chatsr-auth-code">课题组邀请码</label>
          <NInput
            id="chatsr-auth-code"
            v-model:value="inviteCode"
            placeholder="向课题组管理员获取邀请码"
          />
        </div>

        <NButton
          type="primary"
          attr-type="submit"
          block
          size="large"
          :loading="submitting"
          class="auth-submit"
        >
          {{
            ui.auth.needsSetup
              ? "创建管理员并进入工作台"
              : tab === "register"
                ? "注册并登录"
                : "登录"
          }}
        </NButton>
      </form>
    </div>
  </div>
</template>

<style scoped>
.auth-gate {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background: linear-gradient(155deg, #f5f8fd 0%, #ffffff 55%, #eef4fc 100%);
}

.auth-card {
  width: 100%;
  max-width: 410px;
  padding: 32px 30px;
  border-radius: 24px;
  background: #ffffff;
  border: 1px solid #e3e8ef;
  box-shadow: 0 18px 50px rgba(15, 23, 42, 0.06);
}

.auth-brand {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 24px;
}

.auth-title {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  color: #0f172a;
  line-height: 1.2;
}

.auth-subtitle {
  margin: 4px 0 0;
  font-size: 13px;
  color: #5f6368;
}

.auth-tabs {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 6px;
  padding: 4px;
  border-radius: 999px;
  background: #f0f4f9;
  margin-bottom: 20px;
}

.auth-tab {
  height: 36px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: #444746;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease;
}

.auth-tab.active {
  background: #ffffff;
  color: #1a73e8;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
}

.auth-form {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.auth-field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.auth-label {
  font-size: 13px;
  font-weight: 500;
  color: #444746;
}

.auth-submit {
  margin-top: 6px;
}
</style>
