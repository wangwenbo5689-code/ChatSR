<script setup lang="ts">
import {
  NButton,
  NForm,
  NFormItem,
  NInput,
  NInputNumber,
  NModal,
  NSelect,
  NSwitch,
  NTag,
  useDialog,
  useMessage,
} from "naive-ui";
import { computed, onMounted, reactive, ref } from "vue";
import {
  ArrowPathIcon,
  CheckIcon,
  MagnifyingGlassIcon,
  PencilIcon,
  PlusIcon,
  SparklesIcon,
  TrashIcon,
} from "@heroicons/vue/24/outline";

import {
  createSkill,
  deleteSkill,
  fetchSkills,
  reloadSkills,
  toggleSkill,
  updateSkill,
  type AcademicSkill,
} from "../api/system";
import { loadSkills } from "../bootstrap";
import PageHeader from "../components/PageHeader.vue";
import { isAdmin, navigate, setActiveSkillId, ui } from "../state";

const messageApi = useMessage();
const dialog = useDialog();

const loading = ref(false);
const reloading = ref(false);
const keyword = ref("");
const items = ref<AcademicSkill[]>([]);
const togglingId = ref<string | null>(null);

const editorOpen = ref(false);
const editorMode = ref<"create" | "edit" | "view">("create");
const saving = ref(false);

const form = reactive({
  id: "",
  name: "",
  short_label: "",
  description: "",
  recommended_modes: [] as string[],
  temperature_hint: null as number | null,
  prompt: "",
  enabled: true,
});

const MODE_OPTIONS = [
  { label: "自主研究（research）", value: "research" },
  { label: "文献库问答（kb_qa）", value: "kb_qa" },
  { label: "多篇对比（comparison）", value: "comparison" },
  { label: "单篇精读（reading）", value: "reading" },
  { label: "附件问答（attachment）", value: "attachment" },
  { label: "纯模型对话（direct）", value: "direct" },
];

const filteredSkills = computed(() => {
  const q = keyword.value.trim().toLowerCase();
  if (!q) return items.value;
  return items.value.filter(
    (s) =>
      s.name.toLowerCase().includes(q) ||
      s.id.toLowerCase().includes(q) ||
      (s.description || "").toLowerCase().includes(q),
  );
});

async function refreshList() {
  loading.value = true;
  try {
    const res = await fetchSkills({ includePrompt: true, includeDisabled: true });
    items.value = res.skills || [];
  } catch (err) {
    messageApi.error(err instanceof Error ? err.message : "加载技能列表失败");
  } finally {
    loading.value = false;
  }
}

async function handleReload() {
  if (reloading.value) return;
  reloading.value = true;
  try {
    const res = await reloadSkills();
    items.value = res.skills || [];
    await loadSkills();
    messageApi.success(`已重新扫描（共 ${items.value.length} 个技能）`);
  } catch (err) {
    messageApi.error(err instanceof Error ? err.message : "重新扫描失败");
  } finally {
    reloading.value = false;
  }
}

function openCreate() {
  editorMode.value = "create";
  form.id = "";
  form.name = "";
  form.short_label = "";
  form.description = "";
  form.recommended_modes = ["kb_qa"];
  form.temperature_hint = 0.3;
  form.prompt = "";
  form.enabled = true;
  editorOpen.value = true;
}

function openEdit(skill: AcademicSkill) {
  editorMode.value = isAdmin() ? "edit" : "view";
  form.id = skill.id;
  form.name = skill.name;
  form.short_label = skill.short_label || "";
  form.description = skill.description || "";
  form.recommended_modes = [...(skill.recommended_modes || [])];
  form.temperature_hint = skill.temperature_hint ?? null;
  form.prompt = skill.prompt || "";
  form.enabled = skill.enabled ?? true;
  editorOpen.value = true;
}

async function handleSave() {
  if (saving.value || editorMode.value === "view") return;
  saving.value = true;
  const payload = {
    id: form.id.trim().toLowerCase(),
    name: form.name.trim(),
    short_label: form.short_label.trim(),
    description: form.description.trim(),
    recommended_modes: [...form.recommended_modes],
    temperature_hint: form.temperature_hint,
    prompt: form.prompt.trim(),
    enabled: form.enabled,
  };
  try {
    const res =
      editorMode.value === "create"
        ? await createSkill(payload)
        : await updateSkill(payload.id, payload);
    items.value = res.skills || [];
    await loadSkills();
    editorOpen.value = false;
    messageApi.success(`已保存技能「${res.skill.name}」`);
  } catch (err) {
    messageApi.error(err instanceof Error ? err.message : "保存技能失败");
  } finally {
    saving.value = false;
  }
}

async function handleToggle(skill: AcademicSkill, nextEnabled: boolean) {
  if (togglingId.value) return;
  togglingId.value = skill.id;
  try {
    const res = await toggleSkill(skill.id, nextEnabled);
    items.value = res.skills || [];
    await loadSkills();
    messageApi.success(nextEnabled ? `已启用「${skill.name}」` : `已停用「${skill.name}」`);
  } catch (err) {
    messageApi.error(err instanceof Error ? err.message : "切换状态失败");
  } finally {
    togglingId.value = null;
  }
}

function confirmDelete(skill: AcademicSkill) {
  dialog.warning({
    title: "删除科研技能",
    content: `确定删除技能「${skill.name}」（${skill.id}）？将移除对应的 SKILL.md 文件。`,
    positiveText: "删除",
    negativeText: "取消",
    onPositiveClick: async () => {
      try {
        const res = await deleteSkill(skill.id);
        items.value = res.skills || [];
        await loadSkills();
        messageApi.success(`已删除「${skill.name}」`);
      } catch (err) {
        messageApi.error(err instanceof Error ? err.message : "删除失败");
      }
    },
  });
}

function toggleActiveForChat(skill: AcademicSkill) {
  if (ui.activeSkillId === skill.id) {
    setActiveSkillId("");
    messageApi.info("已取消激活当前技能");
    return;
  }
  if (skill.enabled === false) {
    messageApi.warning("该技能当前已停用，请先启用");
    return;
  }
  setActiveSkillId(skill.id);
  messageApi.success(`已在对话中激活「${skill.name}」`);
  navigate("chat");
}

onMounted(() => {
  void refreshList();
});
</script>

<template>
  <div class="skills-page">
    <PageHeader
      kicker="SKILL REGISTRY"
      title="技能管理"
      :icon="SparklesIcon"
      tip="管理 skills/*/SKILL.md 科研写作与审稿技能，支持启用/停用、编辑提示词及在对话中激活使用"
    >
      <template #actions>
        <NButton v-if="isAdmin()" size="small" :loading="reloading" @click="handleReload">
          <template #icon><ArrowPathIcon class="ow-icon ow-icon-xs" /></template>
          重新扫描
        </NButton>
        <NButton v-if="isAdmin()" type="primary" size="small" @click="openCreate">
          <template #icon><PlusIcon class="ow-icon ow-icon-xs" /></template>
          新建技能
        </NButton>
      </template>
    </PageHeader>

    <div class="skills-toolbar">
      <NInput
        v-model:value="keyword"
        clearable
        placeholder="搜索技能名称、ID 或简介…"
        class="skills-search"
      >
        <template #prefix>
          <MagnifyingGlassIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
        </template>
      </NInput>
      <span class="skills-count">共 {{ filteredSkills.length }} 个技能</span>
    </div>

    <div v-if="loading && !items.length" class="skills-empty">正在加载技能列表…</div>
    <div v-else-if="!filteredSkills.length" class="skills-empty">暂无匹配的技能</div>

    <div v-else class="skills-grid">
      <article
        v-for="skill in filteredSkills"
        :key="skill.id"
        class="skill-card"
        :class="{
          'is-active': ui.activeSkillId === skill.id,
          'is-disabled': skill.enabled === false,
        }"
      >
        <div class="skill-card-head">
          <div class="skill-title-row">
            <SparklesIcon class="ow-icon ow-icon-sm skill-icon" aria-hidden="true" />
            <h3 class="skill-name">{{ skill.name }}</h3>
            <NTag size="small" :bordered="false" :type="skill.is_builtin ? 'info' : 'success'">
              {{ skill.is_builtin ? "内置" : "自定义" }}
            </NTag>
          </div>
          <NSwitch
            v-if="isAdmin()"
            size="small"
            :value="skill.enabled !== false"
            :loading="togglingId === skill.id"
            @update:value="(val) => handleToggle(skill, val)"
          />
        </div>

        <p class="skill-id">{{ skill.id }}</p>
        <p class="skill-desc">{{ skill.description || "暂无简介" }}</p>

        <div class="skill-tags">
          <span v-for="mode in skill.recommended_modes" :key="mode" class="skill-mode-chip">
            {{ mode }}
          </span>
          <span v-if="skill.temperature_hint !== null" class="skill-mode-chip">
            temp {{ skill.temperature_hint }}
          </span>
        </div>

        <div class="skill-card-actions">
          <NButton
            size="small"
            :type="ui.activeSkillId === skill.id ? 'primary' : 'default'"
            :disabled="skill.enabled === false"
            @click="toggleActiveForChat(skill)"
          >
            <template #icon><CheckIcon class="ow-icon ow-icon-xs" /></template>
            {{ ui.activeSkillId === skill.id ? "已激活（点击取消）" : "在对话中使用" }}
          </NButton>

          <div class="skill-card-right">
            <NButton size="small" quaternary @click="openEdit(skill)">
              <template #icon><PencilIcon class="ow-icon ow-icon-xs" /></template>
              {{ isAdmin() ? "编辑" : "查看" }}
            </NButton>
            <NButton
              v-if="isAdmin()"
              size="small"
              quaternary
              type="error"
              @click="confirmDelete(skill)"
            >
              <template #icon><TrashIcon class="ow-icon ow-icon-xs" /></template>
            </NButton>
          </div>
        </div>
      </article>
    </div>

    <NModal
      v-model:show="editorOpen"
      preset="card"
      :title="
        editorMode === 'create' ? '新建科研技能' : editorMode === 'edit' ? '编辑科研技能' : '查看技能详情'
      "
      style="width: min(680px, 92vw)"
    >
      <NForm label-placement="top" size="small">
        <div class="editor-row">
          <NFormItem label="技能 ID（目录名）" required style="flex: 1">
            <NInput
              v-model:value="form.id"
              :disabled="editorMode !== 'create'"
              placeholder="例如 paper-summary"
            />
          </NFormItem>
          <NFormItem label="显示名称" required style="flex: 1">
            <NInput
              v-model:value="form.name"
              :disabled="editorMode === 'view'"
              placeholder="例如 顶会论文精简摘要"
            />
          </NFormItem>
        </div>

        <div class="editor-row">
          <NFormItem label="简短标签" style="flex: 1">
            <NInput
              v-model:value="form.short_label"
              :disabled="editorMode === 'view'"
              placeholder="例如 论文摘要"
            />
          </NFormItem>
          <NFormItem label="推荐温度" style="width: 160px">
            <NInputNumber
              v-model:value="form.temperature_hint"
              :disabled="editorMode === 'view'"
              :min="0"
              :max="1.5"
              :step="0.1"
              clearable
              style="width: 100%"
            />
          </NFormItem>
        </div>

        <NFormItem label="简介">
          <NInput
            v-model:value="form.description"
            :disabled="editorMode === 'view'"
            placeholder="一句话说明该技能的适用科研场景"
          />
        </NFormItem>

        <NFormItem label="推荐适用模式">
          <NSelect
            v-model:value="form.recommended_modes"
            :disabled="editorMode === 'view'"
            multiple
            :options="MODE_OPTIONS"
            placeholder="选择推荐模式"
          />
        </NFormItem>

        <NFormItem label="技能系统提示词（SKILL.md 正文）" required>
          <NInput
            v-model:value="form.prompt"
            :disabled="editorMode === 'view'"
            type="textarea"
            :autosize="{ minRows: 7, maxRows: 14 }"
            placeholder="输入详细的科研写作、审稿或分析指令…"
          />
        </NFormItem>
      </NForm>

      <template #footer>
        <div class="editor-footer">
          <NButton @click="editorOpen = false">取消</NButton>
          <NButton v-if="editorMode !== 'view'" type="primary" :loading="saving" @click="handleSave">
            保存技能
          </NButton>
        </div>
      </template>
    </NModal>
  </div>
</template>

<style scoped>
.skills-page {
  height: 100%;
  overflow-y: auto;
  padding: 24px 28px 36px;
}

.skills-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
}

.skills-search {
  max-width: 340px;
}

.skills-count {
  font-size: 12.5px;
  color: var(--chatsr-muted);
}

.skills-empty {
  padding: 48px 16px;
  text-align: center;
  color: var(--chatsr-muted);
  font-size: 14px;
}

.skills-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 16px;
}

.skill-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 16px 18px;
  border: 1px solid var(--chatsr-line);
  border-radius: 14px;
  background: #ffffff;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.skill-card:hover {
  border-color: var(--chatsr-line-strong);
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
}

.skill-card.is-active {
  border-color: var(--chatsr-accent);
  box-shadow: 0 0 0 1px rgba(26, 115, 232, 0.18);
}

.skill-card.is-disabled {
  opacity: 0.64;
}

.skill-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.skill-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.skill-icon {
  flex: none;
  color: var(--chatsr-accent);
}

.skill-name {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  color: var(--chatsr-text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.skill-id {
  margin: 0;
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  color: var(--chatsr-muted);
}

.skill-desc {
  margin: 2px 0 4px;
  font-size: 13px;
  line-height: 1.55;
  color: var(--chatsr-text-secondary);
  flex: 1;
}

.skill-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.skill-mode-chip {
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--chatsr-surface-muted);
  color: var(--chatsr-muted);
  font-family: var(--chatsr-font-mono);
  font-size: 11px;
}

.skill-card-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 6px;
  padding-top: 10px;
  border-top: 1px solid var(--chatsr-line-soft);
}

.skill-card-right {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.editor-row {
  display: flex;
  gap: 12px;
}

.editor-footer {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
</style>
