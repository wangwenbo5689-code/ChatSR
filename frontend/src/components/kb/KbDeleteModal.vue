<script setup lang="ts">
import { NButton, NCheckbox, NModal } from "naive-ui";
import { computed, ref, watch } from "vue";
import type { KbDocument } from "../../api/kb";

const props = defineProps<{
  show: boolean;
  targets: KbDocument[];
  submitting: boolean;
}>();

const emit = defineEmits<{
  (e: "update:show", value: boolean): void;
  (e: "confirm", deleteLocalFile: boolean): void;
}>();

const deleteLocalFile = ref(true);
const hasLocalTargets = computed(() =>
  props.targets.some((item) => item.status !== "file_missing"),
);

watch(
  () => props.show,
  (visible) => {
    if (visible) {
      deleteLocalFile.value = hasLocalTargets.value;
    }
  },
);
</script>

<template>
  <NModal
    :show="show"
    preset="card"
    :title="targets.length > 1 ? `批量删除 ${targets.length} 篇文献` : '删除文献'"
    style="max-width: 480px"
    :mask-closable="!submitting"
    @update:show="emit('update:show', $event)"
  >
    <div class="delete-modal-body">
      <div class="delete-target-list">
        <div v-for="target in targets.slice(0, 5)" :key="target.doc_id" class="delete-target-item">
          <span class="delete-target-title">{{ target.title || target.file_name || target.doc_id }}</span>
          <span v-if="target.file_name" class="delete-target-file">{{ target.file_name }}</span>
        </div>
        <div v-if="targets.length > 5" class="delete-target-more">
          等共 {{ targets.length }} 篇文献
        </div>
      </div>

      <div class="delete-modal-check">
        <NCheckbox v-model:checked="deleteLocalFile" :disabled="!hasLocalTargets">
          同时删除本地源文件（从语料目录永久移除，不可恢复）
        </NCheckbox>
        <p v-if="!hasLocalTargets" class="delete-modal-hint">
          所选文献均已缺失本地源文件，将仅清理索引记录。
        </p>
      </div>

      <div class="delete-modal-actions">
        <NButton size="small" :disabled="submitting" @click="emit('update:show', false)">取消</NButton>
        <NButton
          size="small"
          type="error"
          :loading="submitting"
          @click="emit('confirm', deleteLocalFile && hasLocalTargets)"
        >
          确认删除
        </NButton>
      </div>
    </div>
  </NModal>
</template>

<style scoped>
.delete-modal-body {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.delete-target-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border-radius: 10px;
  background: var(--chatsr-surface-muted);
  max-height: 180px;
  overflow-y: auto;
}

.delete-target-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.delete-target-title {
  font-size: 13.5px;
  font-weight: 500;
  color: var(--chatsr-text);
}

.delete-target-file,
.delete-target-more,
.delete-modal-hint {
  font-size: 12px;
  color: var(--chatsr-muted);
  margin: 0;
}

.delete-modal-check {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.delete-modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
</style>
