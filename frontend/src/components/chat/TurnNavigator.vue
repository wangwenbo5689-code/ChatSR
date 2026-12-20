<script setup lang="ts">
import { computed, ref } from "vue";

export interface TurnNavItem {
  turnNumber: number;
  messageIndex: number;
  preview: string;
}

const props = defineProps<{
  turns: TurnNavItem[];
  activeMessageIndex: number;
  sessionTitle: string;
}>();

const emit = defineEmits<{
  (e: "jump", messageIndex: number): void;
}>();

const open = ref(false);
let closeTimer: ReturnType<typeof setTimeout> | undefined;

const compactTicks = computed(() => props.turns.length > 18);

function handleEnter() {
  if (closeTimer) {
    clearTimeout(closeTimer);
    closeTimer = undefined;
  }
  open.value = true;
}

function handleLeave() {
  closeTimer = setTimeout(() => {
    open.value = false;
  }, 120);
}

function jumpTo(messageIndex: number) {
  emit("jump", messageIndex);
  open.value = false;
}
</script>

<template>
  <nav
    class="turn-nav"
    aria-label="对话轮次导航"
    @mouseenter="handleEnter"
    @mouseleave="handleLeave"
  >
    <div class="turn-rail" :class="{ 'is-compact': compactTicks }">
      <button
        v-for="item in turns"
        :key="item.messageIndex"
        type="button"
        class="turn-tick"
        :class="{ 'is-active': item.messageIndex === activeMessageIndex }"
        :aria-label="`跳转到第 ${item.turnNumber} 轮：${item.preview}`"
        @click="jumpTo(item.messageIndex)"
      />
    </div>

    <div v-if="open" class="turn-popover-bridge">
      <div class="turn-popover" role="region" aria-label="对话目录">
        <div class="turn-popover-head">
          <div class="turn-popover-title">{{ sessionTitle || "当前对话" }}</div>
          <div class="turn-popover-meta">共 {{ turns.length }} 轮对话</div>
        </div>
        <div class="turn-popover-list">
          <button
            v-for="item in turns"
            :key="item.messageIndex"
            type="button"
            class="turn-row"
            :class="{ 'is-active': item.messageIndex === activeMessageIndex }"
            @click="jumpTo(item.messageIndex)"
          >
            <span class="turn-num">#{{ item.turnNumber }}</span>
            <span class="turn-preview">{{ item.preview }}</span>
          </button>
        </div>
      </div>
    </div>
  </nav>
</template>

<style scoped>
.turn-nav {
  position: absolute;
  left: 14px;
  top: 50%;
  transform: translateY(-50%);
  z-index: 18;
  display: flex;
  align-items: center;
}

.turn-rail {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 8px 6px;
  border-radius: 999px;
}

.turn-rail.is-compact {
  gap: 4px;
}

.turn-tick {
  width: 4px;
  height: 14px;
  padding: 0;
  border: 0;
  border-radius: 999px;
  background: #cbd5e1;
  cursor: pointer;
  transition: background 0.16s ease, height 0.16s ease, width 0.16s ease;
}

.turn-rail.is-compact .turn-tick {
  width: 5px;
  height: 5px;
}

.turn-tick:hover {
  background: #64748b;
}

.turn-tick.is-active {
  width: 5px;
  height: 18px;
  background: #1e293b;
}

.turn-rail.is-compact .turn-tick.is-active {
  width: 6px;
  height: 10px;
}

.turn-popover-bridge {
  position: absolute;
  left: 100%;
  top: 50%;
  transform: translateY(-50%);
  padding-left: 10px;
}

.turn-popover {
  width: 340px;
  max-width: calc(100vw - 120px);
  max-height: min(440px, 68vh);
  display: flex;
  flex-direction: column;
  background: #ffffff;
  border: 1px solid #e3e8ef;
  border-radius: 16px;
  box-shadow: 0 12px 36px rgba(15, 23, 42, 0.12);
  overflow: hidden;
}

.turn-popover-head {
  padding: 14px 16px 10px;
  border-bottom: 1px solid #eef2f6;
}

.turn-popover-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--chatsr-text);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.turn-popover-meta {
  margin-top: 2px;
  font-size: 12px;
  color: var(--chatsr-text-secondary);
}

.turn-popover-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 6px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.turn-row {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  padding: 8px 10px;
  border: 0;
  border-radius: 10px;
  background: transparent;
  text-align: left;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease;
}

.turn-row:hover {
  background: #f1f5f9;
}

.turn-row.is-active {
  background: var(--chatsr-accent-soft);
}

.turn-num {
  flex: none;
  min-width: 26px;
  font-size: 12px;
  font-weight: 600;
  color: var(--chatsr-text-secondary);
  font-variant-numeric: tabular-nums;
}

.turn-row.is-active .turn-num {
  color: var(--chatsr-on-accent-soft);
}

.turn-preview {
  flex: 1;
  min-width: 0;
  font-size: 13px;
  color: var(--chatsr-text);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.turn-row.is-active .turn-preview {
  font-weight: 600;
  color: var(--chatsr-on-accent-soft);
}

@media (max-width: 960px) {
  .turn-nav {
    display: none;
  }
}
</style>
