<script setup lang="ts">
import { computed } from "vue";
import {
  AdjustmentsHorizontalIcon,
  CalendarDaysIcon,
  ChevronRightIcon,
  DocumentTextIcon,
  StarIcon,
  TagIcon,
} from "@heroicons/vue/24/outline";

import { hasScopeFilter, navigate, scopeTags, ui } from "../state";

const selectedCount = computed(() => ui.selectedPaths.length);
const tags = computed(() => scopeTags());
const yearText = computed(() => {
  if (ui.yearFrom && ui.yearTo) return `${ui.yearFrom}–${ui.yearTo}`;
  if (ui.yearFrom) return `≥ ${ui.yearFrom}`;
  if (ui.yearTo) return `≤ ${ui.yearTo}`;
  return "";
});

function goSettings() {
  navigate("settings");
}
</script>

<template>
  <div class="scope-strip">
    <span class="scope-chip" :class="{ muted: selectedCount === 0 }">
      <DocumentTextIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      <span class="scope-chip-label">文献</span>{{ selectedCount }} / {{ ui.docs.length }}
    </span>
    <span v-if="tags.length" class="scope-chip">
      <TagIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      <span class="scope-chip-label">标签</span>{{ tags.join("、") }}
    </span>
    <span v-if="yearText" class="scope-chip">
      <CalendarDaysIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      <span class="scope-chip-label">年份</span>{{ yearText }}
    </span>
    <span v-if="ui.favoriteOnly" class="scope-chip">
      <StarIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      <span class="scope-chip-label">范围</span>仅收藏
    </span>
    <span v-if="!hasScopeFilter() && selectedCount === 0" class="scope-hint">
      未限制范围，检索全库
    </span>
    <button class="scope-link" type="button" @click="goSettings">
      <AdjustmentsHorizontalIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
      调整检索范围
      <ChevronRightIcon class="ow-icon ow-icon-xs" aria-hidden="true" />
    </button>
  </div>
</template>

<style scoped>
.scope-strip {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 8px;
  font-size: 13px;
}

.scope-chip {
  padding: 3px 9px;
  border-radius: 999px;
  background: #e8f4f1;
  color: #0b5f58;
  border: 1px solid #d4e9e4;
  white-space: nowrap;
}

.scope-chip.muted {
  background: #f2f4f5;
  color: #78878f;
  border-color: #e6ecf0;
}

.scope-hint {
  color: #6b7280;
}

.scope-link {
  margin-left: auto;
  border: none;
  background: transparent;
  color: #0f766e;
  font-size: 13px;
  cursor: pointer;
  padding: 2px 4px;
  border-radius: 6px;
}

.scope-link:hover {
  background: #e8f4f1;
}
/* ── Academic workbench skin ───────────────────────────────────────────── */
.scope-strip {
  gap: 6px;
  margin-top: 9px;
  font-size: 12.5px;
}

.scope-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 6px;
  border: 1px solid var(--chatsr-line);
  border-radius: 2px;
  background: transparent;
  color: var(--chatsr-text-secondary);
  line-height: 1.6;
}

.scope-chip.muted {
  border-style: dashed;
  background: transparent;
  color: var(--chatsr-faint);
}

.scope-chip-label {
  font-family: var(--chatsr-font-mono);
  font-size: 11.5px;
  letter-spacing: 0.08em;
  color: var(--chatsr-citation);
  text-transform: uppercase;
}

.scope-chip.muted .scope-chip-label {
  color: var(--chatsr-faint);
}

.scope-hint {
  font-size: 12.5px;
  color: var(--chatsr-faint);
}

.scope-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 2px;
  border: none;
  border-radius: 0;
  background: transparent;
  color: var(--chatsr-accent);
  font-size: 12.5px;
  cursor: pointer;
}

.scope-link .ow-icon {
  color: var(--chatsr-muted);
}

.scope-link .ow-icon:last-child {
  transition: transform 0.16s ease;
}

.scope-link:hover {
  background: transparent;
  color: var(--chatsr-accent-hover);
}

.scope-link:hover .ow-icon:last-child {
  transform: translateX(2px);
}
</style>
