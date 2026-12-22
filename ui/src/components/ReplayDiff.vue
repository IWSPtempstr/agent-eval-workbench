<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { ReplayArm, ReplayRecord, TrajectoryStep } from '../types'
import { fmtInt, fmtPct, prettyJson, shortId, statusClass } from '../lib/report'

const props = defineProps<{
  replays: ReplayRecord[]
  activeTraceId?: string | null
}>()

const selectedIndex = ref(0)

watch(
  () => props.activeTraceId,
  (traceId) => {
    const index = props.replays.findIndex((replay) => replay.source_trace_id === traceId)
    selectedIndex.value = index >= 0 ? index : 0
  },
  { immediate: true },
)

watch(
  () => props.replays.length,
  () => {
    if (selectedIndex.value >= props.replays.length) selectedIndex.value = 0
  },
)

const activeReplay = computed<ReplayRecord | null>(() => {
  if (!props.replays.length) return null
  const index = Math.max(0, Math.min(props.replays.length - 1, selectedIndex.value))
  return props.replays[index]
})

function armSteps(arm: ReplayArm | undefined): TrajectoryStep[] {
  if (!arm) return []
  if (arm.steps && arm.steps.length) return arm.steps
  const firstTrial = arm.trials?.[0]
  return firstTrial?.steps ?? []
}

const controlSteps = computed(() => armSteps(activeReplay.value?.control))
const treatmentSteps = computed(() => armSteps(activeReplay.value?.treatment))
const maxSteps = computed(() => Math.max(controlSteps.value.length, treatmentSteps.value.length))

function stepSignature(step: TrajectoryStep | undefined): string {
  if (!step) return '__missing__'
  return JSON.stringify({
    actor_id: step.actor_id,
    role: step.role,
    content: step.content,
    tool_calls: step.tool_calls ?? [],
    tool_outputs: step.tool_outputs ?? [],
    error: step.error ?? null,
  })
}

function rowDiffers(index: number): boolean {
  const control = controlSteps.value[index]
  const treatment = treatmentSteps.value[index]
  if (!control && !treatment) return false
  return stepSignature(control) !== stepSignature(treatment)
}

const changedCount = computed(() => {
  let count = 0
  for (let index = 0; index < maxSteps.value; index += 1) {
    if (rowDiffers(index)) count += 1
  }
  return count
})

function outcomeClass(outcome: string | null | undefined): string {
  const lowered = String(outcome ?? '').toLowerCase()
  if (lowered === 'improved') return 'pass'
  if (lowered === 'degraded') return 'fail'
  if (lowered === 'inconclusive') return 'warn'
  if (lowered === 'unchanged') return 'primary'
  return statusClass(outcome)
}

const patchContent = computed(() => {
  const replay = activeReplay.value
  if (!replay) return null
  if (replay.counterfactual_patch) return replay.counterfactual_patch
  const extras: Record<string, unknown> = {}
  for (const key of [
    'override_system_prompt',
    'inject_hint',
    'patch_memory',
    'override_context_policy',
  ] as const) {
    if (replay[key] !== undefined && replay[key] !== null) extras[key] = replay[key]
  }
  return Object.keys(extras).length ? extras : null
})

const patchJson = computed(() => (patchContent.value ? prettyJson(patchContent.value) : ''))
</script>

<template>
  <section v-if="replays.length > 0" class="panel replay-panel">
    <div class="panel-header">
      <div class="row">
        <h2>Counterfactual replay diff · Control vs Treatment</h2>
        <span v-if="activeReplay" class="pill" :class="outcomeClass(activeReplay.outcome)">
          {{ activeReplay.outcome ?? activeReplay.status ?? 'inconclusive' }}
        </span>
      </div>
      <label v-if="replays.length > 1" class="field">
        <span class="muted">Replay</span>
        <select v-model.number="selectedIndex" class="select" aria-label="Select replay">
          <option v-for="(replay, index) in replays" :key="`${replay.replay_trace_id}-${index}`" :value="index">
            {{ shortId(replay.source_trace_id, 10) }} → {{ shortId(replay.replay_trace_id, 10) }}
          </option>
        </select>
      </label>
    </div>

    <div v-if="activeReplay" class="panel-body stack">
      <dl class="kv-grid replay-meta">
        <div class="kv-item">
          <dt>Source trace</dt>
          <dd class="trace-id">{{ activeReplay.source_trace_id }}</dd>
        </div>
        <div class="kv-item">
          <dt>Replay trace</dt>
          <dd class="trace-id">{{ activeReplay.replay_trace_id }}</dd>
        </div>
        <div class="kv-item">
          <dt>Replay mode</dt>
          <dd>{{ activeReplay.replay_mode }}</dd>
        </div>
        <div class="kv-item">
          <dt>Replay from step</dt>
          <dd class="num">{{ fmtInt(activeReplay.replay_from_step) }}</dd>
        </div>
        <div class="kv-item">
          <dt>Control success</dt>
          <dd class="num">
            {{ fmtPct(activeReplay.control_success_rate ?? activeReplay.control.success_rate) }}
          </dd>
        </div>
        <div class="kv-item">
          <dt>Treatment success</dt>
          <dd class="num">
            {{
              fmtPct(
                activeReplay.treatment_success_rate ?? activeReplay.treatment.success_rate,
              )
            }}
          </dd>
        </div>
        <div class="kv-item">
          <dt>Delta success rate</dt>
          <dd class="num">{{ fmtPct(activeReplay.delta_success_rate) }}</dd>
        </div>
        <div class="kv-item">
          <dt>Changed steps</dt>
          <dd class="num">{{ changedCount }} / {{ maxSteps }}</dd>
        </div>
      </dl>

      <div v-if="patchJson" class="patch-block">
        <h3>Intervention patch</h3>
        <pre>{{ patchJson }}</pre>
      </div>

      <div class="diff-head">
        <h3>Step-by-step side-by-side diff</h3>
        <span class="muted">highlighted rows differ between arms</span>
      </div>
      <div v-if="maxSteps === 0" class="empty-state">
        No replay steps were captured for the Control or Treatment arm.
      </div>
      <div v-else class="diff-table table-scroll">
        <div class="diff-header-row">
          <div class="diff-col-head">Control · {{ shortId(activeReplay.control.trace_id, 14) }}</div>
          <div class="diff-col-head">Treatment · {{ shortId(activeReplay.treatment.trace_id, 14) }}</div>
        </div>
        <div
          v-for="index in maxSteps"
          :key="`diff-row-${index}`"
          class="diff-row"
          :class="{ changed: rowDiffers(index - 1) }"
        >
          <div class="diff-cell">
            <template v-if="controlSteps[index - 1]">
              <div class="step-line-head">
                <span class="pill">step {{ controlSteps[index - 1].step_index }}</span>
                <span class="trace-id muted">
                  {{ controlSteps[index - 1].actor_id }} · {{ controlSteps[index - 1].role }}
                </span>
              </div>
              <div class="step-text">{{ controlSteps[index - 1].content ?? '—' }}</div>
              <div v-if="(controlSteps[index - 1].tool_calls ?? []).length" class="row">
                <span
                  v-for="call in controlSteps[index - 1].tool_calls"
                  :key="call.call_id"
                  class="pill"
                >
                  {{ call.tool_name }}
                </span>
              </div>
              <div
                v-if="controlSteps[index - 1].error"
                class="pill fail step-error"
              >
                {{ controlSteps[index - 1].error?.code ?? controlSteps[index - 1].error?.category }}
              </div>
            </template>
            <span v-else class="muted">—</span>
          </div>
          <div class="diff-cell">
            <template v-if="treatmentSteps[index - 1]">
              <div class="step-line-head">
                <span class="pill">step {{ treatmentSteps[index - 1].step_index }}</span>
                <span class="trace-id muted">
                  {{ treatmentSteps[index - 1].actor_id }} · {{ treatmentSteps[index - 1].role }}
                </span>
              </div>
              <div class="step-text">{{ treatmentSteps[index - 1].content ?? '—' }}</div>
              <div v-if="(treatmentSteps[index - 1].tool_calls ?? []).length" class="row">
                <span
                  v-for="call in treatmentSteps[index - 1].tool_calls"
                  :key="call.call_id"
                  class="pill"
                >
                  {{ call.tool_name }}
                </span>
              </div>
              <div
                v-if="treatmentSteps[index - 1].error"
                class="pill fail step-error"
              >
                {{ treatmentSteps[index - 1].error?.code ?? treatmentSteps[index - 1].error?.category }}
              </div>
            </template>
            <span v-else class="muted">—</span>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.replay-panel {
  border-color: var(--border-strong);
}

.replay-meta {
  padding: 0.5rem 0.625rem;
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--surface-subtle);
}

.patch-block {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
}

.diff-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.diff-table {
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
}

.diff-header-row,
.diff-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
}

.diff-header-row {
  background: var(--surface-subtle);
  border-bottom: 1px solid var(--border-hairline);
}

.diff-col-head {
  padding: 0.5rem 0.625rem;
  font-size: 0.8125rem;
  font-weight: 600;
  color: var(--ink-secondary);
}

.diff-col-head:first-child,
.diff-cell:first-child {
  border-right: 1px solid var(--border-hairline);
}

.diff-row {
  border-bottom: 1px solid var(--border-hairline);
}

.diff-row:last-child {
  border-bottom: none;
}

.diff-row.changed {
  background: var(--status-warn-tint);
}

.diff-cell {
  padding: 0.5rem 0.625rem;
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
  min-width: 0;
}

.step-line-head {
  display: flex;
  align-items: center;
  gap: 0.375rem;
  flex-wrap: wrap;
}

.step-text {
  font-size: 0.8125rem;
  white-space: pre-wrap;
  word-break: break-word;
}

.step-error {
  align-self: flex-start;
}
</style>
