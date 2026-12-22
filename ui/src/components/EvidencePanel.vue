<script setup lang="ts">
import { computed, ref } from 'vue'
import type { TraceRecord, TrajectoryStep } from '../types'
import { prettyJson, shortId } from '../lib/report'

const props = defineProps<{
  trace: TraceRecord
  step: TrajectoryStep | null
}>()

const mode = ref<'raw' | 'diff'>('raw')

interface DiffRow {
  key: string
  before: unknown
  after: unknown
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function diffSummary(before: unknown, after: unknown): DiffRow[] {
  const beforeObj = isRecord(before) ? before : {}
  const afterObj = isRecord(after) ? after : {}
  const keys = new Set([...Object.keys(beforeObj), ...Object.keys(afterObj)])
  const rows: DiffRow[] = []
  for (const key of [...keys].sort()) {
    const beforeValue = beforeObj[key]
    const afterValue = afterObj[key]
    if (JSON.stringify(beforeValue) !== JSON.stringify(afterValue)) {
      rows.push({ key, before: beforeValue, after: afterValue })
    }
  }
  return rows
}

function compactValue(value: unknown): string {
  if (value === undefined) return '—'
  if (typeof value === 'string') return value
  try {
    return JSON.stringify(value)
  } catch {
    return String(value)
  }
}

const rawJson = computed(() => (props.step ? prettyJson(props.step) : ''))

const stepStateDiff = computed<DiffRow[]>(() => {
  const step = props.step
  if (!step) return []
  const before = step.pre_state_snapshot?.summary ?? null
  const after = step.post_state_snapshot?.summary ?? null
  if (before === null && after === null) return []
  return diffSummary(before, after)
})

const terminalStateDiff = computed(() => {
  if (props.trace.state_diff !== undefined && props.trace.state_diff !== null) {
    return props.trace.state_diff
  }
  const evalDiff = props.trace.evaluation?.terminal_state_diff
  return evalDiff !== undefined && evalDiff !== null ? evalDiff : null
})
</script>

<template>
  <section class="panel">
    <div class="panel-header">
      <div class="row">
        <span class="layer-label">05 · EVIDENCE PANEL</span>
        <h2>Raw JSON / StateDiff evidence</h2>
        <span v-if="step" class="pill primary">step {{ step.step_index }}</span>
      </div>
      <div class="row evidence-toggle">
        <button
          class="tab"
          :class="{ active: mode === 'raw' }"
          type="button"
          :aria-pressed="mode === 'raw'"
          @click="mode = 'raw'"
        >
          Raw JSON
        </button>
        <button
          class="tab"
          :class="{ active: mode === 'diff' }"
          type="button"
          :aria-pressed="mode === 'diff'"
          @click="mode = 'diff'"
        >
          StateDiff
        </button>
      </div>
    </div>

    <div class="panel-body stack">
      <div v-if="!step" class="empty-state">
        Select a step in the timeline to inspect its evidence.
      </div>
      <template v-else>
        <div v-if="mode === 'raw'" class="evidence-block">
          <div class="muted evidence-caption">
            Immutable step record · trace {{ shortId(trace.trace_id, 16) }}
          </div>
          <pre class="evidence-pre">{{ rawJson }}</pre>
        </div>
        <div v-else class="stack">
          <div class="evidence-block">
            <h3>Step StateDiff (pre → post state snapshot)</h3>
            <div v-if="stepStateDiff.length === 0" class="muted evidence-caption">
              No pre/post state snapshot transition recorded for step {{ step.step_index }}.
            </div>
            <div v-else class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>State key</th>
                    <th>Before</th>
                    <th>After</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in stepStateDiff" :key="row.key">
                    <td class="trace-id">{{ row.key }}</td>
                    <td class="mono">{{ compactValue(row.before) }}</td>
                    <td class="mono">{{ compactValue(row.after) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
          <div class="evidence-block">
            <h3>Terminal state diff</h3>
            <div v-if="terminalStateDiff === null" class="muted evidence-caption">
              No terminal state diff recorded on this trace.
            </div>
            <pre v-else class="evidence-pre">{{ prettyJson(terminalStateDiff) }}</pre>
          </div>
          <div class="evidence-block">
            <h3>State snapshot hashes</h3>
            <dl class="kv-grid">
              <div class="kv-item">
                <dt>Initial state hash</dt>
                <dd class="trace-id">{{ trace.initial_state_hash ?? '—' }}</dd>
              </div>
              <div class="kv-item">
                <dt>Terminal state hash</dt>
                <dd class="trace-id">{{ trace.terminal_state_hash ?? '—' }}</dd>
              </div>
              <div class="kv-item">
                <dt>Pre snapshot hash</dt>
                <dd class="trace-id">{{ step.pre_state_snapshot?.state_hash ?? '—' }}</dd>
              </div>
              <div class="kv-item">
                <dt>Post snapshot hash</dt>
                <dd class="trace-id">{{ step.post_state_snapshot?.state_hash ?? '—' }}</dd>
              </div>
            </dl>
          </div>
        </div>
      </template>
    </div>
  </section>
</template>

<style scoped>
.evidence-toggle {
  gap: 0.125rem;
}

.evidence-block {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
}

.evidence-caption {
  font-size: 0.75rem;
}

.evidence-pre {
  max-height: 24rem;
  overflow: auto;
}
</style>
