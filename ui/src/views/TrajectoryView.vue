<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import EvidencePanel from '../components/EvidencePanel.vue'
import ReplayDiff from '../components/ReplayDiff.vue'
import StepTimeline from '../components/StepTimeline.vue'
import type {
  Comparability,
  ReplayRecord,
  TrajectoryStep,
  TraceRecord,
} from '../types'
import {
  shortId,
  statusClass,
  suiteClass,
  tracePassed,
} from '../lib/report'

const props = defineProps<{
  trajectories: TraceRecord[]
  replays: ReplayRecord[]
  comparability: Comparability
  selectedCategory: string | null
  totalTraces: number
}>()

const emit = defineEmits<{ (event: 'clear-category'): void }>()

type DimensionKey = 'model' | 'domain' | 'suite' | 'status'

const dimensionBy = ref<DimensionKey>('domain')
const dimensionValue = ref<string | null>(null)
const selectedTraceId = ref<string | null>(null)
const selectedStepIndex = ref<number | null>(null)

const dimensionOptions: { key: DimensionKey; label: string }[] = [
  { key: 'domain', label: 'Domain' },
  { key: 'model', label: 'Model' },
  { key: 'suite', label: 'Suite (base / stress)' },
  { key: 'status', label: 'Status' },
]

const buckets = computed(() => {
  const counts = new Map<string, number>()
  for (const trace of props.trajectories) {
    const value = String(trace[dimensionBy.value] ?? 'unknown')
    counts.set(value, (counts.get(value) ?? 0) + 1)
  }
  return [...counts.entries()]
    .map(([value, count]) => ({ value, count }))
    .sort((a, b) => a.value.localeCompare(b.value))
})

watch(dimensionBy, () => {
  dimensionValue.value = null
})

const listTraces = computed(() =>
  props.trajectories.filter((trace) => {
    if (!dimensionValue.value) return true
    return String(trace[dimensionBy.value] ?? 'unknown') === dimensionValue.value
  }),
)

const activeTrace = computed<TraceRecord | null>(() => {
  const explicit = listTraces.value.find((trace) => trace.trace_id === selectedTraceId.value)
  return explicit ?? listTraces.value[0] ?? null
})

watch(
  () => activeTrace.value?.trace_id,
  () => {
    selectedStepIndex.value = null
  },
)

const activeStepIndex = computed<number | null>(() => {
  const trace = activeTrace.value
  if (!trace) return null
  if (
    selectedStepIndex.value !== null &&
    trace.steps.some((step) => step.step_index === selectedStepIndex.value)
  ) {
    return selectedStepIndex.value
  }
  if (
    trace.first_faulty_step !== null &&
    trace.steps.some((step) => step.step_index === trace.first_faulty_step)
  ) {
    return trace.first_faulty_step
  }
  return trace.steps[0]?.step_index ?? null
})

const activeStep = computed<TrajectoryStep | null>(() => {
  const trace = activeTrace.value
  if (!trace || activeStepIndex.value === null) return null
  return trace.steps.find((step) => step.step_index === activeStepIndex.value) ?? null
})

function selectTrace(traceId: string): void {
  selectedTraceId.value = traceId
}

function selectStep(stepIndex: number): void {
  selectedStepIndex.value = stepIndex
}
</script>

<template>
  <div class="trajectory-view stack">
    <section class="panel">
      <div class="panel-header">
        <div class="row">
          <span class="layer-label">01 · COMPARABILITY</span>
          <h2>Pre-check &amp; active scope</h2>
          <span class="pill" :class="statusClass(comparability.status)">
            {{ comparability.status }}
          </span>
        </div>
        <div class="row">
          <span class="pill">{{ totalTraces }} total traces</span>
          <span class="pill primary">{{ trajectories.length }} in view</span>
          <span v-if="selectedCategory" class="pill primary">
            Category: {{ selectedCategory }}
            <button
              class="chip-clear"
              type="button"
              aria-label="Clear category filter"
              @click="emit('clear-category')"
            >
              ×
            </button>
          </span>
        </div>
      </div>
      <div class="panel-body checks-inline">
        <span v-for="check in comparability.checks" :key="check.id" class="check-chip">
          <span class="pill" :class="statusClass(check.status)">{{ check.status }}</span>
          <span class="check-text">
            <strong>{{ check.label }}</strong>
            <span class="muted"> · {{ check.detail ?? '—' }}</span>
          </span>
        </span>
        <span v-if="(comparability.checks ?? []).length === 0" class="muted">
          No comparability checks recorded.
        </span>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <div class="row">
          <span class="layer-label">02 · DIMENSION</span>
          <h2>Slice cohort</h2>
        </div>
        <label class="field">
          <span>Dimension</span>
          <select v-model="dimensionBy" class="select" aria-label="Select drill-down dimension">
            <option v-for="option in dimensionOptions" :key="option.key" :value="option.key">
              {{ option.label }}
            </option>
          </select>
        </label>
      </div>
      <div class="panel-body">
        <div class="row dim-chips">
          <button
            class="dim-chip"
            :class="{ active: dimensionValue === null }"
            type="button"
            :aria-pressed="dimensionValue === null"
            @click="dimensionValue = null"
          >
            All · {{ trajectories.length }}
          </button>
          <button
            v-for="bucket in buckets"
            :key="bucket.value"
            class="dim-chip"
            :class="{ active: dimensionValue === bucket.value }"
            type="button"
            :aria-pressed="dimensionValue === bucket.value"
            @click="dimensionValue = bucket.value"
          >
            {{ bucket.value }} · {{ bucket.count }}
          </button>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <div class="row">
          <span class="layer-label">03 · TRACE LIST</span>
          <h2>Trajectories</h2>
        </div>
        <span class="muted">{{ listTraces.length }} visible</span>
      </div>
      <div class="panel-body table-scroll">
        <div v-if="listTraces.length === 0" class="empty-state">
          No trajectories match the active filters or category.
        </div>
        <table v-else class="data-table">
          <thead>
            <tr>
              <th>Trace / Task</th>
              <th>Model</th>
              <th>Domain</th>
              <th>Suite</th>
              <th>Status</th>
              <th>Result</th>
              <th class="num">First faulty</th>
              <th>Root cause</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="trace in listTraces"
              :key="trace.trace_id"
              :class="{ selected: activeTrace?.trace_id === trace.trace_id }"
            >
              <td>
                <button
                  class="trace-link"
                  type="button"
                  :aria-pressed="activeTrace?.trace_id === trace.trace_id"
                  @click="selectTrace(trace.trace_id)"
                >
                  <span class="trace-id">{{ shortId(trace.trace_id, 16) }}</span>
                  <span class="task-id">{{ trace.task_id }}</span>
                </button>
              </td>
              <td>{{ trace.model }}</td>
              <td>{{ trace.domain }}</td>
              <td>
                <span class="pill" :class="suiteClass(trace.suite)">{{ trace.suite }}</span>
              </td>
              <td>
                <span class="pill" :class="statusClass(trace.status)">{{ trace.status }}</span>
              </td>
              <td>
                <span
                  v-if="tracePassed(trace) !== null"
                  class="pill"
                  :class="tracePassed(trace) ? 'pass' : 'fail'"
                >
                  {{ tracePassed(trace) ? 'pass' : 'fail' }}
                </span>
                <span v-else class="muted">—</span>
              </td>
              <td class="num">
                <span v-if="trace.first_faulty_step !== null" class="pill solid-fail">
                  step {{ trace.first_faulty_step }}
                </span>
                <span v-else class="muted">—</span>
              </td>
              <td>{{ trace.root_cause_category ?? '—' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section v-if="activeTrace" class="panel">
      <div class="panel-header">
        <div class="row">
          <span class="layer-label">04 · STEP TIMELINE</span>
          <h2>{{ activeTrace.task_id }}</h2>
          <span class="trace-id muted">{{ activeTrace.trace_id }}</span>
        </div>
        <div class="row">
          <span class="pill primary">{{ activeTrace.model }}</span>
          <span class="pill">{{ activeTrace.domain }}</span>
          <span class="pill" :class="suiteClass(activeTrace.suite)">
            {{ activeTrace.suite }}
          </span>
          <span class="pill" :class="statusClass(activeTrace.status)">
            {{ activeTrace.status }}
          </span>
          <span v-if="activeTrace.first_faulty_step !== null" class="pill solid-fail">
            First Faulty Step · step {{ activeTrace.first_faulty_step }}
          </span>
        </div>
      </div>
      <div class="panel-body">
        <StepTimeline
          :trace="activeTrace"
          :active-step-index="activeStepIndex"
          @select-step="selectStep"
        />
      </div>
    </section>

    <EvidencePanel v-if="activeTrace" :trace="activeTrace" :step="activeStep" />

    <div v-if="activeTrace === null && trajectories.length === 0" class="empty-state">
      No trajectory records match the current filters. Clear filters or a category to inspect
      traces.
    </div>

    <ReplayDiff
      v-if="replays.length > 0"
      :replays="replays"
      :active-trace-id="activeTrace?.trace_id ?? null"
    />
  </div>
</template>

<style scoped>
.chip-clear {
  border: none;
  background: transparent;
  color: var(--primary);
  cursor: pointer;
  padding: 0 0.125rem;
  font-size: 0.8125rem;
  line-height: 1;
}

.checks-inline {
  display: flex;
  flex-wrap: wrap;
  gap: 0.375rem 0.75rem;
  align-items: center;
}

.check-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.375rem;
  font-size: 0.8125rem;
}

.check-text {
  font-size: 0.75rem;
}

.dim-chips {
  gap: 0.375rem;
}

.dim-chip {
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--surface-subtle);
  color: var(--ink-secondary);
  padding: 0.25rem 0.5rem;
  font-size: 0.8125rem;
  cursor: pointer;
}

.dim-chip:hover {
  background: var(--primary-tint);
}

.dim-chip.active {
  background: var(--primary-tint);
  border-color: var(--primary);
  color: var(--primary);
  font-weight: 600;
}

.trace-link {
  border: none;
  background: transparent;
  padding: 0;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.125rem;
  color: var(--ink);
  text-align: left;
}

.trace-link:hover .trace-id {
  color: var(--primary);
  text-decoration: underline;
}

.task-id {
  font-size: 0.8125rem;
}
</style>
