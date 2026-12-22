<script setup lang="ts">
import { computed } from 'vue'
import type { TraceRecord } from '../types'
import {
  fmtMoney,
  fmtMs,
  fmtNum,
  fmtPct,
  fmtTokens,
  prettyJson,
  shortId,
  statusClass,
  tracePassed,
} from '../lib/report'

const props = defineProps<{
  trace: TraceRecord
  activeStepIndex: number | null
}>()

const emit = defineEmits<{ (event: 'select-step', stepIndex: number): void }>()

const maxTokens = computed(() => {
  const steps = props.trace.steps ?? []
  return Math.max(
    1,
    ...steps.map((step) => (step.tokens?.input_tokens ?? 0) + (step.tokens?.output_tokens ?? 0)),
  )
})

const maxDuration = computed(() => {
  const steps = props.trace.steps ?? []
  return Math.max(1, ...steps.map((step) => step.duration_ms ?? 0))
})

function barWidth(value: number | null | undefined, max: number): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '0%'
  const clamped = Math.max(0, Math.min(1, value / Math.max(1, max)))
  return `${(clamped * 100).toFixed(1)}%`
}

function stepNodes(stepIndex: number) {
  return props.trace.milestone_dag.nodes.filter((node) => node.step_index === stepIndex) ?? []
}

function truncate(text: string, limit = 480): string {
  return text.length > limit ? `${text.slice(0, limit)}…` : text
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

function numOrNull(value: unknown): number | null {
  return typeof value === 'number' && !Number.isNaN(value) ? value : null
}

function strOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

const evaluation = computed(() => props.trace.evaluation ?? null)
const cost = computed(() => props.trace.cost ?? null)
const attribution = computed(() => props.trace.attribution ?? null)

function selectStep(stepIndex: number): void {
  emit('select-step', stepIndex)
}
</script>

<template>
  <div class="timeline stack">
    <dl class="kv-grid trace-meta">
      <div class="kv-item">
        <dt>Verdict</dt>
        <dd>
          <span
            v-if="tracePassed(trace) !== null"
            class="pill"
            :class="tracePassed(trace) ? 'pass' : 'fail'"
          >
            {{ evaluation?.verdict ?? (tracePassed(trace) ? 'pass' : 'fail') }}
          </span>
          <span v-else class="muted">—</span>
        </dd>
      </div>
      <div class="kv-item">
        <dt>Progress score</dt>
        <dd class="num">{{ fmtPct(numOrNull(evaluation?.progress_score)) }}</dd>
      </div>
      <div class="kv-item">
        <dt>Efficiency score</dt>
        <dd class="num">{{ fmtNum(numOrNull(evaluation?.efficiency_score), 3) }}</dd>
      </div>
      <div class="kv-item">
        <dt>Faulty actor</dt>
        <dd>{{ trace.faulty_actor_id ?? '—' }}</dd>
      </div>
      <div class="kv-item">
        <dt>Root cause</dt>
        <dd>{{ trace.root_cause_category ?? '—' }}</dd>
      </div>
      <div class="kv-item">
        <dt>Symptom</dt>
        <dd>{{ trace.terminal_symptom ?? '—' }}</dd>
      </div>
      <div class="kv-item">
        <dt>Cost per run</dt>
        <dd class="num">{{ fmtMoney(numOrNull(cost?.cost_per_run)) }}</dd>
      </div>
      <div class="kv-item">
        <dt>CPS raw → calibrated</dt>
        <dd class="num">
          {{ fmtNum(numOrNull(cost?.raw_cps), 3) }} →
          {{ fmtNum(numOrNull(cost?.calibrated_est_cps), 3) }}
        </dd>
      </div>
      <div class="kv-item">
        <dt>Wasted spend</dt>
        <dd class="num">
          {{
            numOrNull(cost?.wasted_spend_pct) === null
              ? '—'
              : `${numOrNull(cost?.wasted_spend_pct)?.toFixed(1)}%`
          }}
        </dd>
      </div>
      <div class="kv-item">
        <dt>Verification</dt>
        <dd>
          <span
            v-if="strOrNull(attribution?.verification_status)"
            class="pill"
            :class="statusClass(strOrNull(attribution?.verification_status))"
          >
            {{ attribution?.verification_status }}
          </span>
          <span v-else class="muted">—</span>
        </dd>
      </div>
      <div class="kv-item">
        <dt>Milestone DAG</dt>
        <dd>
          <span
            v-if="trace.milestone_dag.nodes.length"
            class="pill"
            :class="statusClass(trace.milestone_dag.status)"
          >
            {{ trace.milestone_dag.status ?? 'pending' }}
          </span>
          <span v-else class="muted">—</span>
        </dd>
      </div>
      <div class="kv-item">
        <dt>Terminal state hash</dt>
        <dd class="trace-id">{{ shortId(trace.terminal_state_hash, 18) }}</dd>
      </div>
    </dl>

    <div v-if="trace.milestone_dag.nodes.length" class="dag-strip">
      <span class="muted">Milestone DAG:</span>
      <span v-for="node in trace.milestone_dag.nodes" :key="node.id" class="row dag-node">
        <span class="pill" :class="statusClass(node.status)">{{ node.status }}</span>
        <span>{{ node.label }}</span>
        <span v-if="node.step_index !== null" class="muted trace-id">
          step {{ node.step_index }}
        </span>
      </span>
    </div>

    <div v-if="trace.steps.length === 0" class="empty-state">
      This trajectory has no recorded steps.
    </div>
    <div v-else class="step-list">
      <article
        v-for="step in trace.steps"
        :key="step.step_index"
        class="step-card"
        :class="{
          active: step.step_index === activeStepIndex,
          faulty: step.step_index === trace.first_faulty_step,
        }"
      >
        <div class="step-card-head">
          <div class="row">
            <span class="pill primary">step {{ step.step_index }}</span>
            <span
              v-if="step.step_index === trace.first_faulty_step"
              class="pill solid-fail"
            >
              First Faulty Step
            </span>
            <span class="actor-line">
              <strong>{{ step.actor_id ?? 'unknown' }}</strong>
              <span class="muted">
                · {{ step.actor_type ?? 'unknown' }} · {{ step.role ?? 'unknown' }}
              </span>
            </span>
          </div>
          <div class="row">
            <span class="num muted">{{ fmtMs(step.duration_ms) }}</span>
            <button
              class="btn btn-small"
              type="button"
              :aria-pressed="step.step_index === activeStepIndex"
              @click="selectStep(step.step_index)"
            >
              Inspect evidence
            </button>
          </div>
        </div>

        <div class="step-card-body">
          <div v-if="step.content" class="step-content">{{ step.content }}</div>
          <div v-if="step.reasoning_summary" class="step-reasoning muted">
            <strong>Reasoning:</strong> {{ step.reasoning_summary }}
          </div>

          <div v-if="(step.tool_calls ?? []).length" class="tool-section">
            <div class="tool-label muted">Tool calls</div>
            <div v-for="call in step.tool_calls" :key="call.call_id" class="tool-line">
              <span class="pill">{{ call.tool_name }}</span>
              <span class="trace-id muted">{{ call.call_id }}</span>
              <code class="tool-args">{{ truncate(compactValue(call.arguments), 240) }}</code>
            </div>
          </div>

          <div v-if="(step.tool_outputs ?? []).length" class="tool-section">
            <div class="tool-label muted">Tool outputs</div>
            <div
              v-for="output in step.tool_outputs"
              :key="`${output.call_id}-out`"
              class="tool-line"
            >
              <span class="pill" :class="statusClass(output.status)">
                {{ output.tool_name }} · {{ output.status ?? 'unknown' }}
              </span>
              <span class="trace-id muted">{{ output.call_id }}</span>
              <pre class="tool-output">{{ truncate(prettyJson(output.output), 360) }}</pre>
            </div>
          </div>

          <div v-if="step.error" class="step-error row">
            <span class="pill fail">
              {{ step.error.category ?? 'error' }} · {{ step.error.code ?? 'unknown' }}
            </span>
            <span>{{ step.error.message ?? 'No error message.' }}</span>
          </div>

          <div v-if="stepNodes(step.step_index).length" class="row step-dag">
            <span class="muted">Milestones:</span>
            <span
              v-for="node in stepNodes(step.step_index)"
              :key="node.id"
              class="pill"
              :class="statusClass(node.status)"
            >
              {{ node.label }} · {{ node.status }}
            </span>
          </div>

          <div class="waterfall" aria-label="Token and latency waterfall bars">
            <div class="wf-row">
              <span class="wf-label">input tokens</span>
              <div class="wf-track">
                <div
                  class="wf-fill input"
                  :style="{ width: barWidth(step.tokens?.input_tokens, maxTokens) }"
                ></div>
              </div>
              <span class="num wf-value">{{ fmtTokens(step.tokens?.input_tokens) }}</span>
            </div>
            <div class="wf-row">
              <span class="wf-label">output tokens</span>
              <div class="wf-track">
                <div
                  class="wf-fill output"
                  :style="{ width: barWidth(step.tokens?.output_tokens, maxTokens) }"
                ></div>
              </div>
              <span class="num wf-value">{{ fmtTokens(step.tokens?.output_tokens) }}</span>
            </div>
            <div class="wf-row">
              <span class="wf-label">latency</span>
              <div class="wf-track">
                <div
                  class="wf-fill latency"
                  :style="{ width: barWidth(step.duration_ms, maxDuration) }"
                ></div>
              </div>
              <span class="num wf-value">{{ fmtMs(step.duration_ms) }}</span>
            </div>
          </div>
        </div>
      </article>
    </div>
  </div>
</template>

<style scoped>
.trace-meta {
  padding: 0.5rem 0.625rem;
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--surface-subtle);
}

.dag-strip {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.375rem 0.75rem;
  font-size: 0.8125rem;
}

.dag-node {
  gap: 0.25rem;
}

.step-list {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.step-card {
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--bg);
}

.step-card.active {
  border-color: var(--primary);
  background: var(--surface-raised);
}

.step-card.faulty {
  border-color: var(--status-fail);
}

.step-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
  padding: 0.5rem 0.625rem;
  border-bottom: 1px solid var(--border-hairline);
}

.actor-line {
  font-size: 0.8125rem;
}

.step-card-body {
  padding: 0.625rem;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.step-content {
  font-size: 0.8125rem;
  white-space: pre-wrap;
  word-break: break-word;
}

.step-reasoning {
  font-size: 0.75rem;
  white-space: pre-wrap;
}

.tool-section {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.tool-label {
  font-size: 0.75rem;
  font-weight: 600;
}

.tool-line {
  display: flex;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 0.375rem;
  font-size: 0.75rem;
}

.tool-args {
  font-family: var(--font-mono);
  font-size: 0.75rem;
  color: var(--ink-secondary);
  word-break: break-word;
}

.tool-output {
  flex: 1 1 100%;
  max-height: 8rem;
  overflow: auto;
}

.step-error {
  font-size: 0.75rem;
}

.step-dag {
  font-size: 0.75rem;
}

.waterfall {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  padding-top: 0.375rem;
  border-top: 1px solid var(--border-hairline);
}

.wf-row {
  display: grid;
  grid-template-columns: 5.5rem minmax(0, 1fr) 4.5rem;
  align-items: center;
  gap: 0.375rem;
  font-size: 0.75rem;
}

.wf-label {
  color: var(--ink-muted);
}

.wf-track {
  height: 0.5rem;
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  border: 1px solid var(--border-hairline);
  overflow: hidden;
}

.wf-fill {
  height: 100%;
  border-radius: 2px;
}

.wf-fill.input {
  background: var(--primary);
}

.wf-fill.output {
  background: var(--accent);
}

.wf-fill.latency {
  background: var(--status-infra);
}

.wf-value {
  text-align: right;
  color: var(--ink-secondary);
}
</style>
