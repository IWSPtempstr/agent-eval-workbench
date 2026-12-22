<script setup lang="ts">
import { computed, ref } from 'vue'
import ConfusionMatrix from '../components/ConfusionMatrix.vue'
import type { CalibrationRecord, DecoyRow, GlobalFilters } from '../types'
import {
  fmtCI,
  fmtInt,
  fmtNum,
  fmtPct,
  prettyJson,
  statusClass,
} from '../lib/report'

const props = defineProps<{
  records: CalibrationRecord[]
  filters: GlobalFilters
}>()

const expanded = ref<Record<string, boolean>>({})

function toggleRow(key: string): void {
  expanded.value = { ...expanded.value, [key]: !expanded.value[key] }
}

function decoyMatches(decoy: DecoyRow): boolean {
  if (props.filters.model !== 'all' && decoy.model && decoy.model !== props.filters.model) {
    return false
  }
  if (props.filters.domain !== 'all' && decoy.domain && decoy.domain !== props.filters.domain) {
    return false
  }
  if (props.filters.suite !== 'all' && decoy.suite !== props.filters.suite) return false
  return true
}

function decoysFor(record: CalibrationRecord): DecoyRow[] {
  return record.false_positive_decoys.filter(decoyMatches)
}

function barWidth(value: number | null): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '0%'
  const clamped = Math.max(0, Math.min(1, value))
  return `${(clamped * 100).toFixed(1)}%`
}

interface BarPair {
  label: string
  raw: number | null
  hybrid: number | null
  rawText: string
  hybridText: string
}

function barPairs(record: CalibrationRecord): BarPair[] {
  return [
    {
      label: 'Precision',
      raw: record.raw.precision,
      hybrid: record.hybrid.precision,
      rawText: fmtPct(record.raw.precision),
      hybridText: fmtPct(record.hybrid.precision),
    },
    {
      label: 'TPR (recall)',
      raw: record.raw.tpr,
      hybrid: record.hybrid.tpr,
      rawText: fmtPct(record.raw.tpr),
      hybridText: fmtPct(record.hybrid.tpr),
    },
    {
      label: 'FPR',
      raw: record.raw.fpr,
      hybrid: record.hybrid.fpr,
      rawText: fmtPct(record.raw.fpr),
      hybridText: fmtPct(record.hybrid.fpr),
    },
    {
      label: 'Youden J',
      raw: record.raw.youden_j,
      hybrid: record.hybrid.youden_j,
      rawText: fmtNum(record.raw.youden_j, 3),
      hybridText: fmtNum(record.hybrid.youden_j, 3),
    },
  ]
}

const hasRecords = computed(() => props.records.length > 0)

function verdictClass(value: string | null): string {
  const cls = statusClass(value)
  if (cls) return cls
  const lowered = String(value ?? '').toLowerCase()
  if (lowered === 'pass' || lowered === 'fail') return lowered
  return ''
}
</script>

<template>
  <div class="calibration stack">
    <section class="panel">
      <div class="panel-header">
        <h2>Judge calibration: Raw vs Hybrid</h2>
        <span class="muted">2×2 confusion matrices · metric bars · RG debiasing</span>
      </div>
      <div class="panel-body">
        <div v-if="!hasRecords" class="empty-state">
          No calibration records were supplied to this report.
        </div>
      </div>
    </section>

    <article
      v-for="(record, recordIndex) in records"
      :key="`${record.eval_bundle_id ?? 'cal'}-${recordIndex}`"
      class="panel"
    >
      <div class="panel-header">
        <div class="row">
          <h3>
            {{ record.judge_version ?? 'Judge version unknown' }}
            <span class="muted">· {{ record.calibration_dataset_id ?? 'dataset unknown' }}</span>
          </h3>
          <span class="pill" :class="statusClass(record.calibration_status)">
            {{ record.calibration_status ?? 'unknown' }}
          </span>
          <span v-if="record.ci_status" class="pill">{{ record.ci_status }}</span>
        </div>
        <span class="muted trace-id">
          bundle {{ record.eval_bundle_id ?? '—' }}
        </span>
      </div>

      <div class="panel-body stack">
        <section class="matrix-grid">
          <ConfusionMatrix title="Raw judge" :matrix="record.raw" />
          <ConfusionMatrix title="Hybrid judge" :matrix="record.hybrid" />
        </section>

        <section class="metric-bars">
          <div class="section-head">
            <h3>Precision / TPR / FPR / Youden J</h3>
            <div class="row legend-row">
              <span class="legend-item"><span class="legend-dot raw"></span>Raw judge</span>
              <span class="legend-item"
                ><span class="legend-dot hybrid"></span>Hybrid judge</span
              >
            </div>
          </div>
          <div class="bars-body">
            <div v-for="pair in barPairs(record)" :key="pair.label" class="bar-group">
              <div class="bar-group-label">{{ pair.label }}</div>
              <div class="bar-line">
                <span class="bar-arm muted">Raw</span>
                <div
                  class="bar-track"
                  role="img"
                  :aria-label="`Raw judge ${pair.label}: ${pair.rawText}`"
                >
                  <div class="bar-fill raw" :style="{ width: barWidth(pair.raw) }"></div>
                </div>
                <span class="num bar-value">{{ pair.rawText }}</span>
              </div>
              <div class="bar-line">
                <span class="bar-arm muted">Hybrid</span>
                <div
                  class="bar-track"
                  role="img"
                  :aria-label="`Hybrid judge ${pair.label}: ${pair.hybridText}`"
                >
                  <div class="bar-fill hybrid" :style="{ width: barWidth(pair.hybrid) }"></div>
                </div>
                <span class="num bar-value">{{ pair.hybridText }}</span>
              </div>
            </div>
          </div>
        </section>

        <section class="debiased">
          <div class="section-head">
            <h3>Rogan-Gladen debiased prevalence shift</h3>
            <span class="pill" :class="statusClass(record.ci_status)">
              CI status: {{ record.ci_status ?? 'unknown' }}
            </span>
          </div>
          <div class="debiased-grid">
            <div class="prevalence-table">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Estimate</th>
                    <th class="num">Prevalence</th>
                    <th class="num">95% CI</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Raw judge observed</td>
                    <td class="num">{{ fmtPct(record.debiased.raw_prevalence) }}</td>
                    <td class="num">—</td>
                  </tr>
                  <tr>
                    <td>Hybrid judge observed</td>
                    <td class="num">{{ fmtPct(record.debiased.hybrid_prevalence) }}</td>
                    <td class="num">—</td>
                  </tr>
                  <tr>
                    <td>
                      <strong>RG debiased</strong>
                      <span class="pill primary">theta_rg</span>
                    </td>
                    <td class="num">{{ fmtPct(record.debiased.rg_debiased_prevalence) }}</td>
                    <td class="num">
                      {{ fmtCI(record.debiased.ci_lower, record.debiased.ci_upper) }}
                    </td>
                  </tr>
                </tbody>
              </table>
              <div class="row shift-line">
                <span class="muted">Shift raw → RG</span>
                <span class="num shift-value">{{ fmtPct(record.debiased.shift_raw_to_rg) }}</span>
              </div>
            </div>
            <dl class="kv-grid">
              <div class="kv-item">
                <dt>theta_rg</dt>
                <dd class="num">{{ fmtNum(record.debiased.theta_rg, 4) }}</dd>
              </div>
              <div class="kv-item">
                <dt>Bootstrap samples</dt>
                <dd class="num">{{ fmtInt(record.debiased.bootstrap_samples) }}</dd>
              </div>
              <div class="kv-item">
                <dt>Valid bootstrap ratio</dt>
                <dd class="num">{{ fmtPct(record.debiased.valid_bootstrap_ratio) }}</dd>
              </div>
              <div class="kv-item">
                <dt>Dropped resamples</dt>
                <dd class="num">{{ fmtInt(record.debiased.dropped_resamples) }}</dd>
              </div>
              <div class="kv-item">
                <dt>Bootstrap seed</dt>
                <dd class="num">{{ fmtInt(record.debiased.bootstrap_seed) }}</dd>
              </div>
            </dl>
          </div>
        </section>

        <section class="decoys">
          <div class="section-head">
            <h3>False-positive decoy drill-down</h3>
            <span class="muted">{{ decoysFor(record).length }} decoy row(s)</span>
          </div>
          <div v-if="decoysFor(record).length === 0" class="muted decoy-empty">
            No false-positive decoy rows recorded for this calibration.
          </div>
          <div v-else class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Task / Trace</th>
                  <th>Model · Domain · Suite</th>
                  <th>Judge verdict</th>
                  <th>Human verdict</th>
                  <th class="num">Step</th>
                  <th>Evidence</th>
                </tr>
              </thead>
              <tbody>
                <template
                  v-for="(decoy, decoyIndex) in decoysFor(record)"
                  :key="`decoy-${recordIndex}-${decoyIndex}`"
                >
                  <tr>
                    <td>
                      <div>{{ decoy.task_id ?? '—' }}</div>
                      <div class="trace-id muted">{{ decoy.trace_id ?? '—' }}</div>
                    </td>
                    <td>
                      {{ decoy.model ?? '—' }} · {{ decoy.domain ?? '—' }} ·
                      <span class="pill" :class="decoy.suite === 'stress' ? 'warn' : 'primary'">
                        {{ decoy.suite }}
                      </span>
                    </td>
                    <td>
                      <span class="pill" :class="verdictClass(decoy.judge_verdict)">
                        {{ decoy.judge_verdict ?? '—' }}
                      </span>
                    </td>
                    <td>
                      <span class="pill" :class="verdictClass(decoy.human_verdict)">
                        {{ decoy.human_verdict ?? '—' }}
                      </span>
                    </td>
                    <td class="num">{{ fmtInt(decoy.step_index) }}</td>
                    <td>
                      <button
                        class="btn btn-small"
                        type="button"
                        :aria-expanded="Boolean(expanded[`${recordIndex}-${decoyIndex}`])"
                        @click="toggleRow(`${recordIndex}-${decoyIndex}`)"
                      >
                        {{ expanded[`${recordIndex}-${decoyIndex}`] ? 'Hide' : 'Inspect' }}
                      </button>
                    </td>
                  </tr>
                  <tr v-if="expanded[`${recordIndex}-${decoyIndex}`]">
                    <td colspan="6" class="decoy-detail">
                      <div class="stack">
                        <div v-if="decoy.quote" class="decoy-quote">“{{ decoy.quote }}”</div>
                        <div v-if="decoy.rationale" class="muted">{{ decoy.rationale }}</div>
                        <dl class="kv-grid">
                          <div class="kv-item">
                            <dt>Raw verdict</dt>
                            <dd>{{ decoy.raw_verdict ?? '—' }}</dd>
                          </div>
                          <div class="kv-item">
                            <dt>Hybrid verdict</dt>
                            <dd>{{ decoy.hybrid_verdict ?? '—' }}</dd>
                          </div>
                          <div class="kv-item">
                            <dt>Confidence</dt>
                            <dd class="num">{{ fmtNum(decoy.confidence, 3) }}</dd>
                          </div>
                        </dl>
                        <pre v-if="decoy.extra">{{ prettyJson(decoy.extra) }}</pre>
                      </div>
                    </td>
                  </tr>
                </template>
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </article>
  </div>
</template>

<style scoped>
.matrix-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr));
  gap: 0.75rem;
}

.section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
  margin-bottom: 0.5rem;
}

.legend-row {
  font-size: 0.75rem;
  color: var(--ink-muted);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

.legend-dot {
  width: 0.625rem;
  height: 0.625rem;
  border-radius: 2px;
  display: inline-block;
}

.legend-dot.raw,
.bar-fill.raw {
  background: var(--primary);
}

.legend-dot.hybrid,
.bar-fill.hybrid {
  background: var(--accent);
}

.bars-body {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr));
  gap: 0.625rem 1rem;
}

.bar-group {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.bar-group-label {
  font-size: 0.8125rem;
  font-weight: 600;
}

.bar-line {
  display: grid;
  grid-template-columns: 3rem minmax(0, 1fr) 4rem;
  align-items: center;
  gap: 0.375rem;
  font-size: 0.75rem;
}

.bar-arm {
  font-size: 0.75rem;
}

.bar-track {
  height: 0.5rem;
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  border: 1px solid var(--border-hairline);
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 2px;
}

.bar-value {
  text-align: right;
  color: var(--ink-secondary);
}

.debiased-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr));
  gap: 0.75rem;
  align-items: start;
}

.prevalence-table {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
}

.shift-line {
  padding-top: 0.375rem;
  font-size: 0.8125rem;
}

.shift-value {
  font-weight: 600;
  color: var(--primary);
}

.decoys {
  border-top: 1px solid var(--border-hairline);
  padding-top: 0.75rem;
}

.decoy-empty {
  font-size: 0.8125rem;
}

.decoy-detail {
  background: var(--surface-subtle);
}

.decoy-quote {
  font-style: italic;
  color: var(--ink);
  font-size: 0.8125rem;
}
</style>
