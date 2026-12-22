<script setup lang="ts">
import { computed } from 'vue'
import ParetoChart from '../components/ParetoChart.vue'
import type { Comparability, MetricRow, ReportPayload } from '../types'
import { fmtCI, fmtNum, fmtPct, statusClass, suiteClass } from '../lib/report'

const props = defineProps<{
  payload: ReportPayload
  rows: MetricRow[]
  comparability: Comparability
}>()

const sortedRows = computed(() =>
  [...props.rows].sort(
    (a, b) =>
      a.model.localeCompare(b.model) ||
      a.domain.localeCompare(b.domain) ||
      a.suite.localeCompare(b.suite),
  ),
)

const checkCounts = computed(() => {
  const counts = { pass: 0, warn: 0, fail: 0, info: 0 }
  for (const check of props.comparability.checks ?? []) {
    if (check.status in counts) counts[check.status as keyof typeof counts] += 1
  }
  return counts
})

interface DecayPoint {
  k: number
  pass_pow_k: number
  pass_at_k: number
}

interface DecaySeries {
  key: string
  label: string
  colorIndex: number
  points: DecayPoint[]
}

const decaySeries = computed<DecaySeries[]>(() => {
  const series: DecaySeries[] = []
  sortedRows.value.forEach((row, index) => {
    const points: DecayPoint[] = []
    for (const point of row.stability_curve ?? []) {
      if (
        typeof point.k !== 'number' ||
        typeof point.pass_pow_k !== 'number' ||
        typeof point.pass_at_k !== 'number' ||
        !Number.isFinite(point.pass_pow_k) ||
        !Number.isFinite(point.pass_at_k)
      ) {
        continue
      }
      points.push({ k: point.k, pass_pow_k: point.pass_pow_k, pass_at_k: point.pass_at_k })
    }
    points.sort((a, b) => a.k - b.k)
    if (points.length === 0) return
    series.push({
      key: `${row.model}|${row.domain}|${row.suite}`,
      label: `${row.model} · ${row.domain} · ${row.suite}`,
      colorIndex: index % 6,
      points,
    })
  })
  return series
})

const decayMaxK = computed(() =>
  decaySeries.value.reduce(
    (max, series) => Math.max(max, ...series.points.map((point) => point.k)),
    1,
  ),
)

const decayWidth = 560
const decayHeight = 280
const decayPad = { left: 50, right: 20, top: 18, bottom: 40 }
const decayInnerW = decayWidth - decayPad.left - decayPad.right
const decayInnerH = decayHeight - decayPad.top - decayPad.bottom
const yTicks = [0, 0.25, 0.5, 0.75, 1]

function decayX(k: number): number {
  const maxK = Math.max(1, decayMaxK.value)
  return decayPad.left + ((k - 1) / Math.max(1, maxK - 1)) * decayInnerW
}

function decayY(value: number): number {
  const clamped = Math.max(0, Math.min(1, value))
  return decayPad.top + (1 - clamped) * decayInnerH
}

function decayPath(series: DecaySeries): string {
  return series.points
    .map(
      (point, index) =>
        `${index === 0 ? 'M' : 'L'} ${decayX(point.k).toFixed(2)} ${decayY(point.pass_pow_k).toFixed(2)}`,
    )
    .join(' ')
}

const decayXTicks = computed(() => {
  const maxK = Math.max(1, decayMaxK.value)
  const ticks: number[] = []
  for (let k = 1; k <= maxK; k += 1) ticks.push(k)
  return ticks
})

const spentWasteLabel = computed(() => {
  const values = sortedRows.value
    .map((row) => row.wasted_spend_pct)
    .filter((value): value is number => value !== null && value !== undefined)
  if (!values.length) return '—'
  const avg = values.reduce((sum, value) => sum + value, 0) / values.length
  return `${avg.toFixed(1)}%`
})
</script>

<template>
  <div class="overview stack">
    <section class="panel">
      <div class="panel-header">
        <div class="row">
          <h2>Comparability pre-check</h2>
          <span class="pill" :class="statusClass(comparability.status)">
            {{ comparability.status }}
          </span>
        </div>
        <span class="muted summary-counts">
          {{ checkCounts.pass }} pass · {{ checkCounts.warn }} warn ·
          {{ checkCounts.fail }} fail · {{ checkCounts.info }} info
        </span>
      </div>
      <div class="panel-body checks-grid">
        <div v-for="check in comparability.checks" :key="check.id" class="check-item">
          <span class="pill" :class="statusClass(check.status)">{{ check.status }}</span>
          <div>
            <strong>{{ check.label }}</strong>
            <div class="muted check-detail">{{ check.detail ?? '—' }}</div>
          </div>
        </div>
        <div v-if="(comparability.checks ?? []).length === 0" class="empty-state">
          No comparability checks recorded.
        </div>
      </div>
    </section>

    <section class="summary-strip">
      <div class="summary-tile">
        <span class="muted">Base trials</span>
        <span class="metric-value">{{ payload.suite_split.base }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Stress trials</span>
        <span class="metric-value">{{ payload.suite_split.stress }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Models</span>
        <span class="metric-value">{{ payload.models.length }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Metric cells</span>
        <span class="metric-value">{{ sortedRows.length }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Avg wasted spend</span>
        <span class="metric-value">{{ spentWasteLabel }}</span>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2>Cross-model × domain matrix</h2>
        <span class="muted">base vs stress split · RG calibrated rate with 95% CI</span>
      </div>
      <div class="panel-body table-scroll">
        <div v-if="sortedRows.length === 0" class="empty-state">
          No metric cells match the current filters.
        </div>
        <table v-else class="data-table matrix-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Domain</th>
              <th>Suite</th>
              <th class="num">pass@1</th>
              <th class="num">pass@k</th>
              <th class="num">pass^k</th>
              <th class="num">RG calibrated (95% CI)</th>
              <th class="num">Progress</th>
              <th class="num">CPS raw → cal</th>
              <th class="num">Wasted spend</th>
              <th class="num">N</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in sortedRows" :key="`${row.model}|${row.domain}|${row.suite}`">
              <td>{{ row.model }}</td>
              <td>{{ row.domain }}</td>
              <td>
                <span class="pill" :class="suiteClass(row.suite)">{{ row.suite }}</span>
              </td>
              <td class="num">{{ fmtPct(row.pass_at_1) }}</td>
              <td class="num" :title="`k = ${row.k ?? 1}`">{{ fmtPct(row.pass_at_k) }}</td>
              <td class="num">{{ fmtPct(row.pass_pow_k) }}</td>
              <td class="num">
                {{ fmtPct(row.rg_calibrated_rate) }}
                <span class="ci-text">{{ fmtCI(row.rg_ci_lower, row.rg_ci_upper) }}</span>
              </td>
              <td class="num">{{ fmtPct(row.progress_score) }}</td>
              <td class="num">
                {{ fmtNum(row.raw_cps, 3) }} → {{ fmtNum(row.calibrated_est_cps, 3) }}
              </td>
              <td class="num">
                {{
                  row.wasted_spend_pct === null || row.wasted_spend_pct === undefined
                    ? '—'
                    : `${row.wasted_spend_pct.toFixed(1)}%`
                }}
              </td>
              <td class="num">{{ row.n_trajectories }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="chart-grid">
      <div class="panel">
        <div class="panel-header">
          <h2>pass^k decay curve</h2>
          <span class="muted">k = 1 … {{ decayMaxK }}</span>
        </div>
        <div class="panel-body">
          <div v-if="decaySeries.length === 0" class="empty-state">
            No exact stability curve observations match the current filters.
          </div>
          <template v-else>
            <svg
              class="chart-svg"
              :viewBox="`0 0 ${decayWidth} ${decayHeight}`"
              role="img"
              aria-label="pass power k decay curves across models and domains"
            >
              <g v-for="tick in yTicks" :key="`dy-${tick}`">
                <line
                  class="grid-line"
                  :x1="decayPad.left"
                  :x2="decayWidth - decayPad.right"
                  :y1="decayY(tick)"
                  :y2="decayY(tick)"
                />
                <text
                  class="axis-label"
                  :x="decayPad.left - 8"
                  :y="decayY(tick) + 4"
                  text-anchor="end"
                >
                  {{ fmtPct(tick, 0) }}
                </text>
              </g>
              <g v-for="k in decayXTicks" :key="`dx-${k}`">
                <line
                  class="grid-line"
                  :x1="decayX(k)"
                  :x2="decayX(k)"
                  :y1="decayPad.top"
                  :y2="decayHeight - decayPad.bottom"
                />
                <text
                  class="axis-label"
                  :x="decayX(k)"
                  :y="decayHeight - decayPad.bottom + 18"
                  text-anchor="middle"
                >
                  {{ k }}
                </text>
              </g>
              <line
                class="axis-line"
                :x1="decayPad.left"
                :x2="decayPad.left"
                :y1="decayPad.top"
                :y2="decayHeight - decayPad.bottom"
              />
              <line
                class="axis-line"
                :x1="decayPad.left"
                :x2="decayWidth - decayPad.right"
                :y1="decayHeight - decayPad.bottom"
                :y2="decayHeight - decayPad.bottom"
              />
              <text
                class="axis-title"
                :x="decayWidth - decayPad.right"
                :y="decayHeight - 8"
                text-anchor="end"
              >
                k trials
              </text>
              <g v-for="series in decaySeries" :key="series.key">
                <path
                  class="decay-line"
                  :class="`s${series.colorIndex}`"
                  :d="decayPath(series)"
                />
                <circle
                  v-for="point in series.points"
                  :key="`${series.key}-${point.k}`"
                  class="decay-dot"
                  :class="`s${series.colorIndex}`"
                  :cx="decayX(point.k)"
                  :cy="decayY(point.pass_pow_k)"
                  r="3"
                >
                  <title>
                    {{ series.label }} · k={{ point.k }} · pass^k
                    {{ fmtPct(point.pass_pow_k, 2) }} · pass@k {{ fmtPct(point.pass_at_k, 2) }}
                  </title>
                </circle>
              </g>
            </svg>
            <ul class="legend">
              <li v-for="series in decaySeries" :key="`legend-${series.key}`">
                <span class="swatch" :class="`s${series.colorIndex}`" aria-hidden="true"></span>
                <span>{{ series.label }}</span>
              </li>
            </ul>
          </template>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2>Cost vs pass^k Pareto</h2>
          <span class="muted">hover or focus points for 95% CIs</span>
        </div>
        <div class="panel-body">
          <ParetoChart :rows="rows" />
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.summary-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
  gap: 0.5rem;
}

.summary-tile {
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--surface-raised);
  padding: 0.5rem 0.625rem;
  display: flex;
  flex-direction: column;
  gap: 0.125rem;
}

.summary-tile .metric-value {
  font-size: var(--text-md);
  font-weight: 600;
}

.checks-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr));
  gap: 0.5rem 0.75rem;
}

.check-item {
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  font-size: 0.8125rem;
}

.check-detail {
  font-size: 0.75rem;
  margin-top: 0.125rem;
}

.summary-counts {
  font-size: 0.75rem;
}

.ci-text {
  display: inline;
  color: var(--ink-muted);
  font-size: 0.75rem;
}

.chart-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr));
  gap: 0.75rem;
}

.chart-svg {
  display: block;
  width: 100%;
  height: auto;
}

.grid-line {
  stroke: var(--border-hairline);
  stroke-width: 1;
}

.axis-line {
  stroke: var(--border-strong);
  stroke-width: 1;
}

.axis-label {
  fill: var(--ink-muted);
  font-size: 0.75rem;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

.axis-title {
  fill: var(--ink-muted);
  font-size: 0.75rem;
}

.decay-line {
  fill: none;
  stroke-width: 2;
}

.decay-line.s0 {
  stroke: var(--primary);
}

.decay-line.s1 {
  stroke: var(--accent);
}

.decay-line.s2 {
  stroke: var(--status-pass);
}

.decay-line.s3 {
  stroke: var(--status-warn);
}

.decay-line.s4 {
  stroke: var(--status-fail);
}

.decay-line.s5 {
  stroke: var(--status-infra);
}

.decay-dot.s0,
.swatch.s0 {
  fill: var(--primary);
  background: var(--primary);
}

.decay-dot.s1,
.swatch.s1 {
  fill: var(--accent);
  background: var(--accent);
}

.decay-dot.s2,
.swatch.s2 {
  fill: var(--status-pass);
  background: var(--status-pass);
}

.decay-dot.s3,
.swatch.s3 {
  fill: var(--status-warn);
  background: var(--status-warn);
}

.decay-dot.s4,
.swatch.s4 {
  fill: var(--status-fail);
  background: var(--status-fail);
}

.decay-dot.s5,
.swatch.s5 {
  fill: var(--status-infra);
  background: var(--status-infra);
}

.legend {
  list-style: none;
  margin: 0.5rem 0 0;
  padding: 0;
  display: flex;
  flex-wrap: wrap;
  gap: 0.375rem 0.75rem;
  font-size: 0.75rem;
  color: var(--ink-secondary);
}

.legend li {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

.swatch {
  width: 0.625rem;
  height: 0.625rem;
  border-radius: 2px;
  display: inline-block;
}
</style>
