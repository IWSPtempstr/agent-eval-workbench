<script setup lang="ts">
import { computed, ref } from 'vue'
import type { MetricRow } from '../types'
import { fmtCI, fmtMoney, fmtNum, fmtPct } from '../lib/report'

const props = defineProps<{ rows: MetricRow[] }>()

const width = 560
const height = 300
const pad = { left: 50, right: 22, top: 18, bottom: 42 }

interface Point {
  row: MetricRow
  colorIndex: number
  x: number
  y: number
  leftPct: number
  topPct: number
}

const costRows = computed(() =>
  props.rows.filter(
    (row) =>
      row.pass_pow_k !== null &&
      row.pass_pow_k !== undefined &&
      row.cost_per_run !== null &&
      row.cost_per_run !== undefined,
  ),
)

const maxCost = computed(() => {
  const values = costRows.value.map((row) => row.cost_per_run as number)
  const max = values.length ? Math.max(...values) : 1
  return max > 0 ? max * 1.1 : 1
})

const innerW = width - pad.left - pad.right
const innerH = height - pad.top - pad.bottom

function xScale(cost: number): number {
  return pad.left + (cost / maxCost.value) * innerW
}

function yScale(value: number): number {
  const clamped = Math.max(0, Math.min(1, value))
  return pad.top + (1 - clamped) * innerH
}

const points = computed<Point[]>(() =>
  costRows.value.map((row, index) => {
    const x = xScale(row.cost_per_run as number)
    const y = yScale(row.pass_pow_k as number)
    return {
      row,
      colorIndex: index % 6,
      x,
      y,
      leftPct: (x / width) * 100,
      topPct: (y / height) * 100,
    }
  }),
)

const yTicks = [0, 0.25, 0.5, 0.75, 1]
const xTicks = computed(() => [0, maxCost.value / 2, maxCost.value])

const hovered = ref<number | null>(null)

function showPoint(index: number): void {
  hovered.value = index
}

function hidePoint(): void {
  hovered.value = null
}

const hoveredPoint = computed<Point | null>(() =>
  hovered.value === null ? null : points.value[hovered.value] ?? null,
)
</script>

<template>
  <div class="pareto-wrap">
    <div v-if="points.length === 0" class="empty-state">
      No cost / pass^k pairs match the current filters.
    </div>
    <div v-else class="chart-frame">
      <svg
        class="chart-svg"
        :viewBox="`0 0 ${width} ${height}`"
        role="img"
        aria-label="Cost versus pass^k Pareto scatter chart"
      >
        <g v-for="tick in yTicks" :key="`y-${tick}`">
          <line
            class="grid-line"
            :x1="pad.left"
            :x2="width - pad.right"
            :y1="yScale(tick)"
            :y2="yScale(tick)"
          />
          <text class="axis-label" :x="pad.left - 8" :y="yScale(tick) + 4" text-anchor="end">
            {{ fmtPct(tick, 0) }}
          </text>
        </g>
        <g v-for="tick in xTicks" :key="`x-${tick}`">
          <line
            class="grid-line"
            :x1="xScale(tick)"
            :x2="xScale(tick)"
            :y1="pad.top"
            :y2="height - pad.bottom"
          />
          <text
            class="axis-label"
            :x="xScale(tick)"
            :y="height - pad.bottom + 18"
            text-anchor="middle"
          >
            {{ fmtMoney(tick) }}
          </text>
        </g>
        <line
          class="axis-line"
          :x1="pad.left"
          :x2="pad.left"
          :y1="pad.top"
          :y2="height - pad.bottom"
        />
        <line
          class="axis-line"
          :x1="pad.left"
          :x2="width - pad.right"
          :y1="height - pad.bottom"
          :y2="height - pad.bottom"
        />
        <text class="axis-title" :x="width - pad.right" :y="height - 8" text-anchor="end">
          cost per run (USD)
        </text>
        <text
          class="axis-title"
          :x="pad.left - 34"
          :y="pad.top + 8"
          text-anchor="start"
          :transform="`rotate(-90 12 ${pad.top + 8})`"
        >
          pass^k
        </text>

        <template v-for="(point, index) in points" :key="`${point.row.model}-${index}`">
          <circle
            class="scatter-point"
            :class="[`s${point.colorIndex}`, { active: hovered === index }]"
            :cx="point.x"
            :cy="point.y"
            r="5.5"
            tabindex="0"
            :aria-label="`${point.row.model} ${point.row.domain} ${point.row.suite}: pass^k ${fmtPct(point.row.pass_pow_k)}, cost ${fmtMoney(point.row.cost_per_run)}. Press Escape to dismiss.`"
            @mouseenter="showPoint(index)"
            @mouseleave="hidePoint"
            @focus="showPoint(index)"
            @blur="hidePoint"
            @keydown.escape="hidePoint"
          />
        </template>
      </svg>

      <div
        v-if="hoveredPoint"
        class="tooltip"
        role="tooltip"
        :style="{ left: `${hoveredPoint.leftPct}%`, top: `${hoveredPoint.topPct}%` }"
      >
        <div class="tooltip-title">
          {{ hoveredPoint.row.model }} · {{ hoveredPoint.row.domain }}
        </div>
        <div class="tooltip-sub">{{ hoveredPoint.row.suite }} suite</div>
        <dl class="tooltip-grid">
          <dt>pass^k (k={{ hoveredPoint.row.k ?? 1 }})</dt>
          <dd class="num">{{ fmtPct(hoveredPoint.row.pass_pow_k, 2) }}</dd>
          <dt>pass^k 95% CI</dt>
          <dd class="num">
            {{ fmtCI(hoveredPoint.row.ci_lower, hoveredPoint.row.ci_upper) }}
          </dd>
          <dt>RG calibrated</dt>
          <dd class="num">{{ fmtPct(hoveredPoint.row.rg_calibrated_rate, 2) }}</dd>
          <dt>RG 95% CI</dt>
          <dd class="num">
            {{ fmtCI(hoveredPoint.row.rg_ci_lower, hoveredPoint.row.rg_ci_upper) }}
          </dd>
          <dt>Cost / run</dt>
          <dd class="num">{{ fmtMoney(hoveredPoint.row.cost_per_run) }}</dd>
          <dt>CPS raw → cal</dt>
          <dd class="num">
            {{ fmtNum(hoveredPoint.row.raw_cps, 3) }} →
            {{ fmtNum(hoveredPoint.row.calibrated_est_cps, 3) }}
          </dd>
        </dl>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pareto-wrap {
  min-height: 14rem;
}

.chart-frame {
  position: relative;
}

.chart-svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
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

.scatter-point {
  cursor: pointer;
  stroke: var(--surface-raised);
  stroke-width: 1.5;
}

.scatter-point.s0 {
  fill: var(--primary);
}

.scatter-point.s1 {
  fill: var(--accent);
}

.scatter-point.s2 {
  fill: var(--status-pass);
}

.scatter-point.s3 {
  fill: var(--status-warn);
}

.scatter-point.s4 {
  fill: var(--status-fail);
}

.scatter-point.s5 {
  fill: var(--status-infra);
}

.scatter-point.active {
  stroke: var(--ink);
  stroke-width: 2;
}

.tooltip {
  position: absolute;
  transform: translate(-50%, calc(-100% - 0.75rem));
  background: var(--bg);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  padding: 0.5rem 0.625rem;
  font-size: 0.75rem;
  width: max-content;
  max-width: 16rem;
  pointer-events: none;
  z-index: 2;
}

.tooltip-title {
  font-weight: 600;
  color: var(--ink);
  font-size: 0.8125rem;
}

.tooltip-sub {
  color: var(--ink-muted);
  margin-bottom: 0.375rem;
}

.tooltip-grid {
  display: grid;
  grid-template-columns: auto auto;
  gap: 0.125rem 0.5rem;
  margin: 0;
}

.tooltip-grid dt {
  color: var(--ink-muted);
}

.tooltip-grid dd {
  margin: 0;
  text-align: right;
  color: var(--ink);
}
</style>
