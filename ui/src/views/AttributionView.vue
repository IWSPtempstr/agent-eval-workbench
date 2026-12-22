<script setup lang="ts">
import { computed } from 'vue'
import type {
  AttributionData,
  CrossTabRow,
  WhoAndWhenData,
  WhoAndWhenMetrics,
} from '../types'
import { emptyWhoMetrics, fmtInt, fmtPct, statusClass } from '../lib/report'

const props = defineProps<{
  attribution: AttributionData
  whoAndWhen: WhoAndWhenData
  selectedCategory: string | null
}>()

const emit = defineEmits<{ (event: 'select-category', category: string): void }>()

const cellIndex = computed(() => {
  const index = new Map<string, CrossTabRow>()
  for (const row of props.attribution.cross_tab) {
    index.set(`${row.category}\u0000${row.terminal_symptom}`, row)
  }
  return index
})

function cellFor(category: string, symptom: string): CrossTabRow | null {
  return cellIndex.value.get(`${category}\u0000${symptom}`) ?? null
}

function rowTotal(category: string): number {
  return props.attribution.cross_tab
    .filter((row) => row.category === category)
    .reduce((sum, row) => sum + row.count, 0)
}

interface WhoColumn {
  key: string
  label: string
  metrics: WhoAndWhenMetrics
}

const whoColumns = computed<WhoColumn[]>(() => [
  {
    key: 'Algorithm-Generated',
    label: 'Algorithm-Generated',
    metrics:
      props.whoAndWhen.subsets['Algorithm-Generated'] ??
      emptyWhoMetrics('Algorithm-Generated'),
  },
  {
    key: 'Hand-Crafted',
    label: 'Hand-Crafted',
    metrics:
      props.whoAndWhen.subsets['Hand-Crafted'] ?? emptyWhoMetrics('Hand-Crafted'),
  },
  {
    key: 'Overall',
    label: 'Overall',
    metrics: props.whoAndWhen.overall ?? emptyWhoMetrics('Overall'),
  },
])

const verificationCounts = computed(() => {
  const counts = new Map<string, number>()
  for (const record of props.attribution.records) {
    const key = record.verification_status || 'unknown'
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  return [...counts.entries()]
    .map(([status, count]) => ({ status, count }))
    .sort((a, b) => a.status.localeCompare(b.status))
})

function selectCategory(category: string): void {
  emit('select-category', category)
}
</script>

<template>
  <div class="attribution stack">
    <section class="summary-strip">
      <div class="summary-tile">
        <span class="muted">Attributed failures</span>
        <span class="metric-value">{{ attribution.records.length }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Root-cause categories</span>
        <span class="metric-value">{{ attribution.categories.length }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Terminal symptoms</span>
        <span class="metric-value">{{ attribution.symptoms.length }}</span>
      </div>
      <div class="summary-tile">
        <span class="muted">Verification mix</span>
        <div class="row verification-mix">
          <span
            v-for="entry in verificationCounts"
            :key="entry.status"
            class="pill"
            :class="statusClass(entry.status)"
          >
            {{ entry.status }}: {{ entry.count }}
          </span>
          <span v-if="verificationCounts.length === 0" class="muted">—</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <div class="row">
          <h2>Root-cause category × terminal symptom</h2>
          <span v-if="selectedCategory" class="pill primary">
            Active filter: {{ selectedCategory }}
          </span>
        </div>
        <span class="muted">click a category to filter trajectories in View 4</span>
      </div>
      <div class="panel-body">
        <div v-if="attribution.records.length === 0" class="empty-state">
          No attributed failures match the current filters.
        </div>
        <div v-else class="table-scroll">
          <table class="data-table crosstab">
            <thead>
              <tr>
                <th>Root-cause category</th>
                <th
                  v-for="symptom in attribution.symptoms"
                  :key="symptom"
                  class="num"
                >
                  {{ symptom }}
                </th>
                <th class="num">Total</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="category in attribution.categories"
                :key="category"
                :class="{ selected: selectedCategory === category }"
              >
                <td>
                  <button
                    class="cat-btn"
                    :class="{ active: selectedCategory === category }"
                    type="button"
                    :aria-pressed="selectedCategory === category"
                    :title="`Filter trajectories by ${category}`"
                    @click="selectCategory(category)"
                  >
                    {{ category }}
                  </button>
                </td>
                <td
                  v-for="symptom in attribution.symptoms"
                  :key="`${category}-${symptom}`"
                  class="num"
                >
                  <span v-if="cellFor(category, symptom)" class="count-cell">
                    {{ cellFor(category, symptom)?.count }}
                  </span>
                  <span v-else class="muted">·</span>
                </td>
                <td class="num">{{ rowTotal(category) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2>Who &amp; When · dual-subset benchmark</h2>
        <span class="muted">Step@1 / Step@3 / Who accuracy</span>
      </div>
      <div class="panel-body">
        <div v-if="!whoAndWhen.available" class="empty-state who-empty">
          No Who &amp; When report was supplied to this payload.
        </div>
        <div class="table-scroll">
          <table class="data-table who-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th v-for="column in whoColumns" :key="column.key" class="num">
                  {{ column.label }}
                  <span class="muted metric-count">
                    n={{ fmtInt(column.metrics.sample_count) }}
                  </span>
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Step@1 (when accuracy)</td>
                <td v-for="column in whoColumns" :key="`s1-${column.key}`" class="num">
                  {{ fmtPct(column.metrics.step_at_1) }}
                </td>
              </tr>
              <tr>
                <td>Step@3</td>
                <td v-for="column in whoColumns" :key="`s3-${column.key}`" class="num">
                  {{ fmtPct(column.metrics.step_at_3) }}
                </td>
              </tr>
              <tr>
                <td>Step@±1</td>
                <td v-for="column in whoColumns" :key="`spm1-${column.key}`" class="num">
                  {{ fmtPct(column.metrics.step_pm_1) }}
                </td>
              </tr>
              <tr>
                <td>Who accuracy (agent)</td>
                <td v-for="column in whoColumns" :key="`who-${column.key}`" class="num">
                  {{ fmtPct(column.metrics.who_accuracy) }}
                </td>
              </tr>
              <tr>
                <td>Inconclusive rate</td>
                <td v-for="column in whoColumns" :key="`inc-${column.key}`" class="num">
                  {{ fmtPct(column.metrics.inconclusive_rate) }}
                </td>
              </tr>
              <tr>
                <td>Inconclusive count</td>
                <td
                  v-for="column in whoColumns"
                  :key="`incc-${column.key}`"
                  class="num"
                >
                  {{ fmtInt(column.metrics.inconclusive_count) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.summary-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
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

.verification-mix {
  gap: 0.25rem;
}

.cat-btn {
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  color: var(--ink);
  font-family: var(--font-mono);
  font-size: 0.75rem;
  padding: 0.125rem 0.375rem;
  cursor: pointer;
  text-align: left;
}

.cat-btn:hover,
.cat-btn.active {
  background: var(--primary-tint);
  border-color: var(--primary);
  color: var(--primary);
}

.cat-btn.active {
  font-weight: 600;
}

.count-cell {
  font-weight: 600;
}

.crosstab td,
.crosstab th {
  white-space: nowrap;
}

.who-empty {
  margin-bottom: 0.625rem;
}

.metric-count {
  font-weight: 400;
  font-size: 0.75rem;
  margin-left: 0.25rem;
}
</style>
