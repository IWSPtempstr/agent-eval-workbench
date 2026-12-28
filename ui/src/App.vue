<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import AttributionView from './views/AttributionView.vue'
import CalibrationView from './views/CalibrationView.vue'
import OverviewView from './views/OverviewView.vue'
import TrajectoryView from './views/TrajectoryView.vue'
import TrendView from './views/TrendView.vue'
import type {
  ActiveTab,
  AttributionData,
  CrossTabRow,
  GlobalFilters,
  ReportPayload,
} from './types'
import { readInjectedPayload, statusClass } from './lib/report'

const loaded = readInjectedPayload()
const payload = ref<ReportPayload>(loaded.payload)
const injected = ref(loaded.injected)
const loadError = ref(loaded.error)

const theme = ref<'light' | 'dark'>('light')
try {
  const saved = window.localStorage.getItem('agenteval-theme')
  if (saved === 'dark' || saved === 'light') theme.value = saved
} catch {
  theme.value = 'light'
}

watch(
  theme,
  (value) => {
    document.documentElement.setAttribute('data-theme', value)
    try {
      window.localStorage.setItem('agenteval-theme', value)
    } catch {
      /* storage unavailable */
    }
  },
  { immediate: true },
)

watch(
  () => payload.value.title,
  (title) => {
    document.title = title || 'Agent Eval Workbench Report'
  },
  { immediate: true },
)

const filters = reactive<GlobalFilters>({
  model: 'all',
  domain: 'all',
  suite: 'all',
  status: 'all',
})

const activeTab = ref<ActiveTab>('overview')
const selectedCategory = ref<string | null>(null)

const tabs: { id: ActiveTab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'calibration', label: 'Calibration' },
  { id: 'attribution', label: 'Attribution' },
  { id: 'trajectories', label: 'Trajectories' },
  { id: 'trend', label: 'Trend' },
]

const modelOptions = computed(() => {
  const values = new Set<string>()
  for (const model of payload.value.models) values.add(model.id)
  for (const row of payload.value.metrics) if (row.model) values.add(row.model)
  for (const trace of payload.value.trajectories) if (trace.model) values.add(trace.model)
  return [...values].sort()
})

const domainOptions = computed(() => {
  const values = new Set<string>()
  for (const model of payload.value.models) model.domains.forEach((d) => values.add(d))
  for (const row of payload.value.metrics) if (row.domain) values.add(row.domain)
  for (const trace of payload.value.trajectories) if (trace.domain) values.add(trace.domain)
  return [...values].sort()
})

const statusOptions = computed(() => {
  const values = new Set<string>()
  for (const trace of payload.value.trajectories) if (trace.status) values.add(trace.status)
  return [...values].sort()
})

function matchesGlobal(item: {
  model?: string | null
  domain?: string | null
  suite?: string | null
  status?: string | null
}): boolean {
  if (filters.model !== 'all' && item.model !== filters.model) return false
  if (filters.domain !== 'all' && item.domain !== filters.domain) return false
  if (filters.suite !== 'all' && item.suite !== filters.suite) return false
  if (filters.status !== 'all' && item.status !== filters.status) return false
  return true
}

const filteredMetrics = computed(() =>
  payload.value.metrics.filter((row) =>
    matchesGlobal({
      model: row.model,
      domain: row.domain,
      suite: row.suite,
      status: null,
    }),
  ),
)

const filteredTraces = computed(() =>
  payload.value.trajectories.filter((trace) => {
    if (!matchesGlobal(trace)) return false
    if (selectedCategory.value && trace.root_cause_category !== selectedCategory.value) {
      return false
    }
    return true
  }),
)

const filteredReplays = computed(() => {
  const traceIndex = new Map(payload.value.trajectories.map((trace) => [trace.trace_id, trace]))
  return payload.value.replays.filter((replay) => {
    const source = traceIndex.get(replay.source_trace_id)
    return matchesGlobal({
      model: replay.model ?? source?.model ?? null,
      domain: replay.domain ?? source?.domain ?? null,
      suite: replay.suite ?? source?.suite ?? null,
      status: source?.status ?? replay.status ?? null,
    })
  })
})

const filteredAttribution = computed<AttributionData>(() => {
  const records = payload.value.attribution.records.filter((record) => matchesGlobal(record))
  const counts = new Map<string, CrossTabRow>()
  for (const record of records) {
    const key = `${record.category}\u0000${record.terminal_symptom}`
    const entry =
      counts.get(key) ??
      ({
        category: record.category,
        terminal_symptom: record.terminal_symptom,
        count: 0,
        trace_ids: [],
      } as CrossTabRow)
    entry.count += 1
    if (record.trace_id && !entry.trace_ids.includes(record.trace_id)) {
      entry.trace_ids.push(record.trace_id)
    }
    counts.set(key, entry)
  }
  const cross_tab = [...counts.values()].sort(
    (a, b) =>
      a.category.localeCompare(b.category) ||
      a.terminal_symptom.localeCompare(b.terminal_symptom),
  )
  const categories = [...new Set(records.map((r) => r.category))].sort()
  const symptoms = [...new Set(records.map((r) => r.terminal_symptom))].sort()
  return { records, cross_tab, categories, symptoms }
})

function resetFilters(): void {
  filters.model = 'all'
  filters.domain = 'all'
  filters.suite = 'all'
  filters.status = 'all'
  selectedCategory.value = null
}

function clearCategory(): void {
  selectedCategory.value = null
}

function onSelectCategory(category: string): void {
  selectedCategory.value = category
  activeTab.value = 'trajectories'
}

function toggleTheme(): void {
  theme.value = theme.value === 'dark' ? 'light' : 'dark'
}

const comparabilityLabel = computed(() => payload.value.comparability.status ?? 'info')
</script>

<template>
  <div class="app-shell">
    <header class="app-header">
      <div class="brand-block">
        <div class="brand-mark" aria-hidden="true"><span></span></div>
        <div class="brand-text">
          <h1>{{ payload.title }}</h1>
          <div class="subline">
            <span>{{ payload.trajectories.length }} trajectories</span>
            <span aria-hidden="true">·</span>
            <span>{{ payload.models.length }} models</span>
            <span aria-hidden="true">·</span>
            <span class="pill primary">{{ payload.suite_split.base }} base trials</span>
            <span class="pill warn">{{ payload.suite_split.stress }} stress trials</span>
          </div>
        </div>
      </div>
      <div class="header-actions">
        <span class="pill" :class="statusClass(payload.comparability.status)">
          Comparability: {{ comparabilityLabel }}
        </span>
        <button
          class="btn"
          type="button"
          :aria-label="theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'"
          @click="toggleTheme"
        >
          <span aria-hidden="true">{{ theme === 'dark' ? '◐' : '◑' }}</span>
          <span>{{ theme === 'dark' ? 'Light' : 'Dark' }}</span>
        </button>
      </div>
    </header>

    <section class="filter-bar" aria-label="Global filters">
      <label class="field">
        <span>Model</span>
        <select v-model="filters.model" class="select" aria-label="Filter by model">
          <option value="all">All models</option>
          <option v-for="model in modelOptions" :key="model" :value="model">{{ model }}</option>
        </select>
      </label>
      <label class="field">
        <span>Domain</span>
        <select v-model="filters.domain" class="select" aria-label="Filter by domain">
          <option value="all">All domains</option>
          <option v-for="domain in domainOptions" :key="domain" :value="domain">
            {{ domain }}
          </option>
        </select>
      </label>
      <label class="field">
        <span>Suite</span>
        <select v-model="filters.suite" class="select" aria-label="Filter by suite">
          <option value="all">Base + stress</option>
          <option value="base">Base</option>
          <option value="stress">Stress</option>
        </select>
      </label>
      <label class="field">
        <span>Status</span>
        <select v-model="filters.status" class="select" aria-label="Filter by status">
          <option value="all">All statuses</option>
          <option v-for="status in statusOptions" :key="status" :value="status">
            {{ status }}
          </option>
        </select>
      </label>
      <span v-if="selectedCategory" class="pill primary active-filter">
        Category: {{ selectedCategory }}
        <button
          class="chip-clear"
          type="button"
          aria-label="Clear category filter"
          @click="clearCategory"
        >
          ×
        </button>
      </span>
      <button class="btn btn-small" type="button" @click="resetFilters">Reset filters</button>
    </section>

    <nav class="tabs view-tabs" role="tablist" aria-label="Report views">
      <button
        v-for="tab in tabs"
        :key="tab.id"
        class="tab"
        :class="{ active: activeTab === tab.id }"
        type="button"
        role="tab"
        :aria-selected="activeTab === tab.id"
        @click="activeTab = tab.id"
      >
        {{ tab.label }}
      </button>
    </nav>

    <main class="view-area">
      <div v-if="!injected" class="empty-state" role="status">
        <strong>No report payload injected.</strong>
        <div>
          {{
            loadError ??
            'This template is empty until the Python exporter injects a ReportPayload.'
          }}
        </div>
      </div>

      <OverviewView
        v-if="activeTab === 'overview'"
        :payload="payload"
        :rows="filteredMetrics"
        :comparability="payload.comparability"
      />
      <CalibrationView
        v-else-if="activeTab === 'calibration'"
        :records="payload.calibration.records"
        :filters="filters"
      />
      <AttributionView
        v-else-if="activeTab === 'attribution'"
        :attribution="filteredAttribution"
        :who-and-when="payload.who_and_when"
        :selected-category="selectedCategory"
        @select-category="onSelectCategory"
      />
      <TrajectoryView
        v-else-if="activeTab === 'trajectories'"
        :trajectories="filteredTraces"
        :replays="filteredReplays"
        :comparability="payload.comparability"
        :selected-category="selectedCategory"
        :total-traces="payload.trajectories.length"
        @clear-category="clearCategory"
      />
      <TrendView v-else />
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  max-width: 1440px;
  margin: 0 auto;
  padding: 0.875rem 1.25rem 2rem;
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.app-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--border-hairline);
}

.brand-block {
  display: flex;
  align-items: center;
  gap: 0.625rem;
}

.brand-mark {
  width: 1.5rem;
  height: 1.5rem;
  border-radius: var(--radius-md);
  border: 1px solid var(--primary);
  background: var(--primary-tint);
  display: grid;
  place-items: center;
  flex: none;
}

.brand-mark span {
  width: 0.5rem;
  height: 0.5rem;
  border-radius: var(--radius-sm);
  background: var(--primary);
}

.brand-text {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.subline {
  display: flex;
  align-items: center;
  gap: 0.375rem;
  flex-wrap: wrap;
  font-size: 0.8125rem;
  color: var(--ink-muted);
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.filter-bar {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding: 0.5rem 0.625rem;
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  background: var(--surface-subtle);
}

.active-filter {
  gap: 0.25rem;
}

.chip-clear {
  border: none;
  background: transparent;
  color: var(--primary);
  cursor: pointer;
  padding: 0 0.125rem;
  font-size: 0.8125rem;
  line-height: 1;
}

.view-tabs {
  border-bottom: 1px solid var(--border-hairline);
  padding-bottom: 0.375rem;
}

.view-area {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}
</style>
