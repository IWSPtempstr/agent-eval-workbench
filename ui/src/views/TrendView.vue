<script setup lang="ts">
import { onMounted, ref } from 'vue'

interface TrendRow {
  run_id: string
  artifact_type: string
  model: string
  git_branch: string
  git_sha: string | null
  gate_passed: boolean
  pass_hat_k: number | null
  cost_per_solved: number | null
  p95_latency_ms: number | null
  rg_violation_rate: number | null
  binary_kappa: number | null
  created_at: string
}

const rows = ref<TrendRow[]>([])
const loading = ref(false)
const error = ref<string | null>(null)

function fmt(value: number | null, digits = 4): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

async function loadTrend(): Promise<void> {
  if (typeof window === 'undefined' || !window.location.protocol.startsWith('http')) {
    return
  }
  loading.value = true
  error.value = null
  try {
    const resp = await fetch('/api/trend')
    if (!resp.ok) {
      error.value = `Trend API unavailable (HTTP ${resp.status})`
      return
    }
    const data = (await resp.json()) as { rows?: TrendRow[] }
    rows.value = Array.isArray(data.rows) ? data.rows : []
  } catch {
    error.value = 'Trend data requires running `agenteval view --registry <db>`.'
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  void loadTrend()
})
</script>

<template>
  <section class="panel trend-panel">
    <div class="panel-header">
      <h2>Baseline Registry Trend</h2>
      <button type="button" class="refresh-btn" :disabled="loading" @click="loadTrend">
        {{ loading ? 'Loading...' : 'Refresh' }}
      </button>
    </div>
    <p v-if="error" class="muted">{{ error }}</p>
    <p v-else-if="!loading && rows.length === 0" class="muted">
      No baseline trend rows available. Launch <code>agenteval view --registry &lt;db&gt;</code>
      after recording runs with <code>agenteval baseline record</code>.
    </p>
    <div v-else class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Created</th>
            <th>Branch</th>
            <th>Type</th>
            <th>Model</th>
            <th>Gate</th>
            <th>pass^k</th>
            <th>CPS</th>
            <th>P95 (ms)</th>
            <th>RG Viol.</th>
            <th>κ</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.run_id">
            <td>{{ row.created_at }}</td>
            <td><code>{{ row.git_branch }}</code></td>
            <td>{{ row.artifact_type }}</td>
            <td>{{ row.model }}</td>
            <td>{{ row.gate_passed ? 'PASS' : 'FAIL' }}</td>
            <td>{{ fmt(row.pass_hat_k) }}</td>
            <td>{{ fmt(row.cost_per_solved) }}</td>
            <td>{{ fmt(row.p95_latency_ms, 1) }}</td>
            <td>{{ fmt(row.rg_violation_rate) }}</td>
            <td>{{ fmt(row.binary_kappa) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>

<style scoped>
.trend-panel {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.table-wrap {
  overflow-x: auto;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8125rem;
}

th,
td {
  text-align: left;
  padding: 0.45rem 0.6rem;
  border-bottom: 1px solid var(--border-hairline);
  white-space: nowrap;
}

.muted {
  color: var(--ink-muted);
  font-size: 0.875rem;
}

.refresh-btn {
  padding: 0.3rem 0.75rem;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-hairline);
  background: transparent;
  color: inherit;
  cursor: pointer;
}
</style>
