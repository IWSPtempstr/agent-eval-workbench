<script setup lang="ts">
import type { ConfusionMetrics } from '../types'
import { fmtInt, fmtPct } from '../lib/report'

defineProps<{
  title: string
  matrix: ConfusionMetrics
}>()
</script>

<template>
  <div class="cm-wrap">
    <h3>{{ title }}</h3>
    <div class="table-scroll">
      <table class="cm-table" :aria-label="`${title} confusion matrix`">
        <thead>
          <tr>
            <th scope="col" class="corner">Predicted ↓ / Actual →</th>
            <th scope="col" class="num">Human PASS</th>
            <th scope="col" class="num">Human FAIL</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row" class="row-head">Pred PASS</th>
            <td class="cm-cell tp">
              <span class="cm-key">TP</span>
              <span class="num cm-value">{{ fmtInt(matrix.tp) }}</span>
            </td>
            <td class="cm-cell fp">
              <span class="cm-key">FP</span>
              <span class="num cm-value">{{ fmtInt(matrix.fp) }}</span>
            </td>
          </tr>
          <tr>
            <th scope="row" class="row-head">Pred FAIL</th>
            <td class="cm-cell fn">
              <span class="cm-key">FN</span>
              <span class="num cm-value">{{ fmtInt(matrix.fn) }}</span>
            </td>
            <td class="cm-cell tn">
              <span class="cm-key">TN</span>
              <span class="num cm-value">{{ fmtInt(matrix.tn) }}</span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="cm-meta muted">
      <span class="num">n = {{ fmtInt(matrix.total) }}</span>
      <span aria-hidden="true">·</span>
      <span class="num">predicted positives = {{ fmtInt(matrix.positives) }}</span>
      <span aria-hidden="true">·</span>
      <span class="num">observed prevalence = {{ fmtPct(matrix.observed_prevalence) }}</span>
    </div>
  </div>
</template>

<style scoped>
.cm-wrap {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.cm-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.8125rem;
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-md);
  overflow: hidden;
}

.cm-table th,
.cm-table td {
  padding: 0.5rem 0.625rem;
  border-bottom: 1px solid var(--border-hairline);
  border-right: 1px solid var(--border-hairline);
  text-align: left;
}

.cm-table th:last-child,
.cm-table td:last-child {
  border-right: none;
}

.cm-table tbody tr:last-child th,
.cm-table tbody tr:last-child td {
  border-bottom: none;
}

.cm-table thead th {
  font-size: 0.75rem;
  color: var(--ink-muted);
  font-weight: 600;
  background: var(--surface-subtle);
}

.corner,
.row-head {
  color: var(--ink-secondary);
  font-weight: 600;
  font-size: 0.75rem;
  background: var(--surface-subtle);
}

.cm-cell {
  display: table-cell;
  vertical-align: middle;
}

.cm-cell.tp,
.cm-cell.tn {
  background: var(--status-pass-tint);
}

.cm-cell.fp,
.cm-cell.fn {
  background: var(--status-fail-tint);
}

.cm-cell.tn {
  background: var(--surface-subtle);
}

.cm-key {
  display: block;
  font-size: 0.75rem;
  color: var(--ink-muted);
  font-family: var(--font-mono);
}

.cm-value {
  font-size: var(--text-md);
  font-weight: 600;
  color: var(--ink);
}

.cm-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.375rem;
  font-size: 0.75rem;
}
</style>
