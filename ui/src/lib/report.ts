import type {
  CalibrationRecord,
  ConfusionMetrics,
  MetricRow,
  ReportPayload,
  TraceRecord,
  WhoAndWhenMetrics,
} from '../types'

const PLACEHOLDER_MARKER = ['__AGENTEVAL', '_PAYLOAD__'].join('')

export function emptyWhoMetrics(column = ''): WhoAndWhenMetrics {
  return {
    column,
    sample_count: null,
    inconclusive_count: null,
    who_accuracy: null,
    step_at_1: null,
    step_at_3: null,
    step_pm_1: null,
    inconclusive_rate: null,
  }
}

export function emptyConfusion(): ConfusionMetrics {
  return {
    tp: null,
    fp: null,
    tn: null,
    fn: null,
    precision: null,
    tpr: null,
    fpr: null,
    youden_j: null,
    positives: null,
    total: null,
    observed_prevalence: null,
  }
}

export function emptyMetricRow(): MetricRow {
  return {
    model: 'all',
    domain: 'all',
    suite: 'base',
    pass_at_1: null,
    pass_at_k: null,
    pass_pow_k: null,
    k: null,
    n_trajectories: 0,
    n_tasks: 0,
    n_pass: 0,
    progress_score: null,
    efficiency_score: null,
    rg_calibrated_rate: null,
    rg_ci_lower: null,
    rg_ci_upper: null,
    raw_cps: null,
    calibrated_est_cps: null,
    wasted_spend_pct: null,
    cost_per_run: null,
    infra_error_rate: null,
    simulator_fault_rate: null,
    ci_lower: null,
    ci_upper: null,
  }
}

export function emptyPayload(title = 'Agent Eval Workbench Report'): ReportPayload {
  return {
    schema_version: 'agent-eval-report-v1',
    title,
    comparability: {
      status: 'warn',
      checks: [
        {
          id: 'payload_present',
          label: 'Report payload injected',
          status: 'warn',
          detail: 'No payload script data found; showing empty state.',
        },
      ],
    },
    models: [],
    metrics: [],
    suite_split: { base: 0, stress: 0 },
    calibration: { records: [] },
    attribution: { records: [], cross_tab: [], categories: [], symptoms: [] },
    who_and_when: {
      available: false,
      subsets: {
        'Algorithm-Generated': emptyWhoMetrics('Algorithm-Generated'),
        'Hand-Crafted': emptyWhoMetrics('Hand-Crafted'),
      },
      overall: emptyWhoMetrics('Overall'),
    },
    trajectories: [],
    replays: [],
  }
}

function normalizeCalibrationRecord(raw: unknown): CalibrationRecord {
  const item = (raw ?? {}) as Record<string, unknown>
  const rawMetrics = { ...emptyConfusion(), ...((item.raw ?? {}) as Partial<ConfusionMetrics>) }
  const hybridMetrics = {
    ...emptyConfusion(),
    ...((item.hybrid ?? {}) as Partial<ConfusionMetrics>),
  }
  const debiasedRaw = (item.debiased ?? {}) as Record<string, unknown>
  return {
    calibration_dataset_id: (item.calibration_dataset_id as string | null) ?? null,
    eval_bundle_id: (item.eval_bundle_id as string | null) ?? null,
    judge_version: (item.judge_version as string | null) ?? null,
    calibration_status: (item.calibration_status as string | null) ?? null,
    ci_status: (item.ci_status as string | null) ?? null,
    raw: rawMetrics,
    hybrid: hybridMetrics,
    debiased: {
      raw_prevalence: (debiasedRaw.raw_prevalence as number | null) ?? null,
      hybrid_prevalence: (debiasedRaw.hybrid_prevalence as number | null) ?? null,
      rg_debiased_prevalence: (debiasedRaw.rg_debiased_prevalence as number | null) ?? null,
      theta_rg: (debiasedRaw.theta_rg as number | null) ?? null,
      ci_lower: (debiasedRaw.ci_lower as number | null) ?? null,
      ci_upper: (debiasedRaw.ci_upper as number | null) ?? null,
      confidence_interval: (debiasedRaw.confidence_interval as number[] | null) ?? null,
      valid_bootstrap_ratio: (debiasedRaw.valid_bootstrap_ratio as number | null) ?? null,
      dropped_resamples: (debiasedRaw.dropped_resamples as number | null) ?? null,
      bootstrap_samples: (debiasedRaw.bootstrap_samples as number | null) ?? null,
      bootstrap_seed: (debiasedRaw.bootstrap_seed as number | null) ?? null,
      shift_raw_to_rg: (debiasedRaw.shift_raw_to_rg as number | null) ?? null,
    },
    false_positive_decoys: Array.isArray(item.false_positive_decoys)
      ? (item.false_positive_decoys as CalibrationRecord['false_positive_decoys'])
      : [],
  }
}

function normalizeTrace(raw: unknown): TraceRecord {
  const item = (raw ?? {}) as Record<string, unknown>
  const steps = Array.isArray(item.steps) ? item.steps : []
  return {
    trace_id: String(item.trace_id ?? 'unknown'),
    task_id: String(item.task_id ?? item.trace_id ?? 'unknown'),
    benchmark: String(item.benchmark ?? 'custom'),
    domain: String(item.domain ?? 'unknown'),
    suite: String(item.suite ?? 'base'),
    model: String(item.model ?? 'unknown'),
    agent_id: String(item.agent_id ?? 'unknown'),
    adapter_type: (item.adapter_type as string | null) ?? null,
    trial_index: typeof item.trial_index === 'number' ? item.trial_index : 0,
    seed: typeof item.seed === 'number' ? item.seed : null,
    status: String(item.status ?? 'unknown'),
    parent_trace_id: (item.parent_trace_id as string | null) ?? null,
    replay_mode: (item.replay_mode as string | null) ?? null,
    replay_from_step: typeof item.replay_from_step === 'number' ? item.replay_from_step : null,
    execution_fingerprint: (item.execution_fingerprint as string | null) ?? null,
    capabilities: (item.capabilities as Record<string, unknown> | null) ?? null,
    agent_meta: (item.agent_meta as Record<string, unknown> | null) ?? null,
    harness_telemetry: (item.harness_telemetry as Record<string, unknown> | null) ?? null,
    simulator_meta: (item.simulator_meta as Record<string, unknown> | null) ?? null,
    initial_state_hash: (item.initial_state_hash as string | null) ?? null,
    terminal_state_hash: (item.terminal_state_hash as string | null) ?? null,
    usage_ledgers: (item.usage_ledgers as Record<string, unknown> | null) ?? null,
    runtime_cost_snapshot: (item.runtime_cost_snapshot as Record<string, unknown> | null) ?? null,
    steps: steps as TraceRecord['steps'],
    first_faulty_step: typeof item.first_faulty_step === 'number' ? item.first_faulty_step : null,
    faulty_actor_id: (item.faulty_actor_id as string | null) ?? null,
    root_cause_category: (item.root_cause_category as string | null) ?? null,
    terminal_symptom: (item.terminal_symptom as string | null) ?? null,
    milestone_dag: {
      nodes: Array.isArray((item.milestone_dag as Record<string, unknown> | null)?.nodes)
        ? ((item.milestone_dag as Record<string, unknown>).nodes as TraceRecord['milestone_dag']['nodes'])
        : [],
      status:
        ((item.milestone_dag as Record<string, unknown> | null)?.status as string | null) ?? null,
    },
    state_diff: item.state_diff ?? null,
    evaluation: (item.evaluation as Record<string, unknown> | null) ?? null,
    cost: (item.cost as Record<string, unknown> | null) ?? null,
    attribution: (item.attribution as Record<string, unknown> | null) ?? null,
  }
}

export function normalizePayload(parsed: unknown): ReportPayload {
  const base = emptyPayload()
  if (!parsed || typeof parsed !== 'object') return base
  const raw = parsed as Record<string, unknown>
  const comparability = (raw.comparability ?? {}) as ReportPayload['comparability']
  const attribution = (raw.attribution ?? {}) as ReportPayload['attribution']
  const calibration = (raw.calibration ?? {}) as { records?: unknown[] }
  const who = (raw.who_and_when ?? {}) as Record<string, unknown>
  const whoSubsets = (who.subsets ?? {}) as Record<string, unknown>
  return {
    schema_version: String(raw.schema_version ?? base.schema_version),
    title: String(raw.title ?? base.title),
    comparability: {
      status: comparability.status ?? 'info',
      checks: Array.isArray(comparability.checks) ? comparability.checks : [],
    },
    models: Array.isArray(raw.models) ? (raw.models as ReportPayload['models']) : [],
    metrics: Array.isArray(raw.metrics) ? (raw.metrics as MetricRow[]) : [],
    suite_split:
      raw.suite_split && typeof raw.suite_split === 'object'
        ? (raw.suite_split as ReportPayload['suite_split'])
        : { base: 0, stress: 0 },
    calibration: {
      records: Array.isArray(calibration.records)
        ? calibration.records.map(normalizeCalibrationRecord)
        : [],
    },
    attribution: {
      records: Array.isArray(attribution.records) ? attribution.records : [],
      cross_tab: Array.isArray(attribution.cross_tab) ? attribution.cross_tab : [],
      categories: Array.isArray(attribution.categories) ? attribution.categories : [],
      symptoms: Array.isArray(attribution.symptoms) ? attribution.symptoms : [],
    },
    who_and_when: {
      available: Boolean(who.available),
      subsets: {
        'Algorithm-Generated': {
          ...emptyWhoMetrics('Algorithm-Generated'),
          ...(whoSubsets['Algorithm-Generated'] as Partial<WhoAndWhenMetrics> | undefined),
        },
        'Hand-Crafted': {
          ...emptyWhoMetrics('Hand-Crafted'),
          ...(whoSubsets['Hand-Crafted'] as Partial<WhoAndWhenMetrics> | undefined),
        },
      },
      overall: {
        ...emptyWhoMetrics('Overall'),
        ...((who.overall ?? {}) as Partial<WhoAndWhenMetrics>),
      },
    },
    trajectories: Array.isArray(raw.trajectories) ? raw.trajectories.map(normalizeTrace) : [],
    replays: Array.isArray(raw.replays) ? (raw.replays as ReportPayload['replays']) : [],
  }
}

export function readInjectedPayload(): {
  payload: ReportPayload
  injected: boolean
  error: string | null
} {
  const element = document.getElementById('agenteval-data')
  const raw = (element?.textContent ?? '').trim()
  if (!raw || raw === PLACEHOLDER_MARKER) {
    return { payload: emptyPayload(), injected: false, error: null }
  }
  try {
    return { payload: normalizePayload(JSON.parse(raw)), injected: true, error: null }
  } catch {
    return {
      payload: emptyPayload(),
      injected: false,
      error: 'Injected report payload is not valid JSON.',
    }
  }
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function fmtNum(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(digits)
}

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return String(Math.round(value))
}

export function fmtMoney(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `$${value.toFixed(value < 1 ? 4 : 2)}`
}

export function fmtCI(lower: number | null | undefined, upper: number | null | undefined): string {
  if (lower === null || lower === undefined || upper === null || upper === undefined) return '—'
  return `[${fmtPct(lower)}, ${fmtPct(upper)}]`
}

export function fmtMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${Math.round(value)}ms`
}

export function fmtTokens(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toLocaleString('en-US')
}

export function shortId(value: string | null | undefined, length = 12): string {
  if (!value) return '—'
  return value.length > length ? `${value.slice(0, length)}…` : value
}

export function prettyJson(value: unknown): string {
  if (value === undefined) return 'null'
  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

export function statusClass(status: string | null | undefined): string {
  const lowered = String(status ?? '').toLowerCase()
  if (['pass', 'passed', 'ok', 'success', 'completed', 'calibrated', 'valid'].includes(lowered)) {
    return 'pass'
  }
  if (['fail', 'failed', 'error', 'rejected'].includes(lowered)) return 'fail'
  if (['warn', 'warning', 'replay_supported', 'judge_supported', 'inconclusive'].includes(lowered)) {
    return 'warn'
  }
  if (lowered.includes('infra') || lowered.includes('fault')) return 'infra'
  return ''
}

export function suiteClass(suite: string): string {
  return suite === 'stress' ? 'warn' : 'primary'
}

export function tracePassed(trace: TraceRecord): boolean | null {
  const evaluation = trace.evaluation
  if (!evaluation) return null
  const verdict = evaluation.verdict
  if (verdict === 'pass') return true
  if (verdict === 'fail') return false
  if (verdict === 'ungradable') return null
  if (typeof evaluation.benchmark_passed === 'boolean') return evaluation.benchmark_passed
  if (typeof evaluation.workbench_passed === 'boolean') return evaluation.workbench_passed
  return null
}
