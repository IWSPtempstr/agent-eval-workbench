export type CheckStatus = 'pass' | 'warn' | 'fail' | 'info'

export interface ComparabilityCheck {
  id: string
  label: string
  status: CheckStatus
  detail?: string | null
}

export interface Comparability {
  status: 'pass' | 'warn' | 'fail'
  checks: ComparabilityCheck[]
}

export interface ModelInfo {
  id: string
  label: string
  domains: string[]
  suites: string[]
}

export interface StabilityCurvePoint {
  k: number
  pass_at_k: number | null
  pass_pow_k: number | null
}

export interface MetricRow {
  model: string
  domain: string
  suite: string
  pass_at_1: number | null
  pass_at_k: number | null
  pass_pow_k: number | null
  k: number | null
  n_trajectories: number
  n_tasks: number
  n_pass: number
  progress_score: number | null
  efficiency_score: number | null
  rg_calibrated_rate: number | null
  rg_ci_lower: number | null
  rg_ci_upper: number | null
  raw_cps: number | null
  calibrated_est_cps: number | null
  wasted_spend_pct: number | null
  cost_per_run: number | null
  infra_error_rate: number | null
  simulator_fault_rate: number | null
  ci_lower: number | null
  ci_upper: number | null
  task_coverage_k?: number | null
  gradable_rate?: number | null
  ungradable_rate?: number | null
  stability_curve?: StabilityCurvePoint[]
}

export interface ConfusionMetrics {
  tp: number | null
  fp: number | null
  tn: number | null
  fn: number | null
  precision: number | null
  tpr: number | null
  fpr: number | null
  youden_j: number | null
  positives: number | null
  total: number | null
  observed_prevalence: number | null
}

export interface DebiasedMetrics {
  raw_prevalence: number | null
  hybrid_prevalence: number | null
  rg_debiased_prevalence: number | null
  theta_rg: number | null
  ci_lower: number | null
  ci_upper: number | null
  confidence_interval: number[] | null
  valid_bootstrap_ratio: number | null
  dropped_resamples: number | null
  bootstrap_samples: number | null
  bootstrap_seed: number | null
  shift_raw_to_rg: number | null
}

export interface DecoyRow {
  trace_id: string | null
  task_id: string | null
  domain: string | null
  model: string | null
  suite: string
  judge_verdict: string | null
  raw_verdict: string | null
  hybrid_verdict: string | null
  human_verdict: string | null
  step_index: number | null
  quote: string | null
  rationale: string | null
  confidence: number | null
  extra?: Record<string, unknown>
}

export interface CalibrationRecord {
  calibration_dataset_id: string | null
  eval_bundle_id: string | null
  judge_version: string | null
  calibration_status: string | null
  ci_status: string | null
  raw: ConfusionMetrics
  hybrid: ConfusionMetrics
  debiased: DebiasedMetrics
  false_positive_decoys: DecoyRow[]
}

export interface AttributionRecord {
  trace_id: string
  task_id: string | null
  model: string
  domain: string
  suite: string
  status: string
  first_faulty_step: number | null
  faulty_actor_id: string | null
  category: string
  root_cause_category: string
  agent_rx_category: string | null
  primary_mast_code: string | null
  secondary_mast_codes: string[]
  terminal_symptom: string
  confidence: number | null
  verification_status: string
  evidence: unknown[]
  root_cause_candidates: Record<string, unknown>[]
  rationale?: string | null
}

export interface CrossTabRow {
  category: string
  terminal_symptom: string
  count: number
  trace_ids: string[]
}

export interface AttributionData {
  records: AttributionRecord[]
  cross_tab: CrossTabRow[]
  categories: string[]
  symptoms: string[]
}

export interface WhoAndWhenMetrics {
  column: string
  sample_count: number | null
  inconclusive_count: number | null
  who_accuracy: number | null
  step_at_1: number | null
  step_at_3: number | null
  step_pm_1: number | null
  inconclusive_rate: number | null
}

export interface WhoAndWhenData {
  available: boolean
  subsets: Record<string, WhoAndWhenMetrics>
  overall: WhoAndWhenMetrics
}

export interface TokenBreakdown {
  input_tokens: number | null
  output_tokens: number | null
  cached_input_tokens?: number | null
  reasoning_tokens?: number | null
  cached_included_in_input?: boolean
  reasoning_included_in_output?: boolean
}

export interface ToolCall {
  call_id: string
  tool_name: string
  arguments?: Record<string, unknown>
  is_mutating?: boolean | null
  event_order?: number | null
}

export interface ToolOutput {
  call_id: string
  tool_name: string
  status?: string
  output?: unknown
  injected_fault_type?: string | null
}

export interface StateSnapshot {
  snapshot_id?: string
  state_hash?: string
  summary?: Record<string, unknown>
}

export interface StepError {
  category?: string | null
  code?: string | null
  message?: string | null
  retryable?: boolean | null
}

export interface TrajectoryStep {
  step_index: number
  source_step_index?: number | string | null
  span_id?: string | null
  actor_type?: string
  actor_id?: string
  role?: string
  content?: string | null
  reasoning_summary?: string | null
  tool_calls?: ToolCall[]
  tool_outputs?: ToolOutput[]
  pre_state_snapshot?: StateSnapshot | null
  post_state_snapshot?: StateSnapshot | null
  checkpoint_ref?: string | null
  started_at_ms?: number | null
  duration_ms?: number | null
  tokens?: TokenBreakdown | null
  error?: StepError | null
  [key: string]: unknown
}

export interface MilestoneNode {
  id: string
  label: string
  status: string
  step_index: number | null
  detail?: unknown
  blocks_dag_frontier?: boolean | null
}

export interface MilestoneDag {
  nodes: MilestoneNode[]
  status: string | null
}

export interface RecordLike {
  [key: string]: unknown
}

export interface TraceRecord {
  trace_id: string
  task_id: string
  benchmark: string
  domain: string
  suite: string
  model: string
  agent_id: string
  adapter_type: string | null
  trial_index: number
  seed: number | null
  status: string
  parent_trace_id: string | null
  replay_mode: string | null
  replay_from_step: number | null
  execution_fingerprint: string | null
  capabilities: RecordLike | null
  agent_meta: RecordLike | null
  harness_telemetry: RecordLike | null
  simulator_meta: RecordLike | null
  initial_state_hash: string | null
  terminal_state_hash: string | null
  usage_ledgers: RecordLike | null
  runtime_cost_snapshot: RecordLike | null
  steps: TrajectoryStep[]
  first_faulty_step: number | null
  faulty_actor_id: string | null
  root_cause_category: string | null
  terminal_symptom: string | null
  milestone_dag: MilestoneDag
  state_diff: unknown
  evaluation: RecordLike | null
  cost: RecordLike | null
  attribution: RecordLike | null
}

export interface ReplayTrial {
  trial_index: number | null
  seed: number | null
  passed: boolean | null
  terminal_status: string | null
  replay_trace_id: string | null
  steps: TrajectoryStep[]
}

export interface ReplayArm {
  trace_id?: string
  model?: string | null
  domain?: string | null
  success_rate?: number | null
  trials?: ReplayTrial[]
  steps?: TrajectoryStep[]
}

export interface ReplayRecord {
  source_trace_id: string
  replay_trace_id: string
  replay_mode: string
  parent_trace_id?: string | null
  replay_from_step: number | null
  counterfactual_patch: unknown
  override_system_prompt?: unknown
  inject_hint?: unknown
  patch_memory?: unknown
  override_context_policy?: unknown
  passed: boolean | null
  success?: boolean | null
  status?: string | null
  error?: unknown
  diff_summary?: unknown
  outcome?: string | null
  delta_success_rate?: number | null
  control_success_rate?: number | null
  treatment_success_rate?: number | null
  control: ReplayArm
  treatment: ReplayArm
  model?: string
  domain?: string
  suite?: string
}

export interface SuiteSplit {
  base: number
  stress: number
  [key: string]: number
}

export interface ReportPayload {
  schema_version: string
  title: string
  comparability: Comparability
  models: ModelInfo[]
  metrics: MetricRow[]
  suite_split: SuiteSplit
  calibration: { records: CalibrationRecord[] }
  attribution: AttributionData
  who_and_when: WhoAndWhenData
  trajectories: TraceRecord[]
  replays: ReplayRecord[]
}

export type ActiveTab = 'overview' | 'calibration' | 'attribution' | 'trajectories' | 'trend'

export interface GlobalFilters {
  model: string
  domain: string
  suite: 'all' | 'base' | 'stress' | string
  status: string
}
