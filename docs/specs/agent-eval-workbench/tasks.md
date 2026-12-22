# Tasks: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 执行规则

- 严格遵循 **Phase 0.5 → 1A → 1B (`retail` 纵向切片) → 1C → 2A → 2B → 3 → 4** 依赖顺序推进。
- 每项任务必须小到可以独立测试验收，完成时回填**真实命令与输出摘要**，严禁把未运行测试标为 `done`。
- 发现需求/设计冲突时立即暂停并回写上游 `proposal.md` / `design.md`。
- 状态只能使用：`pending / in_progress / blocked / done`。

---

## Phase 0 — 仓库初始化、SDD 规范落盘与最小可安装骨架

### T-001 — 初始化 Git 仓库、安全 `.gitignore` 与本机工具链核验

- 状态：`done`
- 前置依赖：`none`
- 涉及文件：`.gitignore`
- 实际证据：`git init -b main` 完成；Python 3.12.13 与 Node v22.20.0 核验通过；`.gitignore` 排除 `.env`、`runs/`、`data/cache/`、`ui/node_modules/`。

### T-002 — 编写 SDD 四件套初版规范并对齐七大参考仓库与 Harness 双核架构

- 状态：`done`
- 前置依赖：`T-001`
- 涉及文件：`docs/specs/agent-eval-workbench/{proposal,design,tasks,acceptance}.md`, `README.md`
- 实际证据：完成初版规范（Commit `91154dc`）、7 大参考仓库对齐（`5bf96d1`）及 `/grill-me` 双核 Harness 规范（`563fdf9`）。

### T-003 — 搭建 `pyproject.toml` 最小可安装骨架、`SecretRedactor` 与 `ruff`/`pytest` 通道

- 状态：`done`
- 前置依赖：`T-001`, `T-002`
- 涉及文件：`pyproject.toml`, `src/agent_eval_workbench/{__init__,py.typed,security,cli,pytest_plugin}.py`, `tests/test_smoke.py`
- 实际证据：`pip install --no-build-isolation --no-deps -e .` 成功；`ruff check`/`format` 通过；`pytest` 6 passed；`agenteval --version` 输出 `0.1.0`。

---

## Phase 0.5 / 0.6 — 审核问题关闭：解耦协议、数学口径、重放语义与任务重拆分

### T-003B — 第一轮审核修订：解耦模型与任务重拆分

- 状态：`done`
- 实际证据：Commit `ffda37e`（`pytest` 14 passed）；第二轮审核发现 `TrajectoryIR` 能力声明与 OTel 属性仍需收紧，已转入 `T-003C` 关闭。

### T-003C — Phase 0.6 协议冻结：修复 P0-01~P0-03 契约缺陷、P1 边界与文档同步

- 状态：`done`
- 目标：升级 `TrajectoryIR v1.2.0`（修复 `if/then` 缺失 `required`/空哈希/全 `null` 成本/`supports_replay` 依赖/`checkpoint_ref` 完整性），彻底移除 IR 中的派生字段，修正 OTel 官方属性名与完整 `ExecutionSpec` 指纹，补充 `BenchmarkRewardPolicy`、`fixed_cohort`、`commit_unknown`、`cassette_mismatch` 与真单变量消融规范，并同步全部文档引用与 `jsonschema` 开发依赖。
- 前置依赖：`T-003B`
- 涉及文件：`pyproject.toml`, `README.md`, `docs/specs/agent-eval-workbench/{proposal,design,tasks,acceptance}.md`, `tests/test_schema_contract.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 实际证据：`ruff check`（`All checks passed!`）、`ruff format --check`（`6 files already formatted`）、`pytest -q`（**`18 passed in 1.19s`**，覆盖 P0-01 全部 Schema 反例、P0-02 移除 IR 派生字段、P0-03 OTel 官方字段名、结构化 `T-004` 归属检查及全仓零密钥扫描）。

---

## Phase 1A — 原始事实协议、派生对象模型、`EvalBundle`、`CassetteStore` 与安全测试

### T-004 — 实现 `TrajectoryIR v1.2.0`、派生结果 Schema、OTel 双向桥、`CassetteStore` 与 `tests/test_security.py`

- 状态：`done`
- 前置依赖：`T-003C`（且 Phase 0.6 冻结通过）
- 涉及文件：
  - `src/agent_eval_workbench/schemas/__init__.py`
  - `src/agent_eval_workbench/schemas/trajectory.py`
  - `src/agent_eval_workbench/schemas/results.py`
  - `src/agent_eval_workbench/otel/__init__.py`
  - `src/agent_eval_workbench/otel/bridge.py`
  - `src/agent_eval_workbench/sandbox/__init__.py`
  - `src/agent_eval_workbench/sandbox/cassette.py`
  - `tests/test_trajectory_ir.py`
  - `tests/test_security.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q && /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_trajectory_ir.py tests/test_security.py -q`
- 预期证据：主动/被动轨迹（含官方 OTel `gen_ai.usage.cache_read.input_tokens` 与 `gen_ai.usage.reasoning.output_tokens`）均通过校验，同一轨迹支持挂载多次独立 Judge/重定价派生结果，`CassetteStore` 内容寻址可离线读取，独立安全测试套件通过。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`15 files already formatted`）、`pytest -q`（**`76 passed in 1.19s`**）、targeted `pytest tests/test_trajectory_ir.py tests/test_security.py -q`（**`58 passed in 0.91s`**）；Commit `09b94b3`，经 Codex CLI 独立审核发现 `R-01`～`R-12`，已转入 `T-004B` 闭环修复。

### T-004B — Phase 1A 模块化重构、`R-01`～`R-12` 闭环修复与三态裁决契约对齐（待 Codex 独立复审）

- 状态：`done`
- 前置依赖：`T-004`
- 涉及文件：
  - `AGENTS.md`
  - `src/agent_eval_workbench/schemas/{__init__,primitives,trajectory,trajectory_schema,bundle,results}.py`
  - `src/agent_eval_workbench/otel/{__init__,attributes,common,exporter,importer,messages}.py`（删除 `bridge.py`）
  - `src/agent_eval_workbench/sandbox/{__init__,cassette,cassette_common,cassette_json,cassette_sqlite}.py`
  - `tests/{_support,test_trajectory_ir,test_result_schemas,test_execution_identity,test_otel_bridge,test_cassette_store,test_cassette_integrity}.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 实际证据：Commit `89ddc6d` + 三态裁决/文档收口提交；全部 21 个源文件 ≤400 行、全部 10 个测试文件 ≤450 行；`R-01`～`R-12` 全部闭环并补齐回归单测；`EvaluationResult` 新增 `verdict`（`pass`/`fail`/`ungradable`）与 `ungradable_reason` 一致性校验，`MetricsResult` 新增 `gradable_rate`/`ungradable_rate`/`score_label_source`/`cps_status`；待 Codex CLI 独立复审通过后解锁 `T-005`。

---

## Phase 1B — `retail` 单域纵向切片（执行 → 记录 → 终态哈希验证）

### T-005 — 实现 `GatewayLLMClient`、`tau2-bench` `retail` 确定性环境与 `DeterministicUserSimulator`

- 状态：`done`
- 前置依赖：`T-004B`（且 Codex 独立复审通过）
- 涉及文件：
  - `src/agent_eval_workbench/gateway/{__init__,client,stream}.py`
  - `src/agent_eval_workbench/sandbox/{__init__,state_machine,fault_injector,corruption,user_simulator,usage_aggregation}.py`
  - `src/agent_eval_workbench/datasets/{__init__,tau2,tau2_reward,tau2_retail}.py`
  - `tests/fixtures/tau2_retail_sample.json`
  - `tests/{test_gateway_and_faults,test_sandbox_core,test_phase1b_regressions,test_phase1b_final_regressions,test_tau2_reward_regressions}.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_gateway_and_faults.py tests/test_sandbox_core.py tests/test_phase1b_regressions.py tests/test_phase1b_final_regressions.py tests/test_tau2_reward_regressions.py -q`
- 预期证据：网关客户端剥离 `reasoning_effort` 并在流式模式下采集 `TTFT`/`TPOT`（非流式/短输出保留 `None`）；`Before/AfterToolCall` 钩子同 seed 确定性注入故障；`retail` 单域任务（含 `suite_type` base/stress 元数据）可从执行跑到按 `reward_basis` 调度的 `get_data_hash()` + 行级 Diff 验证；`simulator_cost` 与 `agent_cost` 物理分账。
- 实际证据：Codex CLI 正式批准通过（P0:0/P1:0/P2:0）；`ruff check .`（`All checks passed!`）、`ruff format --check .`（`49 files already formatted`）、`pytest -q`（**`244 passed in 1.97s`**）；33 个源文件 ≤400L、16 个测试文件 ≤443L；`B-01`～`B-13` 与最终 5 项复核全部闭环，解锁 Phase 1C（`T-006`～`T-009`）。

---

## Phase 1C — 可插拔白盒 `AgentHarness` 独立组件与完整检查点

### T-006 — 实现 `HarnessSpec`、`ContextManager`（三策略 + KV 前缀守卫 + `ArtifactStore`）

- 状态：`done`
- 前置依赖：`T-005`
- 涉及文件：`configs/harnesses/{baseline_sliding,full_entity_compact}.yaml`, `src/agent_eval_workbench/harness/{__init__,spec,artifacts,context}.py`, `tests/test_harness_context.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_harness_context.py -q`
- 预期证据：多轮静态前缀 SHA-256 稳定、实体锚定压缩不丢 ID、大输出落盘可用 `read_artifact` 回读。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`54 files already formatted`）、`pytest -q`（**`255 passed in 1.58s`**）；全部源文件 ≤400L、测试文件 440L ≤450L（随 Phase 1C 整体提交 Codex 独立审核）。

### T-007 — 实现三层 `MemoryManager` 与 `clean_room` / `continual_ablation` 隔离门控

- 状态：`done`
- 前置依赖：`T-006`
- 涉及文件：`src/agent_eval_workbench/harness/{__init__,memory}.py`, `tests/test_harness_memory.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_harness_memory.py -q`
- 预期证据：`clean_room` 阻止跨 Trial L3 写入（抛 `MemoryContaminationError`），`continual_ablation` 强制 `train/eval` 不相交。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`56 files already formatted`）、`pytest -q`（**`264 passed in 1.59s`**）；`memory.py` 399L ≤400L、`test_harness_memory.py` 421L ≤450L（随 Phase 1C 整体提交 Codex 独立审核）。

### T-008 — 实现五段式 `ToolRegistry` 中间件（含幂等状态机）、动态发现与 MCP 接口

- 状态：`done`
- 前置依赖：`T-006`
- 涉及文件：`src/agent_eval_workbench/harness/{__init__,idempotency,tools}.py`, `tests/test_harness_tools.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_harness_tools.py -q`
- 预期证据：Schema 预校验、风险权限门禁（区分 Agent 主动拒绝、Harness 强制拦截与环境执行失败以支撑 `guardrail_miss_rate`/`false_refusal_rate`）、`idempotency_key`（含并发 `pending` 互斥与 `commit_unknown`）、混沌钩子与脱敏落盘全部通过独立测试。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`59 files already formatted`）、`pytest -q`（**`274 passed in 1.66s`**）；`idempotency.py` 254L、`tools.py` 398L、`test_harness_tools.py` 447L 均达标（随 Phase 1C 整体提交 Codex 独立审核）。

### T-009 — 实现 `HarnessRuntime`（并发预算预留/结算、多维熔断、完整 `StepCheckpoint` 与 `exact_replay`/`stateful_resume`）

- 状态：`done`
- 前置依赖：`T-006`, `T-007`, `T-008`
- 涉及文件：`src/agent_eval_workbench/harness/{__init__,checkpoint,runtime}.py`, `src/agent_eval_workbench/replay/{__init__,engine}.py`, `tests/test_harness_runtime_and_replay.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_harness_runtime_and_replay.py -q`
- 预期证据：并发请求下预算预留不穿透；四类熔断产出正确 `status` 枚举；无干预 `exact_replay` 逐步一致。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`64 files already formatted`）、`pytest -q`（**`279 passed in 1.83s`**）；Phase 1C 全部源文件 ≤400L、测试文件 ≤450L（待 Codex CLI 独立审核通过后解锁 Phase 2A `T-010`）。

---

## Phase 2A — 评测指标闭环（DAG、三层校准裁判、稳定性与 FinOps）

### T-010 — 实现独立 `TrajectoryMatchEvaluator` 与修复反例后的 `MilestoneDAGEvaluator`

- 状态：`done`
- 前置依赖：`T-009`
- 涉及文件：`src/agent_eval_workbench/evaluation/{__init__,trajectory_match,milestone_dag}.py`, `tests/test_milestone_dag.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_milestone_dag.py -q`
- 预期证据：修复同一步倒置（`event_order`）、重复节点一对一匹配、空 `subset` 防除零，并与 `agentevals` 四模式差分一致。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`69 files already formatted`）、`pytest -q`（**`305 passed in 2.00s`**）；`milestone_dag.py` 399L、`trajectory_match.py` 387L、`test_milestone_dag.py` 450L 全部达标（随 Phase 2A 整体提交 Codex 独立审核）。

### T-011 — 实现三层混合裁决（分离逐次布尔裁决与 RG 总体去偏）及退化 Bootstrap 保护

- 状态：`done`
- 前置依赖：`T-010`
- 涉及文件：`src/agent_eval_workbench/evaluation/{__init__,judge,pairwise,calibration}.py`, `src/agent_eval_workbench/datasets/{__init__,calibration_set}.py`, `tests/test_judge_calibration.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_judge_calibration.py -q`
- 预期证据：Layer 1 100% 拦截未写库假阳性；Layer 2 支持三态判决（`pass`/`fail`/`ungradable`）、Mode A/B Rubric、证据先行结构（`mode -> evidence_anchors -> rationale -> verdict`）、拒收无有效步骤引用的裁决，并支持 `(A,B)/(B,A)` 双向洗牌（含平局+胜负冲突检测）与 Cohen's κ 计算（见 `design.md` §4.7）；Layer 3 正确丢弃退化重采样并在 `valid_bootstrap_ratio < 0.90` 时拒绝误导 CI。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`74 files already formatted`）、`pytest -q`（**`320 passed in 2.09s`**）；全部源文件 ≤400L、测试文件 448L ≤450L（随 Phase 2A 整体提交 Codex 独立审核）。

### T-012 — 实现 `pass@k`/`pass^k`（分母映射与覆盖率）及双账单互斥四桶 FinOps 核算

- 状态：`done`
- 前置依赖：`T-011`
- 涉及文件：`configs/pricing.v1.yaml`, `src/agent_eval_workbench/metrics/{__init__,stability,finops,safety_latency}.py`, `tests/test_metrics_and_finops.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_metrics_and_finops.py -q`
- 预期证据：`infra_error`/`simulator_fault`/`ungradable` 分母隔离、`fixed_cohort` 按最大 $K$ 一次性冻结、`task_coverage_k`/`gradable_rate`/`ungradable_rate` 与 `score_label_source` 显式输出，`cached_included_in_input` 与 `reasoning_included_in_output` 防重复计价，零分母输出 `cps_status`（`unsolved`/`insufficient_data`），输出 `TTFT`/`TPOT`/P99、`guardrail_miss_rate`/`false_refusal_rate`、`valid_eval_spend`/`total_billed_spend`/`raw_cps`/`calibrated_est_cps` 与三视角帕累托前沿。
- 实际证据：`ruff check .`（`All checks passed!`）、`ruff format --check .`（`79 files already formatted`）、`pytest -q`（**`333 passed in 2.41s`**）；Phase 2A 全部源文件 ≤400L、测试文件 ≤450L（待 Codex CLI 独立审核通过后解锁 Phase 2B `T-013`～`T-014`）。

---

## Phase 2B — 失败归因、`Who&When` 标签隔离与成对反事实实验

### T-013 — 实现 Guard-Checked 失败归因、`AgentRx`/`MAST` 映射与 `Who&When` 双子集自评

- 状态：`done`
- 前置依赖：`T-004`, `T-010`
- 涉及文件：`src/agent_eval_workbench/datasets/{__init__,who_and_when}.py`, `src/agent_eval_workbench/attribution/{__init__,taxonomy,invariants,locator,benchmark}.py`, `tests/fixtures/who_and_when_sample.json`, `tests/test_attribution.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_attribution.py -q`
- 预期证据：自愈过滤、实质性过滤、`inconclusive` 兜底、一对多主标签优先级、`Who&When` 真值防泄露断言及双子集指标全部通过。
- **实际证据**（Codex 复审闭环）：`ruff check .`、`ruff format --check .`（`99 files already formatted`）、`pytest -q`（**`410 passed in 3.79s`**）；Commit `1588da4` 获 Codex CLI 正式批准（`APPROVE Phase 2B — unlock Phase 3`）。

### T-014 — 实现成对 `counterfactual_replay`（Control vs Treatment）与重复次数统计

- 状态：`done`
- 前置依赖：`T-009`, `T-013`
- 涉及文件：`src/agent_eval_workbench/replay/{__init__,engine,counterfactual}.py`, `tests/test_counterfactual_replay.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_counterfactual_replay.py -q`
- 预期证据：同检查点 Control vs Treatment 对比报告支持改善/无变化/恶化三态，确定性干预翻绿功能单测通过。
- **实际证据**（Codex 复审闭环）：`ruff check .`、`ruff format --check .`（`99 files already formatted`）、`pytest -q`（**`410 passed in 3.79s`**）；Commit `1588da4` 获 Codex CLI 正式批准，解锁 Phase 3（`T-015`～`T-018`）。

---

## Phase 3 — 多适配器、三域扩展、CLI、单文件交互报告与 CI 真实退化门禁

### T-015 — 扩展 `airline`/`telecom` 域与全部外部适配器（`callable`, `langgraph`, `openai_agents`, `stdio`, `http /v1/agent/step`）

- 状态：`done`
- 前置依赖：`T-009`
- 涉及文件：`src/agent_eval_workbench/datasets/tau2.py`, `src/agent_eval_workbench/adapters/{base,reference,callable_adapter,langgraph_adapter,openai_agents_adapter,subprocess_adapter}.py`, `tests/test_adapters.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_adapters.py -q`
- 预期证据：三域 `reward_basis` 调度与全部外部适配器端到端交互通过且子进程剥离环境密钥。
- **实际证据**（Codex 复审闭环）：Commits `3d0ac22`、`0b6a7ee`、`00f2f98` 获 Codex CLI 正式批准（`APPROVE Phase 3 (unlock Phase 4)`）；`P0-R1`/`P1-R1`/`P1-R4` 全部闭环，`483 passed in 13.45s`。

### T-016 — 构建 Vue 3 + TypeScript 零 Node 依赖单文件报告引擎（`ui/`）与反 AI Slop 门禁

- 状态：`done`
- 前置依赖：`T-011`, `T-012`, `T-013`
- 涉及文件：`ui/**`, `src/agent_eval_workbench/_web_assets/report_template.html`, `src/agent_eval_workbench/bundle/exporter.py`, `tests/test_ui_bundle.py`
- 验收命令：`pnpm --dir ui run build && /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_ui_bundle.py -q`
- 预期证据：零外部 CDN 请求、四大交互视图完整支持“可比性前置校验 → 维度分布 → 代表请求 → 步骤/事件 → 原始证据”五层下钻与 base/stress 套件分列展示、反 AI Slop CSS 与无障碍断言全部通过。
- **实际证据**（Codex 复审闭环）：Commits `ec5ee2a`、`0b6a7ee`、`00f2f98` 获 Codex CLI 正式批准；`vue-tsc`、`vite build`、`P1-R3`、`P2-02`/`P2-03` 全部闭环。

### T-017 — 实现 7 大 Rich CLI 子命令、FastAPI 本地校准服务与 `pytest --agent-eval` / `--agent-eval-live`

- 状态：`done`
- 前置依赖：`T-014`, `T-015`, `T-016`
- 涉及文件：`src/agent_eval_workbench/{cli,pytest_plugin}.py`, `src/agent_eval_workbench/server/app.py`, `tests/test_cli_and_pytest_plugin.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_cli_and_pytest_plugin.py -q`
- 预期证据：7 大子命令退出码契约（含 `--cassette --offline` 与 `cassette_mismatch`）、人工覆写回流与 `pytest` 离线/在线开关全部通过。
- **实际证据**（Codex 复审闭环）：Commits `7dbc825`、`03f36d4`、`00f2f98` 获 Codex CLI 正式批准；`P0-02d`、`P1-01`–`P1-06`、`P1-R1`–`P1-R4`、`P2-04` 全部闭环。

### T-018 — 配置 GitHub Actions CI 真实回归门禁（含故意退化候选退出码 `1` 测试）

- 状态：`done`
- 前置依赖：`T-017`
- 涉及文件：`.github/workflows/ci.yml`, `examples/ci_baseline.eval.json`, `examples/ci_regression_cassette/`, `tests/test_ci_workflow.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：正常候选通过（`0`），故意退化候选、`cassette_mismatch` 与覆盖率不足均被拦截（`1`），离线环境零真实外网调用。
- **实际证据**（Codex 复审闭环）：Commits `13b262a`、`03f36d4`、`00f2f98` 获 Codex CLI 正式批准；`P0-01` 真实候选执行与退化检测及 `P2-05` 全部闭环。

---

## Phase 4 — 冻结实验协议下的真实网关评测、消融与文档交付

### T-019 — 冻结实验协议并实跑真实网关评测（多模型对比、真单变量 Harness 消融、校准与 `Who&When`）

- 状态：`done`
- 前置依赖：`T-018`
- 涉及文件：`configs/experiments/phase4_protocol.yaml`, `scripts/{prepare_datasets,run_track_a_frameworks,run_track_b_pi,run_meta_evals,build_phase4_report}.py`, `examples/benchmarks/`
- **实际证据**：锁死 `deepseek/deepseek-v4.1-flash`（省略 `reasoning_effort`、`pricing.v2` 互斥计费），完成 Track A 180 次真实多框架评测（`langgraph`/`crewai`/`smolagents`/`builtin_harness_full`，0 `infra_error`）、Track B `Pi coding agent` v1.11.0（3/3 `pytest` PASS、86.91% 缓存命中）、Raw vs Hybrid Judge 24 例校准（Precision `60%→100%`、McNemar `p=0.007812`）、官方 `Who&When` 184/184 规则基线 + 40 例 LLM 归因；总花费 **\$0.17841**，`phase4_manifest.json` `redacted=true`。
- 验收命令：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_security.py -q
  /root/anaconda3/envs/agent-learning/bin/python -c "import json; from pathlib import Path; m=json.loads(Path('examples/benchmarks/phase4_manifest.json').read_text()); assert m['execution_fingerprint'] and len(m['models'])>=2 and m['task_coverage']>=0.9 and m['redacted'] is True"
  ```
- 预期证据：完整留存实验协议哈希、原始脱敏 Bundle、被动清洗 `IngestionReport`（满足记录守恒）、base vs stress 套件分列结果、多模型/单变量消融结果、配对 Bootstrap `ΔPrecision` 与 McNemar 校准报告、三分类/二分类 Cohen's κ 与 `position_consistency_rate`、`Who&When` 双子集结果及成对反事实重放日志（允许如实呈现未达研究预期项），零密钥泄露。

### T-020 — 生成 `docs/report.html`、Playwright 四视图高清截图与最终文档体系

- 状态：`done`
- 前置依赖：`T-019`
- 涉及文件：`docs/report.html`, `docs/assets/*.png`, `docs/{EVALUATION_REPORT,INTERVIEW_DEEP_DIVE}.md`, `README.md`
- **实际证据**：零 Node 导出 `docs/report.html`（1.18 MB），Playwright 1.61.0 采集 5 张高清截图（4 视图 + Dark 模式，**0 控制台/页面错误**）；全仓密钥扫描 **0 泄露**；`ruff check .`、`ruff format --check .`（145 files）、`pytest -q` 全绿。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`

---

## 进度摘要

- 已完成：24（v1.0 `T-001` ~ `T-020` 共 23 项 + `T-021` `agenteval proxy`）
- 进行中：0
- 阻塞：0
- 待执行：4（Phase 5 / v1.1：`T-022` ~ `T-025`，待 Codex CLI 审核规范后由 Claude CLI 执行）
- 下一步：Codex CLI（`work2:1.1`）审核 v1.1 规范增量 → 批准后分批派给 Claude CLI（`work2:1.2`）实施 `T-022` ~ `T-025`。
- 最后更新：2026-12-22

---

## Phase 5（v1.1）— 零改代码代理归档、MCP 诊断面与双内置 Skill

### T-021 — 零改代码 OpenAI 兼容录制代理（`agenteval proxy`）

- 状态：`done`（Commit `dfcffec`）
- 前置依赖：`T-020`
- 涉及文件：`src/agent_eval_workbench/server/{proxy,proxy_sse,__init__}.py`, `src/agent_eval_workbench/cli.py`, `tests/test_proxy.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_proxy.py -q`
- **实际证据**：`proxy.py`（683L）支持 passthrough / `--inject-key-env`、SSE `stream: true` 零阻塞透传与 `tool_calls` 重组、接收下一请求前按已知累计支出执行 `--max-budget-usd` 熔断（HTTP 429，无价/无 usage 计 0，首请求可跨阈值）、`.eval.json` 原子替换落盘与可选 `write_text` 导出 `report.html`（三项 replay/env 能力均为 `False`）；`ruff` 通过、`488 passed in 11.75s`、真实网关 smoke 零密钥泄露。

### T-022 — 确定性只读分析工具层与受控重放门面（`analysis/`）

- 状态：`pending`
- 前置依赖：`T-021` + Codex 复审批准 v1.1 规范
- 涉及文件：`src/agent_eval_workbench/analysis/{__init__,io_safety,formats,tools}.py`, `tests/test_analysis_tools.py`
- 实现动作：按 `design.md` §12.3–12.4 实现统一路径/符号链接/敏感名校验（**仅常规文件 `S_ISREG`**、覆盖 `baseline_path` 与单一文件句柄读取）、全字段嵌套 JSON 递归深度预脱敏（**显式覆盖 `output` 与二次编码 JSON 字符串**，保留普通字段）、严格原始轨迹索引与格式分派（`eval_bundle` / `track_a_framework` / `track_a_summary` / `cli_calibrate` / `phase4_judge_calibration`）、7 个只读工具与异步 `run_counterfactual_replay` 门面（`ReplayPolicy` + `asyncio.Lock` 共享预算池：已派发未知费用保守扣账 + 检查点实际存在性校验 + `TemporaryDirectory` + `await PairedCounterfactualRunner.run`）；所有新 `.py` 文件 ≤ 800 行。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_analysis_tools.py -q`
- 预期证据：覆盖 `ci_baseline.eval.json`、Track A 单框架（45 trials / 30 passed）/汇总、校准双格式（配对 ΔPrecision=0.4、McNemar c=8、不复制 paired ratio 至单裁判）、common-cohort 严格重算（B 任务不拉动 A 的 CPS、基线 A/B 候选仅 A 覆盖率为 0.5）、`violated=True` 过滤与 `guardrail_violated` 映射、严格引用（拒绝 `trace-1` 合成、错轨迹挂靠、空白/占位符/键名引文）、`list_failures` 分母与 `benchmark_passed=False, workbench_passed=None` 判定规则、含 `arguments`/`output`/二次编码 JSON 秘密脱敏、源输入零改动、`run_counterfactual_replay` 优先级（`error` > 缺快照 `not_applicable` > `live_disabled` > `budget_exceeded` > `ok` 且含并发与取消后余额/调用次数断言、区分 `inconclusive`/`replay_supported`）。

### T-023 — 双内置 Skill 权威源与打包镜像（`agenteval-run` & `agenteval-analyst`）

- 状态：`pending`
- 前置依赖：`T-021` + Codex 复审批准 v1.1 规范
- 涉及文件：`skills/agenteval-run/SKILL.md`, `skills/agenteval-analyst/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-run/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-analyst/SKILL.md`, `pyproject.toml`（保留既有两项并在 `package-data` 追加 `"_skills/*/SKILL.md"`）, `tests/test_skill_contract.py`
- 实现动作：按 `design.md` §12.6 编写两份 `SKILL.md`（各 ≤ 200 行），CLI 示例精确对齐**现有** `cli.py`/`cli_common.py`（`--cassette PATH --offline`、`passive_otel`/`passive_messages --input`、适配器目标参数、`calibrate --dataset`、`diff --fail-on-regression`、`gate` 判决 `0/1` 及全局退出码 `0/1/2/3`、`bundle --output`、`view <dir>`、`replay <bundle> --from-step K --mode counterfactual_replay`）；镜像至 `src/agent_eval_workbench/_skills/`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_skill_contract.py -q`
- 预期证据：两处文件集合**恰为** `agenteval-run/SKILL.md` 与 `agenteval-analyst/SKILL.md`、逐字节相等、YAML frontmatter 完整、各 ≤ 200 行、零密钥字面量、**既有 CLI 示例**参数通过解析验证（新增 `mcp`/`skills` 命令的解析与退出码校验归入 `T-024`）。

### T-024 — `stdio` MCP Server（`agenteval mcp`）与 `agenteval skills path|install`

- 状态：`pending`
- 前置依赖：`T-022`, `T-023`
- 涉及文件：`src/agent_eval_workbench/mcp_server.py`, `src/agent_eval_workbench/cli_skills.py`, `src/agent_eval_workbench/cli_mcp.py`, `src/agent_eval_workbench/cli.py`, `pyproject.toml`（依赖追加 `"mcp>=1.26,<2"`）, `tests/test_mcp_server.py`, `tests/test_skills_cli.py`
- 实现动作：基于 `FastMCP` 实现 `stdio` MCP Server（8 个工具公开 schema 不含 `allow_live`/`max_budget_usd`/`out_path`/`root_dir`/`responder`/`response_map`、拒绝未声明字段、异常与 stderr 深度脱敏、`prompts` 经 `importlib.resources` 返回 `_skills/*/SKILL.md` 完整原文、`instructions` 为路由摘要）；`agenteval mcp --allow-live` 未配 `--max-budget-usd` 或受信 responder 时启动即退出码 `2`（区分未知命令）；`cli_skills.py` 实现 `path` 与 `install`（默认两份、`auto` 0/多宿主退出 `2`、全目标预检、拒符号链接、默认 `os.link` 原子无覆盖、`--force` `os.replace`）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_mcp_server.py tests/test_skills_cli.py -q`
- 预期证据：**真实 `agenteval mcp` 子进程 stdio round-trip**（`initialize`、`list_tools` 8 个及 schema 审计、`list_prompts` 2 个、两次 `get_prompt` 原文比对、`call_tool` 成功与拒绝路径、正常退出、逐帧原始 `stdout` 零非 JSON-RPC 杂音、`stderr` 脱敏）；`agenteval mcp --allow-live` 缺配置退出码 `2`（明确已注册非未知命令）；并发/防覆盖/符号链接/部分失败安装单测通过。

### T-025 — Wheel 打包安装验收、`AGENTS.md`/`README.md` 同步、全量验证与 Codex 终审

- 状态：`pending`
- 前置依赖：`T-024`
- 涉及文件：`AGENTS.md`（§1 补充 `analysis/`）, `README.md`（精简补充 `proxy`/`mcp`/`skills` 用法）, `tests/test_analysis_tools.py`, `tests/test_mcp_server.py`, `tests/test_skills_cli.py`
- 验收命令：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check .
  /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check .
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q
  ```
- 预期证据：从临时构建目录产出 wheel 并在仓库外验证入口点与 `_skills/*/SKILL.md` 打包完整（逐字比对）；所有新增/修改 `.py` 文件 ≤ 800 行、Skill `.md` ≤ 200 行；`ruff`/格式/`pytest` 全绿；密钥扫描 0 泄露；Codex CLI（`work2:1.1`）独立只读复审批准。
