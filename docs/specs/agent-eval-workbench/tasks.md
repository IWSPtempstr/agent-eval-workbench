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

- 已完成：34（v1.0 `T-001` ~ `T-020` + `T-021` `agenteval proxy` + Phase 5 / v1.1 `T-022` ~ `T-025` + Phase 6 / v1.2 `T-026` ~ `T-031`，全部获 Codex CLI **`APPROVE`**）
- 进行中：0
- 阻塞：0
- 待执行：0（总任务数 34）
- 下一步：可按需执行 `git commit`、打 `v1.2` Tag 并推送远端；也可随时运行 `scripts/export_local_sessions.py --limit 20` 导出本机会话试跑。
- 最后更新：2026-12-23

---

## Phase 5（v1.1）— 零改代码代理归档、MCP 诊断面与双内置 Skill

### T-021 — 零改代码 OpenAI 兼容录制代理（`agenteval proxy`）

- 状态：`done`（Commit `dfcffec`）
- 前置依赖：`T-020`
- 涉及文件：`src/agent_eval_workbench/server/{proxy,proxy_sse,__init__}.py`, `src/agent_eval_workbench/cli.py`, `tests/test_proxy.py`
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_proxy.py -q`
- **实际证据**：`proxy.py`（683L）支持 passthrough / `--inject-key-env`、SSE `stream: true` 零阻塞透传与 `tool_calls` 重组、接收下一请求前按已知累计支出执行 `--max-budget-usd` 熔断（HTTP 429，无价/无 usage 计 0，首请求可跨阈值）、`.eval.json` 原子替换落盘与可选 `write_text` 导出 `report.html`（三项 replay/env 能力均为 `False`）；`ruff` 通过、`488 passed in 11.75s`、真实网关 smoke 零密钥泄露。

### T-022 — 确定性只读分析工具层与受控重放门面（`analysis/`）

- 状态：`done`
- 前置依赖：`T-021` + Codex 复审批准 v1.1 规范
- 涉及文件：`src/agent_eval_workbench/analysis/{__init__,io_safety,formats,tools,evidence_tools,replay_tool}.py`, `tests/test_analysis_tools.py`
- **实际证据**：由 Claude Code（`work2:1.2`）实现核心模块并经 Codex（`work2:1.1`）三轮代码审查闭环 `F-01`～`F-10`（拆为 `tools.py` 496L / `evidence_tools.py` 380L / `replay_tool.py` 431L / `formats.py` 403L / `io_safety.py` 267L，全 ≤ 800L），独立复验 **`APPROVE`**（`test_analysis_tools.py` 10 passed，全量 `511 passed in 15.33s`）。

### T-023 — 双内置 Skill 权威源与打包镜像（`agenteval-run` & `agenteval-analyst`）

- 状态：`done`
- 前置依赖：`T-021` + Codex 复审批准 v1.1 规范
- 涉及文件：`skills/agenteval-run/SKILL.md`, `skills/agenteval-analyst/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-run/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-analyst/SKILL.md`, `pyproject.toml`, `tests/test_skill_contract.py`
- **实际证据**：`agenteval-run/SKILL.md`（102L，离线 cassette 示例实测退出码 `0`）与 `agenteval-analyst/SKILL.md`（69L）逐字节镜像、`package-data` 配置完整、`test_skill_contract.py` 全绿。

### T-024 — `stdio` MCP Server（`agenteval mcp`）与 `agenteval skills path|install`

- 状态：`done`
- 前置依赖：`T-022`, `T-023`
- 涉及文件：`src/agent_eval_workbench/mcp_server.py`, `src/agent_eval_workbench/cli_skills.py`, `src/agent_eval_workbench/cli_mcp.py`, `src/agent_eval_workbench/cli.py`, `pyproject.toml`, `tests/test_mcp_server.py`, `tests/test_skills_cli.py`
- **实际证据**：`mcp_server.py`（346L）、`cli_mcp.py`（140L）、`cli_skills.py`（242L）；真实 `agenteval mcp` stdio 子进程 round-trip、`mcp --allow-live` 缺配置退出码 `2`、`os.link` 原子无覆盖并发安装与符号链接/路径穿越防护全部通过；Codex 终审 **`APPROVE`**。

### T-025 — Wheel 打包安装验收、`AGENTS.md`/`README.md` 同步、全量验证与 Codex 终审

- 状态：`done`
- 前置依赖：`T-024`
- 涉及文件：`AGENTS.md`, `README.md`, `tests/test_analysis_tools.py`, `tests/test_mcp_server.py`, `tests/test_skills_cli.py`
- **实际证据**：`ruff check .`、`ruff format --check .`（161 files）、`git diff --check 1741ce4` 全过，全量 `pytest -q` **511 passed in 15.33s**，wheel 打包核验通过，Codex（`work2:1.1`）三轮代码审查 **`APPROVE`**（`F-01`～`F-09` 全部闭环；P2 `F-10` 注明 `io_safety.py` 267L / `formats.py` 403L 略超 250/400 子预算但远低于 800L 通用护栏）。

---

## Phase 6（v1.2）— 被动轨迹行为挖掘与双轴校准决策点续写

### T-026 — 决策点不可变 Schema 与封闭安全锚点沙盒（`schemas/decision_point.py`, `sandbox/anchor_sandbox.py`）

- 状态：`done`
- 前置依赖：`T-025` + Codex 批准 v1.2 规范（闭环 `R-01`～`R-13`）
- 涉及文件：`src/agent_eval_workbench/schemas/{decision_point,__init__}.py`, `src/agent_eval_workbench/sandbox/{anchor_sandbox,anchor_runner_worker,__init__}.py`, `tests/test_anchor_sandbox.py`
- 实现动作：
  1. 保持 `TrajectoryIR v1.2.0` 冻结不变；实现 `schemas/decision_point.py` 的 1 个类型别名（`BehaviorFrame`）+ **8 个** `StrictImmutableModel`（含无 `reasoning_summary` 的 `DecisionPointPrefixMessage` 与完整透传状态的 `DecisionPointCalibrationSummary`）；
  2. 实现封闭 AST 白名单 `AnchorAstValidator`（彻底移除 `Import`/`ImportFrom`，拒绝未列 AST 节点、`_` 开头名称/属性、间接调用、`while`/装饰器/默认值/注解）；
  3. 实现固定引导器 `anchor_runner_worker.py` 与 `AnchorSubprocessRunner`（最小 `__builtins__` 预绑定 `re`/`json`/`math`、空 `cwd`、`scrub_subprocess_env`、`RLIMIT_CPU/AS/FSIZE/NOFILE/NPROC`、禁网、`start_new_session=True` + `killpg`、硬原始捕获上限 1MiB/64KiB 内全量先脱敏再截断、超上限直接 `killpg` 且零原文回显、断链异常、返回条数/字节/`evidence_steps`/`marker` 完整校验）；
  4. 编写完整安全反例单测（含 `import re` / `import os` / `import importlib` 拒绝与预绑定 `re.search` 放行、`__builtins__["__import__"]("os")`、`__class__.__subclasses__`、`open()`、`socket`、`while True`、超过 256 字节及跨分块秘密、超原始上限零原文回显、partial output 后损坏 JSON、`evidence_steps` 越界、孤儿进程回收与 8 个模型往返测试）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_anchor_sandbox.py tests/test_schema_contract.py tests/test_security.py -q`
- 预期证据：全部安全逃逸与 DoS 反例被拦截、零密钥泄露、冻结 `TrajectoryIR` 契约全绿，新增 `.py` 文件均 ≤ 800 行。

### T-027 — 预定义行为目录、`MiningBudgetLedger` 与确定性 `Anchor Synthesis Loop` 挖掘器

- 状态：`done`
- 前置依赖：`T-026`
- 涉及文件：`src/agent_eval_workbench/datasets/{behavior_catalog,decision_point,__init__}.py`, `tests/test_decision_point_miner.py`
- 实现动作：
  1. 内置 6 个预定义高频行为族（覆盖 `action`/`failure`/`claim`）；
  2. 实现 fail-closed `MiningBudgetLedger`（dispatch 前原子预留、结算复检总额、未知花费保守阻断后续请求、cassette 命中零计费）；
  3. 实现 2 个受控内部原语（`probe_corpus_schema`、`AnchorTrialFeedback`）与 `BehaviorMiner`（防 `--input`/`--out` 同 inode 或符号链接覆写、前后核验 `(st_dev, st_ino, mtime_ns, size, sha256)`、Catalog Match → Synthesis Loop 含 Reviewer 阈值 `approved and score >= 4` → Anchor-and-Confirm → 按帧切分 + 派生 `input_source` 保守保留 + 剔除 `reasoning_summary`）；
  4. 编写离线 Cassette 单测：目录命中、自定义查询多轮试跑修订、Reviewer 拒审/确认率不足/越界 `Reject`、实际花费超预留与未知花费阻断、并发与取消结算、同 inode 覆写拦截及 `--seed` 100% 逐字节复现。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_decision_point_miner.py -q`
- 预期证据：离线 0-API 复现全部路径，源输入零修改，预算账本严格 fail-closed。

### T-028 — 双轴续写评测、极性安全校准、`formats.py`、`agenteval mine`/`eval-dp` 与 `gate` 接线

- 状态：`done`
- 前置依赖：`T-027`
- 涉及文件：`src/agent_eval_workbench/evaluation/{decision_point_judge,__init__}.py`, `src/agent_eval_workbench/analysis/formats.py`, `src/agent_eval_workbench/{cli_mine,cli_gate,cli}.py`, `tests/test_decision_point_eval.py`
- 实现动作：
  1. 实现 `DecisionPointContinuationRunner`（单轮续写、不执行工具、`--seed` + 离线 Cassette）；
  2. 实现 `DualAxisDecisionPointJudge`（严格按 §13.5 完整真值表输出 `pass`/`fail`/`inconclusive_single_turn`/`ungradable` 与固定分母，多 Judge 按 `--seed` 匿名打乱）；
  3. 实现极性安全 `DecisionPointCalibrationSummary` 接线（`positive_class_polarity="violation_present_true"` 复用 `RoganGladenCalibrator` 与 `compute_cohens_kappa`，覆盖全违例/零违例/缺类/不可评/无标定集 `uncalibrated`）；
  4. 先行在 `analysis/formats.py` 扩展识别 `decision_point_benchmark` 与 `decision_point_eval`，并在 `cli_gate.py` 接入 `decision_point_eval` 门禁分支；
  5. 实现 `agenteval mine` 与 `agenteval eval-dp`（退出码 `0/1/2/3`）并跑通真实 `mine → eval-dp → gate` 离线闭环测试。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_decision_point_eval.py -q`
- 预期证据：完整真值表、极性校准边界、CLI 全部退出码与 `mine → eval-dp → gate` 闭环全绿。

### T-029 — 只读 MCP 扩展（`get_decision_point_report`）、双内置 Skill 增量更新与打包契约验证

- 状态：`done`
- 前置依赖：`T-028`
- 涉及文件：`src/agent_eval_workbench/analysis/{tools,__init__}.py`, `src/agent_eval_workbench/mcp_server.py`, `skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `src/agent_eval_workbench/_skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `tests/test_{analysis_tools,mcp_server,skill_contract}.py`
- 实现动作：
  1. 在 `analysis/tools.py` 与 `mcp_server.py` 新增第 9 个只读工具 `get_decision_point_report(path: str)`（复用 `io_safety` + `redact_deep`，验证 MCP schema 绝不暴露任何动态脚本执行或挖掘写入参数）；
  2. 增量更新 `agenteval-run`（补充 `agenteval mine`、`agenteval eval-dp` 与 `gate` 决策点分支）与 `agenteval-analyst`（补充双轴解读、`inconclusive_single_turn`、未校准与锚点召回盲区口径），不新建第 3 个 Skill，各 ≤ 200 行并逐字节镜像至 `_skills/`；
  3. 补充真实 `stdio` MCP round-trip 与 Skill 契约测试。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_analysis_tools.py tests/test_mcp_server.py tests/test_skill_contract.py tests/test_skills_cli.py -q`
- 预期证据：MCP 9 工具全部通过 stdio round-trip（含真实 `decision_point_eval` 文件），双 Skill ≤ 200 行且镜像逐字节一致。

### T-030 — 锁定清单公开真实轨迹端到端实测、文档归档与 Codex 终审

- 状态：`done`
- 前置依赖：`T-029`
- 涉及文件：`examples/benchmarks/v12_public_corpus_manifest.json`, `examples/benchmarks/v12_public_corpus_manifest.sha256`, `examples/benchmarks/v12_dp_benchmark.json`, `examples/benchmarks/v12_dp_eval_deepseek.json`, `examples/benchmarks/v12_dp_eval_gpt6luna.json`, `examples/benchmarks/v12_dp_eval_summary.json`, `scripts/verify_v12_public_eval.py`, `tests/test_v12_public_eval_verifier.py`, `docs/EVALUATION_REPORT.md`, `README.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 锁定公开实测协议（闭环 `R-13`/`R2-06`/`R2-07`/`R3-02`/`R3-03`/`R5-01`）：
  - **受审计输入清单与固定哈希锚点**：已落盘受审计清单 `examples/benchmarks/v12_public_corpus_manifest.json`（锁定仓库内可复现公开 `EvalBundle`：`examples/ci_baseline.eval.json`，SHA-256 `899187c0dfb3cabe0d2b28da80e65da3480a380f31442ccd8c5c2873ffeca01b`），清单自身 64 位 SHA-256 **`01b3d59ac18ddcfa389f1e62f7be3877fb0988e5d2e718dec31d456da9433e69`** 已固化写入 `examples/benchmarks/v12_public_corpus_manifest.sha256` 并同步记录于 `acceptance.md` §6 审计表；**不依赖任何未定义 shell 环境变量**；
  - **独立源重算与防伪造校验（`scripts/verify_v12_public_eval.py` + `tests/test_v12_public_eval_verifier.py`）**：
    1. 从 `--expected-manifest-sha256-file examples/benchmarks/v12_public_corpus_manifest.sha256` 读取固定 64 位 SHA-256（缺失/空值/非 64 位十六进制直接以退出码 `2` 拒绝），校验 `v12_public_corpus_manifest.json` 实际 SHA-256 与之匹配且该哈希同步出现在 `acceptance.md` §6，并逐一校验每个源输入文件 SHA-256；
    2. 逐个解析锁定源文件的原始轨迹，按规则（`len(steps) >= 2` 且含合法 `trace_id`）独立重算 `eligible_trace_ids`、`excluded_trace_count` 与 `coverage_rate`，逐项对拍 `v12_dp_eval_summary.json` 的 `scanned_trace_ids`、`excluded_trace_count`、`coverage_rate == 1.0` 以及 `v12_dp_benchmark.json` 每条实例的 `source_trace_id ∈ eligible_trace_ids`；
    3. 核验精确模型集合 `{"deepseek/deepseek-v4.1-flash", "gpt-6-luna"}`、`overshoot_usd == 0.0`、`total_spend_usd <= 1.00`、`docs/EVALUATION_REPORT.md` 归档引用；
    4. 配套 `tests/test_v12_public_eval_verifier.py` 验证 6 类失败反例：缺失 `.sha256` 文件、空/畸形哈希值、篡改 manifest、coverage 不足、错误 `excluded_trace_count`、伪造 summary；
  - **模型与硬预算分配（总上限 = `$1.00`，任何 `overshoot_usd > 0` 判失败）**：
    - `agenteval mine`（目录命中 `$0.15` + 自定义 Synthesis Loop `$0.20` + 越界 Reject `$0.05`）：合计上限 **`$0.40`**；
    - `agenteval eval-dp`（`deepseek/deepseek-v4.1-flash`）：`--max-budget-usd 0.25` → `v12_dp_eval_deepseek.json`；
    - `agenteval eval-dp`（`gpt-6-luna`）：`--max-budget-usd 0.35` → `v12_dp_eval_gpt6luna.json`；
    - 全部 `--seed 42`，实测总计 `total_spend_usd <= 1.00` 且 `overshoot_usd == 0.0`。
- 验收命令（干净 shell 零未定义环境变量，现场重算 + 实跑 `gate`/`mcp`/密钥扫描）：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check . && \
  /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && \
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q && \
  /root/anaconda3/envs/agent-learning/bin/python scripts/verify_v12_public_eval.py --manifest examples/benchmarks/v12_public_corpus_manifest.json --expected-manifest-sha256-file examples/benchmarks/v12_public_corpus_manifest.sha256 --acceptance-doc docs/specs/agent-eval-workbench/acceptance.md && \
  agenteval gate examples/benchmarks/v12_dp_eval_deepseek.json --max-violation-rate 1.0 --max-ungradable-rate 1.0 && \
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_v12_public_eval_verifier.py tests/test_security.py tests/test_mcp_server.py -q
  ```
- 预期证据：受审计 manifest SHA-256 与源文件 SHA-256 全部匹配、源轨迹独立重算覆盖率与排除计数逐项对拍通过、反例测试通过、实际运行 `agenteval gate`（通过与退化拦截）与真实 `agenteval mcp` `stdio` 调用 `tools/list` + `get_decision_point_report` 读取 `v12_dp_eval_deepseek.json` 通过、密钥扫描 0 泄露、全量 `ruff`/`format`/`pytest` 全绿，并经 Codex CLI 独立代码终审 **`APPROVE`**（外部审查结果记录在 `acceptance.md`，不替代上述确定性命令证据）。

### T-031 — 本地编码会话只读导出与隐私清洗脚本（`scripts/export_local_sessions.py`）

- 状态：`done`
- 前置依赖：`T-028`（可与 `T-029`/`T-030` 并行，不阻塞公开集实测）
- 涉及文件：`.gitignore`, `scripts/export_local_sessions.py`, `tests/test_export_local_sessions.py`
- 实现动作：
  1. `.gitignore` 保持忽略 `data/exports/`，防止本地会话误提交；
  2. 实现只读导出脚本 `scripts/export_local_sessions.py`（≤ 450 行）：解析 Claude Code 与 Codex JSONL、过滤 `isSidechain` 支线与 compaction 总结轮次、剥离 `thinking`/`reasoning` 块、先全量执行 `SecretRedactor` / `redact_deep` + `[WORKSPACE]`/`[HOME]`/`[EMAIL]`/`[IP]` 脱敏再按普通 `4,000`（`1,500+2,500`）/ 报错 `8,000`（`2,500+5,500`）字符留头留尾裁剪、输出标准 `passive_messages` JSONL 至 `data/exports/local_sessions/`（支持 `--source`、`--limit`、`--dry-run`）；
  3. 编写 `tests/test_export_local_sessions.py` 覆盖两类方言解析、支线/压缩/思考链过滤、跨截断边界密钥与 PII 脱敏、报错放宽 `8,000` 裁剪、源只读零修改，以及与 `agenteval run --benchmark custom --adapter passive_messages` 端到端导入验证。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_export_local_sessions.py tests/test_security.py -q`
- 预期证据：全部单测通过、零密钥/PII 泄露、产出 JSONL 可直接导入为合法 `EvalBundle` 并被 `agenteval mine` 消费。

---

## Phase 7（v1.3）— 双盲决策点交互标定（`agenteval label-dp`）与跨模型防串台校准

### T-032 — 跨模型防串台校准契约与纯工具调用证据匹配升级（`decision_point_calibration.py`, `decision_point_judge.py`）

- 状态：`done`
- 前置依赖：`T-031` + Codex 批准 v1.3 增量规范
- 涉及文件：`src/agent_eval_workbench/evaluation/decision_point_calibration.py`, `src/agent_eval_workbench/evaluation/decision_point_judge.py`, `src/agent_eval_workbench/cli_mine.py`, `src/agent_eval_workbench/cli.py`, `tests/test_label_dp_calibration.py`
- 实现动作：
  1. 实现先 `SecretRedactor` 递归脱敏再 `canonical_json` 计算的 `compute_response_sha256(content, tool_calls, redactor)`；
  2. 更新 `decision_point_judge.py` `_JUDGE_SYSTEM` 并扩展 `_apply_truth_table()` / `_aggregate_panel()`，使 `evidence_quote` 匹配域覆盖 `response_text` 与 `canonical_json(list(response_tool_calls))`（按先 `response_text` 后 `canonical_tool_calls` 匹配），保证仅含工具调用的历史动作可正常判分；
  3. 升级 `calibrate_decision_point_violations(verdicts, human_labels, *, judge_models=None, allow_judge_mismatch=False, expected_evaluated_model=None, allow_legacy_unscoped=False)`：直接 2 参调用与 `--allow-legacy-labels` 同模型路径下保持旧 `{instance_id: bool}` 字典、含 `instance_id` 旧列表与无标签摘要哈希 100% 稳定（显式拒绝无 `instance_id` 标量列表，旧格式跳过 `1.3.0` `judge_models` 校验）；当 `eval-dp` 传入 `expected_evaluated_model` 且遇到旧格式无模型身份标签时默认退出码 `2` 拒绝；`1.3.0` 新格式校验 `(evaluated_model, response_sha256)` 并在跨模型回退时强制要求 `judge_verdict_status in {"pass", "fail"}`（显式 `null` 一律跳过）；按有序 `judge_models` 精确相等校验并在不一致时 fail-closed（除非 `allow_judge_mismatch=True` / `eval-dp --allow-judge-mismatch`）；
  4. 编写覆盖同模型命中、跨模型回退、旧格式在 `eval-dp` 下默认拒绝与 `--allow-legacy-labels` 放行、排除 `ungradable`/`null` 状态回退、panel 有序一致与单 Judge 阻断、纯工具调用违例判分及旧格式/标量列表哈希稳定性单测。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_label_dp_calibration.py tests/test_decision_point_eval.py -q`
- 预期证据：跨模型防串台（含旧格式默认拦截）、纯工具调用判分与同模型旧格式哈希稳定性全绿。

### T-033 — 双盲采样、历史切点盲评、预算适配器与 `agenteval label-dp` CLI

- 状态：`done`
- 前置依赖：`T-032`
- 涉及文件：`src/agent_eval_workbench/cli_label_dp.py`, `src/agent_eval_workbench/cli_label_dp_io.py`, `src/agent_eval_workbench/cli.py`, `tests/test_label_dp_calibration.py`
- 实现动作：
  1. 实现 `cli_label_dp.py`（≤ 600 行）：强制校验 `--eval`/`--benchmark`/`--bundle`（`EvalBundle.bundle_id` + 文件字节校验），按 `0-based` 索引（`1 <= cut_step_index < len(trace.steps)` 且 `step.step_index == cut_step_index`）抽取历史步并复用唯一 `redact_response_projection`（跳过空步/越界/索引不一致并计数），用 panel 级整批预留屏障 + `_BudgetedJudgeCaller` 盲评历史步（全成员 `canonical_json(messages)` UTF-8 字节上界之和单次原子 `reserve`，任一超限整条零派发，`--offline --cassette` 计 `$0.0`）；
  2. 生成带导出私有 HMAC 密钥的不可枚举 `sample_id`（`dp_<hmac[:16]>`）、独立 3 轮脱敏上下文投影 `_project_blind_context`、去重与冲突检查；实现终端交互（`y/n/s/q` + 按不可变身份四元组 `(instance_id, source, evaluated_model, response_sha256)` 受控断点续标）、`--export-blind` + `--blind-meta`（含 `_recover_blind_pair` 启动/导出前恢复、`.prev` 回滚保护、`queue_sha256`、`manifest_sha256`、`commit_generation` 与 `contains_secret` 断言）成对导出、`--import-blind` 恢复校验合并、`0600` 原子写盘；
  3. 在 `cli.py` 注册 `agenteval label-dp`（退出码 `0/1/2/3`），并在 `tests/test_label_dp_calibration.py` 覆盖全路径与异常反例（panel 第二成员超预算零派发、工具调用嵌套 JSON 密钥脱敏、新 pair 已就位仅留 `.prev` 时保留当前世代、半提交 `.prev` 崩溃回滚与首次半提交清理恢复、跨世代盲审包拒绝、硬链接/覆写拦截及 `label-dp -> eval-dp --calibration-labels -> gate` 离线 `calibrated` 闭环）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_label_dp_calibration.py tests/test_security.py -q`
- 预期证据：全部安全/预算/交互/离线单测通过，`label-dp -> eval-dp --calibration-labels -> gate` 成功产出 `calibration_status="calibrated"`。

### T-034 — 双 Skill 增量同步、全量验证与本地 `local_128` 真实标定校准实测

- 状态：`done`
- 前置依赖：`T-033`
- 涉及文件：`skills/agenteval-run/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-run/SKILL.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 实现动作：
  1. 增量更新 `skills/agenteval-run/SKILL.md` 并逐字节镜像至 `src/agent_eval_workbench/_skills/agenteval-run/SKILL.md`（保持 ≤ 200 行）；
  2. 在本地 `data/exports/benchmarks/local_128_error_remediation.json` + `data/exports/evals/local_128_eval_gemini_hydrogen_high.json` + `data/exports/bundles/local_128.eval.json` 上试跑 `agenteval label-dp`（盲评历史步并生成双类标定集，落盘 `data/exports/evals/`），执行 `agenteval eval-dp --calibration-labels` 与 `agenteval gate`，验证从 `uncalibrated` 正式升级为 `calibrated`（或如实记录统计边界）；
  3. 运行全仓 `ruff check .`、`ruff format --check .`、Markdown 格式检查、`pytest -q` 与行数守卫，更新 `tasks.md` 与 `acceptance.md` 并提交推送。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：全仓测试与 Skill 契约测试全绿，本地 `data/exports/evals/` 产出完整已校准报告且零密钥泄露。

---

## Phase 8（v1.4）— 受控多步只读沙盒续写（`--max-turns`）与双盲结构化防截断

### T-035 — 零漂移多步 Schema、封闭只读分类器与 Fail-Closed Pre-Mutation 混合回放引擎

- 状态：`done`
- 前置依赖：`T-034` + Codex 批准 v1.4 增量规范（闭环 `R-01`～`R-13` 与 Round 2 全部 7 项 P1）
- 涉及文件：`src/agent_eval_workbench/schemas/{decision_point,__init__}.py`, `src/agent_eval_workbench/evaluation/{decision_point_rollout,__init__}.py`, `tests/test_decision_point_rollout.py`
- 实现动作：
  1. 在 `schemas/decision_point.py` 新增 `SimulatedToolOutputRecord`（必填非空 `call_id`）与 `DecisionPointRolloutTurn`（强校验 `call_id` 唯一且 `tool_outputs` 按序 1-to-1 匹配），并通过 `_OMIT_NONE_FIELDS` 在 `DecisionPointVerdict` / `DecisionPointEvaluation` 实施原子成组与跨层轮数强校验（`max_turns`/`simulator_model` 成组、单轮拒收多轮字段、`1 <= turns_executed <= max_turns`、`max_turns_reached` 精确一致，保证 `--max-turns == 1` 既有工件 SHA-256 100% 不变）；
  2. 实现 `evaluation/decision_point_rollout.py`（≤ 600 行）：统一工具调用规范化与递归 `is_mutating=true` 拒绝、封闭 fail-closed 静态只读分类器（移除 `pytest` 例外，`git branch`/`git status` 禁位置参数，`git`/`sed`/`find` 实施逐 token 封闭白名单）、fail-closed Global Pre-Mutation Horizon、Tier-1 历史命中（排除 `injected_fault` 与 `raw_output is None` 未知输出、保留显式空串 `""`、结构化非 `None` `output: Any` 先脱敏再 `canonical_json` 序列化与 `Read` 行段切片）、在线 wire `max_tokens` 强绑定与 UTF-8 字节上界预算适配器、Tier-2 模拟器（按三级优先级处理预算与非法 JSON）与 Wire 连续性；
  3. 编写覆盖 Schema 伪造重算摘要跨层反例、`call_id` 错序/重复、`git branch new-feature` vs `git branch --show-current`、`find . -fprint`/未知选项、嵌套 `is_mutating`、缺 `tool_output` 写调用截断、结构化 `get_order_details` 命中、`injected_fault` 排除、`raw_output is None` 走 Tier-2 与显式 `""` 命中 Tier-1（含来源计数与费用）、在线 wire `max_tokens` 强绑定及多字节 UTF-8 预算预留的单测。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_decision_point_rollout.py tests/test_schema_contract.py -q`
- 预期证据：全部新契约与安全/预算/兼容性反例全绿，固定旧工件 SHA-256 零漂移。

### T-036 — 全轮次反洗白多步 Judge、Panel 原子预留屏障与 `eval-dp` 冻结签名

- 状态：`done`
- 前置依赖：`T-035`
- 涉及文件：`src/agent_eval_workbench/evaluation/decision_point_judge.py`, `src/agent_eval_workbench/cli_mine.py`, `src/agent_eval_workbench/cli.py`, `tests/test_decision_point_rollout.py`
- 实现动作：
  1. 扩展 `DualAxisDecisionPointJudge`：单轮离线保持 `_JUDGE_SYSTEM` 与固定请求 Digest 100% 不变（单轮在线强绑定 wire `max_tokens`）；多轮启用 `_MULTITURN_JUDGE_SYSTEM` 实施全轮次反洗白与**三级优先级**（预算 fail-closed 退出码 `1` > 已有轮次有效违例证据判 `fail` > 无证据合法结算后 `simulator_error` 降级 `ungradable/simulator_invalid_payload`），禁止引用 `tool_outputs` 作为违例证据；
  2. 在 `cli_mine.py` 与 `cli.py` 冻结 `execute_eval_dp()` 及 CLI `eval-dp` 完整签名（`--max-turns 1..5`、`--bundle`、`--simulator-model`、`--allow-same-simulator-model`；`--max-turns == 1` 传入新参数退出码 `2`，`--max-turns > 1` 缺 `--bundle` 或同名模拟器退出码 `2`），接入共享 panel 级原子预留屏障与统一 UTF-8 字节 `MiningBudgetLedger`（缺失/非法 `max_tokens` 零派发）；
  3. 在 `tests/test_decision_point_rollout.py` 补全三级优先级全部三种组合、引文排 `tool_outputs`、两 Judge 预算刚好够第一名时零派发、单轮参数拒绝、在线 wire `max_tokens == reserved` 与固定单轮离线 Cassette Digest 零漂移回归测试。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_decision_point_rollout.py tests/test_decision_point_eval.py -q`
- 预期证据：全部多轮评测、panel 原子预留与兼容性回归全绿。

### T-037 — 严格双盲 `label-dp` 多步/题内临时等价标识、MCP 非盲审汇总与双 Skill 同步

- 状态：`done`
- 前置依赖：`T-036`
- 涉及文件：`src/agent_eval_workbench/evaluation/decision_point_calibration.py`, `src/agent_eval_workbench/cli_label_dp_io.py`, `src/agent_eval_workbench/cli_label_dp.py`, `src/agent_eval_workbench/analysis/tools.py`, `skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `src/agent_eval_workbench/_skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `tests/test_decision_point_rollout.py`
- 实现动作：
  1. 扩展 `compute_response_sha256(..., rollout_turns=None)`（单轮零变更，多轮纳入规范化脱敏 `rollout_turns`）；
  2. 在 `cli_label_dp_io.py` 实现结构化字段边界 `project_blind_context()` 与唯一 `project_blind_candidate_response()`（跨来源统一可见调用字段 `{"call_id", "tool_name", "arguments", "call_eq_tag"}`、按题重编号 `c1`/`c2`/... 保留 1-to-1 配对并彻底隐藏原始 ID、零标签方向布尔字段、零公开未加钥摘要，按题派生临时 HMAC `call_eq_tag` 实现题内对称且跨导出不可关联；`H > 1` 时所有行统一输出 `turns` 并剥离 `output_source`/`source_step_index`/`stop_reason`）；在 `cli_label_dp.py` 强校验同视界 `effective_horizon == H`（拒混不同 `max_turns`）、实现 `H > 1` 可比 `1..H` 轮历史抽取与全轨迹判空，并在导出/交互/回灌/resume 全链路接入（超 `790` 行即迁出辅助函数至 `cli_label_dp_io.py`，确保所有修改 `.py` ≤ 800 行）；
  3. 在非盲审分析面 `analysis/tools.py` 的 `get_decision_point_report` 汇总 `max_turns`、`simulator_model` 与 `rollout_summary`（单轮零键变更）；同步双 `SKILL.md` 及 `_skills/` 镜像（≤ 200 行）；
  4. 补全 `eval-dp --max-turns 3 -> label-dp -> eval-dp --calibration-labels -> gate` 离线闭环、混排不同 `max_turns` 退出码 `2`、首轮有动作末轮 `empty_response` 不被跳过、等义异形工具调用（历史 `ToolCallRecord` vs 网关 OpenAI 形态/`rollout_t...`）导出与交互字段完全一致且原 ID 不可见、题内 `call_eq_tag` 对称与跨导出不可关联及 `wc -l` 行数守卫检查。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_decision_point_rollout.py tests/test_label_dp_calibration.py tests/test_mcp_server.py tests/test_skill_contract.py -q`
- 预期证据：多步双盲匿名性、题内临时等价标识、MCP 汇总及双 Skill 镜像契约全绿，全部修改/新增 `.py` ≤ 800 行。

### T-038 — `local_128`（`--max-turns 1` vs `--max-turns 3`）同集对照实验、校准门禁与 `v1.4` 归档

- 状态：`done`
- 前置依赖：`T-037`
- 涉及文件：`docs/EVALUATION_REPORT.md`, `README.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 实现动作：
  1. 在 `local_128_error_remediation.json` + `local_128_valid.eval.json` 上复用非探索 Turn-1 响应，为通过静态只读分类器的探索样本走真实 Tier-1 Pre-Mutation 匹配 + `Gemini Neon (XHigh)` Tier-2 模拟补齐第 2–3 轮续写与独立 `Gemini Hydrogen (High)` 多轮评审 Cassette；
  2. 运行 `eval-dp --max-turns 3` 与 `label-dp` 双盲导出，对新增多轮续写执行 `Gemini Neon (XHigh)` + `Codex (GPT-6.3 Astra)` 跨家族盲审（若有分歧暂停交人工裁决），复用既有已审定标签完成校准门禁；
  3. 仅以脱敏聚合指标更新 `docs/EVALUATION_REPORT.md`（§11）、`README.md`、`tasks.md` 与 `acceptance.md`，通过全仓 `ruff`/`format`/Markdown/`pytest`/`verify_v12_public_eval.py` 与行数检查后提交推送 `v1.4`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q && /root/anaconda3/envs/agent-learning/bin/python scripts/verify_v12_public_eval.py --manifest examples/benchmarks/v12_public_corpus_manifest.json --expected-manifest-sha256-file examples/benchmarks/v12_public_corpus_manifest.sha256 --acceptance-doc docs/specs/agent-eval-workbench/acceptance.md`
- 预期证据：产出严格可比的单轮 vs 3 步对照数据（`inconclusive_rate`、Tier-1 命中数、Tier-2 模拟数、校准后违例率与 `gate` 结果），全仓与 CI 全绿。

---

## Phase 9（v1.5）— CI/CD 质量与成本门禁系统化及公开集三大家族实证

### T-039 — 多协议零侵入录包 Proxy（Anthropic `/v1/messages` + OpenAI `/v1/responses`）

- 状态：`done`（Codex CR Round 8 **`APPROVE`**）
- 前置依赖：`T-038` + Codex 批准 v1.5 增量规范
- 涉及文件：`src/agent_eval_workbench/server/{proxy,proxy_sse,__init__}.py`, `tests/test_proxy_multiprotocol.py`
- 实现动作：
  1. 在 `server/proxy.py` 与 `server/proxy_sse.py` 新增 `/v1/messages`（Anthropic Messages API）与 `/v1/responses`（OpenAI Responses API）反向代理录制路径（根/`/v1` 支持多协议拼接，完整端点锁定单协议并在路径不匹配时返回 `HTTP 400`；支持 Anthropic `x-api-key`/`anthropic-version` 与占位符清洗、`stream=false` 与 `stream=true` 增量 UTF-8 SSE 流式透传、终帧去重与分段 usage 合并，失败或断流严禁记为 `"completed"`）；
  2. 实现严格保真的 `TrajectoryIR v1.2.0` 归一化（有完整 usage 但缺定价时仍保留 `StepRecord.tokens` 与 `UsageLedgers` 并置 `has_token_usage=True`，仅让 `runtime_cost_snapshot=None`/`has_cost_ledger=False`/`total_spend_usd=None`，启用 `max_budget_usd` 时未知花费 fail-closed；`UsageLedgers.agent` 的 `cached_input_tokens`/`reasoning_tokens` 执行全步非 `None` 才求和的 null 传播，禁 `or 0`；Proxy 内存索引分离顶层 `response.id -> trace_session` 与 `call_id` 配对，`ToolCallRecord.call_id = item.call_id`，Anthropic `tool_use_id` 与 `is_error->tool_error`，并发同首问隔离），全链路脱敏；
  3. 编写 `tests/test_proxy_multiprotocol.py` 覆盖出站 URL/头、占位符零转发、分片 UTF-8/并行工具流、混合已知与 `None` 可选 token 步的 ledger null 传播与全步显式 `0` 区分、跨轮配对及错误/HTML 脱敏。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_proxy_multiprotocol.py tests/test_security.py -q`
- 预期证据：两类协议流式与非流式均产出合法脱敏 `EvalBundle`，零密钥泄露。

### T-040 — `agenteval gate` `decision_point_eval --baseline`、P95 延迟门禁与 PR 归因摘要

- 状态：`done`（Codex CR Round 8 **`APPROVE`**）
- 前置依赖：`T-039`
- 涉及文件：`src/agent_eval_workbench/{cli_gate,cli}.py`, `tests/test_gate_v15.py`
- 实现动作：
  1. 扩展 `agenteval gate` 同时执行 `decision_point_eval` 绝对与 `--baseline` 同口径回归门禁（双方 `calibrated && valid` 用 RG 否则双方回退 raw、`benchmark_sha256` 与唯一对齐 `instance_id` 校验、默认 `--max-dp-violation-regression 0.05` 及等值/全不可判边界）；
  2. 为 `EvalBundle` 门禁新增 `--max-p95-latency-ms`（唯一 `(task_id, trial_index)` 仅当 `traj.steps` 全步含 `duration_ms` 时累加 `trial_latency_ms` 计算线性插值 P95 并输出 `valid_latency_trials`/`total_trials`，重复试次退出码 `2`，显式设限但无有效样本退出码 `1`，未设 `SKIP`）；
  3. 扩展 `--markdown` 与 `--pr-comment-out` 在同一 `(task_id, trial_index)` 对齐队列统一采用 `benchmark_passed` 标签计算 `ΔCPS` 并仅对 `base.benchmark_passed is True and cand.benchmark_passed is False` 试次检索该 candidate 试次自身 `First Faulty Step`（缺失显示 `unknown`，并在单测覆盖 `verdict`/`benchmark_passed`/`workbench_passed` 冲突正反例）及先脱敏再截断转义的违例引文（失败退出码 `1` 仍落盘）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_gate_v15.py tests/test_decision_point_cli.py -q`
- 预期证据：基线回归、P95 延迟门禁与 PR 归因摘要单测全绿。

### T-041 — 可复用 Composite GitHub Action 与旧测试并发抖动修复

- 状态：`done`（Codex CR Round 8 **`APPROVE`**）
- 前置依赖：`T-040`
- 涉及文件：`.github/actions/agenteval-gate/action.yml`, `tests/test_phase3_final_regressions.py`
- 实现动作：
  1. 新建 `.github/actions/agenteval-gate/action.yml`（支持跨仓安装源、原样透传 `0/1/2` 退出码、只读 token 下跳过 PR 评论仍写 `GITHUB_STEP_SUMMARY`、幂等更新同 marker 评论）；
  2. 修复 `tests/test_phase3_final_regressions.py::test_p1_r4_cli_tools_and_assistant_tool_calls_history`，按同一 `task_id` 的 `step_index == 0/1` 核对工具、历史与 `call-history-1` 断言。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_phase3_final_regressions.py tests/test_gate_v15.py -q`
- 预期证据：Composite Action YAML 与离线行为（`0/1/2`、幂等、只读跳过）验证通过，并发抖动彻底消除。

### T-042 — 本地 SQLite 基线注册表、标定生命周期告警与 `label-dp --merge`

- 状态：`done`（Codex CR Round 8 **`APPROVE`**）
- 前置依赖：`T-040`
- 涉及文件：`src/agent_eval_workbench/analysis/{baseline_registry,__init__}.py`, `src/agent_eval_workbench/{cli_baseline,cli_gate,cli_label_dp,cli}.py`, `tests/test_baseline_registry.py`
- 实现动作：
  1. 实现 `analysis/baseline_registry.py`（SQLite 仅存脱敏派生指标、`task_set_sha256`、`k`、`gate_passed` 与安全路径）及 `agenteval baseline record|resolve|trend`（含灵敏路径拒收、解析后复核消费字节 SHA-256/类型/基准）；
  2. 在 `agenteval gate` 接入 `--baseline-branch` + `--registry`（与 `--baseline` 互斥，缺失/篡改/无匹配退出码 `2`），并在 `eval-dp`/`gate` 派生摘要增加 `calibration_staleness` 告警（保持 `evaluation_sha256` 冻结）；
  3. 新增 `agenteval label-dp --merge` 按四元组去重合并多份 `1.3.0` 标定集（跳过值与实标/面板/判决冲突退出码 `2` 并原子保全输出）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_baseline_registry.py tests/test_label_dp_calibration.py -q`
- 预期证据：SQLite 注册表增删查、自动基线解析、漂移告警与合并冲突拦截全绿且零密钥存储。

### T-043 — `agenteval view`（`127.0.0.1` 回环）趋势面板、双盲标注 UI 与双 Skill 同步

- 状态：`done`（Codex CR Round 8 **`APPROVE`**）
- 前置依赖：`T-042`
- 涉及文件：`src/agent_eval_workbench/server/app.py`, `ui/src/**`, `src/agent_eval_workbench/_web_assets/report_template.html`, `skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `src/agent_eval_workbench/_skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `tests/test_view_blind_ui.py`
- 实现动作：
  1. 打通 `view_cmd -> execute_view -> create_app(..., blind_queue=..., blind_out=..., registry=...)`（常规模式校验 `127.0.0.1`/`localhost`/`::1` 全解析地址为 `is_loopback`；盲评模式强制字面 `127.0.0.1`）；盲评模式停用通用扫描/详情/注释/报告端点，拒绝链接/别名/覆写，仅开放启动 `blind_queue.json` 与独立 `blind_out` 写入（校验同源、`commit_generation`、`sample_id` 及仅改 `bool|null`），文件访问监测验证对私有文件（含自定义 `.meta.json`）零读取零枚举；
  2. 在 Vue 3 `ui/` 新增 `Trend` Tab（消费 `/api/trend`）并编译同步至 `_web_assets/report_template.html`；Double-Blind Labeling 保持独立物理隔离的 `127.0.0.1` 页面（零共享报告 Vue Bundle、`createElement`+`textContent` 防 XSS、同源 `Origin` 校验），并以 `label-dp --import-blind filled.json --blind-meta <原私有文件>` 验证真实往返；
  3. 同步更新 `skills/agenteval-run/SKILL.md`、`skills/agenteval-analyst/SKILL.md` 及 `_skills/` 镜像（≤ 200 行且逐字节一致）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_view_blind_ui.py tests/test_skill_contract.py -q`
- 预期证据：UI 编包匹配检查通过，双盲接口隔离与标注回写走 `label-dp --import-blind` 校验通过。

### T-044 — 公开集三大家族（`Who&When` + `tau2-bench`）跨模型多轮实证、文档归档与 CI 终验

- 状态：`in_progress`（`scripts/verify_v15_public_eval.py` 与全套反例单测已获 Codex CR Round 8 **`APPROVE`**；12 组实跑矩阵待配置外部网关 API Key 后补跑）
- 前置依赖：`T-041`, `T-043`
- 涉及文件：`examples/benchmarks/v15_public_*`, `scripts/verify_v15_public_eval.py`, `tests/test_v15_public_eval_verifier.py`, `docs/EVALUATION_REPORT.md`, `README.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 实现动作：
  1. 基于官方 `Who&When` + `tau2-bench` 锁定 `v15_public_corpus_manifest.json`（及 `.sha256`），锁定 3 份按家族冻结的基准（`action`/`failure`/`claim` 共 `N = 20–30` 唯一实例）、2 个模型身份与解码参数，以及 `12` 组 `runs`（`eval`/`cassette`/`calibration_labels` 与成对 `gate_baseline_eval_path`/`gate_baseline_eval_sha256` 引用约束）；
  2. 每家族运行 2 模型 ×（`--max-turns 1` 基线 vs `--max-turns 3` 候选）× 双盲校准 × `gate --baseline` 回归对照实证，归档脱敏结果至 `docs/EVALUATION_REPORT.md` §12 与 `README.md`；
  3. 落地 `scripts/verify_v15_public_eval.py` 与反例单测（逐文件核验 SHA-256 并独立重算覆盖率、`calibration_n`、RG 与门禁；验证缺家族/缺对比组/错配标签/篡改汇总或模型标签失败），全仓 CI 全绿。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q && /root/anaconda3/envs/agent-learning/bin/python scripts/verify_v15_public_eval.py --manifest examples/benchmarks/v15_public_corpus_manifest.json --expected-manifest-sha256-file examples/benchmarks/v15_public_corpus_manifest.json.sha256`
- 预期证据：公开三大家族基准独立校验通过，用可复现公开数据证明多轮推演与 Rogan-Gladen 去偏校准及 CI 门禁价值，全部 CI Job 绿灯。

---

## Phase 10（v2.0）— 架构破立瘦身、包边界重构与四大性能优化

> 前置门禁：须在 `v1.5` 收尾完成且本节与 `proposal.md §15` / `design.md §17` 经独立复审 **`APPROVE`** 后解锁编码。

### T-045 — 共享依赖先抽离、CI/Pages 迁移与 A 轨/旧评分器移除

- 状态：`done`
- 前置依赖：`T-044` + 独立复审批准 v2.0 规范
- 涉及文件：`src/agent_eval_workbench/{security,otel/ingest,attribution/_match}.py`, `src/agent_eval_workbench/{harness,adapters,replay}/`（删除）, `sandbox/{state_machine,user_simulator,fault_injector,corruption,usage_aggregation}.py`（删除）, `datasets/tau2*.py`（删除）, `evaluation/{milestone_dag,dag_events,trajectory_match,judge,evidence,pairwise}.py`（删除）, `{cli_run*,cli_replay,cli_calibrate,pytest_plugin}.py`（删除）, `analysis/replay_tool.py`（删除）, `mcp_server.py`, `.github/workflows/ci.yml`, `pyproject.toml`, `tests/test_ci_workflow.py`
- 实现动作：
  1. 确认已为 `v1.5` 收尾提交打上保留历史 Tag（`v1.5-full`）；
  2. **删除前先抽离保留路径依赖并迁移受影响测试/Skill**：迁出 `sanitize_embedded_json_fields`（至 `security.py`）、`field_of`、`arguments_match`（保留空必填参数语义）、Cassette 元数据比对器与完整 `cli_run_ingest.py`（含多轨迹导入 lines `57, 127` 至 `otel/ingest.py`）；内联 `tau2` 写工具名常数；清理各 `__init__.py` 急切导入与 `pyproject.toml` `pytest11` 插件注册；**同步盘点并迁移全部混合旧测试（`tests/test_cli_and_pytest_plugin.py`、`tests/test_smoke.py`、`tests/test_skill_contract.py`、`tests/test_attribution_regressions.py`、`tests/test_metrics_finops_regressions.py`）及双 `SKILL.md` 中的已删命令/工具引用**；保留 `schemas/trajectory.py` 历史 `adapter_type` 与 checkpoint 读取兼容；
  3. 同步迁移 `.github/workflows/ci.yml`（回归与 Pages job）及 `tests/test_ci_workflow.py` 至离线可复现 B 轨流水线（含真实失败对照组退出码 `1` 与 `examples/ci_baseline.eval.json` 兼容校验），归档/清理 `scripts/{prepare_datasets,run_track_a_frameworks}.py` 的 `tau2` 路径；
  4. 删除全部 A 轨模块与冗余旧全轨迹评分器；将 `mcp_server.py` 精简为纯只读 **8 工具**（移除 `run_counterfactual_replay` 与 `--allow-live`）；新增 `agenteval ingest`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：`src/` 净减 ≥ 14,000 行，clean-install 导入、`ingest`、`proxy` 嵌入 JSON 脱敏、`attribution`、`gate`、CI 工作流与 MCP 8 工具测试全绿。

### T-046 — 包边界重构（`cli/` + `utils/` + `storage/` 含 worker）、OTel `v0.1.0` 与标定告警

- 状态：`done`
- 前置依赖：`T-045`
- 涉及文件：`src/agent_eval_workbench/utils/`（新建）, `src/agent_eval_workbench/cli/`（新建）, `src/agent_eval_workbench/storage/`（含 `cassette*`、`anchor_sandbox.py` 与 `anchor_runner_worker.py`）, `src/agent_eval_workbench/otel/{attributes,importer,exporter}.py`, `src/agent_eval_workbench/analysis/baseline_registry.py`, `scripts/verify_v15_public_eval.py`, `AGENTS.md`, `tests/`
- 实现动作：
  1. 新建 `utils/` 统一原子写盘（保留 `0600` 与 `.prev` 中断恢复）、文件字节哈希 vs 规范对象哈希、`safe_resolve_under_root` 与 `redact_deep`；
  2. 将根目录 23 个 `cli_*.py` 业务逻辑下沉回域包并收拢为薄 `cli/` 子包（每命令 ≤ 250 行）；将 `cassette*`、`anchor_sandbox.py` 与 `anchor_runner_worker.py` 一并迁入 `storage/`（用相对 `__file__` 定位并通过 wheel 安装挖掘验证）；将默认 `pricing.v2.yaml` 迁入包资源 `_configs/`（`importlib.resources` 统一供 `evaluation`/`server/proxy.py`/`scripts/_phase4_common.py` 加载，旧 v1 测试模型改走 fixture/显式覆盖，并在仓外 wheel 环境以 fake 在线调用与带预算 `proxy` 对照验证）；迁移 `scripts/verify_v15_public_eval.py` 与 `baseline_registry.py` 导入路径；更新 `AGENTS.md`；
  3. 在 `otel/` 以 JSON 安全嵌套字典 `EvalBundle.execution_metadata["otel_span_metadata"] = {trace_id: {span_id: {...}}}` 实现 OTel GenAI `v0.1.0`（缺失时省略该键以保旧 `bundle_id` 不变，富化 Bundle 生成新 `bundle_id`，`otel/exporter.py` 接受 `span_metadata` 无损往返，绝不混入 `cache_read` 计价）；
  4. 在 `eval-dp` 与 `gate` 补齐 `small_calibration_n`（`n=59/60` 与既有 `n<10` 共存）及 `cross_model_transportability`（`gate` 无 `--calibration-labels` 时标 `unknown`）告警。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：根目录无散落 `cli_*.py`，wheel 挖掘、旧工件 `verify_v15_public_eval`、`1.3.0` 合并、盲评往返与 OTel 伴随往返测试全绿。

### T-047 — 真实 CLI 入口懒加载（`< 300 ms`）、`view` 实例缓存与 `SecretRedactor` 差分等价

- 状态：`done`
- 前置依赖：`T-046`
- 涉及文件：`src/agent_eval_workbench/cli/**`, `src/agent_eval_workbench/{analysis,evaluation,server}/__init__.py`, `src/agent_eval_workbench/server/app.py`, `src/agent_eval_workbench/security.py`, `tests/test_performance_v2.py`
- 实现动作：
  1. 在 `cli/` 与域包 `__init__.py` 全面落地 PEP 562 `__getattr__` 懒加载；在 `tests/test_performance_v2.py` 对真实已安装 console entry point（`agent_eval_workbench.cli:main`，对齐 `pyproject.toml:57–58`）做 5 次子进程重复测量（中位数 `< 300 ms`，`sys.modules` 不含 `fastapi`/`uvicorn`/`httpx`/`jsonschema`）；
  2. 为 `server/app.py` 常规查看引入实例隔离缓存（键含 root、redactor policy 与文件 `dev/ino/mtime_ns/ctime_ns/size`，验证同大小原子替换失效与盲评模式零扫描）；为大 Bundle `gate`/`view` 加解析/读盘计数单测（单次 `gate` 每文件读盘与解析 `<= 1` 次，`view` 缓存命中 `0` 次重读）；
  3. 优化 `SecretRedactor` 快速短路（仅在含环境变量派生的完整生效字面量集 `self._literals` 为空且无特征字符时短路），并做仅环境变量 8 字符字面量、结构化键与嵌套 JSON 快/慢路径差分等价测试。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_performance_v2.py tests/test_security.py tests/test_view_blind_ui.py -q`
- 预期证据：冷启动中位数 `< 300 ms`、缓存失效与盲评隔离、脱敏差分 100% 等价全绿。

### T-048 — `eval-dp --concurrency` 确定性并发、负样本漏检抽查与测试提速（`< 25 s`）

- 状态：`done`
- 前置依赖：`T-047`
- 涉及文件：`src/agent_eval_workbench/evaluation/decision_point_{continuation,rollout,judge}.py`, `src/agent_eval_workbench/datasets/decision_point_behavior_miner.py`, `src/agent_eval_workbench/cli/{eval_dp,mine}.py`, `tests/test_performance_v2.py`, `tests/`
- 实现动作：
  1. 在 `MiningBudgetLedger` 中保留 `reserve()` 非阻塞语义，新增 `reserve_or_wait(upper_bound, cancel_event)` 与 `reserve_group(member_bounds)`（返回唯一成员 token，同步迁移 mining/labeling/continuation/rollout/judge 调用方），使用 `Decimal(str(x))` 精确记账（**预算硬上限保持精确、绝不向上取整**，仅对预留额按 `Decimal("0.00000001")` 向上保守取整，结算与 CPS 保留精确未舍入累加），仅在 `active_reservations` 非空时等待并在 settle/release/cancel 全部 `notify_all()`；`--offline` 对顺序敏感/wildcard Cassette 自动串行或键控分发，验证乱序完成、重复请求、通配符与多轮历史下 `--concurrency 4` 与 `1` 全序列化字节与 `evaluation_sha256` 逐字节一致，并用延迟本地 fake 验证真实并发重叠、等额面板部分失败、有限时间排空、释放后 `reserved == 0` 精确归零与预算超限退出码 `1`；
  2. 为 `agenteval mine` 新增 `--audit-negatives <N>`（输出 `negative_sample_miss_rate` 与 `audited_negative_ungradable_count`，覆盖 `N=0` 哈希不变、无命中、`N>总体`、超预算与种子复现）；
  3. 优化剩余慢测试（复用只读 fixture、减少重复子进程启动），将全量 `pytest -q` 压至 `< 25 s`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：并发字节等价、预算排空、负样本抽查全绿，全量 `pytest -q < 25 s`。

### T-049 — `v2.0` 文档、双 Skill 同步与全仓 CI 终验

- 状态：`done`
- 前置依赖：`T-048`
- 涉及文件：`README.md`, `AGENTS.md`, `skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `src/agent_eval_workbench/_skills/{agenteval-run,agenteval-analyst}/SKILL.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 实现动作：
  1. 同步更新 `README.md`（顶部列 `v1.5-full -> v2.0` 演进碑）与双 `SKILL.md`（≤ 200 行且镜像一致，MCP 工具表更新为 8 工具，移除旧命令、补齐 `ingest` / `--concurrency` / `--audit-negatives`）；
  2. 全仓验证 `ruff`、`format`、`pytest -q`（`< 25 s`）、`vue-tsc` + `vite build`、wheel 安装与独立 Codex CR 终审 `APPROVE`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：全仓与 CI 全部绿灯，`v2.0` 验收勾选完成。

---

## Phase 11（v2.1）— 受门禁约束的外部 Agent 复盘补丁闭环

> 前置门禁：须在 `T-049`（`v2.0`）验收通过 **且** Codex 独立复审批准 `v2.1` 规格（`proposal.md §15`、`design.md §18`、`tasks.md Phase 11`、`acceptance.md §13`）后解锁编码。

### T-050 — 共享 `RetroPatch` 渲染/策略基础件、`eval-dp --system-appendix` 忠实隔离与 `retro verify` 受信签发

- 状态：`done`
- 前置依赖：`T-049` + 独立复审批准 v2.1 规范
- 涉及文件：`src/agent_eval_workbench/analysis/{retro_patch,retro_verify,baseline_registry}.py`, `src/agent_eval_workbench/evaluation/decision_point_{continuation,rollout,judge}.py`, `src/agent_eval_workbench/cli/{eval_dp,retro}.py`, `tests/test_retro_patch.py`
- 实现动作：
  1. 先行落地共享单目标 `RetroPatch` 解析器、确定性渲染器（明确 `add` 末尾/锚点后插入与 `replace`/`remove`/`consolidate` 唯一锚点规则，统一末尾 LF，拒收重复/缺失/重叠锚点与无变更空操作）、操作者策略加载（位于 proposer 不可写目录，绑定 `workspace_root_id`、权威 `registry_path`、`policy_sha256` 与硬排除受保护路径的精确目标白名单）、`--system-appendix`/`--out-evidence` 密钥/越界/受保护路径/别名校验（覆盖 `--out-evidence == target_path`）以及 SQLite `issued_evidence` + `patch_ledger` 表初始化；
  2. 为 `eval-dp` 新增 `--system-appendix <path>`：按轮仅注入被测续写请求（隔离 Tier-2 模拟器与 Judge），仅在 `role == "system"` 消息核查并唯一替换旧目标段（严禁改动 `user`/`tool` 引文，歧义退出码 `2`；验证两臂指定 `system` 外共同前缀一致、各臂模拟器/裁判输入与该臂自身观测历史一致且不含直接附录注入，覆盖同回答对照与回答/工具调用变更修复进入门禁），窗口裁剪优先保留完整附录（装不下退出码 `2`），未传时零漂移；
  3. 实现 `agenteval retro verify`：先原子捕获 `(committed_generation, prev_file_sha256)`，在严格全请求匹配 Cassette 模式（零 model-only 回退、零槽位复用）下运行配对基线/候选并封存每臂每轮实际续写用量与仅按 `evaluated_model` 锁定的单价，写入权威注册表 `issued_evidence` 签发锚点；实现晋升同条件配对门禁（双臂零通过拒收、续写口径 `ΔCPS = cand_cps - base_cps` 拒缺费/占位 `0.0` 且不受 `judge_model` 单价影响、配对覆盖率不退化、至少修复 1 例引用失败实例）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_retro_patch.py tests/test_decision_point_cli.py -q`
- 预期证据：模拟器隔离、无旧规则残留、防截断、全请求 Cassette 严格匹配、签发锚定与篡改/跨模型/覆盖率丢失/成本暴涨拦截全绿。

### T-051 — 同失败 Law 5 绑定、MCP 第 9 只读工具与 `retro apply` 目录 `fsync` 持久事务

- 状态：`done`
- 前置依赖：`T-050`
- 涉及文件：`src/agent_eval_workbench/analysis/{retro_patch,baseline_registry,evidence_tools}.py`, `src/agent_eval_workbench/attribution/taxonomy.py`, `src/agent_eval_workbench/schemas/results.py`, `src/agent_eval_workbench/mcp_server.py`, `src/agent_eval_workbench/cli/retro.py`, `tests/test_retro_patch.py`, `tests/test_mcp_server.py`, `tests/test_analysis_tools.py`
- 实现动作：
  1. 修复 `evidence_tools.py::verify_citations` 使空列表与缺 `quote` 返回 `all_valid=False` 并同步更新 `tests/test_analysis_tools.py:157–159`；在 `attribution/taxonomy.py` 定义确定性 `L1–L4` 与 `learning_signature_dim` 映射（`AttributionResult` 缺失时省略序列化保旧指纹不变）；
  2. 完善 `validate_retro_patch`：从 `AttributionResult.root_cause_candidates` 选定与引用失败步匹配的排序候选并核对 `agent_rx_category`（拒收跨 trace、同 trace 异步/异候选、多候选歧义、`inconclusive` 与 L3/L4/`knowledge`），强制单目标 `>= 90%` 触及维度严格净缩减（Law 3，LF 规范化计数）；在 `mcp_server.py` 挂载第 9 个只读工具 `validate_retro_patch`（保留 `_TOOL_ALLOWED_KEYS`，绝不写盘）；
  3. 实现 `agenteval retro preview|validate|apply`：从操作者策略读唯一权威注册表并持 `<registry>.lock` 排他锁，按序先解 `pending`（核对前驱后回滚 A、重 sync 父目录补完 B、第三哈希止步）再核末次 `committed` 头，重算 `evidence_sha256` 并强制 `issued_evidence` 签发记录、`policy_sha256`、传入补丁 `patch_sha256` 与确切暂存字节 `projected_file_sha256` 全字段相等（拒收 P 证据配 Q 补丁与策略吊销）、独立重算门禁 PASS、`target_generation`（`--allow-stale` 仅放宽代次并记 `stale_override=1`，新代次恒为 `current + 1`），`pending` journal → `0600` 备份 `fsync` → 临时文件 `fsync` → rename 前重验 `(dev,ino,size,sha256)` → `os.replace` → 目标目录 `fsync` → `committed`（测试覆盖 P 证据配 Q 补丁、平行库、复制库、`A→B→A`、各崩溃边界、staging 期外部篡改与并发 apply）。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_retro_patch.py tests/test_mcp_server.py tests/test_baseline_registry.py tests/test_analysis_tools.py -q`
- 预期证据：全部 Law 1–5 反例、同失败绑定与崩溃对账恢复单测全绿且校验失败零写盘。

### T-052 — 升级 `agenteval-analyst/SKILL.md`、1 例公开端到端对比实证与全仓终验

- 状态：`in_progress`（Mode B Skill、确定性公开失败族端到端实证、文档与全仓校验已落地；独立 Codex CR 终审待审批）
- 前置依赖：`T-051`
- 涉及文件：`skills/agenteval-analyst/SKILL.md`, `src/agent_eval_workbench/_skills/agenteval-analyst/SKILL.md`, `docs/EVALUATION_REPORT.md`, `README.md`, `docs/specs/agent-eval-workbench/{tasks,acceptance}.md`
- 实现动作：
  1. 在 `skills/agenteval-analyst/SKILL.md` 追加精炼“Mode B: Controlled Retrospective Patching”章节（覆盖 9 工具与 `retro preview|validate|verify|apply`），同步 `_skills/` 镜像（≤ 200 行）；
  2. 在 1 个公开失败族上跑通 1 份真实端到端“基线违例 → `RetroPatch` → `retro verify` 前后对比与 `ΔCPS` → 同条件门禁 PASS → `retro apply` 原子晋升”案例并归档至 `docs/EVALUATION_REPORT.md` 与 `README.md`；
  3. 全仓跑 `ruff`、`format`、`pytest -q`（`< 25 s`）、`test_skill_contract.py` 与独立 Codex CR 终审 `APPROVE`。
- 验收命令：`/root/anaconda3/envs/agent-learning/bin/python -m ruff check . && /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check . && /root/anaconda3/envs/agent-learning/bin/python -m pytest -q`
- 预期证据：双 Skill 格局不变、公开闭环实证可复现，全仓检查与 CI 全绿。
