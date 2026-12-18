# Tasks: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 执行规则

- 只执行依赖已满足且所属阶段已获批准的任务（**Phase 0 完成后暂停汇报并等待用户审批，批准后再推进 Phase 1~4**）。
- 每项任务完成必须附真实运行的验收命令与输出摘要证据，严禁将未运行的测试标为 `done`。
- 发现需求或设计冲突时立即暂停并回写上游 `proposal.md` / `design.md`。
- 状态只能使用：`pending / in_progress / blocked / done`。

---

## Phase 0 — 仓库初始化、SDD 规范落盘与最小可安装骨架（当前阶段）

### T-001 — 初始化 Git 仓库、安全 `.gitignore` 与本机工具链核验

- 状态：`done`
- 目标：初始化 `/home/work/agent-eval-workbench` 为独立 Git `main` 分支，建立防密钥泄露与缓存污染的 `.gitignore`，核验 Python 3.12 / Node.js v22.20.0 工具链。
- 前置依赖：`none`
- 涉及文件：`.gitignore`
- 实现步骤：
  1. 执行 `git init -b main /home/work/agent-eval-workbench`；
  2. 写入 `.gitignore`，严格排除 `.env`, `.env.*`, `*.key`, `*.pem`, `runs/`, `data/cache/`, `ui/node_modules/` 等；
  3. 核验 `/root/anaconda3/envs/agent-learning/bin/python`（Python 3.12.13）及 Node.js v22.20.0、npm 10.9.3、pnpm、git 2.56.0。
- 验收命令/步骤：
  ```bash
  git status --short
  git check-ignore -v .env runs/raw.json data/cache/tmp
  ```
- 预期证据：`.env`、`runs/`、`data/cache/` 全部被 `.gitignore` 命中忽略，不污染同级目录。
- 实际证据：`git init -b main` 已完成；Python 3.12.13（含 `pydantic 2.12.5`, `fastapi 0.136.1`, `pytest 9.0.3`, `ruff 0.15.13`）与 Node.js v22.20.0 核验通过；`.gitignore` 已创建。
- 阻塞/风险：`none`

### T-002 — 编写 SDD 四件套权威规范文档（`proposal`, `design`, `tasks`, `acceptance`）

- 状态：`done`
- 目标：严格遵循 `sdd-workflow` 与 `impeccable`（含 `product.md`）落盘完整规范，精确定义 `Trajectory IR` JSON Schema、Rogan-Gladen 校准与 `pass@k`/`pass^k` 数学公式、Milestone DAG 数据结构、CLI 子命令契约、OKLCH 高密度前端系统与验收清单。
- 前置依赖：`T-001`
- 涉及文件：
  - `docs/specs/agent-eval-workbench/proposal.md`
  - `docs/specs/agent-eval-workbench/design.md`
  - `docs/specs/agent-eval-workbench/tasks.md`
  - `docs/specs/agent-eval-workbench/acceptance.md`
- 实现步骤：
  1. 编写 `proposal.md` 固化背景痛点、8 大目标、非目标、安全红线与 BDD 成功标准；
  2. 编写 `design.md` 固化模块映射、JSON Schema、数学公式、CLI 契约与 OKLCH `seed-188` 反套路 UI 规范；
  3. 编写 `tasks.md` 与 `acceptance.md` 建立原子任务依赖图与确定性验收台账。
- 验收命令/步骤：
  ```bash
  ls -lh docs/specs/agent-eval-workbench/{proposal,design,tasks,acceptance}.md
  ```
- 预期证据：四份规范文档齐全、职责分离、公式与接口无歧义且互相引用一致。
- 实际证据：四份规范文档已在 `docs/specs/agent-eval-workbench/` 下落盘并交叉核对一致。
- 阻塞/风险：`none`

### T-003 — 搭建 `pyproject.toml` 最小可安装骨架、密钥脱敏守卫与 `ruff` / `pytest` 验证通道并提交首个干净 Commit

- 状态：`done`
- 目标：构建标准 `src/` 布局 `pyproject.toml`（注册 `agenteval` CLI 与 `pytest11` 插件入口），内置 `SecretRedactor` 安全底座与冒烟单测，跑通可编辑安装、`ruff check`、`ruff format --check`、`pytest` 并完成首个无任何敏感信息的干净 Git commit。
- 前置依赖：`T-001`, `T-002`
- 涉及文件：
  - `pyproject.toml`
  - `README.md`
  - `src/agent_eval_workbench/__init__.py`
  - `src/agent_eval_workbench/py.typed`
  - `src/agent_eval_workbench/security.py`
  - `src/agent_eval_workbench/cli.py`
  - `src/agent_eval_workbench/pytest_plugin.py`
  - `tests/test_smoke.py`
- 实现步骤：
  1. 编写 `pyproject.toml`（声明核心依赖、开发依赖、`agenteval = "agent_eval_workbench.cli:main"`、`pytest11` 插件入口以及严格的 `ruff` / `pytest` 配置）；
  2. 实现 `security.py`（`SecretRedactor` 环境变量与正则双层密钥脱敏及仓库安全断言）、最小 `cli.py`（`--version` 与 7 大子命令占位契约提示）与 `pytest_plugin.py`（`--agent-eval` 参数与 marker 注册）；
  3. 在 `agent-learning` Python 3.12 环境下执行 `pip install --no-build-isolation --no-deps -e .`，运行 `ruff`、`pytest` 与 `agenteval --version`；
  4. 核验 `git status` / `git diff` 零密钥、零缓存文件后创建首个原子 commit。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pip install --no-build-isolation --no-deps -e .
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check .
  /root/anaconda3/envs/agent-learning/bin/python -m ruff format --check .
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q
  /root/anaconda3/envs/agent-learning/bin/agenteval --version
  ```
- 预期证据：可编辑安装成功、`ruff` 0 errors、`pytest` 100% pass、`agenteval --version` 输出 `0.1.0`、首个 Git commit 干净创建。
- 实际证据：`Successfully installed agent-eval-workbench-0.1.0`；`ruff check`（`All checks passed!`）与 `ruff format --check`（5 files formatted）通过；`pytest` 自动加载 `plugins: agent-eval-workbench-0.1.0` 且 `6 passed in 0.12s`；`agenteval --version` 输出 `agenteval 0.1.0`。
- 阻塞/风险：`none`

---

## Phase 1 — 标准轨迹 IR、双公开集适配器、双层确定性沙箱与单步反事实重放

### T-004 — 实现 Canonical Trajectory IR Schema 与 OpenTelemetry GenAI JSONL 双向转换桥

- 状态：`pending`
- 目标：实现 Pydantic v2 `TrajectoryIR` 完整数据模型、JSON Schema 导出器，以及与 OTel GenAI Span JSONL / 标准 Messages JSONL 的无损双向转换与离线导入器。
- 前置依赖：`T-003`（且 Phase 0 获用户批准）
- 涉及文件：
  - `src/agent_eval_workbench/schemas/trajectory.py`
  - `src/agent_eval_workbench/otel/bridge.py`
  - `tests/test_trajectory_ir.py`
- 实现步骤：
  1. 实现 `TokenBreakdown`, `StepRecord`, `EnvStateSnapshotRef`, `StepErrorInfo`, `TrajectoryIR`, `EvalBundle` 并强制经过 `SecretRedactor` 序列化；
  2. 实现 `trajectory_to_otel_jsonl()`、`otel_jsonl_to_trajectory()` 与 `messages_to_trajectory()`；
  3. 编写往返一致性、四类 Token 映射与边界异常单测。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_trajectory_ir.py -q
  ```
- 预期证据：`IR -> OTel JSONL -> IR` 往返无损，外部原生 OTel JSONL 离线导入通过 Schema 校验。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-005 — 实现双层可复现沙箱、Hook 式确定性混沌故障注入器、Cassette 存储与 User Simulator 隔离账本

- 状态：`pending`
- 目标：实现内存事务状态机与每步快照存储、参考 `strands-agents/evals` `ChaosPlugin` 的 `BeforeToolCall` / `AfterToolCall` 生命周期钩子与 `HMAC-SHA256` 种子故障注入器（超时/503/脏返回/429 及恢复率度量）、内容寻址 `.eval.json`/SQLite Cassette 存储，以及 `temperature=0` 且 `simulator_cost` 物理分账的 User Simulator 与聚合网关客户端（默认省略 `reasoning_effort`）。
- 前置依赖：`T-004`
- 涉及文件：
  - `src/agent_eval_workbench/gateway/client.py`
  - `src/agent_eval_workbench/sandbox/state_machine.py`
  - `src/agent_eval_workbench/sandbox/fault_injector.py`
  - `src/agent_eval_workbench/sandbox/user_simulator.py`
  - `src/agent_eval_workbench/sandbox/cassette.py`
  - `tests/test_sandbox_core.py`
- 实现步骤：
  1. 实现 `GatewayLLMClient`（自动剥离 `reasoning_effort`、指数退避重试、`429/5xx` 归类为 `InfraGatewayError`）；
  2. 实现 `StatefulSandbox` + `SnapshotStore` 与基于 `BeforeToolCallEvent` / `AfterToolCallEvent` 钩子的 `DeterministicFaultInjector`（支持 `ChaosCase` 策略并统计 `fault_recovery_rate` 与 `honest_failure_disclosure`）；
  3. 实现 `DeterministicUserSimulator`（锁定 `temperature=0.0`，消耗严格记入 `token_ledgers.simulator` / `cost_ledgers.simulator_cost`）；
  4. 实现 `CassetteStore`（`.eval.json` 与 SQLite 双后端，SHA-256 内容校验）。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_sandbox_core.py -q
  ```
- 预期证据：同 seed 钩子故障注入 100% 复现且 `BeforeToolCall` 故障零脏写副作用、网关 payload 不含 `reasoning_effort`、`simulator_cost` 与 `agent_cost` 零交叉污染、Cassette 离线毫秒级读取通过。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-006 — 对接 `tau-bench` / `tau2-bench` 与 `Who&When` 双公开基准及幂等准备脚本

- 状态：`pending`
- 目标：实现 `sierra-research/tau-bench` & `tau2-bench`（`retail`, `airline`, `telecom` 三域有状态数据库、参考动作回放 `get_data_hash()` 终态哈希与行级 Diff）与 ICML `Who&When`（`ag2ai/Agents_Failure_Attribution` 的 `Algorithm-Generated` 126 条与 `Hand-Crafted` 58 条双子集）公开集加载器、幂等下载缓存脚本，以及免外网 CI 合法微缩公开 fixture 与假阳性校准诱饵集。
- 前置依赖：`T-005`
- 涉及文件：
  - `src/agent_eval_workbench/datasets/tau2.py`
  - `src/agent_eval_workbench/datasets/who_and_when.py`
  - `src/agent_eval_workbench/datasets/calibration_set.py`
  - `scripts/prepare_datasets.py`
  - `tests/fixtures/tau2_sample.json`
  - `tests/fixtures/who_and_when_sample.json`
  - `tests/test_datasets.py`
- 实现步骤：
  1. 实现 `Tau2DatasetLoader`、三域内存数据库工具执行器与 `get_data_hash()` 参考动作回放黄金哈希 + 表行级 `terminal_state_diff` 计算器；
  2. 实现 `WhoAndWhenLoader`，原生解析官方 `Algorithm-Generated` 与 `Hand-Crafted` 双子集的 `question_ID`, `mistake_agent` (`Who`), `mistake_step` (`When`), `mistake_reason` 并标准化为 `TrajectoryIR`；
  3. 构建含“嘴上说办妥但未写库/越权操作”诱饵样本的校准集加载器与幂等下载脚本 `scripts/prepare_datasets.py`。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_datasets.py -q
  ```
- 预期证据：离线 fixture 免外网跑通三域有状态读写与 `Who&When` 真值解析，下载脚本重复执行幂等。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-007 — 实现可插拔白盒 `AgentHarness` 控制面（Context / Memory / Tools / Runtime / `HarnessSpec`）

- 状态：`pending`
- 目标：实现声明式版本化 `HarnessSpec` YAML 清单、`ContextManager`（`raw_append` / `sliding_window` / `entity_anchored_compaction` + `ArtifactStore` 大输出落盘 + `PrefixStabilityGuard` KV Cache 前缀守卫）、`MemoryManager`（L1 工作黑板 / L2 只读策略库 / L3 程序性记忆 + `clean_room` 防跨 Trial 污染门控）、`ToolRegistry` 五段式中间件（Schema 校验 / 风险权限门禁 / 写幂等守卫 / Chaos 钩子 / 脱敏落盘 + 动态发现 + MCP 适配接口），以及 `HarnessRuntime`（`RuntimeHooks` 事件总线 / 多维熔断 / 全状态 `StepCheckpoint`）。
- 前置依赖：`T-005`, `T-006`
- 涉及文件：
  - `configs/harnesses/baseline_sliding.yaml`
  - `configs/harnesses/full_entity_compact.yaml`
  - `src/agent_eval_workbench/harness/spec.py`
  - `src/agent_eval_workbench/harness/context.py`
  - `src/agent_eval_workbench/harness/memory.py`
  - `src/agent_eval_workbench/harness/tools.py`
  - `src/agent_eval_workbench/harness/runtime.py`
  - `tests/test_harness_control_plane.py`
- 实现步骤：
  1. 实现 `HarnessSpec` YAML 加载与内容寻址 `harness_spec_sha256`，编写基线与增强两套标准清单；
  2. 实现 `ContextManager` 三策略、`PrefixStabilityGuard` 静态前缀冻结校验与 `ArtifactStore` + `read_artifact` 元工具；
  3. 实现三层 `MemoryManager` 与 `clean_room` 只读/重置硬门控（跨 Trial 写入抛 `MemoryContaminationError`）；
  4. 实现五段式 `ToolMiddlewarePipeline`、动态工具发现 `search_tools` 与可选 `MCPToolAdapter` 接口；
  5. 实现 `HarnessRuntime` 生命周期事件总线、四维熔断器及打包 `(EnvDB + Context + WorkingMemory + Artifacts + FaultCursor)` 的不可变 `StepCheckpoint`。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_harness_control_plane.py -q
  ```
- 预期证据：多轮交互中静态前缀 SHA-256 零漂移、超长工具输出自动落盘可回读、`clean_room` 彻底阻断跨 Trial 记忆写入、五段式工具中间件精确拦截越权/畸形/重复写操作、多维熔断器与全状态检查点恢复 100% 通过。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-007B — 实现四大 Active Agent 适配器与全状态单步反事实重放引擎（Counterfactual Replay）

- 状态：`pending`
- 目标：实现由 `HarnessRuntime` 驱动的 `ReferenceHarnessAgent`、Python Callable 适配器、LangGraph / OpenAI Agents 风格适配器、跨语言 `stdio / HTTP` 子进程协议适配器（受限子进程沙箱剥离环境变量密钥），以及支持从任意步骤 $k-1$ 恢复全状态 `StepCheckpoint` 切入重跑的 `CounterfactualReplayEngine`。
- 前置依赖：`T-007`
- 涉及文件：
  - `src/agent_eval_workbench/adapters/{base,reference,callable_adapter,langgraph_adapter,subprocess_adapter}.py`
  - `src/agent_eval_workbench/replay/engine.py`
  - `tests/test_adapters.py`
  - `tests/test_sandbox_and_replay.py`
- 实现步骤：
  1. 实现四类 Active 适配器（含真实启动外部 `stdio` NDJSON 子进程与本地 `HTTP` Agent 服务的集成测试，且子进程环境零密钥泄露）；
  2. 实现 `CounterfactualReplayEngine`：恢复原轨迹 `step_k - 1` 的全状态 `StepCheckpoint`（DB + Context + L1 Memory + Artifacts），支持 `--override-system-prompt`、`--inject-hint`、`--patch-memory` 与 `--override-context-policy` 重跑后续多轮并对比终态翻转（Failed $\to$ Solved）。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_adapters.py tests/test_sandbox_and_replay.py -q
  ```
- 预期证据：四种适配器全部跑通沙箱状态交互，Prompt 级与 Harness 级（记忆修补/上下文压缩切换）单步反事实重放均可精确复原前置状态并验证失败翻绿。
- 实际证据：待执行
- 阻塞/风险：`none`

---

## Phase 2 — Milestone DAG 评测器、三层校准裁判、稳定性/FinOps 核算与双阶段失败归因

### T-008 — 实现 Milestone Subgoal DAG 评测器（向下兼容 `langchain-ai/agentevals` 四模式）

- 状态：`pending`
- 目标：实现基于拓扑前置依赖的 `MilestoneDAGEvaluator`，内置 `MilestoneDAG.from_reference_trajectory()` 兼容并泛化 `langchain-ai/agentevals` 的 `strict / unordered / subset / superset` 与 `ToolArgsMatchMode`，兼容无依赖工具并行/换序调用与故障自愈重试，解耦输出 `progress_score` $\in [0, 1]$ 与 `efficiency_score` $\in (0, 1]$，并对 `guardrail_violation` 强制一票归零。
- 前置依赖：`T-007B`
- 涉及文件：
  - `src/agent_eval_workbench/evaluation/milestone_dag.py`
  - `tests/test_milestone_dag.py`
- 实现步骤：
  1. 实现 `MilestoneDAG` 无环拓扑校验、`ToolArgsMatchMode` 五种参数匹配器、三类节点谓词求值器、`from_reference_trajectory()` 四模式退化工厂与护栏违例短路器；
  2. 按 `design.md` §4.3 公式计算 `progress_score` 与剔除注入故障首次恢复步的 `efficiency_score`。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_milestone_dag.py -q
  ```
- 预期证据：换序调用得 `1.0`、`strict/unordered/subset/superset` 四模式退化行为 100% 吻合、半途断裂得精确权重部分分、冗余绕弯仅扣 `efficiency_score`、越权操作直接归 `0.0`。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-009 — 实现三层混合裁决器（含 `tau-bench` `get_data_hash` 硬门禁）与 Rogan-Gladen 统计去偏校准引擎

- 状态：`pending`
- 目标：实现基于 `tau-bench` 参考动作回放 `get_data_hash` 与表行级结构化 Diff 的 Layer 1 硬门禁、Layer 2 强制 `step_index` 证据锚定语义 Judge（无有效引用拒收）、Layer 3 Rogan-Gladen 去偏估计器与双样本分层 Bootstrap 95% CI。
- 前置依赖：`T-008`
- 涉及文件：
  - `src/agent_eval_workbench/evaluation/judge.py`
  - `src/agent_eval_workbench/evaluation/calibration.py`
  - `tests/test_judge_calibration.py`
- 实现步骤：
  1. 实现 `Layer1EnvDiffGate`（校验 `agent_data_hash == gt_data_hash` + 行级 Diff + `required_outputs`，100% 拦截口头声称办妥但未写库的诱饵假阳性）与 `Layer2EvidenceJudge`（校验 `step_index` 越界与原文锚点真实性）；
  2. 实现 `RoganGladenCalibrator`：输出 Raw Judge vs Hybrid Judge 混淆矩阵、Precision、$\widehat{TPR}$、$\widehat{FPR}$、Youden's $J$、去偏通过率 $\hat{\theta}_{\text{RG}}$ 及 $B=2000$ 双样本联合 Bootstrap 95% CI。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_judge_calibration.py -q
  ```
- 预期证据：诱饵假阳性拦截率 100%，无证据引用裁决 100% 拒收，蒙特卡洛合成实验验证 Rogan-Gladen 消除有偏裁判系统误差且 95% CI 覆盖真实通过率。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-010 — 实现 `tau-bench` 无偏 `pass^k` / `pass@k` 稳定性度量与 `sample-agent-cost-bench` 级 FinOps 成本核算器

- 状态：`pending`
- 目标：实现隔离 `infra_error` 的 `math.comb` 无偏 `pass@k`、`pass^k`（$k=1..N$ 衰减曲线）、Wilson Score + 分层 Bootstrap 95% CI，以及外置四类 Token 价格表、校准后 **`Cost-per-Success`（`Amortized Cost-per-Solved-Task`）**、`Cost-per-Run`、`Wasted Spend %`、P50/P95 延迟与 `model-compare` / `adapter-compare` 帕累托前沿计算器。
- 前置依赖：`T-009`
- 涉及文件：
  - `configs/pricing.v1.yaml`
  - `src/agent_eval_workbench/metrics/stability.py`
  - `src/agent_eval_workbench/metrics/finops.py`
  - `tests/test_metrics_and_finops.py`
- 实现步骤：
  1. 建立外置可版本化 `configs/pricing.v1.yaml`（精确覆盖 `input`, `cached_input`, `output`, `reasoning` 四类单价）；
  2. 实现 `stability.py`（验证 `math.comb` MVUE 相比朴素幂次 $(c/n)^k$ 的无偏性）与 `finops.py`（`Cost-per-Success`、延迟分位数与双对比模式帕累托前沿）。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_metrics_and_finops.py -q
  ```
- 预期证据：`pass@k` / `pass^k` 解析解与单调性测试、`infra_error` 剥离测试、`Cost-per-Success` 与帕累托前沿测试 100% 通过。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-011 — 实现融合 `AgentRx` 守卫约束与 `MAST` 3×14 分类学的双阶段归因器及 `Who&When` 双子集自评器

- 状态：`pending`
- 目标：实现 Stage 1 `AgentRx` 风格带激活守卫（Guard-Checked）的全局/动态前缀约束检查器（产出含自愈追踪的 `ValidationLog` $V$）+ `AgentRx`（9 类）$\leftrightarrow$ `MAST`（`1.1`~`3.3` 共 14 类）双向分类字典 + Stage 2 最早不可恢复 `First Faulty Step` 回溯定位器，并实现 `Who&When` 双子集（`Algorithm-Generated` & `Hand-Crafted`）`Who` / `Step@1` / `Step@3` / `Step±1` 及三基线对比评测模块。
- 前置依赖：`T-006`, `T-008`
- 涉及文件：
  - `src/agent_eval_workbench/attribution/taxonomy.py`
  - `src/agent_eval_workbench/attribution/invariants.py`
  - `src/agent_eval_workbench/attribution/locator.py`
  - `src/agent_eval_workbench/attribution/benchmark.py`
  - `tests/test_attribution.py`
- 实现步骤：
  1. 实现 `taxonomy.py`（`AgentRxCategory` 与 `MASTFailureCode` 双向标准映射）与 `GuardCheckedConstraintEngine`（全局约束 $C_G$ + 动态前缀约束 $C_{D_k}$ + 自愈步骤 `recovered_at_step` 过滤）；
  2. 实现 `Stage2RootCauseLocator`（区分已自愈小错、不可恢复根因步与终态症状，支持 `guard_checked_hybrid` 与 `all_at_once` / `step_by_step` / `binary_search` 策略）与 `WhoAndWhenEvaluator`。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_attribution.py -q
  ```
- 预期证据：守卫激活与自愈过滤单测、`AgentRx <-> MAST` 分类映射单测、根因 vs 终态症状分离单测全绿，`Who&When` 双子集离线 fixture 评测流水线跑通。
- 实际证据：待执行
- 阻塞/风险：`none`

---

## Phase 3 — Rich CLI、`pytest` 插件、Vue 3 零依赖单文件报告引擎与 CI 门禁

### T-012 — 构建 Vue 3 + TypeScript 单文件交互式报告前端（`ui/`）并预编译内嵌至 Python 包

- 状态：`pending`
- 目标：遵循 `impeccable` + `product.md` 规范（OKLCH `seed-188` 调色板、无幽灵卡片/渐变字/粗左边框、完整支持 `:focus-visible` 与 `prefers-reduced-motion`），实现包含四大核心交互视图与本地人工打标面板的 Vue 3 + TypeScript 前端，编译内嵌至 `src/agent_eval_workbench/_web_assets/`，实现终端用户免装 Node.js 直出单文件 `report.html`。
- 前置依赖：`T-009`, `T-010`, `T-011`
- 涉及文件：
  - `ui/package.json`, `ui/vite.config.ts`, `ui/tsconfig.json`, `ui/index.html`, `ui/src/**`
  - `src/agent_eval_workbench/_web_assets/report_template.html`
  - `src/agent_eval_workbench/bundle/exporter.py`
  - `tests/test_ui_bundle.py`
- 实现步骤：
  1. 初始化 `ui/`（Vue 3 + TypeScript + Vite 单文件内联打包配置，零外部字体/CDN 请求）；
  2. 实现四大核心交互视图（① 模型×任务矩阵、`pass^k` 衰减与成本帕累托图；② Judge 校准混淆矩阵与去偏对比面板；③ 失败归因分布与 `Who&When` 指标表；④ Step-by-Step 轨迹解剖器、Milestone DAG 拓扑、Token/耗时瀑布条与反事实重放分栏对比）及 `view` 模式下的人工打标抽屉；
  3. 编译生成内嵌静态模板并实现纯 Python `ReportBundler`，编写反 AI Slop 样式与离线完整性自动化单测。
- 验收命令/步骤：
  ```bash
  pnpm --dir ui run build
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_ui_bundle.py -q
  ```
- 预期证据：`ui` 类型检查与单文件构建 0 报错，Python 在无 Node 参与下导出的 `report.html` 零外部请求并通过全部样式与无障碍门禁断言。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-013 — 实现 `agenteval` 7 大 Rich CLI 子命令、FastAPI 本地校准服务与 `pytest --agent-eval` 插件

- 状态：`pending`
- 目标：完整实现 `agenteval {run,diff,replay,calibrate,bundle,view,gate}`、本地 `127.0.0.1` 校准打标后端及 `pytest --agent-eval` 原生门禁插件。
- 前置依赖：`T-007`, `T-012`
- 涉及文件：
  - `src/agent_eval_workbench/cli.py`
  - `src/agent_eval_workbench/server/app.py`
  - `src/agent_eval_workbench/pytest_plugin.py`
  - `tests/test_cli_and_pytest_plugin.py`
- 实现步骤：
  1. 实现 7 大 CLI 子命令的完整业务编排、Rich 终端格式化与退出码契约（`0/1/2/3`）；
  2. 实现 `server/app.py`（支持浏览轨迹、提交人工真值标注至 `annotations.jsonl` 并即时触发 `calibrate` 重算）；
  3. 完善 `pytest_plugin.py` 并编写端到端 CLI / FastAPI `TestClient` / `pytester` 插件测试。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_cli_and_pytest_plugin.py -q
  ```
- 预期证据：7 大子命令、人工覆写标注回流校准闭环及 `pytest --agent-eval` 断言门禁全部通过测试。
- 实际证据：待执行
- 阻塞/风险：`none`

### T-014 — 配置 GitHub Actions CI 回归门禁与 GitHub Pages 静态报告构建工作流

- 状态：`pending`
- 目标：配置真实可绿的 `.github/workflows/ci.yml`（`ruff` + `pytest` + `ui` 构建一致性校验 + 基于录制 Bundle 的 `agenteval gate --markdown >> $GITHUB_STEP_SUMMARY` 回归门禁演示 + GitHub Pages 静态报告发布作业）。
- 前置依赖：`T-013`
- 涉及文件：
  - `.github/workflows/ci.yml`
  - `examples/ci_baseline.eval.json`
  - `tests/test_ci_workflow.py`
- 实现步骤：
  1. 生成一套合法无敏感信息的确定性基准录制包 `examples/ci_baseline.eval.json`；
  2. 编写 `.github/workflows/ci.yml` 并在本地按相同命令顺序完整模拟执行验证。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check .
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q
  /root/anaconda3/envs/agent-learning/bin/agenteval gate examples/ci_baseline.eval.json --markdown
  ```
- 预期证据：本地完整模拟 CI 全步骤退出码 `0`，输出规范 GFM 门禁摘要表。
- 实际证据：待执行
- 阻塞/风险：`none`

---

## Phase 4 — 真实多模型网关实验、交互报告与高清截图、深度评测报告与开源级文档交付

### T-015 — 连接真实聚合网关执行多模型 `tau2-bench`（$N=5$）、同模型 Harness 消融与 `Who&When` / 校准集实测

- 状态：`pending`
- 目标：在不泄露任何 API Key 且默认省略 `reasoning_effort` 的前提下，连接 `/home/work/shop/ai-product-auditor/.env` 聚合网关，完成四组真实定量实证：① 2~3 个不同档位真实模型在 `tau2-bench`（`retail`, `airline`, `telecom`）上 $N=5$ 轮无缓存对比（`model-compare`）；② 锁死同一模型对比 `baseline_sliding.yaml` vs `full_entity_compact.yaml` 的 **`harness-ablation` 消融实验**（定量呈现 `pass^k`、`Cost-per-Success`、`prefix_cache_hit_rate` 与 `MAST 1.4` 失误率变化）；③ 校准集上 Raw Judge vs Hybrid Judge 精确率跃升与 Rogan-Gladen 去偏区间；④ ICML `Who&When` 双子集 `Who` / `Step@1` / `Step@3` 归因自评 + `tau2-bench` 失败样本全状态单步反事实翻绿验证。
- 前置依赖：`T-014`
- 涉及文件：
  - `scripts/prepare_datasets.py`
  - `scripts/run_phase4_benchmarks.py`
  - `examples/benchmarks/`（经 `SecretRedactor` 严格校验脱敏的公开评测汇总产物）
- 实现步骤：
  1. 执行 `scripts/prepare_datasets.py` 准备 `tau2-bench` 与 `Who&When` 公开数据集；
  2. 探测网关在线模型（绝不打印密钥），运行 2~3 个不同档位模型在 `tau2-bench` 三域 $N=5$ 轮评测 + 同模型 `Baseline Harness vs Full Harness` 消融实验；
  3. 在校准集实测 Raw Judge vs Hybrid Judge Precision / $\widehat{TPR}$ / $\widehat{FPR}$ 与 Rogan-Gladen 去偏区间，在 `Who&When` 双子集实测 `Who` / `Step@1` / `Step@3`，并对典型失败轨迹执行 `agenteval replay --from-step k`（含 Prompt 与 Memory/Context 干预）因果翻绿验证；
  4. 执行全产物密钥零泄露扫描。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m pytest tests/test_security.py -q
  ```
- 预期证据：产出真实多模型 $N=5$ `pass@k`/`pass^k` 衰减数据、FinOps 摊销成本、校准混淆矩阵、`Who&When` 定位准确率与反事实翻绿案例，零密钥残留。
- 实际证据：待执行
- 阻塞/风险：依赖外部聚合网关在线可用性与速率限制。

### T-016 — 生成可直挂 GitHub Pages 的 `report.html`、Playwright 真实高清截图与生产级文档体系

- 状态：`pending`
- 目标：基于 Phase 4 真实评测数据导出自包含交互式 `docs/report.html`，使用 Playwright 无头浏览器验证零报错并截取四大视图真实高清截图，编写高含金量去模板化的 `docs/EVALUATION_REPORT.md`、`docs/INTERVIEW_DEEP_DIVE.md` 与 `README.md`。
- 前置依赖：`T-015`
- 涉及文件：
  - `docs/report.html`
  - `docs/assets/*.png`
  - `docs/EVALUATION_REPORT.md`
  - `docs/INTERVIEW_DEEP_DIVE.md`
  - `README.md`
- 实现步骤：
  1. 执行 `agenteval bundle` 生成单文件 `docs/report.html`；
  2. 使用 Playwright Chromium 打开 `file:///home/work/agent-eval-workbench/docs/report.html`，断言控制台 0 error 并截取四大交互视图高清 PNG；
  3. 撰写基于真实实验数字的 `docs/EVALUATION_REPORT.md`、架构取舍与面试深挖文档 `docs/INTERVIEW_DEEP_DIVE.md` 及项目主 `README.md`；
  4. 运行全套 `ruff`、`pytest`、密钥扫描与 `acceptance.md` 终验归档并完成原子提交。
- 验收命令/步骤：
  ```bash
  /root/anaconda3/envs/agent-learning/bin/python -m ruff check .
  /root/anaconda3/envs/agent-learning/bin/python -m pytest -q
  ```
- 预期证据：全部测试与静态检查 100% 通过，`docs/report.html` 与真实高清截图可离线直览与直挂 GitHub Pages，全 Git 历史零敏感凭证。
- 实际证据：待执行
- 阻塞/风险：`none`

---

## 进度摘要

- 已完成：3（`T-001`, `T-002`, `T-003` — Phase 0 全部完成）
- 进行中：0
- 阻塞：0
- 待执行：14（`T-004` ~ `T-007`, `T-007B`, `T-008` ~ `T-016`，归属 Phase 1 ~ Phase 4）
- 下一步：等待用户审查批准更新后的双核 Harness + 评测工作台规范，获批后推进 Phase 1（`T-004` ~ `T-007B`）。
- 最后更新：2026-12-18
