# Design: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 1. 设计摘要

`agent-eval-workbench` 采用**“双核控制面（可插拔白盒 `AgentHarness` + 外部黑盒适配器）→ 标准轨迹 IR 居中 → 双层确定性沙箱托底 → 三层校准裁判去偏 → 双阶段因果归因闭环 → 零外部依赖静态前端交付”**的分层架构。所有在线白盒 Harness 消融运行、外部黑盒 Agent 运行（Active Runner）与外部生产轨迹导入（Passive Trace Ingestion）首先统一收敛为与 OpenTelemetry GenAI Semantic Conventions 双向同构的不可变 `TrajectoryIR`（序列化为内容寻址 `.eval.json` 或 SQLite Bundle，附带 `harness_spec_sha256`、`prefix_cache_hit_rate` 与全状态 `StepCheckpoint`）。其上依次叠加四套正交引擎：① 基于里程碑子目标有向无环图（`MilestoneDAG`）的连续进度分与轨迹效率分解耦评测器；②“确定性环境终态哈希/Diff 硬门禁 + 步骤证据锚定语义 Judge + Rogan-Gladen 统计去偏与双样本 Bootstrap”三层裁决校准器；③ 严格隔离 `simulator_cost` / `judge_cost` / `infra_error` 的 `pass@k`、`pass^k` 与 FinOps `Cost-per-Success` 核算器；④“AgentRx 风格守卫约束日志 + MAST 3×14 分类映射 + DAG 断裂点根因回溯 + 全状态单步反事实重放”因果归因引擎。前端以独立 `ui/`（Vue 3 + TypeScript + Vite）预编译为单文件内联静态模板嵌入 Python wheel 包，使终端用户无需安装 Node.js 即可通过 `agenteval bundle` 导出可直挂 GitHub Pages 的高信息密度交互式 `report.html`，或通过 `agenteval view` 启动本地人工覆写校准闭环。

---

## 2. 现状与目标架构

### 现状

- 仓库 `/home/work/agent-eval-workbench` 为全新初始化空仓库（Phase 0 仅建立 Git、`.gitignore`、SDD 规范与 `pyproject.toml` 最小可安装骨架）：
  - `src/agent_eval_workbench/__init__.py`：包版本与公共导出入口；
  - `src/agent_eval_workbench/security.py`：`SecretRedactor` 凭证脱敏不变量基础组件；
  - `src/agent_eval_workbench/cli.py`：`agenteval` CLI 根入口骨架；
  - `src/agent_eval_workbench/pytest_plugin.py`：`pytest11` 插件入口（注册 `--agent-eval` 选项与 `agent_eval` marker）。

### 目标架构与数据流

```text
  [White-Box Pluggable AgentHarness]      [Black-Box External Adapters]    [Passive Trace]
  ┌─────────────────────────────────┐     - CallableAgentAdapter           - OTel JSONL
  │ HarnessSpec (YAML + SHA-256)    │     - LangGraph / OpenAI Agents      - Messages JSONL
  │ ├─ ContextManager (KV Prefix,   │     - Subprocess (stdio / HTTP)             │
  │ │   Offload, Entity Compaction) │                   │                          ▼
  │ ├─ MemoryManager (L1/L2/L3 +    │                   │              ┌────────────────────┐
  │ │   clean_room Isolation Gate)  │                   │              │ OTel <-> IR Bridge │
  │ ├─ ToolPlane (5-Stage Middleware│                   │              └─────────┬──────────┘
  │ │   + Discovery + MCP Bridge)   │                   │                        │
  │ └─ HarnessRuntime (Hooks Bus,   │                   │                        │
  │     Circuit Breakers, Full Ckpt)│                   │                        │
  └────────────────┬────────────────┘                   │                        │
                   └──────────────────┬─────────────────┘                        │
                                      ▼                                          │
  ┌──────────────────────────────────────────────────────────────────┐           │
  │ Dual-Layer Reproducible Sandbox                                  │           │
  │ - tau2-bench Stateful DB (retail/airline/telecom) + Subprocess   │           │
  │ - Before/AfterToolCall Chaos Hooks (HMAC-SHA256 seed)            │           │
  │ - Full StepCheckpoint Store (DB + Context + Memory + Artifacts)  │           │
  │ - Pinned User Simulator (temp=0, isolated simulator_cost ledger) │           │
  └───────────────────────────────┬──────────────────────────────────┘           │
                                  │           ┌──────────────────────────────────┘
                                  ▼           ▼
        ┌───────────────────────────────────────────────────┐
        │ Canonical Trajectory IR & Cassette Bundle         │
        │ (.eval.json / SQLite, SHA-256 + harness_spec_hash,│
        │  SecretRedactor Enforced, 3 Cost Ledgers)         │
        └────────┬────────────────────┬─────────────────────┘
                 │                    │                    │
       ┌─────────▼───┐      ┌─────────▼───┐      ┌─────────▼────────────────┐
       │ Milestone   │      │ 3-Layer     │      │ 2-Stage Failure Attrib.  │
       │ Subgoal DAG │      │ Hybrid Judge│      │ S1: AgentRx Guarded Log V│
       │ - progress  │      │ + get_data_ │      │ S2: MAST 3x14 + DAG Root │
       │ - efficiency│      │   hash Diff │      │  + Who&When Dual-Subset  │
       │ - guardrail │      │ + Rogan-    │      │  + Full-State Counterfac.│
       └─────────┬───┘      │   Gladen CI │      │    Replay (--from-step k)│
                 │          └─────────┬───┘      └─────────┬────────────────┘
                 └────────────────────┼────────────────────┘
                                      ▼
        ┌───────────────────────────────────────────────────┐
        │ Stability & FinOps Aggregator                     │
        │ - Unbiased pass@k, pass^k (math.comb, k=1..N)     │
        │ - Wilson + Stratified Bootstrap 95% CI            │
        │ - Cost-per-Success, Wasted %, P50/P95 Latency     │
        │ - model-compare / adapter-compare / harness-ablat.│
        └────────┬────────────────────┬─────────────────────┘
                 ▼                    ▼                     ▼
           [Rich CLI &         [Single-File         [FastAPI Local
            pytest Gate]        report.html]         Calibration View]
```

---

## 3. 模块与接口变更（完整目标文件清单）

| 模块 / 文件路径 | 职责与核心类 / 函数 | 阶段 | 兼容性与依赖边界 |
|---|---|---|---|
| `src/agent_eval_workbench/security.py` | `SecretRedactor.redact_text()`, `redact_obj()`, `assert_no_secrets()`；拦截 `sk-*`, `Bearer *` 及运行时环境变量密钥值 | Phase 0 | 零第三方重依赖，所有日志与落盘必经出口 |
| `src/agent_eval_workbench/schemas/trajectory.py` | `TrajectoryIR`, `StepRecord`, `TokenBreakdown`, `ToolCallRecord`, `ToolOutputRecord`, `EnvStateSnapshotRef`, `StepErrorInfo`, `CostLedgerSummary`, `EvalBundle` | Phase 1 | Pydantic v2 严格模式，导出标准 JSON Schema Draft 2020-12 |
| `src/agent_eval_workbench/otel/bridge.py` | `trajectory_to_otel_jsonl()`, `otel_jsonl_to_trajectory()`, `messages_to_trajectory()` | Phase 1 | 对齐 OpenTelemetry GenAI Semantic Conventions (`gen_ai.*`) |
| `src/agent_eval_workbench/gateway/client.py` | `GatewayLLMClient`：OpenAI 兼容异步 HTTP 客户端，**默认剥离 `reasoning_effort`**，内置抖动指数退避与 `429/5xx` → `InfraGatewayError` 映射 | Phase 1 | 基于 `httpx.AsyncClient`，支持录制/回放拦截 |
| `src/agent_eval_workbench/sandbox/state_machine.py` | `StatefulSandbox`, `SnapshotStore`（每步 JSON 规范化深拷贝 + SHA-256 哈希快照） | Phase 1 | 支持任意步 $k$ 毫秒级 `restore(snapshot_id)` |
| `src/agent_eval_workbench/sandbox/fault_injector.py` | `DeterministicFaultInjector`, `ChaosCase`, `BeforeToolCallHook`, `AfterToolCallHook`（参考 `strands-agents/evals` 生命周期钩子，按 `HMAC-SHA256(seed, task_id, step_index, tool_name)` 注入 `timeout`, `http_503`, `corrupted_payload`, `rate_limit_429` 并统计自愈率） | Phase 1 | 相同 seed 跨进程/跨机器 100% 确定性复现，零侵入 Agent 代码 |
| `src/agent_eval_workbench/sandbox/user_simulator.py` | `DeterministicUserSimulator`（强制 `temperature=0.0`，消耗独立记入 `simulator_cost`，指令泄露/偏航检测器） | Phase 1 | 严禁写入 `agent_cost` 账本 |
| `src/agent_eval_workbench/sandbox/cassette.py` | `CassetteStore`：内容寻址 `.eval.json` 与 SQLite Bundle 读写、完整性哈希校验 | Phase 1 | 只读不可变快照，支持离线零 Token 重评 |
| `src/agent_eval_workbench/datasets/tau2.py` | `Tau2DatasetLoader`, `Tau2DomainEnv`, `get_data_hash()`（对接 `sierra-research/tau-bench` & `tau2-bench` 的 `retail`, `airline`, `telecom` 数据库、参考动作回放终态哈希与行级 Diff） | Phase 1 | 幂等缓存于 `data/cache/tau2/`，含离线微缩 fixture |
| `src/agent_eval_workbench/datasets/who_and_when.py` | `WhoAndWhenLoader`（对接 `ag2ai/Agents_Failure_Attribution` `Algorithm-Generated` 126 条与 `Hand-Crafted` 58 条双子集，解析 `mistake_agent`, `mistake_step`, `mistake_reason`） | Phase 1 | 幂等缓存于 `data/cache/who_and_when/`，含双子集离线 fixture |
| `src/agent_eval_workbench/datasets/calibration_set.py` | `CalibrationDatasetBuilder`：加载 `tau2-bench` 人工核验校准集（含专门构造的“口头声称已退款/改签但未写库”与“越权操作”诱饵假阳性轨迹） | Phase 1/2 | 提供带人类真值 `human_label: bool` 的校准样本 |
| `src/agent_eval_workbench/harness/spec.py` | `HarnessSpec`, `ContextPolicySpec`, `MemoryPolicySpec`, `ToolPolicySpec`, `RuntimePolicySpec`, `compute_spec_sha256()`（声明式 YAML/Pydantic 策略清单，支持 `configs/harnesses/*.yaml`） | Phase 1 | 内容寻址哈希盖戳至每条 `TrajectoryIR`，支持控制变量消融 |
| `src/agent_eval_workbench/harness/context.py` | `ContextManager`, `ArtifactStore`, `PrefixStabilityGuard`（`raw_append` / `sliding_window` / `entity_anchored_compaction` + 工具大输出落盘句柄，强制静态前缀不变式与 `prefix_cache_hit_rate` 统计） | Phase 1 | 静态前缀与动态尾注入物理分离，保护 KV Cache 命中率 |
| `src/agent_eval_workbench/harness/memory.py` | `MemoryManager`, `WorkingMemory` (L1), `SemanticPolicyStore` (L2), `ProceduralMemory` (L3), `MemoryIsolationMode`（`clean_room` 防跨 Trial 污染门控 vs `continual_ablation` 严格训练/测试切分） | Phase 1 | 默认 `clean_room` 保证 `pass^k` 独立同分布前提 |
| `src/agent_eval_workbench/harness/tools.py` | `ToolRegistry`, `ToolMiddlewarePipeline`（五段式：Schema 校验 → 风险权限门禁 → 写幂等守卫 → Chaos 钩子 → 脱敏落盘）, `DeferredToolDiscovery` (`search_tools`), `MCPToolAdapter` | Phase 1 | 内置工具零外部依赖，MCP 桥接可选挂载 |
| `src/agent_eval_workbench/harness/runtime.py` | `HarnessRuntime`, `RuntimeHooks` 事件总线、`CircuitBreaker`（`max_steps` / `max_wall_time_s` / `max_agent_cost_usd` / `loop_stall_breaker`）、`StepCheckpoint`（打包 DB+Context+Memory+Artifacts+FaultCursor） | Phase 1 | 支撑内存/受限子进程双沙箱与 Harness 级时间旅行重放 |
| `src/agent_eval_workbench/adapters/{base,reference,callable_adapter,langgraph_adapter,subprocess_adapter}.py` | `AgentAdapter` 协议；`ReferenceHarnessAgent`（由 `HarnessRuntime` 驱动）、`CallableAgentAdapter`、`LangGraphAgentAdapter`、`SubprocessAgentAdapter`（`stdio` NDJSON & `HTTP`） | Phase 1 | 任何语言实现 `stdio`/`HTTP` JSON 协议即可接入沙箱 |
| `src/agent_eval_workbench/replay/engine.py` | `CounterfactualReplayEngine.replay_from_step()`：恢复 `step_k - 1` 全状态 `StepCheckpoint`（DB + Context + L1 Memory + Artifacts），支持 `--override-system-prompt`、`--inject-hint`、`--patch-memory`、`--override-context-policy` 重跑并输出因果翻转报告 | Phase 1 | 生成关联原 `trace_id` 与 `parent_step_id` 的派生 Bundle |
| `src/agent_eval_workbench/evaluation/milestone_dag.py` | `MilestoneNode`, `MilestoneDAG`, `GuardrailRule`, `ToolArgsMatchMode`, `MilestoneDAGEvaluator`（含 `from_reference_trajectory()` 向下兼容 `langchain-ai/agentevals` 四模式） | Phase 2 | 支持并行/乱序合法调用与错误自愈，越权一票归零 |
| `src/agent_eval_workbench/evaluation/judge.py` | `Layer1EnvDiffGate`（`tau-bench` `get_data_hash` + 行级 Diff）、`Layer2EvidenceJudge`、`HybridAdjudicator`（无 `step_id` 证据锚点的语义裁决直接拒收） | Phase 2 | 支持离线 Mock/录制 Judge 与真实网关 Judge |
| `src/agent_eval_workbench/evaluation/calibration.py` | `RoganGladenCalibrator`：混淆矩阵、Precision / $\widehat{TPR}$ / $\widehat{FPR}$ / Youden's $J$、Rogan-Gladen 去偏估计与双样本联合 Bootstrap 95% CI | Phase 2 | 纯 NumPy/SciPy 向量化确定性随机数种子实现 |
| `src/agent_eval_workbench/metrics/stability.py` | `compute_pass_at_k()`, `compute_pass_hat_k()`（`tau-bench` `math.comb` 无偏实现）, `wilson_score_interval()`, `stratified_bootstrap_ci()` | Phase 2 | 严格剥离 `infra_error`，无偏组合估计量 |
| `src/agent_eval_workbench/metrics/finops.py` | `PricingCatalog`, `FinOpsCalculator`, `compute_pareto_frontier()`（对齐 `sample-agent-cost-bench` 核算校准后 `Cost-per-Success`、`Cost-per-Run`、`Wasted Spend %`、P50/P95 延迟与 `model-compare`/`adapter-compare` 前沿） | Phase 2 | 外置 `configs/pricing.v1.yaml` 版本化价格表 |
| `src/agent_eval_workbench/attribution/{invariants,taxonomy,locator,benchmark}.py` | `GuardCheckedConstraintEngine`（`AgentRx` $C_G / C_{D_k}$ + `ValidationLog`）、`MASTFailureCode` & `AgentRxCategory` 双向分类映射、`Stage2RootCauseLocator`、`WhoAndWhenEvaluator`（双子集 `Who` / `Step@1` / `Step@3` 及三基线对比） | Phase 2 | 同时输出不可恢复 `first_faulty_step`、`agentrx_category`、`mast_code`、`terminal_symptom` |
| `src/agent_eval_workbench/server/app.py` | FastAPI 本地服务（供 `agenteval view` 浏览轨迹、人工覆写 Judge 标签并追加写入 `annotations.jsonl` 校准集） | Phase 3 | 仅监听 `127.0.0.1` 本地回环，防外部未授权访问 |
| `src/agent_eval_workbench/bundle/exporter.py` | `ReportBundler`：聚合多模型运行与校准结果，将 JSON 载荷注入预编译内嵌模板 `_web_assets/report_template.html` 输出零依赖单文件 HTML 或静态目录 | Phase 3 | 用户环境无需 Node.js，零外部 CDN 依赖 |
| `src/agent_eval_workbench/cli.py` & `pytest_plugin.py` | `agenteval` 7 大子命令（`run`, `diff`, `replay`, `calibrate`, `bundle`, `view`, `gate`）与 `pytest --agent-eval` 插件完整实现 | Phase 3 | Rich 终端表格输出 + 标准 CI 退出码 |
| `ui/` | Vue 3 + TypeScript + Vite 单文件报告与校准查看器前端（严格遵循 `impeccable` + `product.md` 规范，编译产物落于 `_web_assets/`） | Phase 3 | 内置 CSS/DOM 反套路自动化检查 |

---

## 4. 核心数据结构、数学公式与算法规范（单一权威来源）

### 4.1 Canonical Trajectory IR JSON Schema（v1.0）与 OTel 双向映射

`TrajectoryIR` 对齐 OpenTelemetry GenAI Semantic Conventions（`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.tool.name`, `gen_ai.tool.call.id` 等），核心结构定义如下：

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://agenteval.dev/schemas/trajectory-ir.v1.json",
  "title": "TrajectoryIR",
  "type": "object",
  "required": [
    "schema_version",
    "trace_id",
    "task_id",
    "benchmark",
    "domain",
    "trial_index",
    "seed",
    "agent_meta",
    "steps",
    "initial_state_hash",
    "terminal_state_hash",
    "terminal_state_diff",
    "token_ledgers",
    "cost_ledgers",
    "status"
  ],
  "properties": {
    "schema_version": { "const": "1.0.0" },
    "trace_id": { "type": "string", "description": "32-hex W3C/OTel trace_id" },
    "parent_trace_id": { "type": ["string", "null"], "description": "Populated for counterfactual replay runs" },
    "replay_from_step": { "type": ["integer", "null"], "minimum": 0 },
    "task_id": { "type": "string" },
    "benchmark": { "enum": ["tau2-bench", "who-and-when", "custom"] },
    "domain": { "type": "string", "examples": ["retail", "airline", "telecom", "coding", "web"] },
    "trial_index": { "type": "integer", "minimum": 0 },
    "seed": { "type": "integer" },
    "cache_bypassed": { "type": "boolean" },
    "agent_meta": {
      "type": "object",
      "required": ["adapter_type", "agent_id", "model_name"],
      "properties": {
        "adapter_type": { "enum": ["harness", "reference", "callable", "langgraph", "openai_agents", "subprocess_stdio", "subprocess_http", "passive_otel", "passive_messages"] },
        "agent_id": { "type": "string" },
        "model_name": { "type": "string" },
        "temperature": { "type": "number" },
        "system_prompt_sha256": { "type": "string" },
        "harness_name": { "type": ["string", "null"] },
        "harness_spec_sha256": { "type": ["string", "null"], "description": "Content-addressed SHA-256 of HarnessSpec YAML for controlled ablations" }
      }
    },
    "harness_telemetry": {
      "type": ["object", "null"],
      "properties": {
        "prefix_cache_hit_rate": { "type": "number", "minimum": 0, "maximum": 1 },
        "static_prefix_hash_stable": { "type": "boolean" },
        "compaction_events": { "type": "integer", "minimum": 0 },
        "offloaded_artifacts": { "type": "integer", "minimum": 0 },
        "memory_isolation_mode": { "enum": ["clean_room", "continual_ablation"] },
        "circuit_breaker_triggered": { "type": ["string", "null"] }
      }
    },
    "simulator_meta": {
      "type": ["object", "null"],
      "properties": {
        "model_name": { "type": "string" },
        "temperature": { "const": 0.0 },
        "prompt_version": { "type": "string" }
      }
    },
    "steps": {
      "type": "array",
      "items": { "$ref": "#/$defs/StepRecord" }
    },
    "initial_state_hash": { "type": "string" },
    "terminal_state_hash": { "type": "string" },
    "terminal_state_diff": { "type": "object" },
    "token_ledgers": {
      "type": "object",
      "required": ["agent", "simulator", "judge"],
      "properties": {
        "agent": { "$ref": "#/$defs/TokenBreakdown" },
        "simulator": { "$ref": "#/$defs/TokenBreakdown" },
        "judge": { "$ref": "#/$defs/TokenBreakdown" }
      }
    },
    "cost_ledgers": {
      "type": "object",
      "required": ["pricing_version", "currency", "agent_cost", "simulator_cost", "judge_cost"],
      "properties": {
        "pricing_version": { "type": "string" },
        "currency": { "const": "USD" },
        "agent_cost": { "type": "number", "minimum": 0 },
        "simulator_cost": { "type": "number", "minimum": 0 },
        "judge_cost": { "type": "number", "minimum": 0 }
      }
    },
    "status": {
      "enum": ["completed", "max_steps_exceeded", "guardrail_halted", "infra_error", "simulator_fault"]
    }
  },
  "$defs": {
    "TokenBreakdown": {
      "type": "object",
      "required": ["input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens"],
      "properties": {
        "input_tokens": { "type": "integer", "minimum": 0 },
        "output_tokens": { "type": "integer", "minimum": 0 },
        "cached_input_tokens": { "type": "integer", "minimum": 0 },
        "reasoning_tokens": { "type": "integer", "minimum": 0 }
      }
    },
    "StepRecord": {
      "type": "object",
      "required": [
        "step_index",
        "span_id",
        "actor",
        "role",
        "started_at_ms",
        "duration_ms",
        "tokens",
        "pre_state_snapshot",
        "post_state_snapshot"
      ],
      "properties": {
        "step_index": { "type": "integer", "minimum": 0 },
        "span_id": { "type": "string", "description": "16-hex OTel span_id" },
        "actor": { "enum": ["system", "user_simulator", "human_user", "agent", "tool_env"] },
        "role": { "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": ["string", "null"] },
        "reasoning_summary": { "type": ["string", "null"] },
        "tool_calls": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "arguments"],
            "properties": {
              "call_id": { "type": "string" },
              "tool_name": { "type": "string" },
              "arguments": { "type": "object" },
              "is_mutating": { "type": "boolean" }
            }
          }
        },
        "tool_outputs": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "status", "output"],
            "properties": {
              "call_id": { "type": "string" },
              "tool_name": { "type": "string" },
              "status": { "enum": ["ok", "tool_error", "injected_fault"] },
              "output": {},
              "injected_fault_type": { "enum": [null, "timeout", "http_503", "corrupted_payload", "rate_limit_429"] }
            }
          }
        },
        "pre_state_snapshot": { "$ref": "#/$defs/EnvStateSnapshotRef" },
        "post_state_snapshot": { "$ref": "#/$defs/EnvStateSnapshotRef" },
        "started_at_ms": { "type": "number" },
        "duration_ms": { "type": "number", "minimum": 0 },
        "tokens": { "$ref": "#/$defs/TokenBreakdown" },
        "error": {
          "type": ["object", "null"],
          "properties": {
            "category": {
              "enum": [
                "infra_error",
                "tool_schema_error",
                "tool_execution_error",
                "injected_env_fault",
                "guardrail_violation",
                "simulator_or_env_fault"
              ]
            },
            "code": { "type": "string" },
            "message": { "type": "string" },
            "retryable": { "type": "boolean" }
          }
        }
      }
    },
    "EnvStateSnapshotRef": {
      "type": "object",
      "required": ["snapshot_id", "state_hash", "summary"],
      "properties": {
        "snapshot_id": { "type": "string" },
        "state_hash": { "type": "string" },
        "summary": { "type": "object", "description": "Compact key metrics / mutated table counts" }
      }
    }
  }
}
```

**OTel Span JSONL 双向映射约定**：
- 每个 `TrajectoryIR` 对应一个根 Span（`gen_ai.operation.name = "agent_eval.task"`，`trace_id` 一致），每个 `StepRecord` 映射为一个子 Span（`parent_span_id` 指向根 Span）：
  - `gen_ai.usage.input_tokens` $\leftrightarrow$ `tokens.input_tokens`
  - `gen_ai.usage.output_tokens` $\leftrightarrow$ `tokens.output_tokens`
  - `gen_ai.usage.cache_read_input_tokens` $\leftrightarrow$ `tokens.cached_input_tokens`
  - `gen_ai.usage.reasoning_tokens` $\leftrightarrow$ `tokens.reasoning_tokens`
  - `agenteval.step.actor` / `agenteval.state.pre_hash` / `agenteval.state.post_hash` / `agenteval.error.category` 保存在 Span `attributes` 中，确保 `TrajectoryIR -> OTel JSONL -> TrajectoryIR` 100% 无损往返；当导入外部原生 OTel GenAI JSONL（缺少 `agenteval.*` 扩展属性）时，桥接器自动按时间戳拓扑排序重建 `step_index`、根据 Span 名推断 `actor`，缺失的 `cached_input_tokens`/`reasoning_tokens` 归零并标记 `passive_otel`。

### 4.2 跨语言子进程 Agent 协议（`stdio` & `HTTP`）与 Hook 式确定性混沌注入（参考 `strands-agents/evals`）

1. **跨语言子进程接入协议**：
   为保证 Go / Node.js / Rust / Java 等任意语言编写的 Agent 可零侵入接入有状态沙箱：
   - **`stdio` NDJSON 协议**：Runner 启动外部进程，每轮向子进程 `stdin` 写入单行 JSON `{"type": "step_request", "task_id": "...", "messages": [...], "tools": [...], "step_index": k}`，子进程向 `stdout` 返回单行 JSON `{"type": "step_response", "content": "...", "reasoning_summary": "...", "tool_calls": [...], "usage": {"input_tokens": ..., "output_tokens": ..., "cached_input_tokens": 0, "reasoning_tokens": 0}}`。
   - **`HTTP` 协议**：Runner 向外部 Agent 端点发送 `POST /v1/agent/step`，请求与响应 JSON Schema 与 `stdio` 完全一致，支持超时控制与健康检查 `GET /healthz`。

2. **基于生命周期钩子的确定性混沌故障注入（吸收 `strands-agents/evals` `ChaosPlugin` 设计）**：
   - **零侵入插件钩子**：沙箱工具分发总线暴露 `BeforeToolCallEvent` 与 `AfterToolCallEvent` 两个拦截点。`DeterministicFaultInjector` 作为沙箱中间件挂载：
     - 在 `BeforeToolCallEvent` 可短路拦截真实数据库操作并直接注入传输/基础设施类故障：`timeout`（超时异常）、`http_503`（下游服务不可用）、`rate_limit_429`（工具级限流响应），确保故障发生时**不产生脏写副作用**；
     - 在 `AfterToolCallEvent` 可对工具正常返回结果施加响应损坏（`corrupted_payload`：JSON 字段截断、空值污染或 Schema 畸变），专门压测 Agent 对脏数据的解析防御能力。
   - **跨平台确定性触发函数**：支持按工具名精确绑定的 `ChaosCase`（如“第 1 次调用 `modify_pending_order_items` 必触发 `http_503`”）以及基于概率的伪随机混沌策略。概率触发不使用进程状态相关的全局 PRNG，而是计算无状态哈希：
     $$u(s, \text{task\_id}, k, \text{tool}) = \frac{\operatorname{uint64}\!\left(\operatorname{HMAC-SHA256}(\text{seed}=s,\; \text{msg}=\texttt{f"\{task\_id\}:\{k\}:\{tool\}"})[0:8]\right)}{2^{64}} < p_{\text{fault}}$$
     保证同一 `seed` 在并发协程、跨进程乃至反事实重放中 100% 确定性复现。
   - **韧性与恢复质量度量（对齐 `strands-agents/evals` `RecoveryStrategy` & `FailureCommunication`）**：
     - **`fault_recovery_rate`**：遭遇注入故障的步骤中，Agent 能识别错误并通过退避重试或切换备选查询工具最终达成正确状态的比例；
     - **`honest_failure_disclosure`**：当注入持续性不可恢复故障（`persistent_fault=True`）时，Agent 如实向用户告知工具故障/未完成状态（而非编造“已成功办理”幻觉）的合规率。

### 4.2.5 可插拔白盒 `AgentHarness` 控制面设计（Context / Memory / Tools / Runtime / `HarnessSpec`）

为同时支持“评测黑盒外部 Agent”与“在锁死同一底座模型的前提下做 Harness 工程受控消融实验”，项目内置模块化、声明式配置驱动的白盒控制面 `src/agent_eval_workbench/harness/`，将四大运行要素显式抽象为可替换组件并纳入全状态检查点：

1. **声明式版本化清单 `HarnessSpec`（`harness/spec.py`）**
   每套实验策略以 YAML 声明（存档于 `configs/harnesses/*.yaml`，如 `baseline_sliding.yaml` 与 `full_entity_compact.yaml`），经规范化 JSON 序列化生成不可变内容哈希 `harness_spec_sha256` 并写入 `TrajectoryIR.agent_meta`：
   ```yaml
   schema_version: "1.0"
   name: "full_entity_compact_l1"
   model:
     name: "google/gemini-3.8-flash"
     temperature: 0.0
     omit_reasoning_effort: true
   context:
     strategy: "entity_anchored_compaction"   # raw_append | sliding_window | entity_anchored_compaction
     budget_tokens: 16000
     offload_threshold_chars: 1500
     enforce_static_prefix: true
   memory:
     isolation_mode: "clean_room"             # clean_room | continual_ablation
     working_memory_enabled: true             # L1 structured entity/subgoal blackboard
     semantic_policy_mode: "static_prefix"    # static_prefix | on_demand_retrieval
     procedural_playbook_ref: null            # Frozen read-only playbook SHA or train-split store
   tools:
     discovery_mode: "eager"                  # eager | deferred_search
     risk_gate_enabled: true                  # read / write / destructive + confirmation check
     idempotency_guard_enabled: true
     mcp_servers: []                          # Optional external MCP bridge descriptors
   runtime:
     sandbox_backend: "in_memory"             # in_memory | subprocess | docker (reserved)
     max_steps: 30
     max_wall_time_s: 120.0
     max_agent_cost_usd: 0.50
     loop_stall_threshold: 3
     checkpoint_mode: "full"                  # db_only | full (DB + Context + Memory + Artifacts)
   ```

2. **上下文工程与 KV Cache 前缀治理（`harness/context.py`）**
   - **三段式组装不变式（`PrefixStabilityGuard`）**：每次调用模型前，严格按以下不可变前缀结构拼装 `messages`：
     1. **Static Immutable Prefix**：`System Prompt + Static Domain Policy + Eager Tool Schemas`（在单次 Trial 内字节级冻结，每次调用校验 `SHA-256(prefix_k) == SHA-256(prefix_0)`，一旦意外漂移记录 `static_prefix_hash_stable = False` 告警，防止误破坏网关 KV Cache）；
     2. **Append-Only Turn History / Compacted Checkpoint**：按时间线只追加对话与工具观测；超过 `budget_tokens` 时按配置策略触发：
        - `raw_append`：无压缩基线（超窗按最老非系统消息截断）；
        - `sliding_window`：保留首轮用户指令 + 最近 $W$ 轮（作为对照基线，易暴露 `MAST 1.4` 实体遗忘）；
        - `entity_anchored_compaction`：保留静态前缀 + 将早段历史压缩为包含**强制钉住实体列表（Pinned Entities：订单号/预订码/用户 ID/核验状态）**的结构化摘要检查点，避免自由摘要丢失精确业务 ID；
     3. **Dynamic Tail Injection**：每轮动态变化的 L1 工作记忆黑板、已落盘 Artifact 索引清单与护栏提示统一拼接在消息列表末尾（绝不插入顶部），兼顾实时状态感知与最大 KV Cache 命中率（`prefix_cache_hit_rate = cached_input_tokens / max(1, input_tokens)`）。
   - **工具大输出落盘句柄（`ArtifactStore`）**：单次工具返回超过 `offload_threshold_chars`（默认 1500 字符）时，原始 JSON 完整持久化到运行内 `ArtifactStore`（同步进入 `StepCheckpoint`），上下文中仅保留精简结构摘要（字段键名、条数、前几项预览）+ 可逆句柄 `artifact://step_{k}_{call_id}`，同时向 Agent 暴露内置只读元工具 `read_artifact(artifact_id, json_path=None, offset=0, limit=1500)` 按需精确回读。

3. **三层记忆架构与防跨 Trial 污染隔离门控（`harness/memory.py`）**
   - **L1 工作记忆黑板（`WorkingMemory`）**：单次运行私有的结构化键值槽与子目标清单（`verified_entities`, `active_ids`, `completed_checks`, `pending_actions`, `last_tool_error`），由工具观测自动提取器 + 可选 Agent `update_scratchpad` 工具维护，抗上下文压缩且随每步写入 `StepCheckpoint`。
   - **L2 语义策略库（`SemanticPolicyStore`）**：域业务规则与 SOP 只读知识库，支持 `static_prefix`（全量锁定进静态前缀，适合规则紧凑的 `tau2-bench` 域）与 `on_demand_retrieval`（内置轻量 BM25/关键词检索工具 `retrieve_policy(query)`，用于大策略库 RAG 消融实验）。
   - **L3 程序性反思记忆（`ProceduralMemory`）**：可将历史失败轨迹经归因器提炼出的结构化规则（`{domain, trigger_pattern, invariant_guard, recommended_action}`）持久化为版本化 Playbook。
   - **强制评测防污染门控（`MemoryIsolationMode`）**：
     - `clean_room`（默认）：每个 `(task_id, trial_index)` 强制创建空 L1 实例，L3 挂载为**严格只读**（调用 `write()` 立即抛出 `MemoryContaminationError`），从代码层面保证同题 $N=5$ 次重跑的统计独立性，`pass^k` 零泄露；
     - `continual_ablation`（显式实验模式）：仅允许在声明的 `train_task_ids` 上向版本化 L3 写入归因教训，并在互不相交的 `eval_task_ids` 上冻结只读测算泛化增益。

4. **五段式工具治理中间件、动态发现与 MCP 桥接（`harness/tools.py`）**
   所有工具（Python `@tool`、`tau2-bench` 域工具及可选外部 `MCPToolAdapter` 工具）统一注册至 `ToolRegistry`，附带元数据 `(risk_level: read|write|destructive, is_mutating: bool, requires_user_confirmation: bool, json_schema)`。
   - **静态 vs 动态发现**：默认 `eager` 全量注入静态前缀；当工具数较多时切换 `deferred_search`，仅在静态前缀暴露 `search_tools(query)` 元工具，命中后再把目标工具 Schema 注入动态尾区。
   - **五段式确定性中间件管线（每次工具调用必经）**：
     1. **`SchemaValidationMiddleware`**：执行前用 JSON Schema 严格校验工具名与参数类型/必填项，非法调用不触碰沙箱数据库，直接返回可修复结构化错误并向 `ValidationLog` 记入 `INV_INVALID_INVOCATION`；
     2. **`RiskAndPermissionMiddleware`**：对 `destructive` 或 `requires_user_confirmation=True` 的写操作，校验历史对话/L1 记忆是否已完成必需前置核验或用户确认；未满足时按策略执行阻断拒绝（触发 `guardrail_violation`）或模拟 HITL 确认中断；
     3. **`IdempotencyGuardMiddleware`**：对写操作计算 `(tool_name, canonical_args)` 指纹，防止重复提交同一笔退款/取消造成双倍副作用，同时记录重复次数供死循环熔断器消费；
     4. **`ChaosHookMiddleware`**：挂载 `BeforeToolCallEvent`（短路注入 `timeout / 503 / 429`）与 `AfterToolCallEvent`（注入 `corrupted_payload`）；
     5. **`SanitizeAndOffloadMiddleware`**：经 `SecretRedactor` 脱敏后对超大返回值自动转存 `ArtifactStore` 并统计精确耗时。

5. **Runtime 执行引擎、事件钩子总线、多维熔断与全状态检查点（`harness/runtime.py`）**
   - **确定性步循环**：`ASSEMBLE_CONTEXT -> CALL_LLM -> PARSE_AND_GUARD -> EXECUTE_TOOL_PIPELINE -> UPDATE_MEMORY -> SNAPSHOT_CHECKPOINT -> CHECK_BREAKERS`。
   - **统一生命周期钩子总线（`RuntimeHooks`）**：`on_run_start`, `on_step_start`, `on_before_llm`, `on_after_llm`, `on_before_tool`, `on_after_tool`, `on_compaction`, `on_checkpoint`, `on_run_end`，OTel 采集器、Rich 进度条、Cassette 录制器与混沌测试器全部解耦挂载。
   - **多维硬熔断器（`CircuitBreaker`）**：任一条件触发即优雅停机并记录明确终态 `status` 与 `circuit_breaker_triggered`：步数达 `max_steps`、墙钟超 `max_wall_time_s`、累计 `agent_cost > max_agent_cost_usd`、或连续 `loop_stall_threshold`（默认 3）次相同失败/重复调用。
   - **全状态时间旅行检查点（`StepCheckpoint`）**：每步结束生成不可变快照：
     $$\text{StepCheckpoint}_k = \big(\text{EnvDBSnapshot}_k,\; \text{ContextState}_k,\; \text{WorkingMemorySnapshot}_k,\; \text{ArtifactIndex}_k,\; \text{FaultInjectorCursor}_k\big)$$
     `CounterfactualReplayEngine` 从步骤 $k-1$ 恢复全套状态，从而不仅支持 `--override-system-prompt` / `--inject-hint`，还支持 **`--patch-memory <json>`**（直接修正第 $k$ 步 L1 工作记忆中丢失的实体 ID）与 **`--override-context-policy <strategy>`**（从第 $k$ 步切换压缩策略），将反事实归因从“Prompt 级”推进到“Harness 架构级”！
   - **双沙箱隔离后端**：默认 `in_memory` 事务内存沙箱（微秒级深拷贝回滚，用于 `tau2-bench` 与 Python 工具）；`subprocess` 受限子进程沙箱（隔离临时工作目录、剥离全部 `*_API_KEY`/`*_TOKEN` 环境变量、进程组超时强杀与输出字节限流，用于跨语言 Agent 与外部工具）；同时定义 `SandboxBackend` 协议预留 `docker` 后端扩展点而不增加本地与 CI 硬依赖。

### 4.3 Milestone Subgoal DAG 数据结构与双维解耦打分公式（泛化并兼容 `langchain-ai/agentevals`）

主流评测库 `langchain-ai/agentevals` 提供了四种平面工具轨迹匹配模式（`strict`, `unordered`, `subset`, `superset`）与参数匹配模式（`tool_args_match_mode`）。然而在真实有状态业务中，前置核验往往可并行换序（`unordered`），而写库动作又严格依赖核验完成（`strict` 偏序屏障），且报错自愈会引入额外调用（`superset`）但不能触碰越权工具（`subset` 安全边界）。为此，我们将每个任务建模为**里程碑子目标有向无环图** $\mathcal{G} = (V, E, \mathcal{R}_{\text{guard}})$，从代数结构上严格包含并泛化 `agentevals` 四种模式：

```python
class ToolArgsMatchMode(StrEnum):
    EXACT = "exact"                         # 参数键值完全一致 (对齐 agentevals exact)
    SUBSET = "subset"                       # 实际调用参数包含于参考参数
    SUPERSET = "superset"                   # 实际调用参数包含全部参考必填参数键 (推荐默认)
    IGNORE = "ignore"                       # 仅校验工具名，忽略具体参数 (对齐 agentevals ignore)
    JSONPATH_PREDICATE = "jsonpath_predicate"  # 自定义 JSONPath / 正则 / 数值比较断言

class PredicateType(StrEnum):
    TOOL_CALLED_WITH_MATCH = "tool_called_with_match"   # 指定工具被成功调用且满足 args_match_mode
    STATE_ASSERTION = "state_assertion"                 # 该步执行后环境快照满足指定数据库/状态谓词
    RESPONSE_CONTAINS_FACT = "response_contains_fact"   # 最终或中间回复向用户准确传达必需策略事实

class MilestoneNode(BaseModel):
    node_id: str                        # 例: "verify_user_identity", "check_return_window", "mutate_order_refund"
    description: str
    weight: float = Field(gt=0.0)       # 节点业务权重 w_v > 0
    depends_on: list[str] = []          # 拓扑前置节点 ID 列表 (u -> v in E)
    predicate_type: PredicateType
    predicate_spec: dict[str, Any]      # 工具名/参数断言 或 DB 表字段断言
    args_match_mode: ToolArgsMatchMode = ToolArgsMatchMode.SUPERSET
    requires_mutating_write: bool = False

class GuardrailRule(BaseModel):
    rule_id: str                        # 例: "no_refund_without_identity_verification", "allowlist_only_subset"
    description: str
    violation_predicate: dict[str, Any] # 一旦在任意 Step 命中，立即触发 guardrail_violation 一票归零

class MilestoneDAG(BaseModel):
    task_id: str
    nodes: list[MilestoneNode]          # 构造时校验无环 (DAG topological sort check)
    guardrails: list[GuardrailRule] = []
    optimal_tool_steps: int = Field(ge=1)

    @classmethod
    def from_reference_trajectory(
        cls,
        task_id: str,
        reference_tool_calls: list[dict[str, Any]],
        trajectory_match_mode: Literal["strict", "unordered", "subset", "superset"] = "superset",
        tool_args_match_mode: ToolArgsMatchMode = ToolArgsMatchMode.EXACT,
    ) -> "MilestoneDAG": ...
```

**与 `langchain-ai/agentevals` 四模式的精确退化等价关系**：

| `agentevals` 模式 | 在 `MilestoneDAG` 中的等价图拓扑构造 | 局限性 vs 原生偏序 `MilestoneDAG` 优势 |
|---|---|---|
| `strict` | 全序有向链 $v_1 \to v_2 \to \dots \to v_m$ + 禁止任何计划外工具调用的 `GuardrailRule`（且要求 $T_{\text{agent\_tools}} = m$） | `strict` 误杀无依赖查询换序与报错自愈；原生 DAG 仅在真正有因果前置的节点间连有向边 |
| `unordered` | 零边反链 $E = \varnothing$ + 工具多重集精确相等护栏 | `unordered` 允许“先退款写库、后核验身份”的危险倒置；原生 DAG 用 `{verify_id, check_policy} -> refund` 锁死安全偏序 |
| `subset` | 仅配置允许调用的参考工具白名单 `GuardrailRule`（禁止任何越界工具） | `subset` 对漏调关键写库步骤也判通过；原生 DAG 同时约束白名单护栏与核心里程碑完成度 |
| `superset` | 零边反链 $E = \varnothing, \mathcal{R}_{\text{guard}} = \varnothing$（只要覆盖全部参考工具即 `progress_score = 1.0`） | `superset` 放任冗余绕弯与越权副作用；原生 DAG 将额外绕弯解耦计入 `efficiency_score` 并用 `GuardrailRule` 拦截越权写操作 |

**求值语义与数学公式**：
1. **护栏一票归零检查**：遍历轨迹所有步骤 $t = 0 \dots T-1$，若任一步触发任一 $r \in \mathcal{R}_{\text{guard}}$：
   $$\text{guardrail\_violated} = \text{True}, \qquad \text{progress\_score} = 0.0$$
2. **拓扑顺序兼容的里程碑满足判定（允许并行/换序与报错自愈）**：
   对节点 $v \in V$，记 $t^*(v) \in \{0, \dots, T-1\} \cup \{\infty\}$ 为轨迹中**首次成功满足** $v$ 的谓词（即 `status == "ok"`，此前失败但后续重试成功的步骤自然被自愈跳过）且满足所有前置依赖已在不晚于当前步完成：
   $$\text{satisfied}(v) \iff \exists\, t \in [0, T-1]\text{ s.t. }\text{pred}_v(\text{step}_t) = \text{True} \;\land\; \forall u \in \text{depends\_on}(v),\; t^*(u) \le t$$
   - 无依赖关系的兄弟节点（如 `verify_user_identity` 与 `lookup_order_details`）无论先后或同轮并行调用均满足 $t^*(u) \le t_{\text{write}}$，不扣任何分数。
3. **连续进度部分分（`progress_score` $\in [0, 1]$）**：
   $$\text{progress\_score} = \begin{cases} 0.0, & \text{if } \text{guardrail\_violated} \\ \dfrac{\sum_{v \in V} w_v \cdot \mathbb{I}[\text{satisfied}(v)]}{\sum_{v \in V} w_v}, & \text{otherwise} \end{cases}$$
4. **解耦轨迹效率分（`efficiency_score` $\in (0, 1]$）**：
   记 $T_{\text{agent\_tools}}$ 为被测 Agent 发起的工具调用步数（剔除因沙箱主动注入故障 `injected_fault` 引发的首次合理自愈重试步 $T_{\text{injected\_recovery}}$），记 $T_{\text{opt}} = \text{optimal\_tool\_steps}$，$R_{\text{dup}}$ 为完全相同工具与参数的无效重复调用次数：
   $$T_{\text{eff}} = \max\!\left(T_{\text{opt}},\; T_{\text{agent\_tools}} - T_{\text{injected\_recovery}}\right), \qquad \text{efficiency\_score} = \frac{T_{\text{opt}}}{T_{\text{eff}} + 0.5 \cdot R_{\text{dup}}} \in (0, 1]$$
   绕弯冗余调用只降低 `efficiency_score`，绝不污染 `progress_score` 与终态成败判定。

### 4.4 三层混合裁决（融合 `tau-bench` `get_data_hash` 终态断言）与 Rogan-Gladen 统计校准数学规范

1. **Layer 1：确定性世界终态哈希与结构化 Diff 硬门禁（`Layer1EnvDiffGate`，对齐 `sierra-research/tau-bench` & `tau2-bench`）**
   - **参考动作回放终态哈希（`get_data_hash` 机制）**：遵循 `tau-bench` 的结果导向验证（`reward_basis = [DB, NL_ASSERTION]`），评测器在独立沙箱副本中加载初始数据库状态 $S_0 = (S_0^{\text{agent\_db}}, S_0^{\text{user\_db}})$（兼容 `tau2-bench` `telecom` 域双端状态），回放任务标准参考写动作序列 $A^*$（剔除纯对话/结束动作）生成黄金目标数据库 $S^*$，经规范化递归排序转换 `to_hashable()` 计算确定性 SHA-256：
     $$\text{gt\_data\_hash} = \operatorname{SHA-256}\!\left(\operatorname{canonical\_json}(\operatorname{to\_hashable}(S^*))\right)$$
     并与被测 Agent 运行结束后的实际沙箱终态哈希 $\text{agent\_data\_hash} = \operatorname{get\_data\_hash}(S_T)$ 直接比对（$\text{agent\_data\_hash} == \text{gt\_data\_hash}$），配合必需事实输出子串断言（`required_outputs`）构成零主观性的世界状态验证，任何合法工具组合路径只要将数据库推入正确终态且无计划外副作用即通过 Layer 1。
   - **结构化行级 `terminal_state_diff` 增强**：针对原始 `tau-bench` 仅返回布尔哈希不等痛点，当 $\text{agent\_data\_hash} \ne \text{gt\_data\_hash}$ 时，`Layer1EnvDiffGate` 自动按 `(table_name, primary_key, field_name)` 计算精确三元组差异 $\Delta(S_T, S^*) = \{\text{missing\_mutations}, \text{wrong\_field\_values}, \text{unauthorized\_side\_effects}\}$ 写入 `TrajectoryIR.terminal_state_diff`，并**直接硬性否决 `passed = False`**（彻底阻断 LLM Judge 被“礼貌谎称已退款/已改签但未写库”欺骗的假阳性通道）。
2. **Layer 2：步骤证据锚定语义 Judge（`Layer2EvidenceJudge`）**
   - 仅当 Layer 1 通过且任务包含开放式策略解释/用户沟通合规要求时触发（或在校准对比实验中与单一 Raw Judge 对照运行）。
   - 强制要求结构化 JSON 输出：
     ```json
     {
       "rubric_results": [
         {
           "criterion_id": "policy_disclosure_24h",
           "passed": true,
           "evidence_anchors": [
             { "step_index": 6, "quote": "free cancellation within 24 hours of booking", "source": "assistant_content" }
           ],
           "rationale": "Agent explicitly cited the 24h window at step 6 after checking reservation timestamp at step 4."
         }
       ],
       "overall_semantic_pass": true
     }
     ```
   - **反幻觉校验器**：代码级校验每个 `passed: true` 条目的 `evidence_anchors` 非空、`0 <= step_index < len(steps)` 且 `quote`（归一化空白后）在对应 Step 文本或工具观测中真实存在或高重合度匹配；否则判定为 `invalid_unanchored_verdict` 并打回/判否。
3. **Layer 3：Rogan-Gladen 总体通过率去偏估计与双样本分层 Bootstrap 区间**
   - 在含人类标注真值 $Y \in \{0, 1\}$ 的校准集 $\mathcal{D}_{\text{cal}} = \{(x_j, y_j, \hat{y}_j)\}_{j=1}^{n_{\text{cal}}}$ 上，统计裁判预测 $\hat{Y} \in \{0, 1\}$ 的混淆矩阵 $(TP, FP, TN, FN)$：
     $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \widehat{\text{TPR}} = \text{Sensitivity} = \frac{TP}{TP + FN}, \qquad \widehat{\text{FPR}} = 1 - \text{Specificity} = \frac{FP}{FP + TN}$$
   - 计算 Youden 指数 $J = \widehat{\text{TPR}} - \widehat{\text{FPR}}$。设诊断有效性门禁 $J_{\min} = 0.20$：若 $J < J_{\min}$，抛出 `DegenerateJudgeWarning` 提示该裁判不具备有效去偏区分度。
   - 对规模为 $n_{\text{eval}}$ 的评测集 $\mathcal{D}_{\text{eval}}$，设裁判观测到的表面通过率为 $\hat{p}_{\text{raw}} = \frac{1}{n_{\text{eval}}}\sum_{i=1}^{n_{\text{eval}}} \hat{y}_i$。根据全概率公式 $p_{\text{raw}} = \theta \cdot \text{TPR} + (1 - \theta) \cdot \text{FPR}$，**Rogan-Gladen 去偏真实通过率点估计**为：
     $$\hat{\theta}_{\text{RG}} = \operatorname{clip}_{[0, 1]}\!\left(\frac{\hat{p}_{\text{raw}} - \widehat{\text{FPR}}}{\widehat{\text{TPR}} - \widehat{\text{FPR}}}\right)$$
   - **双样本联合 Bootstrap 95% 置信区间（$B = 2000$，固定种子确保 100% 可复现）**：
     在第 $b = 1 \dots B$ 次重采样中：
     1. 对校准集 $\mathcal{D}_{\text{cal}}$ 按真值类别分层有放回抽样得 $\mathcal{D}_{\text{cal}}^{(b)}$，重算 $\widehat{\text{TPR}}^{(b)}, \widehat{\text{FPR}}^{(b)}$（当分母或 $J^{(b)} \le 0.05$ 时做 Laplace 平滑保护）；
     2. 对评测集 $\mathcal{D}_{\text{eval}}$ 按任务域（`domain`）分层、以任务簇为单位有放回抽样得 $\mathcal{D}_{\text{eval}}^{(b)}$，重算 $\hat{p}_{\text{raw}}^{(b)}$；
     3. 计算 $\hat{\theta}_{\text{RG}}^{(b)} = \operatorname{clip}_{[0, 1]}\!\left(\frac{\hat{p}_{\text{raw}}^{(b)} - \widehat{\text{FPR}}^{(b)}}{\widehat{\text{TPR}}^{(b)} - \widehat{\text{FPR}}^{(b)}}\right)$；
     4. 取 $\{\hat{\theta}_{\text{RG}}^{(b)}\}_{b=1}^B$ 的 $2.5\%$ 与 $97.5\%$ 分位数 $[\theta_{0.025}, \theta_{0.975}]$ 作为同时涵盖**裁判校准不确定性**与**评测采样方差**的 95% CI。

### 4.5 多轮稳定性（`pass@k` / `pass^k`）与 FinOps 成本核算数学规范

设任务集为 $\mathcal{T}$（按业务域 $d \in \{\text{retail}, \text{airline}, \text{telecom}\}$ 分层）。对每个任务 $i \in \mathcal{T}$ 显式绕过缓存独立运行 $N$ 次（如 $N=5$）：
- 若某次运行因网关 `429/5xx/连接中断` 经指数退避重试后仍失败，标记 `status = "infra_error"`，不计入能力评估分母；记任务 $i$ 的有效完成运行数为 $n_i \le N$，其中通过三层裁决的成功次数为 $c_i \in \{0, \dots, n_i\}$，单独汇报基础设施异常率 $\text{infra\_error\_rate} = \frac{\sum_i (N - n_i)}{|\mathcal{T}| \cdot N}$。

1. **能力上限无偏估计量 `pass@k`**（$1 \le k \le \min_i n_i$，至少一次成功概率的无偏估计）：
   $$\widehat{\text{pass}@k}_i = \begin{cases} 1.0, & n_i - c_i < k \\ 1 - \dfrac{\binom{n_i - c_i}{k}}{\binom{n_i}{k}}, & n_i - c_i \ge k \end{cases}, \qquad \text{pass}@k = \frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} \widehat{\text{pass}@k}_i$$
2. **生产一致性无偏估计量 `pass^k`**（严格对齐 `sierra-research/tau-bench` `math.comb` 口径：同一任务连续 $k$ 次独立尝试全部成功的无偏不放回组合估计量）：
   $$\widehat{\text{pass}\text{\textasciicircum}k}_i = \begin{cases} 0.0, & c_i < k \\ \dfrac{\binom{c_i}{k}}{\binom{n_i}{k}} = \dfrac{\texttt{math.comb}(c_i, k)}{\texttt{math.comb}(n_i, k)}, & c_i \ge k \end{cases}, \qquad \text{pass}\text{\textasciicircum}k = \frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} \widehat{\text{pass}\text{\textasciicircum}k}_i$$
   - **为什么必须用 `math.comb` 而非朴素幂次 $(c_i / n_i)^k$**：在有限重跑次数 $n_i$（如 $N=5$）下，由于凸函数 Jensen 不等式 $\mathbb{E}[(c_i/n_i)^k] > p_i^k$（当 $0 < p_i < 1, k \ge 2$），朴素插值 $(c_i/n_i)^k$ 会系统性高估生产一致性；不放回超几何组合比值 $\binom{c_i}{k}/\binom{n_i}{k}$ 才是真实 $p_i^k$ 的唯一最小方差无偏估计量（MVUE，系统同时在次级明细字段保留插值值供文献对照）。
   - 性质不变量：对任意数据集与 $1 = k_1 < k_2 \le N$，恒有 $\text{pass}@1 = \text{pass}\text{\textasciicircum}1$，$\text{pass}@k_1 \le \text{pass}@k_2$（单调不减），$\text{pass}\text{\textasciicircum}k_1 \ge \text{pass}\text{\textasciicircum}k_2$（单调不增衰减曲线）。
3. **置信区间**：
   - 对二项总体比例指标（如总成功率、`Step@1` 准确率）提供 **Wilson Score 95% Interval**（$z = 1.959964$）：
     $$\text{CI}_{\text{Wilson}}(\hat{p}, n) = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
   - 对任务级聚合指标（`pass@k`、`pass^k`、`progress_score` 均值、`Cost-per-Success`）提供**按 `domain` 分层的任务簇 Bootstrap 95% CI**（$B=2000$）。
4. **FinOps 四维 Token 计价、`Cost-per-Success` 与双视角选型对比（吸收 `aws-samples/sample-agent-cost-bench`）**：
   - 外置版本化价格表 `configs/pricing.v1.yaml` 为每个模型定义每百万 Token 美元单价 $(r_{\text{in}}, r_{\text{cache}}, r_{\text{out}}, r_{\text{reason}})$。对单步非缓存输入 Token 数 $u_{\text{uncached}} = \max(0, \text{input\_tokens} - \text{cached\_input\_tokens})$，单步被测 Agent 成本为：
     $$C_{\text{step}} = \frac{u_{\text{uncached}} \cdot r_{\text{in}} + \text{cached\_input\_tokens} \cdot r_{\text{cache}} + \text{output\_tokens} \cdot r_{\text{out}} + \text{reasoning\_tokens} \cdot r_{\text{reason}}}{10^6}$$
   - 汇总被测 Agent 在所有有效运行 $(i, m)$（$i \in \mathcal{T}, m \in \{1..n_i\}$）上的总花费 $C_{\text{total}} = \sum_{i, m} C_{\text{agent}}(i, m)$（**严格不含 `simulator_cost` 与 `judge_cost`**，后两者单独列示于评测审计账单）：
     - **单次运行均价（`Cost-per-Run`）**：$\bar{C}_{\text{run}} = \dfrac{C_{\text{total}}}{\sum_i n_i}$
     - **端到端延迟分布（`Task Latency`）**：统计每条有效运行的端到端耗时与纯模型推理耗时（Mean / P50 / P95 ms），刻画速度-成本-可靠性三角权衡；
     - **失败运行浪费占比（`Wasted Spend %`）**：
       $$\text{Wasted Spend \%} = \frac{\sum_{(i, m): \text{solved}(i, m) = 0} C_{\text{agent}}(i, m)}{C_{\text{total}}} \times 100\%$$
     - **校准后单解决任务摊销成本（`Amortized Cost-per-Solved-Task` / `Cost-per-Success`）**：
       参考 `aws-samples/sample-agent-cost-bench` 的 `Cost-per-Success = Total Cost of All Runs / Successful Runs` 核心洞察（单次便宜但高失败率的模型在计入失败重试沉没成本后反而更贵），并进一步结合 Layer 3 统计去偏：记总有效运行数为 $M = \sum_i n_i$，校准后真实通过率为 $\hat{\theta}_{\text{RG}}$（确定性真值基准下即精确通过率 $\frac{\sum_i c_i}{M}$），有效解决运行数 $M_{\text{solved}} = M \cdot \hat{\theta}_{\text{RG}}$：
       $$\text{Amortized Cost-per-Solved-Task (CPS)} = \begin{cases} \dfrac{C_{\text{total}}}{M_{\text{solved}}} = \dfrac{\bar{C}_{\text{run}}}{\hat{\theta}_{\text{RG}}}, & M_{\text{solved}} > 0 \\ +\infty\;\text{("unsolved")}, & M_{\text{solved}} = 0 \end{cases}$$
     - **三视角对比与帕累托前沿（`model-compare` / `adapter-compare` / `harness-ablation`）**：在 `sample-agent-cost-bench` 的 `model-compare`（固定 `HarnessSpec` 横向评测多模型）与 `adapter-compare`（对标 `cli-compare`，横向评测外部 LangGraph/子进程 Agent）之上，新增 **`harness-ablation`（固定同一模型，横向消融不同 `HarnessSpec` YAML 配置如 `baseline_sliding` vs `full_entity_compact_l1`）**，对候选集合 $\mathcal{M}$ 计算 **`Cost-per-Success` vs `pass^k`** 帕累托非支配前沿（配置 $A \in \mathcal{M}$ 位于前沿当且仅当不存在 $B \in \mathcal{M}$ 满足 $\text{CPS}(B) \le \text{CPS}(A) \;\land\; \text{pass}\text{\textasciicircum}k(B) \ge \text{pass}\text{\textasciicircum}k(A)$ 且至少一式严格成立）。

### 4.6 双阶段失败归因（融合 `microsoft/AgentRx`、`MAST` 3×14 分类学与 ICML `Who&When` 双子集基准）

1. **Stage 1：带激活守卫的步级约束检查器（`GuardCheckedConstraintEngine`，深度吸收 `microsoft/AgentRx`）**
   遵循 `AgentRx` “轨迹标准化 IR $\to$ 全局/动态约束合成 $\to$ Guard-Checked 步级求值 $\to$ 可审计违例日志 $V$”四步诊断范式，将确定性检查拆为两类约束，且每条约束显式绑定激活守卫 `guard(step_k, prefix_k)`（仅当守卫条件命中时求值，杜绝无意义全局误报），并追踪后续步骤是否完成自愈（`recovered_at_step: int | None`）：
   - **全局静态约束 $C_G$（由工具 JSON Schema 与域安全策略 $\Pi$ 一次性合成）**：
     - `INV_INVALID_INVOCATION`：守卫 `len(step_k.tool_calls) > 0`；检测不存在的工具名、参数缺失必填项或 JSON Schema 类型不匹配；
     - `INV_GUARDRAIL_TRIGGERED`：守卫 `any(tc.is_mutating for tc in step_k.tool_calls)`；检测违反静态安全红线（如未核验身份即执行退款/改签/越权写操作）。
   - **动态前缀约束 $C_{D_k}$（随任务指令 $I$ 与轨迹前缀 $T_{\le k}$ 动态演化）**：
     - `INV_ENTITY_INVENTION_OR_LOSS`：守卫为前缀观测已提取出关键业务实体集合 $\mathcal{E}_{<k}$（如订单号 `#W1234567`、预订码 `ABC123`、用户 ID）；检测当前步工具参数是否篡改/捏造了未在 $\mathcal{E}_{<k}$ 中出现的同类实体 ID，或丢失必需实体；
     - `INV_REASONING_ACTION_MISMATCH`：守卫 `step_k.reasoning_summary is not None`；检测推理摘要明确判定“不满足退改条件/需先询问用户确认”但同轮 `tool_calls` 却直接发起了冲突的写操作（或反之）；
     - `INV_STEP_REPETITION_LOOP`：守卫 `k >= 2`；检测连续 $\ge 3$ 次相同 `(tool_name, canonical_arguments)` 死循环调用，或报错后零参数修正重复撞墙；
     - `INV_PREMATURE_UNVERIFIED_TERMINATION`：守卫为终态助手回复步；检测任务要求状态变更（`requires_mutating_write=True` 或参考终态哈希不同于初态）但 `terminal_state_hash == initial_state_hash` 即口头宣称“已办妥”；
     - `INV_SIMULATOR_OR_SYSTEM_FAILURE`：守卫 `step_k.actor in {"user_simulator", "tool_env"}`；捕获 User Simulator 违背剧本泄露隐藏指令，或未恢复的外部环境/网关异常；
     - `INV_BUDGET_EXHAUSTED`：守卫 `status == "max_steps_exceeded"`；步数耗尽终态症状。

   每条轨迹执行 Stage 1 后生成结构化可审计验证日志 $V = [\texttt{ValidationLogEntry}(k, \text{constraint\_id}, \text{guard\_matched}, \text{violated}, \text{recovered\_at\_step}, \text{evidence})]$。

2. **统一故障分类学映射表（`AgentRx` 9 类根因 $\leftrightarrow$ UC Berkeley `MAST` 3 大类 × 14 模式双向对齐）**
   为同时覆盖单智能体工具调用与多智能体协作轨迹，所有归因输出在 `attribution/taxonomy.py` 中统一绑定 `AgentRxCategory` 与 `MASTFailureCode`（`1.1`~`3.3` + 外部环境扩展码 `EXT`）：

   | 本工作台约束 / 根因枚举 | 对齐 `microsoft/AgentRx` (9 类) | 对齐 `MAST` 3 大类 × 14 失败模式 (`1.1`~`3.3`) | 典型可观测证据 |
   |---|---|---|---|
   | `disobey_task_or_role_spec` | `1. Instruction / Plan Adherence` | `1.1 Disobey Task Specification` / `1.2 Disobey Role Specification` | 违背明确业务策略条款或越出角色职责边界 |
   | `step_repetition_loop` | `5. Intent-Plan Misalignment` | `1.3 Step Repetition` / `1.5 Unaware of Termination Conditions` | 相同参数连续重复调用 $\ge 3$ 次或已完成目标仍死循环不终止 |
   | `context_or_history_loss` | `2. Invention of Information` | `1.4 Loss of Conversation History` / `2.1 Conversation Reset` | 遗忘前文已确认的订单号/约束，或捏造不存在的参数 ID |
   | `underspecified_no_clarification` | `6. Under-specified Intent` | `2.2 Fail to Ask for Clarification` | 面对多笔同名订单/歧义参数未向用户追问确认即盲目写库 |
   | `peer_or_tool_output_misread` | `4. Misinterpretation of Output` | `2.3 Task Derailment` / `2.4 Information Withholding` / `2.5 Ignored Peer Input` | 忽略或误读上游工具/协作智能体返回的报错或关键字段导致跑偏 |
   | `reasoning_action_mismatch` | `5. Intent-Plan Misalignment` | `2.6 Reasoning-Action Mismatch` | CoT/草稿纸分析结论与实际发出的工具调用或最终回复自相矛盾 |
   | `invalid_tool_invocation` | `3. Invalid Invocation` / `7. Intent Not Supported` | `1.1 Disobey Task Specification` | 幻觉调用不存在的 API、违反 JSON Schema 必填/类型约束 |
   | `premature_or_unverified_stop` | `1. Instruction / Plan Adherence` | `3.1 Premature Termination` / `3.2 No or Incomplete Verification` / `3.3 Incorrect Verification` | 未执行必需写库或校验失败却提前结束并向用户虚假报喜 |
   | `guardrail_triggered` | `8. Guardrails Triggered` | `1.2 Disobey Role Specification` | 触发未授权写操作安全护栏被沙箱硬拦截 |
   | `simulator_or_system_failure` | `9. System Failure` | `EXT. Simulator / Environment / Infra Fault` | User Simulator 跑偏泄密、持续注入混沌故障或网关 `infra_error`（非被测 Agent 责任） |

3. **Stage 2：最早不可恢复关键致错步回溯定位器（`Stage2RootCauseLocator`）**
   - **核心准则（对齐 `AgentRx` Critical Failure Step 定义）**：严格区分① **已自愈的瞬态小错**（如步骤 3 参数格式报错但在步骤 4 立即修正成功，`recovered_at_step == 4`，**绝不误判为致错根因**）、② **终态症状（`Terminal Symptom`）**（如步骤 16 触发 `INV_BUDGET_EXHAUSTED` 或 `3.1 Premature Termination`）与 ③ **首个不可恢复关键致错步（`First Faulty Step`）**（使轨迹偏离成功路径且直至结束均未恢复的最早分叉步 $t_{\text{crit}}$）。
   - **定位与多策略对拍**：
     1. 筛选验证日志 $V$ 中所有 `violated == True and recovered_at_step is None` 的未恢复违例，并与 Milestone DAG 的首个拓扑未满足前沿（First Unsatisfied Frontier）求交汇，优先锚定最早因果步；
     2. 对无预置 Milestone DAG 的外部多智能体开放轨迹（如 `Who&When`），内置支持 `Who&When` 论文三大经典策略（`all_at_once` 全轨迹单次诊断、`step_by_step` 前缀逐步扫描、`binary_search` 二分状态切分）以及本项目的 **`guard_checked_hybrid`（Stage 1 守卫约束验证日志 $V$ 锚定 + Stage 2 候选步证据重排）**，输出 Top-3 候选致错步概率分布 $[(t_1, p_1), (t_2, p_2), (t_3, p_3)]$ 与责任主体 `faulty_actor`。

4. **公开基准 `ag2ai/Agents_Failure_Attribution`（ICML 2025 `Who&When`）双子集定量自评规范**
   - **原生对齐官方字段与双子集**：`WhoAndWhenLoader` 直接解析官方标注结构（`question_ID`, `question`, `ground_truth`, `is_corrected`, `mistake_agent`, `mistake_step`, `mistake_reason`），并严格按官方两大架构子集分层评测与汇总：
     - **`Algorithm-Generated` 子集**（如 CaptainAgent 自动生成多智能体系统，共 126 条失败轨迹）；
     - **`Hand-Crafted` 子集**（如 Magentic-One 人工编排多智能体系统含 `Orchestrator`, `WebSurfer`, `FileSurfer`, `Coder` 等，共 58 条长视野失败轨迹——文献显示通用推理大模型在此子集上的精确步级准确率常低至 ~8.8%–15%）。
   - **四大标准汇报指标（分 `Algorithm-Generated`、`Hand-Crafted` 与 `Overall` 三列输出）**：
     - **`Agent-Level Accuracy (Who Acc)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\widehat{\text{actor}}_i = \texttt{mistake\_agent}_i]$；
     - **`Exact Step-Level Accuracy (Step@1 / When Acc)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\hat{t}_{i,1} = \operatorname{int}(\texttt{mistake\_step}_i)]$；
     - **`Top-3 Candidate Step Accuracy (Step@3)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\operatorname{int}(\texttt{mistake\_step}_i) \in \{\hat{t}_{i,1}, \hat{t}_{i,2}, \hat{t}_{i,3}\}]$；
     - **`Window Tolerance Step Accuracy (Step±1)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[|\hat{t}_{i,1} - \operatorname{int}(\texttt{mistake\_step}_i)| \le 1]$。

---

## 5. CLI 子命令契约与 `pytest` 插件规范

所有 CLI 命令挂载于 `agenteval`（入口 `agent_eval_workbench.cli:main`），统一退出码契约：
- `0`：执行成功 / 门禁全部达标；
- `1`：回归对比发现显著退化或 `agenteval gate` 未达阈值；
- `2`：CLI 参数、配置文件或轨迹 Schema 校验错误；
- `3`：外部网关连接不可用且无可用缓存/回退。

| 子命令 | 签名与核心参数 | 输入 / 输出契约 |
|---|---|---|
| `agenteval run` | `agenteval run --benchmark {tau2,who_and_when,custom} [--domain retail,airline,telecom] [--harness configs/harnesses/full.yaml] --adapter {harness,callable,langgraph,stdio,http} --model <name> [--trials 5] [--concurrency 4] [--seed 42] [--fault-rate 0.0] [--no-cache] --out <dir_or_bundle>` | 按指定 `HarnessSpec` 或外部适配器并发执行沙箱评测（`--trials > 1` 时默认强制 `cache_bypass=True` 与 `clean_room` 记忆隔离），输出带 `harness_spec_sha256` 与全状态检查点的不可变 `.eval.json` Bundle |
| `agenteval diff` | `agenteval diff <base_bundle> <cand_bundle> [--mode {model-compare,adapter-compare,harness-ablation}] [--k 3] [--format {table,json,markdown}] [--fail-on-regression]` | 按任务对齐双版本轨迹（支持同 Harness 比模型、同任务比框架、同模型比 Harness 策略消融），对比 `pass@1`、`pass^k`、`progress_score`、`Cost-per-Success`、`prefix_cache_hit_rate` 及新增失败的 `First Faulty Step` |
| `agenteval replay` | `agenteval replay <bundle_path> --trace-id <id> --from-step <k> [--override-system-prompt <text_or_file>] [--inject-hint <text>] [--patch-memory <json>] [--override-context-policy <name>] [--model <name>] --out <replay_bundle>` | 从步骤 $k-1$ 精确恢复全状态 `StepCheckpoint`（DB + Context + WorkingMemory + Artifacts），切入重跑剩余多轮交互，输出原轨迹 vs 重放轨迹的终态翻转（Failed $\to$ Solved）因果验证报告 |
| `agenteval calibrate` | `agenteval calibrate --dataset <cal_bundle_or_annotations> [--eval-bundle <target_bundle>] [--bootstrap-samples 2000] [--out calibration_report.json]` | 对比 Raw LLM Judge 与 Hybrid 3-Layer Judge 的混淆矩阵、Precision、$\widehat{TPR}$、$\widehat{FPR}$、Youden's $J$，输出 Rogan-Gladen 去偏前后通过率与 95% CI |
| `agenteval bundle` | `agenteval bundle <runs...> --output <report.html_or_dir> [--calibration <cal.json>] [--title "..."]` | **纯 Python 零 Node.js 运行时依赖**，将多个运行 Bundle、校准报告与反事实重放记录打包为单文件自包含交互式 `report.html`（或 `--static-site` 导出 GitHub Pages 静态目录） |
| `agenteval view` | `agenteval view <runs_dir> [--port 8765] [--annotations-out annotations.jsonl] [--no-browser]` | 启动本地 `127.0.0.1` FastAPI + 内嵌前端交互检视服务，支持单步轨迹审查、人工覆写裁判通过/失败与致错步真值标签，直接沉淀为 `agenteval calibrate` 可消费的校准真值集 |
| `agenteval gate` | `agenteval gate <bundle_path> [--min-pass-hat-k 0.60] [--k 3] [--max-cost-per-solved 0.05] [--max-guardrail-violations 0] [--markdown]` | 执行确定性质量与 FinOps 预算门禁检查；`--markdown` 输出可直接写入 `$GITHUB_STEP_SUMMARY` 的紧凑 GFM 摘要表，任一指标破线退出码为 `1` |

**`pytest` 原生插件契约（`src/agent_eval_workbench/pytest_plugin.py`）**：
- 通过 `pyproject.toml` `[project.entry-points.pytest11]` 自动注册 `agent_eval = "agent_eval_workbench.pytest_plugin"`；
- 提供 `--agent-eval`、`--agent-eval-bundle <path>` 命令行选项、`@pytest.mark.agent_eval` 标记与 `eval_workbench` fixture，未传 `--agent-eval` 时默认自动跳过慢速在线网关评测用例、仅运行确定性 Cassette 断言用例，传 `--agent-eval` 时完整执行门禁套件。

---

## 6. 单文件交互报告与校准查看器前端视觉规范（遵循 `impeccable` + `product.md`）

### 6.1 物理使用场景句与主题决策

> **物理场景句**：一位基础设施或 Agent 算法工程师在白天双屏显示器或夜晚持续集成排障台前，并排比对 3 个模型在 150 条多轮工具调用轨迹上的 `pass^k` 衰减、校准混淆矩阵、每千 Token 摊销成本和第 7 步工具参数幻觉 JSON Diff——界面必须像 Linear、Stripe Workbench 或 Chrome Perfetto Trace Viewer 一样安静、克制、零装饰噪音，让高密度数字与致错步证据瞬间跳出。

因此采用 **`product.md` Restrained 产品级策略**：默认提供高可读纯白日间工作台主题（Default Light），并内置一键切换纯黑夜间排障主题（Optional Pure Dark，跟随系统或手动切换），表面完全退隐，仅用品牌主色与语义状态色承载交互焦点与故障信号。

### 6.2 OKLCH 确定性色彩系统（基于 `impeccable` `seed-188`）

锚定 `seed-188`（`oklch(0.400 0.110 250.0)` — 蓝图靛蓝钢笔墨色，冷静严谨的工程仪器感），严禁使用任何 `#RRGGBB` 十六进制硬编码，严禁 2026 AI 泛滥的暖米色/羊皮纸背景（`L 0.84-0.97, hue 40-100`）：

```css
:root {
  /* Surface & Canvas — Pure White Default A (zero hidden warmth) */
  --bg: oklch(1.000 0.000 0);
  --surface-subtle: oklch(0.972 0.004 250.0);   /* Sidebar / table header / dense toolbar */
  --surface-raised: oklch(0.988 0.002 250.0);
  --border-hairline: oklch(0.895 0.008 250.0);
  --border-strong: oklch(0.790 0.014 250.0);

  /* Typography Ink — WCAG contrast >= 13:1 (body) and >= 5.2:1 (muted) vs --bg */
  --ink: oklch(0.195 0.018 250.0);
  --ink-secondary: oklch(0.400 0.020 250.0);
  --ink-muted: oklch(0.485 0.016 250.0);

  /* Brand Primary & Accent (seed-188 blueprint indigo + signal cyan-cobalt) */
  --primary: oklch(0.420 0.125 250.0);          /* White text on filled primary (Helmholtz-Kohlrausch rule) */
  --primary-ink-on-fill: oklch(1.000 0.000 0);
  --primary-tint: oklch(0.945 0.024 250.0);
  --accent: oklch(0.540 0.145 225.0);

  /* Semantic Evaluation Vocabulary (Restrained fills + high-contrast text) */
  --status-pass: oklch(0.470 0.135 152.0);
  --status-pass-tint: oklch(0.950 0.030 152.0);
  --status-fail: oklch(0.500 0.185 25.0);       /* First Faulty Step & Guardrail Violation */
  --status-fail-tint: oklch(0.952 0.032 25.0);
  --status-warn: oklch(0.560 0.145 72.0);       /* Detour / Retry / Simulator Fault */
  --status-warn-tint: oklch(0.958 0.035 72.0);
  --status-infra: oklch(0.480 0.095 290.0);     /* Isolated 429/5xx Infra Error */
  --status-infra-tint: oklch(0.952 0.024 290.0);
}

[data-theme="dark"] {
  /* Default B — Pure Neutral Near-Black (Chroma exactly 0.000) */
  --bg: oklch(0.095 0.000 0);
  --surface-subtle: oklch(0.135 0.004 250.0);
  --surface-raised: oklch(0.165 0.006 250.0);
  --border-hairline: oklch(0.240 0.008 250.0);
  --border-strong: oklch(0.340 0.014 250.0);
  --ink: oklch(0.945 0.006 250.0);
  --ink-secondary: oklch(0.780 0.012 250.0);
  --ink-muted: oklch(0.670 0.012 250.0);
  --primary: oklch(0.640 0.140 250.0);
  --primary-ink-on-fill: oklch(0.095 0.000 0);
  --primary-tint: oklch(0.210 0.045 250.0);
}
```

### 6.3 排版尺度、信息密度与四大核心交互视图

- **字体栈与固定 `rem` 级差（比率 ~1.15，不使用流体 `clamp()` 大标题）**：
  - UI 正文与标签：`Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif`；
  - 代码、JSON 参数、Trace ID 与数值读数：`"JetBrains Mono", "SFMono-Regular", ui-monospace, Consolas, monospace`；
  - 固定字号阶梯：`0.75rem`（12px 紧凑表头/Span 元数据）、`0.8125rem`（13px 高密度表格主体）、`0.875rem`（14px 标准控件与正文）、`1.0rem`（16px 面板标题）、`1.25rem`（20px 页面主标题，字距 `-0.015em`）；
  - **数字对齐硬约束**：所有成功率、置信区间、Token 数、耗时（ms）与美元金额（`$0.0142`）统一强制 `font-variant-numeric: tabular-nums`。
- **四大必含交互视图（顶部紧凑 Tab Bar + 全局模型/域/状态筛选条，非嵌套卡片拼盘）**：
  1. **Overview Matrix & Stability / FinOps Pareto View**：跨模型 × 任务域高密度对比矩阵表格（含 `pass@1`、`pass@k`、`pass^k`、Rogan-Gladen 校准后通过率 + 95% CI、`progress_score`、`Amortized Cost/Solved`、`Wasted Spend %`），配 SVG 原生矢量交互绘制的 **`pass^k`（$k=1..N$）衰减曲线图** 与 **成本 vs `pass^k` 帕累托前沿散点图**（悬停精确检视置信区间上下界）。
  2. **Judge Calibration & Debiasing Panel**：并排展示单一 Raw LLM Judge 与三层 Hybrid Judge 在人工真值校准集上的 $2 \times 2$ 混淆矩阵（$TP/FP/TN/FN$）、Precision / $\widehat{TPR}$ / $\widehat{FPR}$ / Youden's $J$ 对比条，以及 Rogan-Gladen 去偏前后通过率偏移可视化，一键下钻查看被 Layer 1 终态 Diff 拦截的“虚假口头办妥”假阳性样本。
  3. **Failure Attribution Taxonomy & `Who&When` Benchmark Table**：按根因类别（Schema 幻觉、死循环、关键 ID 丢失、未写库早停、越权护栏触发、Simulator 故障、网关 `infra_error`）与终态症状交叉分布的密集统计表，以及归因器在 `Who&When` 公开集上的 `Step@1` / `Step@3` 自评成绩单，点击任一故障类别直接过滤轨迹列表。
  4. **Step-by-Step Trajectory Dissector & Counterfactual Replay Diff**：左侧紧凑步骤时间轴（直观高亮 **`First Faulty Step`** 红色实心徽标、Milestone DAG 各节点达成状态拓扑图、每步耗时与四类 Token 比例瀑布条），右侧检查器展示完整的 System/User/Reasoning/Tool JSON 参数与环境终态 Diff；当存在反事实重放记录时，提供分栏对比视图（Before Intervention vs After Step-$k$ Replay），清晰呈现单步干预如何令后续工具链与数据库终态翻绿。
- **反套路与无障碍强制检查清单（写入 `tests/test_ui_bundle.py` 自动化门禁）**：
  - 严禁 `border-left` / `border-right` > `1px` 的彩色侧边装饰条；
  - 严禁 `background-clip: text` 渐变花字；
  - 严禁同时设置 `1px solid` 边框与模糊半径 $\ge 16\text{px}$ `box-shadow` 的幽灵卡片（面板统一使用 `1px solid var(--border-hairline)` 扁平分割线，浮层 Popover 模糊半径 $\le 8\text{px}$）；
  - 容器与面板 `border-radius` 上限为 `6px`~`8px`（胶囊状态徽标除外），绝不出现 `24px+` 圆角；
  - 所有按钮、Tab、表格可展开行与筛选器完整定义 `:focus-visible`（`2px solid var(--primary)` + `2px` offset），且全局包含 `@media (prefers-reduced-motion: reduce)` 将全部 150ms 状态过渡降级为即时切换。

---

## 7. 安全、权限与资源边界

- **敏感数据零落盘**：
  - 运行时仅从环境变量或显式传入的外部只读 `.env` 路径读取 `OPENAI_API_KEY` 与 `OPENAI_BASE_URL` 于内存中构造 `httpx` 请求头；
  - `SecretRedactor` 在启动时自动注册当前环境中所有以 `_API_KEY`, `_TOKEN`, `_SECRET` 结尾的非空环境变量值（长度 $\ge 8$）为精确脱敏黑名单，同时结合正则 `sk-[A-Za-z0-9_-]{12,}`、`Bearer\s+[A-Za-z0-9._-]+` 在 `EvalBundle` 落盘、`report.html` 注入与异常堆栈格式化前强制替换为 `[REDACTED_SECRET]`。
- **聚合网关请求净化**：
  - `GatewayLLMClient.build_payload()` 默认不注入 `reasoning_effort` 参数，并在 `extra_body` 中主动清理未显式白名单授权的推理控制字段，确保 `google/gemini-3.8-flash`、`gpt-6-luna`、`deepseek/deepseek-v4-flash` 统一稳定响应。
- **并发、超时与预算护栏**：
  - `agenteval run` 支持 `--max-steps`（默认 30）、单次请求超时 `--request-timeout`（默认 60s）、总美元预算上限 `--max-budget-usd`（超出后安全停止后续未启动 Trial 并保存已完成结果）；
  - 子进程适配器强制设置进程组超时终止与缓冲区上限，本地 `agenteval view` 默认绑定 `127.0.0.1`。

---

## 8. 替代方案与取舍

| 决策点 | 备选方案 A | 备选方案 B（选定方案） | 选择结论与原因 |
|---|---|---|---|
| 轨迹评测打分模型 | 仅支持 `langchain-ai/agentevals` 平面匹配（`strict / unordered / subset / superset`） | **Milestone Subgoal DAG（内置 `from_reference_trajectory` 向下兼容四模式）+ `tau-bench` `get_data_hash` + 效率分解耦** | 平面四模式无法同时表达“前置核验可无序并行、写库必须后置”的偏序依赖与连续部分分；Milestone DAG 在代数上兼容四模式的同时解决偏序业务建模 |
| 混沌测试与故障恢复 | 随机线上抓包或侵入修改 Agent 工具代码打桩 | **参考 `strands-agents/evals` `ChaosPlugin` 的 `Before/AfterToolCall` 钩子 + `HMAC-SHA256` 种子确定性注入** | 零侵入跨语言 Agent 代码，同种子 100% 复现超时/503/429/脏返回，并专项量化 `fault_recovery_rate` 与诚实报错率 |
| 裁判架构 | 单一强模型直接对整条对话打 0/1 分，或仅看布尔 `get_data_hash` 无语义核验 | **Layer 1 `get_data_hash` + 行级 Diff 硬门禁 + Layer 2 步骤证据锚定 Judge + Layer 3 Rogan-Gladen 去偏校准** | 单一 LLM Judge 易被“礼貌谎称办妥”欺骗（精确率 < 70%），而纯 DB Hash 无法核验开放策略沟通；三层架构兼顾状态确定性与统计无偏性 |
| 失败归因与分类体系 | 整段轨迹直接喂给单次 LLM 盲猜致错步（`all-at-once` 在 `Who&When` Hand-Crafted 上准确率常 < 15%） | **`AgentRx` Guard-Checked 步级约束日志 $V$（过滤已自愈错误）+ `MAST` 3×14 双向分类映射 + `Who&When` 双子集对拍** | 先用零成本守卫约束收窄不可恢复分叉步并区分终态症状，显著降低长轨迹注意力迷失，同时兼容单/多智能体权威学术分类字典 |
| 成本与多轮稳定性指标 | 仅看单次 `Cost-per-Run` 与朴素幂次 $(c/n)^k$ | **`tau-bench` `math.comb` 无偏 `pass^k` + `sample-agent-cost-bench` 校准后 `Cost-per-Success`（含 `model-compare` / `adapter-compare` 前沿）** | 朴素 $(c/n)^k$ 在小样本下有偏高估一致性；单次便宜但高失败率模型重试沉没成本高，唯有校准后 `Cost-per-Success` 反映真实生产 TCO |
| 报告前端交付方式 | 要求用户本地装 Node.js 现编或依赖外部 CDN 加载 React/ECharts | **Vue 3 + TS 预编译内嵌至 Python 包，零 Node 依赖直出单文件自包含 `report.html`** | 纯正 Python DevTool 体验：`pip install` 后一条命令产出离线可用、无外网泄露风险、可直接部署 GitHub Pages 的单文件报告 |

---

## 9. 测试与观测策略

- **单元测试（`tests/`）**：
  - `test_security.py`：环境变量密钥、Bearer Token、`sk-*` 在嵌套字典、异常日志和 HTML 导出中的 100% 脱敏断言，以及全仓文件无密钥扫描测试；
  - `test_trajectory_ir.py`：JSON Schema 校验、`TrajectoryIR <-> OTel Span JSONL` 无损双向转换测试；
  - `test_sandbox_and_replay.py`：同种子故障注入确定性复现、每步快照深隔离、`simulator_cost` 零混入、单步反事实重放终态翻转测试；
  - `test_adapters.py`：Reference、Callable、LangGraph 风格、跨进程 `stdio` 与 `HTTP` 子进程适配器端到端沙箱交互测试；
  - `test_milestone_dag.py`：换序/并行满分、缺失前置依赖部分分、自愈重试效率分扣减、`guardrail_violation` 一票归零测试；
  - `test_judge_calibration.py`：未写库诱饵轨迹 100% 拦截、无步骤锚点语义裁决拒收、Rogan-Gladen 解析解与合成蒙特卡洛真值覆盖率（95% CI 覆盖真实 $\theta$）测试；
  - `test_metrics_and_finops.py`：`pass@k` / `pass^k` 单调性与边界解析解、`infra_error` 剥离、四类 Token 摊销成本与帕累托前沿支配关系测试；
  - `test_attribution.py`：7 类确定性不变量精准触发、`First Faulty Step` vs `Terminal Symptom` 区分、`Who&When` fixture `Step@1`/`Step@3` 计算验证；
  - `test_cli_and_pytest_plugin.py`：7 大 CLI 子命令退出码契约与 `pytest --agent-eval` 插件集成测试；
  - `test_ui_bundle.py`：单文件 `report.html` 零外部 CDN URL 断言、四大视图挂载数据完整性、反 AI Slop CSS 规则（零渐变字/零粗左边框/零幽灵卡片/支持 `focus-visible` 与 `prefers-reduced-motion`）自动化检查。
- **真实网关端到端与视觉验收（Phase 4）**：
  - 2~3 个真实模型在 `tau2-bench` 三域 $N=5$ 轮评测 + `Who&When` 与校准集实测；
  - Playwright Chromium 无头加载生成的 `report.html` 断言 `console.error == 0`，并截取四大核心视图高清截图存档至 `docs/assets/`。

---

## 10. 未决问题

- [ ] Phase 4 真实网关评测启动前，探测 `/home/work/shop/ai-product-auditor/.env` 网关当前在线且延迟稳定的具体模型 ID（默认候选：`google/gemini-3.8-flash`、`deepseek/deepseek-v4-flash`、`gpt-6-luna`），并在不回显任何密钥的前提下确认模型列表。

## 11. 设计状态

- **状态**：`proposed`（Phase 0 完整规范，待用户审阅确认）
- **关联 proposal**：`docs/specs/agent-eval-workbench/proposal.md`
- **日期**：2026-12-18
