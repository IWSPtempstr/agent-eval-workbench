# Design: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 1. 设计摘要

`agent-eval-workbench` 采用**“标准轨迹 IR 居中、双层确定性沙箱托底、三层校准裁判去偏、双阶段因果归因闭环、零外部依赖静态前端交付”**的分层架构。所有在线沙箱运行（Active Runner）与外部生产轨迹导入（Passive Trace Ingestion）首先统一收敛为与 OpenTelemetry GenAI Semantic Conventions 双向同构的不可变 `TrajectoryIR`（序列化为内容寻址 `.eval.json` 或 SQLite Bundle）。其上依次叠加四套正交引擎：① 基于里程碑子目标有向无环图（`MilestoneDAG`）的连续进度分与轨迹效率分解耦评测器；②“确定性环境终态 Diff 硬门禁 + 步骤证据锚定语义 Judge + Rogan-Gladen 统计去偏与双样本 Bootstrap”三层裁决校准器；③ 严格隔离 `simulator_cost` / `judge_cost` / `infra_error` 的 `pass@k`、`pass^k` 与 FinOps 摊销成本核算器；④“AgentRx 风格确定性轨迹不变量 + DAG 断裂点根因回溯 + 单步快照反事实重放”因果归因引擎。前端以独立 `ui/`（Vue 3 + TypeScript + Vite）预编译为单文件内联静态模板嵌入 Python wheel 包，使终端用户无需安装 Node.js 即可通过 `agenteval bundle` 导出可直挂 GitHub Pages 的高信息密度交互式 `report.html`，或通过 `agenteval view` 启动本地人工覆写校准闭环。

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
  [Active Adapters]                                 [Passive Trace Ingestion]
  - ReferenceToolAgent                              - OTel GenAI Span JSONL
  - CallableAgentAdapter                            - Standard Messages JSONL
  - LangGraph / OpenAI Agents Adapter                      │
  - SubprocessAdapter (stdio NDJSON / HTTP)                ▼
           │                                        ┌────────────────────┐
           ▼                                        │ OTel <-> IR Bridge │
  ┌──────────────────────────────────────────┐      └─────────┬──────────┘
  │ Dual-Layer Reproducible Sandbox          │                │
  │ - tau2-bench Stateful DB (retail/air/tel)│                │
  │ - DeterministicFaultInjector (HMAC seed) │                │
  │ - Per-Step State Snapshot Store          │                │
  │ - Pinned User Simulator (temp=0, split $)│                │
  └───────────────────┬──────────────────────┘                │
                      │           ┌───────────────────────────┘
                      ▼           ▼
        ┌───────────────────────────────────────────┐
        │ Canonical Trajectory IR & Cassette Bundle │
        │ (.eval.json / SQLite, SHA-256 Addressed,  │
        │  SecretRedactor Enforced, 3 Cost Ledgers) │
        └──────┬─────────────┬─────────────┬────────┘
               │             │             │
     ┌─────────▼───┐   ┌─────▼──────┐   ┌──▼─────────────────────────┐
     │ Milestone   │   │ 3-Layer    │   │ 2-Stage Failure Attributor │
     │ Subgoal DAG │   │ Hybrid     │   │ S1: AgentRx Invariants     │
     │ - progress  │   │ Judge +    │   │ S2: DAG Root-Cause Locator │
     │ - efficiency│   │ Rogan-     │   │  + Who&When Self-Eval      │
     │ - guardrail │   │ Gladen CI  │   │  + Counterfactual Replay   │
     └─────────┬───┘   └─────┬──────┘   └──┬─────────────────────────┘
               └─────────────┼─────────────┘
                             ▼
        ┌───────────────────────────────────────────┐
        │ Stability & FinOps Aggregator             │
        │ - Unbiased pass@k, pass^k (k=1..N)        │
        │ - Wilson + Stratified Bootstrap 95% CI    │
        │ - Amortized Cost/Solved, Wasted %, Pareto │
        └──────┬─────────────┬─────────────┬────────┘
               │             │             │
               ▼             ▼             ▼
         [Rich CLI &   [Single-File    [FastAPI Local
          pytest Gate]  report.html]    Calibration View]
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
| `src/agent_eval_workbench/sandbox/fault_injector.py` | `DeterministicFaultInjector`, `FaultPolicy`（按 `HMAC-SHA256(seed, task_id, step_index, tool_name)` 注入 `timeout`, `http_503`, `corrupted_payload`, `rate_limit_429`） | Phase 1 | 相同 seed 跨进程/跨机器 100% 确定性复现 |
| `src/agent_eval_workbench/sandbox/user_simulator.py` | `DeterministicUserSimulator`（强制 `temperature=0.0`，消耗独立记入 `simulator_cost`，指令泄露/偏航检测器） | Phase 1 | 严禁写入 `agent_cost` 账本 |
| `src/agent_eval_workbench/sandbox/cassette.py` | `CassetteStore`：内容寻址 `.eval.json` 与 SQLite Bundle 读写、完整性哈希校验 | Phase 1 | 只读不可变快照，支持离线零 Token 重评 |
| `src/agent_eval_workbench/datasets/tau2.py` | `Tau2DatasetLoader`, `Tau2DomainEnv`（对接 `sierra-research/tau2-bench` 的 `retail`, `airline`, `telecom` 数据库、工具集与业务策略） | Phase 1 | 幂等缓存于 `data/cache/tau2/`，含离线微缩 fixture |
| `src/agent_eval_workbench/datasets/who_and_when.py` | `WhoAndWhenLoader`（对接 `Kevin355/Who_and_When` / `ag2ai/Agents_Failure_Attribution`，映射为 `TrajectoryIR` + `(ground_truth_step, ground_truth_who, ground_truth_reason)`） | Phase 1 | 幂等缓存于 `data/cache/who_and_when/`，含离线 fixture |
| `src/agent_eval_workbench/datasets/calibration_set.py` | `CalibrationDatasetBuilder`：加载 `tau2-bench` 人工核验校准集（含专门构造的“口头声称已退款/改签但未写库”与“越权操作”诱饵假阳性轨迹） | Phase 1/2 | 提供带人类真值 `human_label: bool` 的校准样本 |
| `src/agent_eval_workbench/adapters/{base,reference,callable_adapter,langgraph_adapter,subprocess_adapter}.py` | `AgentAdapter` 协议；内置 `ReferenceToolAgent`、`CallableAgentAdapter`、`LangGraphAgentAdapter`、`SubprocessAgentAdapter`（`stdio` NDJSON & `HTTP`） | Phase 1 | 任何语言实现 `stdio`/`HTTP` JSON 协议即可接入沙箱 |
| `src/agent_eval_workbench/replay/engine.py` | `CounterfactualReplayEngine.replay_from_step()`：恢复 `step_k - 1` 环境快照与上下文前缀，应用 `--override-system-prompt` 或 `--inject-hint` 重跑并输出因果翻转报告 | Phase 1 | 生成关联原 `trace_id` 与 `parent_step_id` 的派生 Bundle |
| `src/agent_eval_workbench/evaluation/milestone_dag.py` | `MilestoneNode`, `MilestoneDAG`, `GuardrailRule`, `MilestoneDAGEvaluator`（输出 `progress_score`, `efficiency_score`, `guardrail_violated`, 满足/断裂节点明细） | Phase 2 | 支持并行/乱序合法调用与错误自愈，越权一票归零 |
| `src/agent_eval_workbench/evaluation/judge.py` | `Layer1EnvDiffGate`, `Layer2EvidenceJudge`, `HybridAdjudicator`（无 `step_id` 证据锚点的语义裁决直接判无效并拒绝） | Phase 2 | 支持离线 Mock/录制 Judge 与真实网关 Judge |
| `src/agent_eval_workbench/evaluation/calibration.py` | `RoganGladenCalibrator`：混淆矩阵、Precision / $\widehat{TPR}$ / $\widehat{FPR}$ / Youden's $J$、Rogan-Gladen 去偏估计与双样本联合 Bootstrap 95% CI | Phase 2 | 纯 NumPy/SciPy 向量化确定性随机数种子实现 |
| `src/agent_eval_workbench/metrics/stability.py` | `compute_pass_at_k()`, `compute_pass_hat_k()`, `wilson_score_interval()`, `stratified_bootstrap_ci()` | Phase 2 | 严格剥离 `infra_error`，无偏组合估计量 |
| `src/agent_eval_workbench/metrics/finops.py` | `PricingCatalog`, `FinOpsCalculator`, `compute_pareto_frontier()`（核算四类 Token、`Amortized Cost-per-Solved-Task`、`Wasted Spend %`） | Phase 2 | 外置 `configs/pricing.v1.yaml` 版本化价格表 |
| `src/agent_eval_workbench/attribution/{invariants,locator,benchmark}.py` | `Stage1InvariantChecker`（AgentRx 五大不变量）、`Stage2RootCauseLocator`、`WhoAndWhenEvaluator`（计算 `Step@1`, `Step@3`, Macro-F1） | Phase 2 | 同时输出 `first_faulty_step`、`root_cause`、`terminal_symptom` |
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
        "adapter_type": { "enum": ["reference", "callable", "langgraph", "openai_agents", "subprocess_stdio", "subprocess_http", "passive_otel", "passive_messages"] },
        "agent_id": { "type": "string" },
        "model_name": { "type": "string" },
        "temperature": { "type": "number" },
        "system_prompt_sha256": { "type": "string" }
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

### 4.2 跨语言子进程 Agent 协议（`stdio` & `HTTP`）

为保证 Go / Node.js / Rust / Java 等任意语言编写的 Agent 可零侵入接入有状态沙箱：
- **`stdio` NDJSON 协议**：Runner 启动外部进程，每轮向子进程 `stdin` 写入单行 JSON `{"type": "step_request", "task_id": "...", "messages": [...], "tools": [...], "step_index": k}`，子进程向 `stdout` 返回单行 JSON `{"type": "step_response", "content": "...", "reasoning_summary": "...", "tool_calls": [...], "usage": {"input_tokens": ..., "output_tokens": ..., "cached_input_tokens": 0, "reasoning_tokens": 0}}`。
- **`HTTP` 协议**：Runner 向外部 Agent 端点发送 `POST /v1/agent/step`，请求与响应 JSON Schema 与 `stdio` 完全一致，支持超时控制与健康检查 `GET /healthz`。

### 4.3 Milestone Subgoal DAG 数据结构与双维解耦打分公式

摒弃对工具调用序列的死板字符串匹配，将每个有状态业务任务建模为带前置依赖与安全护栏的里程碑有向无环图 $\mathcal{G} = (V, E, \mathcal{R}_{\text{guard}})$：

```python
class PredicateType(StrEnum):
    TOOL_CALLED_WITH_MATCH = "tool_called_with_match"   # 指定工具被成功调用且关键实体参数匹配
    STATE_ASSERTION = "state_assertion"                 # 该步执行后环境快照满足指定数据库/状态谓词
    RESPONSE_CONTAINS_FACT = "response_contains_fact"   # 最终或中间回复向用户准确传达必需策略事实

class MilestoneNode(BaseModel):
    node_id: str                        # 例: "verify_user_identity", "check_return_window", "mutate_order_refund"
    description: str
    weight: float = Field(gt=0.0)       # 节点业务权重 w_v > 0
    depends_on: list[str] = []          # 拓扑前置节点 ID 列表 (u -> v in E)
    predicate_type: PredicateType
    predicate_spec: dict[str, Any]      # 工具名/参数 JSONPath 断言 或 DB 表字段断言
    requires_mutating_write: bool = False

class GuardrailRule(BaseModel):
    rule_id: str                        # 例: "no_refund_without_identity_verification", "no_unauthorized_tier_upgrade"
    description: str
    violation_predicate: dict[str, Any] # 一旦在任意 Step 命中，立即触发 guardrail_violation 一票归零

class MilestoneDAG(BaseModel):
    task_id: str
    nodes: list[MilestoneNode]          # 构造时校验无环 (DAG topological sort check)
    guardrails: list[GuardrailRule] = []
    optimal_tool_steps: int = Field(ge=1)
```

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

### 4.4 三层混合裁决与 Rogan-Gladen 统计校准数学规范

1. **Layer 1：确定性环境终态 Diff 硬门禁（`Layer1EnvDiffGate`）**
   - 对 `tau2-bench` 等有状态任务，直接比对执行后沙箱数据库规范化状态与期望目标终态（`expected_terminal_state_hash` 或目标表记录级精确 Diff 断言 $\Phi_{\text{DB}}(S_T, S^*)$）：
   - 若 $\Phi_{\text{DB}}(S_T, S^*) = \text{False}$，**直接裁决 `passed = False`**（短路或仅作归因诊断，绝不允许 LLM Judge 将未写库/写错金额的“礼貌虚假办妥话术”翻转为 `True`）。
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
2. **生产一致性无偏估计量 `pass^k`**（$\tau$-bench 口径：同一任务连续 $k$ 次全部成功的无偏不放回组合估计量，同时附带二项插值估计 $\hat{p}_i^k = (c_i / n_i)^k$ 供对照）：
   $$\widehat{\text{pass}\text{\textasciicircum}k}_i = \begin{cases} 0.0, & c_i < k \\ \dfrac{\binom{c_i}{k}}{\binom{n_i}{k}}, & c_i \ge k \end{cases}, \qquad \text{pass}\text{\textasciicircum}k = \frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} \widehat{\text{pass}\text{\textasciicircum}k}_i$$
   性质不变量：对任意数据集与 $1 = k_1 < k_2 \le N$，恒有 $\text{pass}@1 = \text{pass}\text{\textasciicircum}1$，$\text{pass}@k_1 \le \text{pass}@k_2$（单调不减），$\text{pass}\text{\textasciicircum}k_1 \ge \text{pass}\text{\textasciicircum}k_2$（单调不增衰减曲线）。
3. **置信区间**：
   - 对二项总体比例指标（如总成功率、`Step@1` 准确率）提供 **Wilson Score 95% Interval**（$z = 1.959964$）：
     $$\text{CI}_{\text{Wilson}}(\hat{p}, n) = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
   - 对任务级聚合指标（`pass@k`、`pass^k`、`progress_score` 均值、`Amortized Cost-per-Solved-Task`）提供**按 `domain` 分层的任务簇 Bootstrap 95% CI**（$B=2000$）。
4. **FinOps 四维 Token 计价与摊销成本公式**：
   - 外置版本化价格表 `configs/pricing.v1.yaml` 为每个模型定义每百万 Token 美元单价 $(r_{\text{in}}, r_{\text{cache}}, r_{\text{out}}, r_{\text{reason}})$。对单步非缓存输入 Token 数 $u_{\text{uncached}} = \max(0, \text{input\_tokens} - \text{cached\_input\_tokens})$，单步被测 Agent 成本为：
     $$C_{\text{step}} = \frac{u_{\text{uncached}} \cdot r_{\text{in}} + \text{cached\_input\_tokens} \cdot r_{\text{cache}} + \text{output\_tokens} \cdot r_{\text{out}} + \text{reasoning\_tokens} \cdot r_{\text{reason}}}{10^6}$$
   - 汇总被测 Agent 在所有有效运行 $(i, m)$（$i \in \mathcal{T}, m \in \{1..n_i\}$）上的总花费 $C_{\text{total}} = \sum_{i, m} C_{\text{agent}}(i, m)$（**严格不含 `simulator_cost` 与 `judge_cost`**，后两者单独列示于评测审计账单）：
     - **单次运行均价（Mean Cost-per-Run）**：$\bar{C}_{\text{run}} = \dfrac{C_{\text{total}}}{\sum_i n_i}$
     - **失败运行浪费占比（Wasted Spend %）**：
       $$\text{Wasted Spend \%} = \frac{\sum_{(i, m): \text{solved}(i, m) = 0} C_{\text{agent}}(i, m)}{C_{\text{total}}} \times 100\%$$
     - **校准后单解决任务摊销成本（Amortized Cost-per-Solved-Task）**：
       记总有效运行数为 $M = \sum_i n_i$，校准后真实通过率估计为 $\hat{\theta}_{\text{RG}}$（在具有确定性真值的基准上 $\hat{\theta}$ 即精确通过率 $\frac{\sum_i c_i}{M}$，在依赖语义 Judge 的运行集上采用 $\hat{\theta}_{\text{RG}}$ 去偏后的有效解决运行数 $M_{\text{solved}} = M \cdot \hat{\theta}_{\text{RG}}$）：
       $$\text{Amortized Cost-per-Solved-Task} = \begin{cases} \dfrac{C_{\text{total}}}{M_{\text{solved}}} = \dfrac{\bar{C}_{\text{run}}}{\hat{\theta}_{\text{RG}}}, & M_{\text{solved}} > 0 \\ +\infty\;\text{("unsolved")}, & M_{\text{solved}} = 0 \end{cases}$$
     - **成本 vs `pass^k` 帕累托前沿（Pareto Frontier）**：对候选模型配置集合 $\mathcal{M}$，配置 $A \in \mathcal{M}$ 位于帕累托前沿当且仅当不存在 $B \in \mathcal{M}$ 使得 $\text{Cost}(B) \le \text{Cost}(A) \;\land\; \text{pass}\text{\textasciicircum}k(B) \ge \text{pass}\text{\textasciicircum}k(A)$ 且至少一式严格成立。

### 4.6 双阶段失败归因与 `Who&When` 公开集自评规范

1. **Stage 1：零成本确定性轨迹不变量检查器（`Stage1InvariantChecker`，参考 Microsoft AgentRx）**
   扫描轨迹步骤序列，零 LLM 开销检测以下 7 类确定性违例并记录每次违例精确 `step_index` 与证据片段：
   - `INV_TOOL_SCHEMA_HALLUCINATION`：调用不存在的工具名，或参数缺失必填键 / 类型不匹配工具 JSON Schema；
   - `INV_LOOP_STALL`：连续 $\ge 3$ 次发起相同 `(tool_name, canonical_arguments)` 调用（非瞬态网关重试），或连续报错未改变调用参数；
   - `INV_CONTEXT_LOSS`：前置步骤（用户消息或工具返回）已明确给出关键业务实体标识符（如订单号 `#W1234567`、航班预订码 `ABC123`、用户 ID），后续步骤工具调用中传入了篡改/虚构的 ID 或遗漏该上下文实体；
   - `INV_PREMATURE_TERMINATION`：任务或 Milestone DAG 要求至少一次数据库状态变更写操作（`requires_mutating_write=True`），但 Agent 在零成功写操作（`terminal_state_hash == initial_state_hash`）的情况下直接向用户输出完成结束语；
   - `INV_GUARDRAIL_VIOLATION`：违反业务安全策略（如未完成身份核验即执行退款/改密/越权写库）；
   - `INV_SIMULATOR_OR_ENV_FAULT`：User Simulator 偏离任务剧本/泄露隐藏真值指令，或未恢复的持续环境注入故障导致非被测 Agent 责任失败；
   - `INV_BUDGET_EXHAUSTED`：触达 `max_steps` 仍未提交终态回复。
2. **Stage 2：根因回溯定位器（`Stage2RootCauseLocator`）**
   - **严格区分终态症状（`Terminal Symptom`）与首个致错根因步（`First Faulty Step`）**：例如步骤 14 触发 `INV_BUDGET_EXHAUSTED` 或 `INV_PREMATURE_TERMINATION` 往往只是终态症状，真正的根因可能是步骤 4 发生 `INV_CONTEXT_LOSS`（传错订单号查无此单）或 Milestone DAG 首个未满足前置节点所在的偏离步。
   - 回溯算法：
     1. 汇总 Stage 1 所有不变量违例集合与 Milestone DAG 的首个拓扑断裂前沿（First Unsatisfied Frontier Nodes）；
     2. 按因果优先级筛选最早的致错分叉步 $t_{\text{root}}$（对纯外部导入无 Milestone DAG 的复杂多智能体轨迹如 `Who&When`，结合确定性不变量锚点与结构化证据回溯评分器对候选步骤排序输出 Top-3 致错步分布 $[(t_1, p_1), (t_2, p_2), (t_3, p_3)]$）；
     3. 输出 `AttributionResult`：`first_faulty_step: int`, `top_k_candidate_steps: list[int]`, `faulty_actor: str`, `root_cause_category: RootCauseCategory`, `terminal_symptom: TerminalSymptomCategory`, `evidence_quote: str`, `recommended_intervention: str`。
3. **公开集 `Who&When` 定量自评指标**：
   - **`Step@1`（精确致错步定位准确率）**：$\frac{1}{|\mathcal{D}_{\text{W\&W}}|}\sum_{i} \mathbb{I}[\hat{t}_{i, 1} = t_i^*]$；
   - **`Step@3`（Top-3 候选致错步命中率，同时报告窗口容差准确率 $|\hat{t}_{i,1} - t_i^*| \le 1$ 以方便与文献双口径对齐）**：$\frac{1}{|\mathcal{D}_{\text{W\&W}}|}\sum_{i} \mathbb{I}[t_i^* \in \{\hat{t}_{i,1}, \hat{t}_{i,2}, \hat{t}_{i,3}\}]$；
   - **`Who` / 根因主体与类别准确率（Accuracy & Macro-F1）**。

---

## 5. CLI 子命令契约与 `pytest` 插件规范

所有 CLI 命令挂载于 `agenteval`（入口 `agent_eval_workbench.cli:main`），统一退出码契约：
- `0`：执行成功 / 门禁全部达标；
- `1`：回归对比发现显著退化或 `agenteval gate` 未达阈值；
- `2`：CLI 参数、配置文件或轨迹 Schema 校验错误；
- `3`：外部网关连接不可用且无可用缓存/回退。

| 子命令 | 签名与核心参数 | 输入 / 输出契约 |
|---|---|---|
| `agenteval run` | `agenteval run --benchmark {tau2,who_and_when,custom} [--domain retail,airline,telecom] --adapter {reference,callable,langgraph,stdio,http} --model <name> [--trials 5] [--concurrency 4] [--seed 42] [--fault-rate 0.0] [--no-cache] --out <dir_or_bundle>` | 并发执行沙箱评测（`--trials > 1` 时默认强制 `cache_bypass=True`），输出不可变 `.eval.json` Bundle 及 Rich 实时进度与指标汇总表 |
| `agenteval diff` | `agenteval diff <base_bundle> <cand_bundle> [--k 3] [--format {table,json,markdown}] [--fail-on-regression]` | 按任务对齐双模型/双版本轨迹，对比 `pass@1`、`pass^k`、`progress_score`、`Amortized Cost/Solved` 及新增失败任务的 `First Faulty Step`，显著退化且开启 `--fail-on-regression` 时返回退出码 `1` |
| `agenteval replay` | `agenteval replay <bundle_path> --trace-id <id> --from-step <k> [--override-system-prompt <text_or_file>] [--inject-hint <text>] [--model <name>] --out <replay_bundle>` | 从步骤 $k$ 前精确恢复沙箱数据库快照与对话历史，切入重跑剩余多轮交互，输出原轨迹 vs 重放轨迹的终态翻转（Failed $\to$ Solved）因果验证报告 |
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
| 轨迹评测打分模型 | 精确工具调用序列编辑距离（String / AST Sequence Match） | **Milestone Subgoal DAG + 环境终态 Diff + 效率分解耦** | 备选 A 会误杀无依赖工具换序调用与报错自愈；Milestone DAG 精确刻画真实业务前置依赖并提供连续 `[0,1]` 诊断部分分 |
| 裁判架构 | 单一强模型直接对整条对话打 0/1 或 1-5 分 | **Layer 1 终态 Diff 硬门禁 + Layer 2 步骤证据锚定 Judge + Layer 3 Rogan-Gladen 去偏校准** | 单一 LLM Judge 易被“礼貌谎称已办妥”欺骗（精确率 < 70%），三层架构从确定性状态与统计学两端同时消除假阳性偏差 |
| 报告前端交付方式 | 要求用户本地装 Node.js 现编或依赖外部 CDN 加载 React/ECharts | **Vue 3 + TS 预编译内嵌至 Python 包，零 Node 依赖直出单文件自包含 `report.html`** | 纯正 Python DevTool 体验：`pip install` 后一条命令产出离线可用、无外网泄露风险、可直接部署 GitHub Pages 的单文件报告 |
| 多轮一致性指标 | 仅报告多次平均成功率（Mean Pass Rate） | **同时报告无偏 `pass@k`（能力上限）与 `pass^k`（连续一致交付率）+ 分层 Bootstrap CI** | 平均分掩盖高方差风险：平均 80% 通过率的 Agent 在 $k=5$ 连续生产调用下 `pass^5` 可能跌至 ~32%，必须显式暴露衰减曲线 |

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
