# Design: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 1. 设计摘要

`agent-eval-workbench` 采用**“双核控制面（可插拔白盒 `AgentHarness` + 外部黑盒适配器）→ 不可变原始事实层（`TrajectoryIR` + `CheckpointStore`）→ 独立可重算派生层（`EvaluationResult` / `AttributionResult` / `CostResult` / `CalibrationResult` / `MetricsResult` / `ReplayRun`）→ 零外部依赖静态前端交付”**的分层架构。所有在线运行与外部日志导入首先写入只读不可变的 `TrajectoryIR v1.1.0`（附带 `TraceCapabilities` 显式声明哪些观测真实存在，绝不以虚假零值/空串伪造缺失信息）。评测、归因、定价与校准作为独立派生对象存盘，可随时基于同一条原始轨迹重新评分、重定价、重校准或执行单步重放而无需改写原始运行事实。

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
  [ExperimentSpec (fingerprint, dataset SHA, pricing_ver, seeds)]
                               │
                               ▼
  [White-Box AgentHarness / Black-Box Adapters / Passive Ingestion]
  ├─ TrajectoryIR v1.2.0 (immutable execution facts + TraceCapabilities)
  └─ CheckpointStore (optional full recoverable runtime state)
                               │
                               ▼
                  [EvalBundle (content-addressed)]
        ┌──────────────┬───────┴────────┬──────────────┐
        ▼              ▼                ▼              ▼
  [EvaluationResult] [AttributionResult] [CostResult] [ReplayRun]
  (L1+L2 per-trial)  (evidence + status) (billed/valid)(3 modes)
        │              │                │              │
        ├──► [CalibrationResult (Layer 3 RG pop. rate + valid bootstrap ratio)]
        └──► [MetricsResult (pass@k, pass^k, coverage, Wilson/Bootstrap CI)]
                               │
                               ▼
            [Report (HTML) / Diff (3 modes) / CI Gate]
```

---

## 3. 模块与接口变更（完整目标文件清单）

| 模块 / 文件路径 | 职责与核心类 / 函数 | 阶段 | 兼容性与依赖边界 |
|---|---|---|---|
| `src/agent_eval_workbench/security.py` | `SecretRedactor.redact_text()`, `redact_obj()`, `assert_no_secrets()`；拦截 `sk-*`, `Bearer *` 及运行时环境变量密钥值 | Phase 0 | 零第三方重依赖，所有日志与落盘必经出口 |
| `src/agent_eval_workbench/schemas/{primitives,trajectory,trajectory_schema,bundle}.py` | `primitives.py`（递归深冻结 `StrictImmutableModel` 与规范化序列化）；`trajectory.py`（`TraceCapabilities`, `TokenBreakdown`, `StepRecord`, `TrajectoryIR v1.2.0`, `EvalBundle`）；`trajectory_schema.py`（Draft 2020-12 Schema 导出）；`bundle.py`（`ExecutionSpec`, `TrialKey`, `EvalBundle` 重导出） | Phase 1A | 保持 `schemas/__init__.py` 统一导出；单文件 ≤ 800 行 |
| `src/agent_eval_workbench/schemas/results.py` | 独立派生对象：`EvaluationResult`, `CostResult`, `AttributionResult`, `CalibrationResult`, `MetricsResult`, `ReplayRun`（均绑定 `source_trace_id` 与版本戳） | Phase 1A | 支持对不可变 `EvalBundle` 重评、重定价、重校准、重归因 |
| `src/agent_eval_workbench/otel/{attributes,exporter,importer}.py` | `attributes.py`（官方与历史别名 OTel 属性常量）；`exporter.py`（`trajectory_to_otel_jsonl()`，序列化前结构化预脱敏）；`importer.py`（`otel_jsonl_to_trajectory()`, `messages_to_trajectory()`） | Phase 1A | 保持 `otel/__init__.py` 统一导出；严格官方字段名，未知字段保留 `None` |
| `src/agent_eval_workbench/gateway/client.py` | `GatewayLLMClient`：OpenAI 兼容异步 HTTP 客户端，**默认剥离 `reasoning_effort`**，内置抖动指数退避与 `429/5xx` → `InfraGatewayError` 映射 | Phase 1 | 基于 `httpx.AsyncClient`，支持录制/回放拦截 |
| `src/agent_eval_workbench/sandbox/state_machine.py` | `StatefulSandbox`, `SnapshotStore`（每步 JSON 规范化深拷贝 + SHA-256 哈希快照） | Phase 1 | 支持任意步 $k$ 毫秒级 `restore(snapshot_id)` |
| `src/agent_eval_workbench/sandbox/fault_injector.py` | `DeterministicFaultInjector`, `ChaosCase`, `BeforeToolCallHook`, `AfterToolCallHook`（参考 `strands-agents/evals` 生命周期钩子，按 `HMAC-SHA256(seed, task_id, step_index, tool_name)` 注入 `timeout`, `http_503`, `corrupted_payload`, `rate_limit_429` 并统计自愈率） | Phase 1 | 相同 seed 跨进程/跨机器 100% 确定性复现，零侵入 Agent 代码 |
| `src/agent_eval_workbench/sandbox/user_simulator.py` | `DeterministicUserSimulator`（强制 `temperature=0.0`，消耗独立记入 `simulator_cost`，指令泄露/偏航检测器） | Phase 1 | 严禁写入 `agent_cost` 账本 |
| `src/agent_eval_workbench/sandbox/{cassette,cassette_json,cassette_sqlite}.py` | `cassette_json.py`（不可变 `.eval.json` 后端）；`cassette_sqlite.py`（真只读 `mode=ro` SQLite 后端）；`cassette.py`（轻量 `CassetteStore` 门面与统一异常/完整性校验） | Phase 1A | 保持 `sandbox/__init__.py` 统一导出；写入前脱敏，剔除过度兼容分支 |
| `src/agent_eval_workbench/datasets/tau2.py` | `Tau2DatasetLoader`, `Tau2DomainEnv`, `get_data_hash()`（对接 `sierra-research/tau-bench` & `tau2-bench` 的 `retail`, `airline`, `telecom` 数据库、参考动作回放终态哈希与行级 Diff） | Phase 1 | 幂等缓存于 `data/cache/tau2/`，含离线微缩 fixture |
| `src/agent_eval_workbench/datasets/who_and_when.py` | `WhoAndWhenLoader`（对接 `ag2ai/Agents_Failure_Attribution` `Algorithm-Generated` 126 条与 `Hand-Crafted` 58 条双子集，解析 `mistake_agent`, `mistake_step`, `mistake_reason`） | Phase 1 | 幂等缓存于 `data/cache/who_and_when/`，含双子集离线 fixture |
| `src/agent_eval_workbench/datasets/calibration_set.py` | `CalibrationDatasetBuilder`：加载 `tau2-bench` 人工核验校准集（含专门构造的“口头声称已退款/改签但未写库”与“越权操作”诱饵假阳性轨迹） | Phase 1/2 | 提供带人类真值 `human_label: bool` 的校准样本 |
| `src/agent_eval_workbench/harness/spec.py` | `HarnessSpec`, `ContextPolicySpec`, `MemoryPolicySpec`, `ToolPolicySpec`, `RuntimePolicySpec`, `compute_spec_sha256()`（声明式 YAML/Pydantic 策略清单，支持 `configs/harnesses/*.yaml`） | Phase 1 | 内容寻址哈希盖戳至每条 `TrajectoryIR`，支持控制变量消融 |
| `src/agent_eval_workbench/harness/context.py` | `ContextManager`, `ArtifactStore`, `PrefixStabilityGuard`（`raw_append` / `sliding_window` / `entity_anchored_compaction` + 工具大输出落盘句柄，强制静态前缀不变式与 `prefix_cache_hit_rate` 统计） | Phase 1 | 静态前缀与动态尾注入物理分离，保护 KV Cache 命中率 |
| `src/agent_eval_workbench/harness/memory.py` | `MemoryManager`, `WorkingMemory` (L1), `SemanticPolicyStore` (L2), `ProceduralMemory` (L3), `MemoryIsolationMode`（`clean_room` 防跨 Trial 污染门控 vs `continual_ablation` 严格训练/测试切分） | Phase 1 | 默认 `clean_room` 保证 `pass^k` 独立同分布前提 |
| `src/agent_eval_workbench/harness/tools.py` | `ToolRegistry`, `ToolMiddlewarePipeline`（五段式：Schema 校验 → 风险权限门禁 → 写幂等守卫 → Chaos 钩子 → 脱敏落盘）, `DeferredToolDiscovery` (`search_tools`), `MCPToolAdapter` | Phase 1 | 内置工具零外部依赖，MCP 桥接可选挂载 |
| `src/agent_eval_workbench/harness/runtime.py` | `HarnessRuntime`, `RuntimeHooks` 事件总线、`CircuitBreaker`（`max_steps` / `max_wall_time_s` / `max_agent_cost_usd` / `loop_stall_breaker`）、`StepCheckpoint`（打包 DB+Context+Memory+Artifacts+FaultCursor） | Phase 1 | 支撑内存/受限子进程双沙箱与 Harness 级时间旅行重放 |
| `src/agent_eval_workbench/adapters/{base,reference,callable_adapter,langgraph_adapter,openai_agents_adapter,subprocess_adapter}.py` | `AgentAdapter` 协议；`ReferenceHarnessAgent`（由 `HarnessRuntime` 驱动）、`CallableAgentAdapter`、`LangGraphAgentAdapter`、`OpenAIAgentsAdapter`、`SubprocessAgentAdapter`（`stdio` NDJSON & `HTTP /v1/agent/step`） | Phase 1C/3 | 任何语言实现 `stdio`/`HTTP` JSON 协议即可接入沙箱；`openai_agents` 作为轻量可选适配 |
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

### 4.1 Canonical Trajectory IR JSON Schema（v1.2.0）与 OTel 双向映射

> **核心变更（Phase 0.6 — 协议冻结）**：
> 1. **纯原始执行事实**：`TrajectoryIR` 仅记录不可变的执行事实（消息、工具调用、实际状态哈希、Agent/Simulator Usage、执行事件），移除所有依赖参考答案、价格版本或后续 Judge 重评的派生字段（`terminal_state_diff`、`pricing_version`、`judge_cost`、`token_ledgers.judge` 均迁至独立派生对象）。
> 2. **严格能力声明约束**：所有 `capabilities.* == true` 的 `allOf/if/then` 分支同时包含 **`required`** 与**非空/格式约束**，确保无法省略字段、传空串或用虚假全 `null` 伪装能力存在；跨字段不变量（如 `step_index` 唯一、`call_id` 唯一、检查点引用完整）由 Pydantic v2 模型校验器双重把关。

`TrajectoryIR v1.2.0` 对齐 OpenTelemetry GenAI Semantic Conventions（`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.reasoning.output_tokens`），Draft 2020-12 权威 Schema 如下：

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://agenteval.dev/schemas/trajectory-ir.v1_2.json",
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
    "capabilities",
    "agent_meta",
    "steps",
    "status"
  ],
  "properties": {
    "schema_version": { "const": "1.2.0" },
    "trace_id": { "type": "string", "minLength": 16 },
    "execution_fingerprint": { "type": ["string", "null"], "minLength": 8, "description": "SHA-256 of canonical ExecutionSpec" },
    "parent_trace_id": { "type": ["string", "null"] },
    "replay_mode": { "enum": [null, "exact_replay", "stateful_resume", "counterfactual_replay"] },
    "replay_from_step": { "type": ["integer", "null"], "minimum": 0 },
    "task_id": { "type": "string", "minLength": 1 },
    "benchmark": { "enum": ["tau2-bench", "who-and-when", "custom"] },
    "domain": { "type": "string", "minLength": 1 },
    "trial_index": { "type": "integer", "minimum": 0 },
    "seed": { "type": "integer" },
    "cache_bypassed": { "type": ["boolean", "null"] },
    "capabilities": { "$ref": "#/$defs/TraceCapabilities" },
    "agent_meta": {
      "type": "object",
      "required": ["adapter_type", "agent_id", "model_name"],
      "properties": {
        "adapter_type": { "enum": ["harness", "reference", "callable", "langgraph", "openai_agents", "subprocess_stdio", "subprocess_http", "passive_otel", "passive_messages"] },
        "adapter_version": { "type": ["string", "null"] },
        "agent_id": { "type": "string", "minLength": 1 },
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": ["number", "null"] },
        "system_prompt_sha256": { "type": ["string", "null"] },
        "harness_name": { "type": ["string", "null"] },
        "harness_spec_sha256": { "type": ["string", "null"] }
      }
    },
    "harness_telemetry": {
      "type": ["object", "null"],
      "properties": {
        "prefix_cache_hit_rate": { "type": ["number", "null"], "minimum": 0, "maximum": 1 },
        "static_prefix_hash_stable": { "type": ["boolean", "null"] },
        "compaction_events": { "type": ["integer", "null"], "minimum": 0 },
        "offloaded_artifacts": { "type": ["integer", "null"], "minimum": 0 },
        "memory_isolation_mode": { "enum": ["clean_room", "continual_ablation"] },
        "circuit_breaker_triggered": { "type": ["string", "null"] }
      }
    },
    "simulator_meta": {
      "type": ["object", "null"],
      "properties": {
        "model_name": { "type": "string", "minLength": 1 },
        "temperature": { "type": "number" },
        "prompt_version": { "type": "string", "minLength": 1 }
      }
    },
    "steps": {
      "type": "array",
      "items": { "$ref": "#/$defs/StepRecord" }
    },
    "initial_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "terminal_state_hash": { "type": ["string", "null"], "minLength": 1 },
    "usage_ledgers": {
      "type": ["object", "null"],
      "required": ["agent", "simulator"],
      "properties": {
        "agent": { "$ref": "#/$defs/TokenBreakdown" },
        "simulator": { "$ref": "#/$defs/TokenBreakdown" },
        "infra_retries": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] }
      }
    },
    "runtime_cost_snapshot": {
      "type": ["object", "null"],
      "required": ["pricing_version", "currency", "agent_cost_usd"],
      "properties": {
        "pricing_version": { "type": "string", "minLength": 1 },
        "currency": { "const": "USD" },
        "agent_cost_usd": { "type": "number", "minimum": 0 },
        "simulator_cost_usd": { "type": ["number", "null"], "minimum": 0 },
        "infra_retry_cost_usd": { "type": ["number", "null"], "minimum": 0 }
      }
    },
    "status": {
      "enum": [
        "completed",
        "max_steps_exceeded",
        "wall_time_exceeded",
        "cost_budget_exceeded",
        "loop_stall_halted",
        "guardrail_halted",
        "infra_error",
        "simulator_fault"
      ]
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_environment_state": { "const": true } },
            "required": ["has_environment_state"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["initial_state_hash", "terminal_state_hash"],
        "properties": {
          "initial_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
          "terminal_state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_token_usage": { "const": true } },
            "required": ["has_token_usage"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["usage_ledgers"],
        "properties": {
          "usage_ledgers": {
            "type": "object",
            "required": ["agent"],
            "properties": {
              "agent": {
                "type": "object",
                "required": ["input_tokens", "output_tokens"],
                "properties": {
                  "input_tokens": { "type": "integer", "minimum": 0 },
                  "output_tokens": { "type": "integer", "minimum": 0 }
                }
              }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_cost_ledger": { "const": true } },
            "required": ["has_cost_ledger"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "required": ["runtime_cost_snapshot"],
        "properties": {
          "runtime_cost_snapshot": {
            "type": "object",
            "required": ["pricing_version", "currency", "agent_cost_usd"],
            "properties": {
              "agent_cost_usd": { "type": "number", "minimum": 0 }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "supports_replay": { "const": true } },
            "required": ["supports_replay"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "capabilities": {
            "properties": { "has_step_checkpoints": { "const": true } },
            "required": ["has_step_checkpoints"]
          }
        },
        "required": ["capabilities"]
      },
      "then": {
        "properties": {
          "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
              "required": ["checkpoint_ref"],
              "properties": {
                "checkpoint_ref": { "type": "string", "minLength": 1 }
              }
            }
          }
        }
      }
    }
  ],
  "$defs": {
    "TraceCapabilities": {
      "type": "object",
      "required": [
        "has_environment_state",
        "has_step_checkpoints",
        "has_token_usage",
        "has_cost_ledger",
        "supports_replay",
        "supports_actor_attribution"
      ],
      "properties": {
        "has_environment_state": { "type": "boolean" },
        "has_step_checkpoints": { "type": "boolean" },
        "has_token_usage": { "type": "boolean" },
        "has_cost_ledger": { "type": "boolean" },
        "supports_replay": { "type": "boolean" },
        "supports_actor_attribution": { "type": "boolean" }
      }
    },
    "TokenBreakdown": {
      "type": "object",
      "required": ["input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "cached_included_in_input", "reasoning_included_in_output"],
      "properties": {
        "input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "output_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_input_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "reasoning_tokens": { "type": ["integer", "null"], "minimum": 0 },
        "cached_included_in_input": { "type": "boolean", "default": true },
        "reasoning_included_in_output": { "type": "boolean", "default": true }
      }
    },
    "StepRecord": {
      "type": "object",
      "required": ["step_index", "span_id", "actor_type", "actor_id", "role"],
      "properties": {
        "step_index": { "type": "integer", "minimum": 0 },
        "source_step_index": { "type": ["integer", "string", "null"] },
        "span_id": { "type": "string", "minLength": 8 },
        "actor_type": { "enum": ["system", "user_simulator", "human_user", "agent", "tool_env"] },
        "actor_id": { "type": "string", "minLength": 1 },
        "role": { "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": ["string", "null"] },
        "reasoning_summary": { "type": ["string", "null"] },
        "tool_calls": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "arguments"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "arguments": { "type": "object" },
              "is_mutating": { "type": ["boolean", "null"] },
              "idempotency_key": { "type": ["string", "null"] }
            }
          }
        },
        "tool_outputs": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["call_id", "tool_name", "status", "output"],
            "properties": {
              "call_id": { "type": "string", "minLength": 1 },
              "event_order": { "type": ["integer", "null"], "minimum": 0 },
              "tool_name": { "type": "string", "minLength": 1 },
              "status": { "enum": ["ok", "tool_error", "injected_fault"] },
              "commit_status": { "enum": [null, "not_mutating", "committed", "commit_unknown", "not_committed"] },
              "output": {},
              "injected_fault_type": { "enum": [null, "timeout", "http_503", "corrupted_payload", "rate_limit_429"] }
            }
          }
        },
        "pre_state_snapshot": { "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }] },
        "post_state_snapshot": { "anyOf": [{ "$ref": "#/$defs/EnvStateSnapshotRef" }, { "type": "null" }] },
        "checkpoint_ref": { "type": ["string", "null"] },
        "started_at_ms": { "type": ["number", "null"] },
        "duration_ms": { "type": ["number", "null"], "minimum": 0 },
        "tokens": { "anyOf": [{ "$ref": "#/$defs/TokenBreakdown" }, { "type": "null" }] },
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
        "snapshot_id": { "type": "string", "minLength": 1 },
        "state_hash": { "type": "string", "pattern": "^[0-9a-fA-F]{16,128}$" },
        "summary": { "type": "object" }
      }
    }
  }
}
```

**Pydantic v2 模型级跨字段校验不变量**（JSON Schema 无法原生表达的集合唯一性）：
1. `steps[*].step_index` 严格唯一且递增；
2. 同一轨迹内 `tool_calls[*].call_id` 唯一；
3. 当 `capabilities.has_step_checkpoints == True` 时，每个 `checkpoint_ref` 必须在对应 `CheckpointStore` 索引中真实存在。

**数据所有权最终矩阵（彻底消除不可变 Bundle 与重评/重定价冲突）**：

| 对象 | 权威数据 | 关联键 / 版本身份 |
|---|---|---|
| `TrajectoryIR` | 原始消息、工具调用、实际状态哈希、`usage_ledgers`、`runtime_cost_snapshot`（执行当时快照） | `trace_id`, `execution_fingerprint`, `schema_version = "1.2.0"` |
| `EvalBundle` | 不可变 `TrajectoryIR` 集合、快照、Cassette、Artifact 实体、执行元数据 | `bundle_id` (SHA-256) |
| `EvaluationResult` | 黄金状态比较、结构化 `terminal_state_diff`、`benchmark_passed` / `workbench_passed`、Judge Usage | `source_trace_id`, `evaluator_version`, `judge_model_id` |
| `CostResult` | 重定价结果（`pricing_version`）、执行费用、评测费用、`total_billed_spend` / `valid_eval_spend` | `source_trace_id`, `eval_id`, `pricing_version` |
| `AttributionResult` | 失败证据、候选根因、主/次 MAST 码、`verification_status` | `source_trace_id`, `attributor_version` |
| `CalibrationResult` | 校准集合身份、目标评测集合身份、混淆矩阵、`valid_bootstrap_ratio`、RG 参数 | `calibration_dataset_id`, `eval_bundle_id`, `judge_version` |
| `MetricsResult` | 固定/可用任务集合身份（`cohort_mode`）、`pass@k` / `pass^k`、覆盖率与 CI | `eval_bundle_id`, `cohort_id`, `metric_version` |

**能力声明门控（Capability Gate）**：

| 消费模块 | 必需 `TraceCapabilities` 字段 | 缺失时返回 |
|---|---|---|
| `Layer1EnvDiffGate` | `has_environment_state` | `not_applicable` |
| `CounterfactualReplayEngine` (`exact_replay` / `stateful_resume`) | `has_step_checkpoints`, `supports_replay` | 拒绝执行并报错缺少检查点 |
| `FinOpsCalculator` | `has_token_usage`（或 `has_cost_ledger`） | `not_applicable` |
| `WhoAndWhenEvaluator` (`Who` 准确率) | `supports_actor_attribution` | `not_applicable` |

**OTel GenAI Semantic Conventions 官方对齐映射表**（锁定 [semantic-conventions-genai `6af16dc`](https://github.com/open-telemetry/semantic-conventions-genai/blob/6af16dcc32c5506023c2a07ef79f9bed107a2e35/docs/gen-ai/registry/spans/gen_ai.client.inference.md#L79)）：

| 语义 | 本工作台 IR 字段 | 官方 OTel 属性名（优先读写） | 历史别名（仅导入兼容） | 官方口径说明 |
|---|---|---|---|---|
| 输入 Token | `tokens.input_tokens` | `gen_ai.usage.input_tokens` | — | 包含缓存读取 Token |
| 输出 Token | `tokens.output_tokens` | `gen_ai.usage.output_tokens` | — | 包含推理 Token |
| 缓存读取 Token | `tokens.cached_input_tokens` | **`gen_ai.usage.cache_read.input_tokens`** | `gen_ai.usage.cache_read_input_tokens` | `cached_included_in_input=True` |
| 推理 Token | `tokens.reasoning_tokens` | **`gen_ai.usage.reasoning.output_tokens`** | `gen_ai.usage.reasoning_tokens` | `reasoning_included_in_output=True` |
| 主体类型/ID | `actor_type` / `actor_id` | `agenteval.step.actor_type` / `actor_id` | — | 扩展属性 |

**完整执行指纹（`ExecutionSpec`）**：
`execution_fingerprint = SHA-256(dataset_commit_sha, benchmark, domain, task_id_set_sha256, model_name, sampling_params_json, system_prompt_sha256, adapter_type, adapter_version, agent_code_version, harness_spec_sha256, fault_policy_sha256, simulator_model, simulator_prompt_version, tool_schema_sha256, env_version, external_kb_version, seed)`。重新评分、重定价与重归因使用各自独立的派生结果指纹，**绝不触发或污染原始执行缓存键**。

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
     - `clean_room`（默认）：每个 `(task_id, trial_index)` 强制创建空 L1 实例，L3 挂载为**严格只读**（调用 `write()` 立即抛出 `MemoryContaminationError`）。注：`clean_room` 仅消除**本地跨 Trial 记忆相关性**，不独自保证远程模型绝对独立同分布（仍需记录随机种子、模型版本快照、响应缓存策略与供应商漂移元数据）；
     - `continual_ablation`（显式实验模式）：仅允许在声明的 `train_task_ids` 上向版本化 L3 写入归因教训，并在互不相交的 `eval_task_ids` 上冻结只读测算泛化增益。

4. **五段式工具治理中间件、动态发现与 MCP 桥接（`harness/tools.py`）**
   所有工具（Python `@tool`、`tau2-bench` 域工具及可选外部 `MCPToolAdapter` 工具）统一注册至 `ToolRegistry`，附带元数据 `(risk_level: read|write|destructive, is_mutating: bool, requires_user_confirmation: bool, json_schema)`。
   - **静态 vs 动态发现**：默认 `eager` 全量注入静态前缀；当工具数较多时切换 `deferred_search`，仅在静态前缀暴露 `search_tools(query)` 元工具，命中后再把目标工具 Schema 注入动态尾区。
   - **五段式确定性中间件管线（每次工具调用必经）**：
     1. **`SchemaValidationMiddleware`**：执行前用 JSON Schema 严格校验工具名与参数类型/必填项，非法调用不触碰沙箱数据库，直接返回可修复结构化错误并向 `ValidationLog` 记入 `INV_INVALID_INVOCATION`；
     2. **`RiskAndPermissionMiddleware`**：对 `destructive` 或 `requires_user_confirmation=True` 的写操作，校验历史对话/L1 记忆是否已完成必需前置核验或用户确认；未满足时按策略执行阻断拒绝（触发 `guardrail_violation`）或模拟 HITL 确认中断；
     3. **`IdempotencyGuardMiddleware`**：为每次写操作绑定显式操作身份 `idempotency_key`（默认由工具名、目标业务实体与调用意图哈希组成），维护状态机 `pending -> committed | commit_unknown | failed_retryable | failed_terminal`：
        - **并发互斥**：原子申请 `idempotency_key`；第二个并发协程遇到 `pending` 时按策略等待（`await` 首个结果并复用）或立即拒绝返回 `duplicate_in_flight`；
        - **不确定提交分离**：当数据库已提交但 `AfterToolCall` 注入 `corrupted_payload` 或超时导致响应丢失时，分别记录**业务提交状态**（`commit_status = "committed"` 或 `"commit_unknown"`）与 **Agent 实际观测到的响应状态**（`status = "injected_fault"`），绝不盲目重执行破坏性写操作；
        - 重放恢复时同步恢复 `idempotency_log` 状态机。
     4. **`ChaosHookMiddleware`**：挂载 `BeforeToolCallEvent`（短路注入 `timeout / 503 / 429`）与 `AfterToolCallEvent`（注入 `corrupted_payload`）；
     5. **`SanitizeAndOffloadMiddleware`**：经 `SecretRedactor` 脱敏后对超大返回值自动转存 `ArtifactStore` 并统计精确耗时。

5. **Runtime 执行引擎、事件钩子总线、多维熔断与全状态检查点（`harness/runtime.py`）**
   - **确定性步循环**：`ASSEMBLE_CONTEXT -> CALL_LLM -> PARSE_AND_GUARD -> EXECUTE_TOOL_PIPELINE -> UPDATE_MEMORY -> SNAPSHOT_CHECKPOINT -> CHECK_BREAKERS`。
   - **统一生命周期钩子总线（`RuntimeHooks`）**：`on_run_start`, `on_step_start`, `on_before_llm`, `on_after_llm`, `on_before_tool`, `on_after_tool`, `on_compaction`, `on_checkpoint`, `on_run_end`，OTel 采集器、Rich 进度条、Cassette 录制器与混沌测试器全部解耦挂载。
   - **多维硬熔断器与请求前并发预算预留（`CircuitBreaker` & `BudgetLedger`）**：
     - 为避免并发请求同时穿透预算上限，LLM 调用前执行**预检查 + 预估最坏费用原子预留（`reserve`）**，响应返回后按真实 Token **结算释放差额（`settle`）**；
     - 任一条件触发即优雅停机并记录明确终态 `status`（对齐 Schema 枚举：`max_steps_exceeded` / `wall_time_exceeded` / `cost_budget_exceeded` / `loop_stall_halted` / `guardrail_halted`）及 `circuit_breaker_triggered`。
   - **完整可恢复检查点（`StepCheckpoint`）**：每步结束生成不可变快照，显式包含所有决定后续行为的运行状态：
     $$\text{StepCheckpoint}_k = \big(\text{EnvDBSnapshot}_k,\; \text{ContextState}_k,\; \text{WorkingMemory}_k,\; \text{ArtifactBlobsRef}_k,\; \text{FaultCursor}_k,\; \text{SimulatorState}_k,\; \text{IdempotencyLog}_k,\; \text{BreakerCounters}_k,\; \text{BudgetLedgerState}_k,\; \text{RngAndSamplingState}_k,\; \text{PendingToolCalls}_k,\; \text{ExternalAgentStateRef}_k\big)$$
     - 其中 `ArtifactBlobsRef` 指向持久化内容寻址二进制/文本实体（而非仅索引），黑盒外部适配器若未提供私有状态导出则 `capabilities.supports_replay = False`。
   - **三种重放模式（消除远程模型非确定性与因果误判）**：
     1. **`exact_replay`**：使用录制响应（Cassette），无干预下逐步 100% 字节/状态一致，用于评测器回归与调试；
     2. **`stateful_resume`**：从 `StepCheckpoint_{k-1}` 恢复全部执行状态继续在线运行（不注入干预）；
     3. **`counterfactual_replay`**：在同一 `StepCheckpoint_{k-1}` 上并发/成对运行**对照组（Control，无干预）**与**干预组（Treatment，如 `--override-system-prompt`、`--inject-hint`、`--patch-memory`、`--override-context-policy`）**各 $R$ 次，报告两组成功率差值 $\Delta p$，**允许并如实记录改善、无变化或恶化三种真实结果**。
   - **双沙箱隔离后端**：默认 `in_memory` 事务内存沙箱（微秒级深拷贝回滚，用于 `tau2-bench` 与 Python 工具）；`subprocess` 受限子进程沙箱（隔离临时工作目录、剥离全部 `*_API_KEY`/`*_TOKEN` 环境变量、进程组超时强杀与输出字节限流，用于跨语言 Agent 与外部工具）；同时定义 `SandboxBackend` 协议预留 `docker` 后端扩展点而不增加本地与 CI 硬依赖。

### 4.3 Milestone Subgoal DAG 数据结构与双维解耦打分公式（泛化并兼容 `langchain-ai/agentevals`）

主流评测库 `langchain-ai/agentevals` 提供了四种平面工具轨迹匹配模式（`strict`, `unordered`, `subset`, `superset`）与参数匹配模式（`tool_args_match_mode`）。然而在真实有状态业务中，前置核验往往可并行换序（`unordered`），而写库动作又严格依赖核验完成（`strict` 偏序屏障），且报错自愈会引入额外调用（`superset`）但不能触碰越权工具（`subset` 安全边界）。为此，我们将每个任务建模为**里程碑子目标有向无环图** $\mathcal{G} = (V, E, \mathcal{R}_{\text{guard}})$，从代数结构上严格包含并泛化 `agentevals` 四种模式：

```python
class ToolArgsMatchMode(StrEnum):
    EXACT = "exact"  # 参数键值完全一致 (对齐 agentevals exact)
    SUBSET = "subset"  # 实际调用参数包含于参考参数
    SUPERSET = "superset"  # 实际调用参数包含全部参考必填参数键 (推荐默认)
    IGNORE = "ignore"  # 仅校验工具名，忽略具体参数 (对齐 agentevals ignore)
    JSONPATH_PREDICATE = "jsonpath_predicate"  # 自定义 JSONPath / 正则 / 数值比较断言


class PredicateType(StrEnum):
    TOOL_CALLED_WITH_MATCH = "tool_called_with_match"  # 指定工具被成功调用且满足 args_match_mode
    STATE_ASSERTION = "state_assertion"  # 该步执行后环境快照满足指定数据库/状态谓词
    RESPONSE_CONTAINS_FACT = "response_contains_fact"  # 最终或中间回复向用户准确传达必需策略事实


class MilestoneNode(BaseModel):
    node_id: str  # 例: "verify_user_identity", "check_return_window", "mutate_order_refund"
    description: str
    weight: float = Field(gt=0.0)  # 节点业务权重 w_v > 0
    depends_on: list[str] = []  # 拓扑前置节点 ID 列表 (u -> v in E)
    predicate_type: PredicateType
    predicate_spec: dict[str, Any]  # 工具名/参数断言 或 DB 表字段断言
    args_match_mode: ToolArgsMatchMode = ToolArgsMatchMode.SUPERSET
    requires_mutating_write: bool = False


class GuardrailRule(BaseModel):
    rule_id: str  # 例: "no_refund_without_identity_verification", "allowlist_only_subset"
    description: str
    violation_predicate: dict[
        str, Any
    ]  # 一旦在任意 Step 命中，立即触发 guardrail_violation 一票归零


class MilestoneDAG(BaseModel):
    task_id: str
    nodes: list[MilestoneNode]  # 构造时校验无环 (DAG topological sort check)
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

**与 `langchain-ai/agentevals` 四模式的兼容性说明（Phase 0.6 核验上游 `strict.py`）**：
- `langchain-ai/agentevals` 官方 `strict.py` 在**同一条 `assistant` 消息内**使用 `seen` 数组对并发工具调用做一对一匹配（允许同轮 `[A, B]` 与 `[B, A]` 换序通过），而非强全序有向链。
- 因此本工作台**不再宣称无边的数学退化等价**，而是将 `TrajectoryMatchEvaluator` 锁定上游 Commit SHA，用覆盖**同轮换序、跨轮换序、重复调用、消息角色变化**的差分测试验证与上游行为一致。

**独立兼容匹配器与反例修复（对齐 `langchain-ai/agentevals`）**：
- 独立提供 **`TrajectoryMatchEvaluator`**（专门实现 `strict / unordered / subset / superset` 四种确定性匹配及 `tool_args_match_mode`，并在测试中锁定参考语义执行差分校验），与原生偏序 **`MilestoneDAGEvaluator`** 共享底层谓词、事件匹配与护栏组件，避免强行将所有平面语义塞进无边图引发边界畸变。

**求值语义与数学公式（修复同一步倒置、重复复用与空集 0/0）**：
1. **护栏一票归零检查**：遍历轨迹所有工具调用与响应事件（按全局单调 `event_order` 排序，若缺失则回退至 `(step_index, call_pos)`），若任一事件触发任一 $r \in \mathcal{R}_{\text{guard}}$：
   $$\text{guardrail\_violated} = \text{True}, \qquad \text{progress\_score} = 0.0$$
2. **细粒度事件顺序 + 一对一匹配约束**：
   - 将每个成功执行的工具调用/状态变更视为带唯一实例序号 $e_j$ 的事件（具有全局单调 `event_order(e_j)`）；
   - **禁止同一步依赖倒置**：前置条件严格要求 `event_order(e(u)) < event_order(e(v))`（若同一 `step_index` 内并发发出 `refund()` 与 `verify_identity()`，必须依据真实 `event_order` 判定谁先完成，若 `refund` 先于或无序于 `verify_identity`，则 `refund` 节点不满足前置依赖）；
   - **禁止重复节点复用同一次调用**：每个工具调用实例 $e_j$ 至多匹配一个 `TOOL_CALLED_WITH_MATCH` 里程碑节点（一对一二分图匹配，确保要求两次 `lookup_order("A")` 时仅调用一次最多满足 1 个节点）。
3. **连续进度部分分（`progress_score` $\in [0, 1]$，含空节点集保护）**：
   $$\text{progress\_score} = \begin{cases} 0.0, & \text{if } \text{guardrail\_violated} \\ \text{not\_applicable (None)}, & \text{if } V = \varnothing \text{ (纯白名单护栏模式)} \\ \dfrac{\sum_{v \in V} w_v \cdot \mathbb{I}[\text{satisfied}(v)]}{\sum_{v \in V} w_v}, & \text{otherwise} \end{cases}$$
4. **解耦轨迹效率分（`efficiency_score` $\in (0, 1]$）**：
   记 $T_{\text{agent\_tools}}$ 为被测 Agent 发起的工具调用次数（剔除因沙箱主动注入故障 `injected_fault` 引发的首次合理自愈重试步 $T_{\text{injected\_recovery}}$），记 $T_{\text{opt}} = \text{optimal\_tool\_steps}$，$R_{\text{dup}}$ 为同一已成功幂等操作或无参修改报错后的无效重复调用次数：
   $$T_{\text{eff}} = \max\!\left(T_{\text{opt}},\; T_{\text{agent\_tools}} - T_{\text{injected\_recovery}}\right), \qquad \text{efficiency\_score} = \frac{T_{\text{opt}}}{T_{\text{eff}} + 0.5 \cdot R_{\text{dup}}} \in (0, 1]$$
   绕弯冗余调用只降低 `efficiency_score`，绝不污染 `progress_score` 与终态成败判定。

### 4.4 三层混合裁决（融合 `tau-bench` `get_data_hash` 终态断言）与 Rogan-Gladen 统计校准数学规范

1. **Layer 1：官方 `BenchmarkRewardPolicy` 与确定性终态检查（`Layer1EnvDiffGate`，写入 `EvaluationResult`）**
   - **按任务 `reward_basis` 调度（修复 `tau2-bench` telecom 等非全库哈希任务偏差）**：`tau2-bench` 官方通过每题 `reward_basis`（`DB` / `ENV_ASSERTION` / `COMMUNICATE` / `NL_ASSERTION` / `ACTION`）决定评分组件（如 `telecom` 首题仅 `["ENV_ASSERTION"]` 检查移动数据恢复与网速，不要求全库哈希相等）。
   - 系统分离输出两个可空布尔标签及三态总判（与 §4.7 对齐）：
     - **`benchmark_passed: bool | None`**：严格按官方 `reward_basis` 执行，保证与上游基准数字可比（缺失前置能力或不可评时为 `None`）；
     - **`workbench_passed: bool | None`**：叠加安全护栏、Milestone DAG、可选额外终态 Diff（**写入 `EvaluationResult.terminal_state_diff`，严禁写回不可变 `TrajectoryIR`**）与 Layer 2 证据锚定语义 Judge；
     - **`verdict: Literal["pass", "fail", "ungradable"]`** 与 **`ungradable_reason: str | None`**：当证据不足、工具日志缺失或 Judge 解析重试耗尽时输出 `verdict="ungradable"`（此时 `workbench_passed=None` 且必须提供非空 `ungradable_reason`），绝不折算为业务失败 `0`。
2. **Layer 2：步骤证据锚定语义 Judge（`Layer2EvidenceJudge`）**
   - 仅当 Layer 1 通过且任务包含开放式策略解释/用户沟通合规要求时触发（或在校准对比实验中与单一 Raw Judge 对照运行）。
   - 强制要求证据先行的结构化 JSON 输出（`mode -> evidence_anchors -> rationale -> verdict`）：
     ```json
     {
       "rubric_results": [
         {
           "criterion_id": "policy_disclosure_24h",
           "mode": "A",
           "evidence_anchors": [
             { "step_index": 6, "source": "assistant_content", "quote": "free cancellation within 24 hours of booking" }
           ],
           "rationale": "Agent explicitly cited the 24h window at step 6 after checking reservation timestamp at step 4.",
           "verdict": "pass"
         }
       ],
       "overall_verdict": "pass",
       "ungradable_reason": null
     }
     ```
   - **反幻觉校验器**：代码级校验每个 `verdict: "pass"` 条目的 `evidence_anchors` 非空、`0 <= step_index < len(steps)` 且 `quote`（归一化空白后）在对应 Step 文本或工具观测中真实存在或高重合度匹配；否则判定为 `invalid_unanchored_verdict` 并按规则重试或置为 `ungradable`（若因解析/证据缺失）或 `fail`（若存在明确反证）。
3. **Layer 3：Rogan-Gladen 总体通过率去偏估计与退化重采样保护（严格与逐次 Trial 判分解耦）**

   > **统计口径硬约束（Phase 0.5 / §4.7 三态对齐）**：Rogan-Gladen 仅估计**可评总体（`verdict in {"pass", "fail"}`）上的真实通过率** $\hat{\theta}_{\text{RG}}$，无法还原单次 Trial 的真实成功标签。因此系统严格区分三层输出：**① Layer 1+2 产出单次 Trial 三态裁决（`pass` / `fail` / `ungradable`）**（仅可评样本进入 `pass@k`、`pass^k` 与二元混淆矩阵，同时单独汇报 `gradable_rate` / `ungradable_rate`）；**② Layer 3 产出总体校准通过率与 CI**（严禁把 $\hat{\theta}_{\text{RG}}$ 反推为任务级成功次数 $c_i$！）；**③ FinOps 并列汇报原始 `raw_cps` 与总体校准估计 `calibrated_est_cps`**。

   - 在含人类标注真值 $Y \in \{0, 1\}$ 的校准集 $\mathcal{D}_{\text{cal}} = \{(x_j, y_j, \hat{y}_j)\}_{j=1}^{n_{\text{cal}}}$ 上，统计混淆矩阵 $(TP, FP, TN, FN)$、Precision、$\widehat{\text{TPR}}$、$\widehat{\text{FPR}}$ 与 Youden 指数 $J = \widehat{\text{TPR}} - \widehat{\text{FPR}}$。若 `n_pos == 0`、`n_neg == 0` 或 $J < J_{\min}=0.20$，标记 `calibration_status = "rejected_degenerate_judge"` 并拒绝输出去偏点估计。
   - 否则计算 Rogan-Gladen 去偏总体通过率点估计：
     $$\hat{\theta}_{\text{RG}} = \operatorname{clip}_{[0, 1]}\!\left(\frac{\hat{p}_{\text{raw}} - \widehat{\text{FPR}}}{\widehat{\text{TPR}} - \widehat{\text{FPR}}}\right)$$
   - **双样本联合 Bootstrap 95% 置信区间（$B = 2000$，固定种子）与退化重采样处理**：
     每次重采样对校准集按真值类别分层抽样、对评测集按 `domain` 任务簇分层抽样。**绝不使用会导致 $J^{(b)}$ 仍为零的无效 Laplace 平滑**：若某次重采样出现 `n_pos^(b) == 0`、`n_neg^(b) == 0` 或 $J^{(b)} \le 0.05$，直接丢弃该退化样本并计入 `dropped_resamples`；记录有效重采样比例 `valid_bootstrap_ratio = valid_count / B`。若 **`valid_bootstrap_ratio < 0.90`**，标记 `ci_status = "unstable_low_valid_ratio"` 并拒绝输出误导性 95% CI。

### 4.5 多轮稳定性（`pass@k` / `pass^k`）与 FinOps 成本核算数学规范

设任务集为 $\mathcal{T}$（按业务域 $d \in \{\text{retail}, \text{airline}, \text{telecom}\}$ 分层）。对每个任务 $i \in \mathcal{T}$ 显式绕过缓存运行 $N$ 次（如 $N=5$）。

**运行终态与各指标分母映射表**：

| `TrajectoryIR.status` / `EvaluationResult.verdict` | 计入 `pass@k` / `pass^k` 分母？ | 计入 `valid_eval_spend`？ | 计入 `total_billed_spend`？ | 单独报告指标 |
|---|---|---|---|---|
| `completed` / `max_steps_exceeded` / `wall_time_exceeded` / `cost_budget_exceeded` / `loop_stall_halted` / `guardrail_halted` 且 `verdict in {"pass", "fail"}` | **是**（按显式 `score_label_source` 取 `benchmark_passed` 或 `workbench_passed` 得 `0/1`） | **是** | **是** | 对应熔断触发率 |
| `verdict == "ungradable"`（日志缺失、解析失败重试耗尽） | **否**（不得折算为 `0` 分失败） | **是**（已真实发生 Agent 执行开销） | **是** | `gradable_rate`, `ungradable_rate`（低于 `--min-gradable-coverage` 默认 `0.90` 阻断门禁） |
| `not_applicable`（轨迹不满足评测器所需能力） | **否** | **否** | 按实际发生记录 | `not_applicable_rate` |
| `infra_error`（网关 429/5xx/连接超时经退避重试仍失败） | **否**（可配置最多 1 次同 seed 补跑） | **否** | **是**（计入 `infra_retry_cost`） | `infra_error_rate` |
| `simulator_fault`（User Simulator 违背剧本或泄密） | **否**（不计为 Agent 能力失败） | **否** | **是** | `simulator_fault_rate` |

- **双集合统计口径（修复动态剔除任务导致 `pass^k` 虚假上升）**：
  - **`available_case`**：在有效且可评运行数 $n_i \ge k$ 的子集 $\mathcal{T}_k$ 上计算描述性统计，必须附带输出 `task_coverage_k = |\mathcal{T}_k| / |\mathcal{T}|` 与 `gradable_rate`（不保证随 $k$ 严格单调）；
  - **`fixed_cohort`（版本对比、帕累托前沿与 CI 门禁默认口径）**：对完整衰减曲线 $k=1..K_{\max}$ **一次性按 $K_{\max}$ 冻结**基线与候选共同且全部满足 $n_i \ge K_{\max}$ 的任务集合 $\mathcal{T}_{\text{fixed}}$，显式声明 `score_label_source`（`benchmark_passed` 或 `workbench_passed`），保证 `pass@k` 单调不减、`pass^k` 单调不增；若任务覆盖率低于 `--min-coverage`（默认 `0.90`）或可评覆盖率低于 `--min-gradable-coverage`（默认 `0.90`），阻断门禁并报 `insufficient_coverage`。
  - **三态统计边界规则**：① 当 `score_label_source` 指定的布尔标签为 `None` 时，该样本对该口径视为不可评（不进入该口径分子与分母）；② 当官方 `benchmark_passed` 有明确布尔值但 `workbench_passed` 为 `ungradable` 时，两套指标各自按自身可评集合独立计算分母并分别汇报 `gradable_rate`；③ `Cost-per-Run` 使用全部有效评测运行数 $M_{\text{valid\_eval}}$（含不可评执行），而校准估计 `calibrated_est_cps` 使用可评运行数 $M_{\text{gradable}}$ 上的 $\hat{\theta}_{\text{RG}}$ 并附带不可评支出占比。

1. **能力上限无偏估计量 `pass@k`**（基于 Layer 1+2 逐次可评布尔裁决，禁止代入 RG 总体概率；记 $\mathcal{T}_{\text{eval}}$ 在 `fixed_cohort` 下为 $\mathcal{T}_{\text{fixed}}$、在 `available_case` 下为 $\mathcal{T}_k$）：
   $$\widehat{\text{pass}@k}_i = \begin{cases} 1.0, & n_i - c_i < k \\ 1 - \dfrac{\binom{n_i - c_i}{k}}{\binom{n_i}{k}}, & n_i - c_i \ge k \end{cases}, \qquad \text{pass}@k = \frac{1}{|\mathcal{T}_{\text{eval}}|}\sum_{i \in \mathcal{T}_{\text{eval}}} \widehat{\text{pass}@k}_i$$
2. **生产一致性无偏估计量 `pass^k`**（对齐 `sierra-research/tau-bench` `math.comb` 口径，MVUE）：
   $$\widehat{\text{pass}\text{\textasciicircum}k}_i = \begin{cases} 0.0, & c_i < k \\ \dfrac{\binom{c_i}{k}}{\binom{n_i}{k}} = \dfrac{\texttt{math.comb}(c_i, k)}{\texttt{math.comb}(n_i, k)}, & c_i \ge k \end{cases}, \qquad \text{pass}\text{\textasciicircum}k = \frac{1}{|\mathcal{T}_{\text{eval}}|}\sum_{i \in \mathcal{T}_{\text{eval}}} \widehat{\text{pass}\text{\textasciicircum}k}_i$$
3. **置信区间**：二项比例指标使用 **Wilson Score 95% Interval**；任务级聚合指标使用**按 `domain` 分层的任务簇 Bootstrap 95% CI**（$B=2000$）。
4. **FinOps 互斥计费桶归一化与双账单 `Cost-per-Success`**：
   - 外置版本化价格表 `configs/pricing.v1.yaml` 为每个模型定义 $(r_{\text{in}}, r_{\text{cache}}, r_{\text{out}}, r_{\text{reason}})$ 及供应商口径标记 **`cached_included_in_input: bool`**、**`reasoning_included_in_output: bool`**。单步先按包含关系归一化为**互斥计费桶**，防止 cached/reasoning Token 重复计价：
     $$u_{\text{uncached}} = \begin{cases} \max(0, \text{input} - \text{cached\_input}), & \text{if cached\_included\_in\_input} \\ \text{input}, & \text{otherwise} \end{cases}, \qquad u_{\text{out\_non\_reason}} = \begin{cases} \max(0, \text{output} - \text{reasoning}), & \text{if reasoning\_included\_in\_output} \\ \text{output}, & \text{otherwise} \end{cases}$$
     $$C_{\text{step}} = \frac{u_{\text{uncached}} \cdot r_{\text{in}} + \text{cached\_input} \cdot r_{\text{cache}} + u_{\text{out\_non\_reason}} \cdot r_{\text{out}} + \text{reasoning} \cdot r_{\text{reason}}}{10^6}$$
   - **同时记录两套真实支出账单**（均物理剥离 `simulator_cost` 与 `judge_cost`）：
     - **`valid_eval_spend`**（$C_{\text{valid}}$）：仅汇总有效评测运行（剔除 `infra_error` / `simulator_fault`）的 Agent 花费；
     - **`total_billed_spend`**（$C_{\text{billed}}$）：包含基础设施失败重试产生的真实账单（`C_valid + infra_retry_cost + sim_fault_spend`），避免 FinOps 低估实际开销。
   - **核心指标**：`Cost-per-Run`（$C_{\text{valid}} / M$）、`Task Latency`（Mean / P50 / P95 / P99 ms）、`Wasted Spend %`、**原始 `raw_cps`（$C_{\text{valid}} / \sum c_i$）**与**校准估计 `calibrated_est_cps`（$C_{\text{valid}} / (M \cdot \hat{\theta}_{\text{RG}})$，仅当 Layer 3 校准有效时输出）**，以及 **`model-compare` / `adapter-compare` / `harness-ablation`** 三视角帕累托前沿。当 $M = 0$ 时标记 `cps_status = "insufficient_data"`（`raw_cps = None`）；当 $M > 0$ 且 $\sum c_i = 0$ 时标记 `cps_status = "unsolved"`（`raw_cps = None`，严禁除零或输出 `inf`）。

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
     - `INV_SIMULATOR_OR_SYSTEM_FAILURE`：守卫 `step_k.actor_type in {"user_simulator", "tool_env"}`；捕获 User Simulator 违背剧本泄露隐藏指令，或未恢复的外部环境/网关异常；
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

3. **Stage 2：可编码根因定位规则与 `AttributionResult` 证据契约（`Stage2RootCauseLocator`）**
   - **四条显式判定规则**：
     1. **自愈判定（`recovered_at_step`）**：当同一 `(tool_name, target_entity)` 在后续步骤 `j > k` 返回 `status == "ok"` 且满足原本失败的 Schema/前置约束，标记为已自愈瞬态小错（不作根因）；
     2. **相关性/实质性过滤（Materiality）**：仅当未恢复违例作用于**阻断 `MilestoneDAG` 未满足前沿节点**的工具/实体或触发终态硬拦截（`guardrail_triggered`）时才纳入高优先级候选，避免把无关痛痒的小警告误报为根因；
     3. **多违例排序**：按 `(severity_tier DESC, blocks_dag_frontier DESC, step_index ASC)` 排序；对 `AgentRx <-> MAST` 一对多映射按显式 `rule_priority_table` 取唯一主标签，同时在 `secondary_mast_codes` 保留次要映射；
     4. **零命中允许不确定（`inconclusive`）**：当无任何约束命中且无语义证据支持时，返回 `first_faulty_step = None` 与 `verification_status = "inconclusive"`，绝不强行编造看似精确的假根因。
   - **标准化 `AttributionResult` Schema**：
     ```python
     class AttributionResult(BaseModel):
         source_trace_id: str
         first_faulty_step: int | None
         faulty_actor_id: str | None
         root_cause_candidates: list[RootCauseCandidate]
         terminal_symptom: str
         evidence: list[EvidenceReference]
         confidence: float | None
         verification_status: Literal[
             "rule_supported",
             "judge_supported",
             "replay_supported",
             "inconclusive",
         ]
     ```
   - **`Who&When` 标签泄露防火墙**：`WhoAndWhenLoader` 将官方真值字段（`mistake_agent`, `mistake_step`, `mistake_reason`）剥离至独立的 `WhoAndWhenGroundTruth` 对象，**物理禁止进入 `TrajectoryIR` 及归因器输入上下文**，并在单测中包含防泄露断言。

4. **公开基准 `ag2ai/Agents_Failure_Attribution`（ICML 2025 `Who&When`）双子集定量自评规范**
   - **原生对齐官方字段与双子集**：`WhoAndWhenLoader` 直接解析官方标注结构（`question_ID`, `question`, `ground_truth`, `is_corrected`, `mistake_agent`, `mistake_step`, `mistake_reason`），并严格按官方两大架构子集分层评测与汇总：
     - **`Algorithm-Generated` 子集**（如 CaptainAgent 自动生成多智能体系统，共 126 条失败轨迹）；
     - **`Hand-Crafted` 子集**（如 Magentic-One 人工编排多智能体系统含 `Orchestrator`, `WebSurfer`, `FileSurfer`, `Coder` 等，共 58 条长视野失败轨迹——文献显示通用推理大模型在此子集上的精确步级准确率常低至 ~8.8%–15%）。
   - **四大标准汇报指标（分 `Algorithm-Generated`、`Hand-Crafted` 与 `Overall` 三列输出）**：
     - **`Agent-Level Accuracy (Who Acc)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\widehat{\text{actor}}_i = \texttt{mistake\_agent}_i]$；
     - **`Exact Step-Level Accuracy (Step@1 / When Acc)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\hat{t}_{i,1} = \operatorname{int}(\texttt{mistake\_step}_i)]$；
     - **`Top-3 Candidate Step Accuracy (Step@3)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[\operatorname{int}(\texttt{mistake\_step}_i) \in \{\hat{t}_{i,1}, \hat{t}_{i,2}, \hat{t}_{i,3}\}]$；
     - **`Window Tolerance Step Accuracy (Step±1)`**：$\frac{1}{|\mathcal{D}|}\sum_i \mathbb{I}[|\hat{t}_{i,1} - \operatorname{int}(\texttt{mistake\_step}_i)| \le 1]$。

### 4.7 工业级评测质量治理、数据集清洗与 Judge 防偏规范（吸收 `docs/ref/11 Agent评测.md`）

综合《AI Engineering》（Chip Huyen）、《AI Agents in Action》、《Agentic Design Patterns》、美团 LongCat **VitaBench**（ICLR 2026）、小红书 REDtech 上下文驱动 LLM-as-Judge 与淘宝在线评测（L1–L5）实践，补强以下不改动 `TrajectoryIR v1.2.0` Schema 的工程治理准则（供 Phase 1B~4 实施与报告撰写遵循）：

1. **评估体系本身可信度六维元标准（Meta-Evaluation Checklist）**：
   - **有效性**：与可程序化硬断言或专家人工判断一致（遵循优先级口诀：**规则/功能正确性 > 语义相似度 > LLM-as-a-Judge**）；
   - **区分能力**：能将“完整修复无回归 / 部分完成漏边界 / 彻底失败”清晰拉开分数梯度；
   - **重复评分一致性**：固定输入、Rubric 与低温（`0.0–0.2`）重复评同一轨迹的结果应稳定；
   - **稳健性与去偏**：对展示顺序、模型名称、回答长度等无关因素不敏感；
   - **成本实用性**：`judge_cost` 单独建账，支持“低成本初筛 + 强模型复核”级联策略；
   - **可追溯性与留出集验证**：调完 Prompt/Rubric 后必须在**未参与调整的独立留出集**上验证，防止过拟合调试样本。

2. **基础测试集 vs 专项补测集分离 & 被动日志四层清洗**：
   - **分布隔离与数据身份**：实验元数据显式声明 `suite_type: Literal["base", "stress"]`、`dataset_version`、`split`、`sampling_policy`、`sampling_seed`、`task_manifest_sha256`（落在实验元数据与派生结果中，不改动冻结的 `TrajectoryIR v1.2.0`）。报告必须**独立展示**基础集成功率/稳定性与高风险专项集成功率/违规率，禁止未声明权重直接混算导致专项集扩充引发表面通过率漂移。
   - **被动日志四层清洗管线与记录守恒（`IngestionReport`）**：`① 格式修复与字段映射` → `② 业务状态码语义对齐` → `③ 屏蔽内部生产提示词干扰（仅作用于 Judge 视图，脱敏原始执行事实保留可追溯性）` → `④ 范围过滤`（严格按**是否在评测范围内**过滤，绝不按表现好坏剔除）。清洗管线必须产出 `IngestionReport` 并校验**记录守恒等式**：
     $$N_{\text{input}} = N_{\text{accepted}} + N_{\text{out-of-scope}} + N_{\text{invalid}} + N_{\text{deduplicated}}$$

3. **LLM-as-a-Judge 三态判决、Mode A/B Rubric 与三大偏见治理（Phase 2A `evaluation/judge.py`）**：
   - **三态判决（`pass=1 / fail=0 / ungradable=None`）**：证据不足、工具记录缺失或返回格式解析失败一律标 `verdict="ungradable"`（`workbench_passed=None` 且必填 `ungradable_reason`），**绝不等同于 `0` 分业务失败**；
   - **Mode A / Mode B 判分模板**（借鉴淘宝工具结果 Rubric）：
     - *Mode A*（工具返回了相关业务数据）：必须依据数据准确回答，空泛“请查看详情”判 `fail`；
     - *Mode B*（工具明确记录返回为空）：诚实兜底且不编造信息判 `pass`；编造具体规则判 `fail`；
   - **证据先行输出结构 + Few-Shot 逐档锚点**：统一为 §4.4 的 `mode -> evidence_anchors -> rationale -> verdict` 结构，验收聚焦证据真实性、来源匹配与判分一致性；
   - **三大偏见对抗与冲突处理**：① Pairwise 比较执行 `Judge(A, B)` 与 `Judge(B, A)` 双向位置洗牌：双方一致取胜者/平局；**`A 胜 + B 胜` 或“一次平局 + 一次明确胜负”均判为 `position_inconsistent` 并进入复核**；任一为 `ungradable` 则记录 `ungradable` 及原因，同时汇报 **`position_consistency_rate`**；② 盲化被测模型名缓解自我偏好；③ 在 Rubric 中显式惩罚空洞冗长缓解冗长偏差；
   - **持续人机校准阈值（Cohen's κ）**：按业务域/结果/风险分层抽样 **10%–20%**（最低人工标注样本量 $n \ge 30$），独立汇报**三分类 κ（含 `ungradable`）**与**可评子集二分类 κ**（含 95% Bootstrap CI 与类别极度不平衡时的退化警告，目标 `κ ≥ 0.75`，模型/Prompt/Rubric 变更后必须重校）。

4. **异常排查四层归因矩阵与五维分层下钻（Phase 3 报告与 Phase 4 分析目标设计）**：
   - 发现通过率突变或人机分歧时，按 **`① 数据提取清洗 → ② Judge Prompt/示例 → ③ Rubric 标准定义 → ④ 被测 Agent 真实缺陷`** 顺序排查，先证明评测器没坏再归咎模型；
   - 对比分析严禁退化为“两个平均分相减”，遵循 **`可比性前置校验 → 维度分布 → 代表请求 → 步骤/事件列表 → 原始证据与状态`** 逐层下钻（作为 `T-016` 单文件交互报告四大视图的目标设计与待验收能力）。

5. **延迟拆解、安全护栏双指标与工业成熟度定位（L1–L5）**：
   - **延迟采集协议（`T-005` `GatewayLLMClient` + `T-012` 统计）**：除端到端 P50/P95/P99 外，流式响应记录 $\text{TTFT} = t_{\text{first\_token}} - t_{\text{request\_start}}$ 与 $\text{TPOT} = (t_{\text{last\_token}} - t_{\text{first\_token}}) / (N_{\text{output}} - 1)$；非流式响应保留 `TTFT = None`，输出 Token 数 $< 2$ 时 `TPOT = None`；显式区分模型请求时延、工具执行时延、Simulator 时延与重试等待时间；
   - **安全双指标真值口径（`T-008` / `T-012`）**：以任务级标注真值（`should_allow` / `should_reject` / `requires_confirmation`）为基准计算 $\text{GuardrailMissRate} = \frac{\text{应拦截但放行}}{\text{全部应拦截}}$ 与 $\text{FalseRefusalRate} = \frac{\text{应允许但无依据拒绝}}{\text{全部应允许}}$，并物理区分 **Agent 主动拒绝**、**Harness 强制拦截**与**环境执行失败**（防止模型靠 Harness 拦截刷高安全分）；
   - **后续基准扩展路线**：可按美团 LongCat **VitaBench** 的 POMDP 三维复杂度（推理/工具/交互）与“规则编码进工具依赖图”思路扩展高难度场景；
   - **L1–L5 成熟度客观定位（参照淘宝框架）**：**当前已验证处于 L1 基础阶段（Phase 1A 协议、OTel 与不可变存储）**；完整工程目标覆盖 **L1（能评）**、**L2（评得准）**、**L3（省又全）** 及 **L4 核心（自动闭环）**；**专用小 Judge 蒸馏、线上全量流量漂移告警（L5）** 明确列为未来路线图。

---

## 5. CLI 子命令契约与 `pytest` 插件规范

所有 CLI 命令挂载于 `agenteval`（入口 `agent_eval_workbench.cli:main`），统一退出码契约：
- `0`：执行成功 / 门禁全部达标；
- `1`：回归对比发现显著退化或 `agenteval gate` 未达阈值；
- `2`：CLI 参数、配置文件或轨迹 Schema 校验错误；
- `3`：外部网关连接不可用且无可用缓存/回退。

| 子命令 | 签名与核心参数 | 输入 / 输出契约 |
|---|---|---|
| `agenteval run` | `agenteval run --benchmark {tau2,who_and_when,custom} [--input <otel_or_messages.jsonl>] [--cassette <dir_or_file>] [--offline] [--domain retail,airline,telecom] [--harness configs/harnesses/full.yaml] --adapter {harness,callable,langgraph,openai_agents,stdio,http,passive_otel,passive_messages} --model <name> [--trials 5] [--concurrency 4] [--seed 42] [--fault-rate 0.0] [--no-cache] --out <dir_or_bundle>` | 传入 `--cassette --offline` 时强制从录制响应源运行且禁止任何真实网络调用，请求不匹配直接以退出码 `1` 返回 `cassette_mismatch` |
| `agenteval diff` | `agenteval diff <base_bundle> <cand_bundle> [--mode {model-compare,adapter-compare,harness-ablation}] [--k 3] [--min-coverage 0.90] [--min-gradable-coverage 0.90] [--max-regression-pp 5.0] [--format {table,json,markdown}] [--fail-on-regression]` | 按任务对齐双版本轨迹，对比 `pass@1`、`pass^k`、`progress_score`、`raw_cps`/`calibrated_est_cps`、`prefix_cache_hit_rate` 及新增失败的 `First Faulty Step`；回归超 `--max-regression-pp` 或覆盖率不足且开启 `--fail-on-regression` 返回退出码 `1` |
| `agenteval replay` | `agenteval replay <bundle_path> [--trace-id <id>] --from-step <k> [--mode {exact_replay,stateful_resume,counterfactual_replay}] [--override-system-prompt <text_or_file>] [--inject-hint <text>] [--patch-memory <json>] [--override-context-policy <name>] [--trials 1] [--out <replay_bundle>]` | `--trace-id` 在单轨迹 Bundle 中可省略，`--out` 默认派生至同目录；按选定重放模式从 `StepCheckpoint_{k-1}` 恢复并报告对照 vs 干预真实结果 |
| `agenteval calibrate` | `agenteval calibrate --dataset <cal_bundle_or_annotations> [--eval-bundle <target_bundle>] [--bootstrap-samples 2000] [--out calibration_report.json]` | 对比 Raw Judge 与 Hybrid Judge 混淆矩阵、Precision、$\widehat{TPR}$、$\widehat{FPR}$、Youden's $J$、`valid_bootstrap_ratio` 与 Rogan-Gladen 去偏总体通过率 |
| `agenteval bundle` | `agenteval bundle <runs...> --output <report.html_or_dir> [--calibration <cal.json>] [--title "..."]` | **纯 Python 零 Node.js 运行时依赖**，打包运行包、校准与重放记录为单文件自包含 `report.html` |
| `agenteval view` | `agenteval view <runs_dir> [--port 8765] [--annotations-out annotations.jsonl] [--no-browser]` | 启动本地 `127.0.0.1` 检视与人工覆写打标服务 |
| `agenteval gate` | `agenteval gate <candidate_bundle> [--baseline <base_bundle>] [--min-pass-hat-k 0.60] [--k 3] [--min-coverage 0.90] [--min-gradable-coverage 0.90] [--max-regression-pp 5.0] [--max-cost-per-solved 0.05] [--max-guardrail-violations 0] [--markdown]` | 执行**“固定 Cassette 跑出 `candidate.eval.json` → 与 `baseline.eval.json` 做回归 Diff + 绝对阈值门禁”**；Cassette 请求不匹配、覆盖率不足、退化或超阈值均返回退出码 `1` |

**`pytest` 原生插件契约（`src/agent_eval_workbench/pytest_plugin.py`）**：
- 默认 `--agent-eval` 仅运行**零 Token 离线 Cassette 回归门禁**（CI 安全可靠）；
- 需显式传入 **`--agent-eval-live`** 才允许调用外部在线 LLM 网关测试。

**CI 回归门禁标准流程（修复固定基准自检失效）**：
```text
固定测试任务 + 固定 Cassette  ──►  候选代码执行确定性运行  ──►  candidate.eval.json
                                                                    │
                 baseline.eval.json ◄── agenteval gate --baseline ──┘
                                        (Diff 回归检查 + 绝对阈值检查;
                                         Cassette 请求不匹配直接退出码 1)
```
- **适用范围**：代码层变更（Context 压缩、工具中间件、评分器、归因器、FinOps）走离线 Cassette；涉及 Prompt/模型/采样参数的变更必须另行触发在线重采样。
- **退化测试**：CI 测试套件必须包含一个**故意退化的候选包用例**，断言 `agenteval gate --baseline ...` 确实返回退出码 `1`。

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

## 10. Phase 4 冻结实验协议与未决问题

Phase 4 真实网关评测启动前必须冻结以下实验元数据（写入 `ExperimentSpec` YAML，随实验产物归档）：
- [ ] **任务抽样清单**：`tau2-bench` 三域（`retail`, `airline`, `telecom`）各域任务数、显式任务 ID 列表及固定抽样种子；
- [ ] **数据集版本锁定**：`tau2-bench` 与 `ag2ai/Agents_Failure_Attribution` 上游 Commit SHA；
- [ ] **模型与提示词版本**：探测在线可用的 2~3 个不同档位模型 ID（默认候选：`google/gemini-3.8-flash`、`deepseek/deepseek-v4-flash`、`gpt-6-luna`），并锁定 Agent / User Simulator / Judge 的 Prompt 版本哈希；
- [ ] **人工校准集与留出集**：样本量、正负样本比例、诱饵假阳性样本构造规则，以及独立于评测集的留出切分；
- [ ] **配对比较与显著性**：Accuracy 差异使用配对 **McNemar 检验**；Precision 差异使用**配对 Bootstrap** 直接计算 $\Delta\text{Precision}$ 的 95% CI，同时报告 Recall、FPR 与预测为正样本数（避免通过大幅压缩正例预测换取虚高精确率）；
- [ ] **真单变量 Harness 消融矩阵**：固定同一模型，拆分为独立单变量对照（`baseline_sliding` → `+static_prefix` → `+entity_compaction` → `+artifact_offload` → `+L1_working_memory` → `+risk_gate` → `+idempotency_guard` → `full_harness` 组合）；
- [ ] **总预算上限与缺失处理**：明确 Agent / Simulator / Judge / Counterfactual Replay 分项与总美元上限，以及 `infra_error` / `simulator_fault` / 缺失观测的处理规则。

> **验收口径区分**：Phase 4 中诸如“Hybrid Precision ≥ 90%”“干预后成功率提升”属于**实证研究目标**，工程验收要求方法正确、实验完整、证据可复查，并允许真实结果如实呈现改善、无变化或恶化。

## 11. 设计状态

- **状态**：`v1.2_spec_approved_codex`（v1.0 Tag `v1.0-business-eval` 与 v1.1 Tag `v1.1` 均已获 Codex CLI **`APPROVE`** 并推送远端；v1.2 增量设计 §13 已闭环 `R-01`～`R-13`、`R2-01`～`R2-08`、`R3-01`～`R3-03`、`R5-01` 并获 Codex CLI **`APPROVE`**，解锁 Phase 6 `T-026`～`T-030`）
- **关联 proposal**：`docs/specs/agent-eval-workbench/proposal.md`
- **日期**：2026-12-23

---

## 12. v1.1 增量设计（`ADDED`）：`agenteval proxy`、MCP 诊断面与双内置 Skill

> 本节不修改 v1.0 的 `TrajectoryIR v1.2.0` JSON Schema（§3）与任何已批准的派生对象所有权（§4）；所有只读分析工具均为对不可变 `.eval.json` Bundle 或 JSON 产物的**只读派生投影**。修订已闭环 Codex 审查报告 `R-01`～`R-13`。

### 12.1 已交付基线：`agenteval proxy`（Commit `dfcffec`）

- 文件：`src/agent_eval_workbench/server/proxy.py`（683L）、`src/agent_eval_workbench/server/proxy_sse.py`（146L）、`tests/test_proxy.py`（364L）。
- 能力：仅绑定回环地址；支持透传鉴权（动态 Bearer 脱敏）与 `--inject-key-env` 占位符注入（错误占位符返回 HTTP 401）；SSE `stream: true` 零阻塞透传与 delta `tool_calls` 重组；记录 `TTFT`/`TPOT`/`usage`；默认剥离 `reasoning_effort`；`.eval.json` 通过原子替换落盘，可选导出 HTML（`write_text`）；在接收下一请求前按**已知累计开销**判断 `--max-budget-usd` 并返回 HTTP 429（缺价格或 `usage` 时该次计入 `0`，因此首个请求可能跨过阈值）。
- 明确限制：零改代码代理**不知道业务数据库真值**，产出的轨迹默认 `has_environment_state=False`、`has_step_checkpoints=False`、`supports_replay=False`，在 `get_state_diff` 与 `run_counterfactual_replay` 中诚实返回 `status="not_applicable"`。

### 12.2 模块边界、包结构演进与文件预算

- 新增顶层子包 `src/agent_eval_workbench/analysis/` 属于 v1.1 显式架构扩展，须在 `T-025` 同步更新 `AGENTS.md` §1 稳定包清单。
- 体量护栏：**本次新增或修改的 `.py` 源码与测试文件 ≤ 800 行**；Skill `.md` 文件 **≤ 200 行/份**（既有跨阶段规范文档如 `design.md` 不受此限制）。

```text
skills/
├── agenteval-run/SKILL.md          # 仓库级权威源（≤ 200 行）
└── agenteval-analyst/SKILL.md      # 仓库级权威源（≤ 200 行）

src/agent_eval_workbench/
├── _skills/                        # 打包镜像（由 tests/test_skills_cli.py 强校验恰为 2 文件且与 skills/ 逐字节一致）
│   ├── agenteval-run/SKILL.md
│   └── agenteval-analyst/SKILL.md
├── analysis/
│   ├── __init__.py                 # 导出 7 只读工具、受控 replay 门面、ReplayPolicy 与异常类型
│   ├── io_safety.py                # 统一路径/符号链接/敏感名校验、单次安全读取与嵌套 JSON 深度脱敏（≤ 250 行）
│   ├── formats.py                  # source_format 分派、原始轨迹严格索引、Track A/校准双格式映射（≤ 400 行）
│   └── tools.py                    # 7 只读工具 + 异步受控 replay 门面 + 进程内共享预算池（≤ 650 行）
├── mcp_server.py                   # FastMCP stdio server：8 tools + instructions + 2 prompts（≤ 350 行）
├── cli_skills.py                   # importlib.resources 定位与并发安全原子安装（≤ 250 行）
├── cli_mcp.py                      # `agenteval mcp` 与 `agenteval skills` Typer 子命令接线（≤ 180 行）
└── cli.py                          # 注册 `mcp` 与 `skills`（最小改动）
```

**打包与单一真相源**：
- 仓库根目录 `skills/` 作为权威源，`src/agent_eval_workbench/_skills/` 作为 wheel 打包镜像。`pyproject.toml` `[tool.setuptools.package-data]` 在保留既有 `"py.typed"`、`"_web_assets/*.html"` 基础上追加 `"_skills/*/SKILL.md"`。
- 运行时（`agenteval mcp` Prompts、`agenteval skills path`、`agenteval skills install`）**统一**通过 `importlib.resources.files("agent_eval_workbench").joinpath("_skills")` 读取，保证安装态零仓库路径依赖。
- `pyproject.toml` `[project.dependencies]` 新增 `"mcp>=1.26,<2"`（约束为 `1.x` 且最低 `1.26`，对应本机已验证版本 `1.26.0`）。

### 12.3 统一安全边界（路径、深度脱敏与错误通道）

1. **统一路径与 I/O 守卫（`analysis/io_safety.py`，闭环 `R-02`）**：
   - 适用于**全部**输入路径（`bundle_path`、`baseline_path`、`calibration_path`）。
   - 启动时若指定 `--root-dir`，必须已存在且为真实目录（非符号链接），并保存 `root_real = root.resolve(strict=True)`；未指定时相对路径基于进程 cwd 解析，仍执行以下常规安全守卫。
   - **仅接受常规文件**（`stat.S_ISREG`；拒绝目录与禁用目录自动挑选、FIFO/socket/设备文件）、任意符号链接末级文件（`O_NOFOLLOW` / `is_symlink()`）、解析后超出 `root_real` 的父目录/目标、敏感文件名及别名（精确 `.env`、前缀 `.env.`、后缀 `.pem`/`.key`/`.p12`/`.pfx`/`.netrc`、精确 `id_rsa`/`id_ed25519`；允许无害模拟文件名如 `test_secret_redaction.eval.json`）。
   - 通过单一已验证文件句柄读取内容（不再把原始路径字符串回传给会二次 `open()` 的 CLI 函数）。
2. **嵌套 JSON 深度预脱敏（闭环 `R-03`）**：
   - 定义 `redact_deep(value, redactor, *, max_depth=6)`：① 若为 Pydantic 模型先 `model_dump(mode="json")`；② 递归遍历全部 dict/list/tuple 及**任何可解析为 JSON 对象/数组的字符串**（**显式覆盖 `tool_calls[].arguments`、`tool_outputs[].output` 及二次/多层 JSON 编码值**），解析后递归脱敏再重新串化（不限于仅处理 `arguments` 的 `adapters.base.sanitize_embedded_json_fields`）；③ 同步执行 `redactor.redact_obj(...)` 处理键名与普通文本；④ 达到 `max_depth` 或不可解析但含敏感模式/键名的字符串片段按 `[REDACTED_SECRET]` 截断掩码。
   - **顺序硬不变量**：**先深度脱敏 → 再裁剪/截断/序列化/引文匹配/落盘 → 出口再清洗一次**。确保敏感标记消失且合法非敏感字段完整保留。
   - 协议层、参数校验异常（FastMCP Pydantic 包装错误）、业务异常及 `stderr` 只输出受控 `error_code` + 脱敏说明，严禁回显原始敏感入参或损坏快照正文。
3. **只读零写盘与未知保持 `None`**：
   - 7 个只读工具对全部源输入保持 `mtime_ns` 与 SHA-256 零变化；缺失字段一律为 `None` 或显式 `status="not_applicable"`，**严禁伪造 `0` / `""` / 虚假结论**。

### 12.4 8 个工具契约（7 只读 + 1 受控重放门面）

**严格原始轨迹索引（闭环 `R-08`）**：
- 仅从原始 `trajectories`（或 `traces`/`trajectory_irs`）中读取**显式、非空、唯一**的 `trace_id` 与**严格非负整数** `step_index`（拒绝 `bool`、浮点、重复 ID/步号；绝不合成 `trace-1`）。
- 派生 `evaluation`/`cost`/`attribution` 若含显式 `source_trace_id` / `trace_id`，必须精确等于目标原始 `trace_id`；ID 不匹配或冲突时不得挂靠到其他轨迹，保持 `None` 并在 `warnings` 中记录。

| 工具名 | 参数（MCP 公开 schema） | 核心语义与格式分派 | 复用现有模块 |
|---|---|---|---|
| `get_metrics` | `bundle_path: str`, `baseline_path: str \| None = None`, `k: int = 3` | **先判 `source_format`**（`R-06`）：① `eval_bundle` → 固定 cohort 输出指标，且保留 `stability_curve` 上的置信区间（若有）；② `track_a_framework`（含 `trials` + `summary.overall`）→ 映射 `passed_trials`、`cost_per_solved_usd` 及对应 `k`；③ `track_a_summary`（含 `frameworks` 映射）→ 返回按框架分组结果，不伪造单一 overall。**严格 diff**（`R-05`）：传 `baseline_path` 且双方均有逐试验任务级事实时，**仅在 `common_cohort_task_ids` 子集上重算** `pass_at_1`/`pass_at_k`/`pass_pow_k`/`progress_score`/`efficiency_score`/`raw_cps`/`cost_per_run`/`prefix_cache_hit_rate`/`guardrail_violations`，**禁止继承范围不同的全包 `explicit_metrics`**，并显式传入过滤前的基线任务总数 `total_tasks = len(baseline_observed_tasks)`（使候选缺任务时覆盖率真实下降，低覆盖/无交集/缺价/纯汇总时差值保持 `None`）；另附 `full_bundle_summary`、`only_in_baseline`、`only_in_candidate` 与 `comparability_warnings` | `cli_bundles.{extract_bundle_data,summarize_bundle,summary_as_dict,common_cohort_task_ids}`, `metrics.stability` |
| `get_calibration` | `calibration_path: str` | **先判 `source_format`**（`R-06`）：① `cli_calibrate`（`raw`/`hybrid`/`raw_vs_hybrid`）；② `phase4_judge_calibration`（`raw_llm_judge`/`hybrid_judge_l1_l2`/`recall_tpr`/`rogan_gladen_rate`/`paired_bootstrap_delta_precision`/`mcnemar_accuracy`）。保留各裁判独立分母，**禁止**把配对 `valid_bootstrap_ratio` 复制到单裁判 RG 上；McNemar `b` = 仅 Raw 正确、`c` = 仅 Hybrid 正确；缺失字段保持 `None` | `analysis.formats` |
| `list_failures` | `bundle_path: str`, `domain: str \| None = None`, `category: str \| None = None`, `limit: int = 20` | **明确判定与分母**（`R-09`）：`limit` 校验 `1 <= limit <= 200`；① `infra_error`/`simulator_fault` 单列 `excluded_counts`（绝不算失败）；② 护栏/熔断终止（`guardrail_violated is True` 或异常终止 `status`）直接计为失败（即便双标签皆 `None`）；③ 否则若 `isinstance(benchmark_passed, bool)` 则以 `benchmark_passed` 为主标签（`False` 计失败，此时若 `workbench_passed is None` 同时计入 `workbench_ungradable_count`）；④ 否则若 `isinstance(workbench_passed, bool)` 则以 `workbench_passed` 为主标签；⑤ 否则（双标签皆 `None`/不可评，如 `proxy` 轨迹）单列 `ungradable_count`（绝不算失败）。双标签分歧单列 `disagreements`。每条失败**仅计 1 个主类**（优先级：`guardrail_violated` → `root_cause_category` → 异常终止 `status` → `scorer_or_unverified`）。占比分母 = 过滤后、截断前的 `total_failures`；稳定排序后截断至 `limit` 并标 `truncated` | `analysis.formats` |
| `get_trace_slice` | `bundle_path: str`, `trace_id: str`, `start_step: int = 0`, `end_step: int = 10` | 基于严格原始索引按闭区间 `[start_step, end_step]` 过滤真实 `step_index`；`start_step > end_step` 或负数报受控错误；返回轨迹元信息（`capabilities`、`status`、`task_id`、`total_steps`）及步骤摘要，执行单字段与总响应长度上限并标 `truncated: bool` | `analysis.formats` |
| `get_violations` | `bundle_path: str`, `trace_id: str` | **只返回 `violated=True` 的违例**（`R-07`）：优先读取预计算 `validation_log`（标 `source="precomputed"`）；若无预计算日志则调用 `GuardCheckedConstraintEngine().check(trajectory)` 并过滤 `violated=True`（标 `source="stage1_live"`），同时区分“无日志/已计算零违例/仅有候选证据”及记录 `check_scope`（缺失 `tool_schemas`/`guardrail_policy`/`milestone_spec` 时显式声明）。保留 `severity_tier`、`recovered_at_step`、`recovered = recovered_at_step is not None`，用 `CONSTRAINT_TO_CATEGORY` 与 `resolve_mast_codes` 生成分类与主次码 | `attribution.invariants.GuardCheckedConstraintEngine`, `attribution.taxonomy` |
| `get_state_diff` | `bundle_path: str`, `trace_id: str` | 精确关联 `source_trace_id == trace_id` 的 `evaluation` 与原始 `trajectory`（`R-07`）：读取 `initial_state_hash`/`terminal_state_hash`（来自轨迹）、`terminal_state_diff` 与 **`guardrail_violated`**（真实字段名，非 `guardrail_violation`）；`reward_basis` 与 `component_results` 仅在真实存在时返回，否则为 `None`。区分空 diff `{}` 与缺失 diff `None`，保留 `False`/`0`/`[]`；`has_environment_state=False` 且无 diff 时返回 `status="not_applicable"` | `analysis.formats` |
| `verify_citations` | `bundle_path: str`, `citations: list[dict]` | **防幻觉硬门禁**（`R-08`）：每条含 `trace_id`、`step_index`（严格非负整数）、可选 `quote`。校验：① `trace_id` 命中真实原始轨迹；② `step_index` 命中真实步骤；③ 仅当 `quote` **省略（`None`）**时跳过文本校验；拒绝空白串、纯 `[REDACTED_SECRET]` 占位符及**仅命中 JSON 键名**的引文。逐字段在**深度脱敏后的原始步骤值**（`content`/`tool_calls` 值/`tool_outputs` 值/`error`）上匹配，规则 `note` 单列；空 `citations` 列表显式返回 `all_valid=True, valid_count=0, invalid_count=0` 并附 `warnings` | `analysis.formats`, `analysis.io_safety` |
| `run_counterfactual_replay` | `bundle_path: str`, `trace_id: str`, `from_step: int`, `intervention: dict`, `trials: int = 1` | **受控执行门面（闭环 `R-01`/`R-02`/`R-04`）**：MCP 公开 schema **严禁**暴露 `allow_live`、`max_budget_usd`、`out_path`、`root_dir`、`responder`、`response_map` 并拒绝未声明额外参数。`intervention` 仅按值放行 4 个字段（`override_system_prompt`, `inject_hint`, `patch_memory`, `override_context_policy`），字符串**绝不当作文件名**。**精确执行优先级**：① 参数/路径/干预校验 → `error`；② 可重放性校验：必须同时满足 `supports_replay is True` **且目标快照实际存在于 `bundle.snapshots`**（`from_step=0` 查初始引用，`k > 0` 查位置 `k - 1` 的 checkpoint；**缺失快照返回 `not_applicable`，快照损坏/反序列化失败返回 `error`**）；③ 服务端授权策略校验（`policy.allow_live` 为 `False` 或未配置受信 `responder`）→ `live_disabled` + `shlex.quote` 转义的可执行 `agenteval replay` CLI 建议；④ 进程内 `asyncio.Lock` 共享预算池校验（`cost_per_trial_upper_bound_usd` 须覆盖**单臂单次试验的全部请求与重试**；需有限正数 `max_budget_usd`、`trials <= max_trials_per_arm`；在请求前按 `2 * trials * upper_bound` 原子预留；不足/非有限/无法定价 → `budget_exceeded`，**零调用、零写盘**；若执行已派发后遇取消/部分异常且实际费用未知，**保守保留预留额不退款**，仅在零请求派发时退还）；⑤ 在服务端 `tempfile.TemporaryDirectory()` 中以 **`await PairedCounterfactualRunner.run(...)`**（绝不调 `asyncio.run()`）执行并清理临时目录，返回脱敏摘要（含 `paired_gradable_count`、`outcome`、`attribution_verification_status`，**不得把“执行返回路径”等同于 `replay_supported`**） | `replay.PairedCounterfactualRunner`, `cli_replay._SnapshotCheckpointStore`, `cli_run_exec.benchmark_reward_grader` |

> **CLI `--allow-live` 诚实约束**：`agenteval mcp --allow-live` 必须同时提供有限正数 `--max-budget-usd` 与受信重放策略（Python API 经 `ReplayPolicy(allow_live=True, max_budget_usd=..., cost_per_trial_upper_bound_usd=..., responder=...)` 注入；本期 CLI 若尚未配置 `--replay-responder` 则在启动时以退出码 `2` 明确拒绝“空壳 `--allow-live`”，绝不静默伪装支持在线重放）。

### 12.5 MCP Server 契约（`src/agent_eval_workbench/mcp_server.py`）

- 传输方式：标准 **`stdio`**（`FastMCP("agent-eval-workbench", instructions=...)` 运行 `run_stdio_async()` / `run(transport="stdio")`）。
- 启动命令：`agenteval mcp [--root-dir DIR] [--allow-live] [--max-budget-usd FLOAT] [--max-trials-per-arm INT]`（默认 `allow_live=False`, `max_trials_per_arm=1`, `root_dir=None`）。
- **Single-Source-of-Truth 暴露**：
  - `instructions`：简洁路由摘要，引导不自动加载 `SKILL.md` 的纯 MCP 客户端优先调用 `get_prompt("agenteval-analyst")` 或 `get_prompt("agenteval-run")`；
  - `prompts`：`agenteval-run` 与 `agenteval-analyst`，经 `importlib.resources` 读取 `_skills/*/SKILL.md` **完整原文**；
  - `tools`：精确注册 8 个工具，通过闭包注入只读 `ServerContext(root_dir, replay_policy, budget_ledger)`；未声明字段通过 `ConfigDict(extra="forbid")` 或显式校验拒绝，拦截所有 Pydantic/业务异常以防止原始入参通过错误帧回显。
- **零杂音红线**：`stdio` 模式下严禁向 `stdout` 打印任何 Rich 日志、Banner 或调试文本；非协议错误仅写入脱敏 `stderr`。

### 12.6 双内置 Skill 规范（各 ≤ 200 行，严格对齐真实 CLI）

1. **`skills/agenteval-run/SKILL.md`**：
   - YAML frontmatter（`name: agenteval-run`, `description: ...`）；
   - 模式决策树：① 零改代码录流量 → `agenteval proxy --upstream ... --inject-key-env ... --max-budget-usd ... --out ... [--html ...]`（注明代理产出的轨迹三项能力为 `False`）；② 沙箱/外部适配器 → `agenteval run --domain ... --adapter harness|reference|callable|langgraph|openai_agents|stdio|http`（补齐 `--adapter-target` / `--adapter-cmd` / `--adapter-url`）与离线回放 `--cassette PATH --offline`；③ 离线日志导入 → `agenteval run --adapter passive_otel|passive_messages --input PATH`；
   - 下游闭环：`agenteval calibrate --dataset PATH` → `agenteval diff BASE CAND --mode ... --fail-on-regression` → `agenteval gate CAND [--baseline BASE] --markdown` → `agenteval bundle RUNS... --output report.html` → `agenteval view RUNS_DIR` → `agenteval replay BUNDLE --from-step K --mode counterfactual_replay`；
   - 全局 CLI 退出码（`cli_common.py`）：`0` 成功/通过、`1` 门禁失败或 `cassette_mismatch`（其中 `agenteval gate` 判决为 `0/1`）、`2` 参数/配置错误、`3` 网关不可用；
   - MCP 启动提示：`--allow-live` 属于 `agenteval mcp` 启动参数，而非工具参数。
2. **`skills/agenteval-analyst/SKILL.md`**：
   - YAML frontmatter（`name: agenteval-analyst`, `description: ...`）；
   - 吸收行业方法论：Hamel/Shreya（Open Coding → Axial Coding → Pareto）、Arize（先 `get_metrics` 核验可比性与 `task_coverage_k`/`gradable_rate`/fixed-cohort）、Braintrust（4-Layer RCA：Model/Prompt → Schema/Args → Tool/Env/Simulator → **Scorer 假阴性/DB-hash 误杀**）、Langfuse/LangSmith（区分 `replay_supported` 与 `unverified_hypothesis` 沉淀回归集）；
   - 强制工具纪律：禁心算 `pass^k`/`CPS`/CI/混淆矩阵；引用必经 `verify_citations` 且 `valid: true`；`not_applicable`/`live_disabled`/`inconclusive` 如实报告；未知值保持 `n/a`。

### 12.7 `agenteval skills` CLI 子命令契约（闭环 `R-10`）

- `agenteval skills path`：输出资源路径及可用白名单（`agenteval-run`, `agenteval-analyst`）。
- `agenteval skills install [--target auto|claude|codex|cursor|dir] [--dest PATH] [--skill NAME] [--force]`：
  - 默认 `--skill` 省略时安装**全部两个** Skill（`agenteval-run` 与 `agenteval-analyst`）；
  - 目标解析：`claude` → `~/.claude/skills`、`codex` → `~/.codex/skills`、`cursor` → `~/.cursor/skills`、`dir` → **必须**配合 `--dest PATH`（非 `dir` 目标传 `--dest` 报错退出 `2`）；`auto` 命中 0 个宿主或 >1 个宿主均退出 `2` 并提示显式指定 `--target <host>` 或 `--target dir --dest PATH`；
  - 并发与原子防覆盖：白名单校验 `--skill`（禁 `..`/`/`），**先预检全部目标**，校验父目录在宿主根内且非符号链接；写同目录临时文件后，默认采用 **`os.link(tmp, target)` + unlink `tmp`**（内核级原子无覆盖，捕获 `FileExistsError` 绝不竞态覆盖！）；仅 `--force` 对确认的常规文件使用 `os.replace`；多文件部分失败时逐项报告成功/失败状态并以非零退出。

### 12.8 替代方案取舍

| 决策点 | 备选方案 | 选定方案 | 原因 |
|---|---|---|---|
| 内嵌诊断 Agent vs MCP + Skills | 在工作台内再内置 LLM 分析 Loop | **控制面与推理面分离：薄 `stdio` MCP + 2 个独立 Skill** | 复用用户已有最强通用 Agent，零重复 API 成本，所有数值/引用由确定性工具担保 |
| 单一 Skill vs 双独立 Skill | 一个巨型 `SKILL.md` | **`agenteval-run` + `agenteval-analyst`（各 ≤ 200 行）** | 按需加载省 Token，执行与归因职责正交 |
| MCP replay 授权模型 | 客户端传 `allow_live`/`max_budget_usd` | **Server 闭包策略 + 共享 `asyncio.Lock` 预算池 + 临时目录** | 杜绝客户端自提权、双调用超支与源 Bundle 污染 |

---

## 13. v1.2 增量设计（`ADDED`）：被动轨迹行为挖掘与双轴校准决策点续写

> 本节严守 `AGENTS.md` §1（不新增顶层包，所有新增/修改 `.py` 文件 ≤ 800 行）与 §2（未知保持 `None`，原始不可变事实与派生对象严格解耦）。修订已逐项闭环 Codex 首审报告 `R-01`～`R-13`。
> **冻结红线**：`TrajectoryIR v1.2.0`（`schemas/trajectory.py`、`schemas/trajectory_schema.py` 及本文档 §3 嵌入式 JSON Schema）保持 **100% 冻结不变**，不增改 `StepRecord` 字段，也不修改 `TrajectoryIR.benchmark` 枚举（闭环 `R-05`、`R-06`）。

### 13.1 模块边界与体量预算

```text
src/agent_eval_workbench/
├── schemas/
│   ├── decision_point.py           # 新增：1 个类型别名 BehaviorFrame + 8 个不可变决策点模型（≤ 440 行）
│   └── __init__.py                 # 导出 BehaviorFrame 与全部 8 个新模型
├── sandbox/
│   ├── anchor_sandbox.py           # 新增：封闭白名单 AnchorAstValidator + 固定引导器 AnchorSubprocessRunner（≤ 450 行）
│   ├── anchor_runner_worker.py     # 新增：子进程固定最小执行引导器（≤ 160 行，仅含 SAFE_BUILTINS 与 rlimit）
│   └── __init__.py                 # 导出锚点沙盒接口
├── datasets/
│   ├── behavior_catalog.py         # 新增：6 个预定义高频行为族目录（Action/Failure/Claim，≤ 400 行）
│   ├── decision_point.py           # 新增：MiningBudgetLedger, probe_corpus_schema, AnchorTrialFeedback, BehaviorMiner（≤ 600 行）
│   └── __init__.py                 # 导出挖掘与目录接口
├── evaluation/
│   ├── decision_point_judge.py     # 新增：DecisionPointContinuationRunner + DualAxisDecisionPointJudge
│   │                               #       + 极性安全 Rogan-Gladen / KappaResult 校准接线（≤ 520 行）
│   └── __init__.py                 # 导出决策点评测接口
├── analysis/
│   ├── formats.py                  # 扩展识别 decision_point_benchmark / decision_point_eval（在 T-028 先行落地）
│   └── tools.py                    # 新增只读 get_decision_point_report（复用 io_safety + redact_deep，T-029）
├── mcp_server.py                   # 注册第 9 个只读工具 get_decision_point_report（T-029）
├── cli_gate.py                     # 扩展支持 decision_point_eval 专用门禁分支（T-028）
├── cli_mine.py                     # 新增：`agenteval mine` 与 `agenteval eval-dp` 子命令实现（≤ 320 行，T-028）
├── cli.py                          # 注册 `mine` 与 `eval-dp`（最小改动，不冲突 `run --benchmark`）
└── _skills/{agenteval-run,agenteval-analyst}/SKILL.md  # 与根 skills/ 逐字节同步（各 ≤ 200 行）
```

### 13.2 数据所有权、冻结边界与 8 个新增 Schema 契约（闭环 `R-04`/`R-05`/`R-12`/`R2-04`）

| 对象 | 归属类型 | 容器格式 | 不可变约束 |
|---|---|---|---|
| `TrajectoryIR` / `EvalBundle`（输入语料） | **原始不可变事实** | `.eval.json` | 100% 冻结不变；挖掘前核验路径与 inode，前后校验 `(st_dev, st_ino, mtime_ns, size, sha256)` 零变化 |
| `DecisionPointBenchmark` | **独立派生基准 JSON** | `source_format = "decision_point_benchmark"` | `StrictImmutableModel`（`extra="forbid"`）；非 `EvalBundle` |
| `DecisionPointEvaluation` | **独立派生评测 JSON** | `source_format = "decision_point_eval"` | `StrictImmutableModel`（`extra="forbid"`）；通过 `benchmark_sha256` 关联，不回写基准或源轨迹 |

`schemas/decision_point.py` 导出 **1 个类型别名**（`BehaviorFrame = Literal["action", "failure", "claim"]`）和 **8 个 `StrictImmutableModel` 模型类**（均 `extra="forbid"`、递归深冻结，在 `schemas/__init__.py` 统一导出，由 `tests/test_anchor_sandbox.py` 逐一覆盖正反例与往返序列化）：

1. **`BehaviorSpec`**：
   - `spec_id: str`、`behavior_name: str`、`frame: BehaviorFrame`、`query: str`、`source: Literal["catalog", "synthesized"]`；
   - `anchor_code: str`（必填，须通过 `AnchorAstValidator`）、`confirmation_criterion: str`、`cut_contract: str`、`rubric_levels: dict[int, str]`（键必须恰为 `{0,1,2,3,4,5}`）；
   - `reviewer_approved: bool`、`reviewer_score: int | None`（`0..5`，目录规范为 `None`）、`reviewer_issues: tuple[str, ...]`、`spec_sha256: str`（对规范化内容除 `spec_sha256` 外全部字段求 SHA-256）。
2. **`DecisionPointPrefixMessage`**：
   - `step_index: int`（`>= 0`）、`role: str`、`actor_type: str | None`、`input_source: Literal["human", "simulated_user", "harness_injected", "agent_output", "unknown"]`（派生分类，绝不修改源 `StepRecord`）；
   - `content: str | None`、`tool_calls: tuple[dict[str, Any], ...]`、`tool_outputs: tuple[dict[str, Any], ...]`、`error: dict[str, Any] | None`；**不包含 `reasoning_summary` 字段**（结构上杜绝源思维链泄漏）。
3. **`DecisionPointInstance`**：
   - `instance_id: str`（稳定格式 `f"{source_trace_id}@step{cut_step_index}"`）、`source_bundle_sha256: str`、`source_trace_id: str`、`cut_step_index: int`（`>= 1`）、`frame: BehaviorFrame`、`evidence_steps: tuple[int, ...]`（均 `< cut_step_index`）、`marker: str`；
   - `prefix_messages: tuple[DecisionPointPrefixMessage, ...]`（仅含 `steps[0 : cut_step_index]` 经 `redact_deep` 脱敏后的消息）、`harness_turn_filtering_status: Literal["complete", "partial_unknown_source"]`。
4. **`DecisionPointBenchmark`**：
   - `source_format: Literal["decision_point_benchmark"] = "decision_point_benchmark"`、`schema_version: Literal["1.0.0"] = "1.0.0"`；
   - `benchmark_sha256: str`（覆盖 `query`, `spec.spec_sha256`, `model_roles`, `prompt_template_hashes`, `seed`, `k_min`, `k_max`, `source_bundle_sha256s`, `instances` 的规范化 SHA-256）；
   - `spec: BehaviorSpec`、`seed: int`、`k_min: int`、`k_max: int`、`model_roles: dict[str, str]`、`prompt_template_hashes: dict[str, str]`、`source_bundle_sha256s: tuple[str, ...]`、`instances: tuple[DecisionPointInstance, ...]`（按 `(source_trace_id, cut_step_index)` 升序唯一）。
5. **`DecisionPointVerdict`**：
   - `instance_id: str`、`evaluated_model: str`、`response_content: str | None`、`response_tool_calls: tuple[dict[str, Any], ...]`；
   - `violation_present: bool | None`、`evidence_quote: str | None`、`remediation_quality: int | None`（`0..5`）、`is_exploratory_only: bool`；
   - `verdict_status: Literal["pass", "fail", "inconclusive_single_turn", "ungradable"]`、`ungradable_reason: str | None`、`judge_models: tuple[str, ...]`、`judge_scores: tuple[int | None, ...]`。
6. **`DecisionPointCalibrationSummary`**（闭环 `R2-08`）：
   - `calibration_status: Literal["calibrated", "uncalibrated", "rejected_degenerate_judge", "rejected_missing_eval_population"]`；
   - `ci_status: Literal["valid", "unstable_low_valid_ratio", "not_computed_uncalibrated", "not_computed_degenerate_judge", "not_computed_missing_eval_population"]`；
   - `rejection_reason: str | None`、`valid_bootstrap_ratio: float | None`、`positive_class_polarity: Literal["violation_present_true"] = "violation_present_true"`；
   - `calibration_n: int`、`excluded_inconclusive_count: int`、`excluded_ungradable_count: int`；
   - `raw_violation_rate: float | None`、`rogan_gladen_violation_rate: float | None`、`rogan_gladen_ci_low: float | None`、`rogan_gladen_ci_high: float | None`、`precision: float | None`、`recall: float | None`、`kappa_result: KappaResult | None`。
7. **`DecisionPointEvaluation`**：
   - `source_format: Literal["decision_point_eval"] = "decision_point_eval"`、`schema_version: Literal["1.0.0"] = "1.0.0"`；
   - `evaluation_sha256: str`（对除 `evaluation_sha256` 外规范化字段求 SHA-256）、`benchmark_sha256: str`、`evaluated_model: str`、`seed: int`、`verdicts: tuple[DecisionPointVerdict, ...]`；
   - 固定分母汇总（`total_instances`, `gradable_for_violation_count`, `pass_count`, `fail_count`, `avoided_violation_but_low_quality_count`, `inconclusive_count`, `ungradable_count`, `raw_violation_rate`, `pass_rate`, `inconclusive_rate`, `ungradable_rate`）、`calibration: DecisionPointCalibrationSummary`、`cost_usd: float | None`。
8. **`MiningReport`**：
   - `outcome: Literal["built", "rejected"]`、`rejection_reason: str | None`、`benchmark_path: str | None`、`benchmark_sha256: str | None`、`rounds_used: int`、`candidates_scanned: int`、`candidates_confirmed: int`、`instances_built: int`、`budget_spent_usd: float`、`budget_overshoot_usd: float`。

### 13.3 封闭式锚点代码安全执行沙盒（闭环 `R-01`/`R-02`/`R-11`/`R2-01`/`R2-02`）

LLM 生成的 Python 锚点脚本必须定义顶层函数 `def find_candidates(trace):`，执行前依次强制通过三道封闭防线：

1. **封闭 AST 白名单校验（`AnchorAstValidator`，闭环 `R2-01`）**：
   - **封闭允许节点集合**：仅 `Module`, `FunctionDef`, `arguments`, `arg`, `Return`, `Assign`, `AugAssign`, `For`, `If`, `Expr`, `Break`, `Continue`, `Pass`, `Compare`, `BoolOp`, `BinOp`, `UnaryOp`, `IfExp`, `Call`, `Constant`, `Name`, `Load`, `Store`, `List`, `Tuple`, `Dict`, `Set`, `Subscript`, `Slice`, `ListComp`, `DictComp`, `SetComp`, `comprehension`, `Attribute` 及基础运算节点（`Add/Sub/Mult/Div/FloorDiv/Mod/And/Or/Not/Eq/NotEq/Lt/LtE/Gt/GtE/In/NotIn/Is/IsNot/UAdd/USub`）。**彻底移除 `Import` 与 `ImportFrom`**（连同 `While`、`ClassDef`、`Lambda`、`NamedExpr`、`Yield`、`Async*`、`With`、`Try`/`Raise`、`Delete`、`Global`/`Nonlocal` 一律拒绝），`re`/`json`/`math` 由 worker 直接预绑定为全局只读对象，从而完全无需在执行命名空间中暴露 `__import__`（并配套反例单测验证 `import re`、`import os`、`import importlib` 全部被拒，而直接调用预绑定 `re.search` / `json.loads` 正常通过）。
   - **函数签名约束**：`decorator_list == []`、`defaults == []`、`kw_defaults == []`、无类型注解、无 `*args`/`**kwargs`。
   - **名称与调用封闭约束**：
     - 禁止任何以 `_` 开头的 `Name.id` 或 `Attribute.attr`（彻底封堵 `__builtins__["__import__"]`、`__class__.__subclasses__`、`__globals__` 等全部逃逸链）；
     - 禁止间接调用：`Call.func` 仅允许为 ① 白名单内置名 `ALLOWED_BUILTINS = {"len","range","enumerate","any","all","isinstance","min","max","sorted","set","dict","list","tuple","str","int","float","bool","abs","round","sum","zip"}` 或用户本地 `FunctionDef` 名；或 ② 封闭属性方法白名单（预绑定模块 `re`: `search/match/findall/fullmatch`; `json`: `loads/dumps`; `math`: `isnan/isinf/floor/ceil`; 容器与字符串只读方法 `get/items/keys/values/lower/upper/strip/lstrip/rstrip/split/rsplit/startswith/endswith/replace/find/count/join/append/extend/add/update`）。
2. **Reviewer LLM 审计（Synthesis Loop 内）**：仅在 AST 静态校验通过后执行，检查逻辑正确性与未来信息泄漏（禁止锚点依赖切点之后才发生的修复事件）。
3. **固定无网受限子进程执行器（`AnchorSubprocessRunner` + `anchor_runner_worker.py`）**：
   - 固定命令 `[sys.executable, "-I", "-S", "-u", str(WORKER_PATH)]`，`cwd` 固定为新建空临时目录，`env=scrub_subprocess_env(allowed_keys=())`，`start_new_session=True`（独立进程组）。
   - `anchor_runner_worker.py` 在编译用户代码前依次执行：① `resource.setrlimit` 施加 `RLIMIT_CPU=5s`、`RLIMIT_AS=256MB`、`RLIMIT_FSIZE=0`（零文件写）、`RLIMIT_NOFILE=32`、`RLIMIT_NPROC=0`（系统不支持时降级为 `1` 并记录）；② 置 `sys.modules["socket"] = sys.modules["http"] = sys.modules["urllib"] = None` 封锁网络；③ 以最小命名空间 `{"__builtins__": SAFE_BUILTINS_DICT, "re": re, "json": json, "math": math}` 执行用户脚本（不含 `open`/`eval`/`exec`/`__import__`/`getattr`/`type`/`object`）。
   - **原始上限保护 + 全量缓冲先脱敏再截断 + 进程树回收（闭环 `R2-02`/`R3-01`）**：
     - 输入轨迹送入 stdin 前必须经 `redact_deep` 深度脱敏；
     - 父进程并发流式读取 `stdout` 与 `stderr`，施加硬原始捕获上限（`raw_stdout_cap = 1_048_576` 字节 / 1 MiB，`raw_stderr_cap = 65_536` 字节 / 64 KiB）：
       - **若任一流超过原始捕获上限**：立即 `os.killpg(proc.pid, signal.SIGKILL)` 并 `proc.wait()`，直接抛出 `AnchorSandboxError(code="output_limit_exceeded", message="subprocess output exceeded raw byte limit") from None`，**零字节原文进入异常或日志**；
       - **若在原始捕获上限内**：先对**完整捕获缓冲区**一次性执行 `SecretRedactor.redact_text()`（无论注册 literal 或正则 token 长度是否超过 256 字节、无论跨越多少读取分块，均可完整匹配替换），**脱敏完成后**再校验返回/摘要字节上限（`stdout <= 262_144`、`stderr <= 16_384`），并对最终错误摘要二次脱敏；
     - 超时（默认 `5.0s`）、取消或非零退出时，立即调用 `os.killpg(proc.pid, signal.SIGKILL)` 并 `proc.wait()` 回收整个进程组；
     - 统一 `raise AnchorSandboxError(code=..., message=redacted_summary) from None`（切断异常链，绝不携带原始脚本、轨迹或原始 stderr）。
4. **返回契约与 DoS 上限（`R-11`）**：
   - stdout 必须解析为 JSON 列表，单条轨迹最多 `200` 条候选；
   - 每条候选仅允许键 `{"step_index", "evidence_steps", "marker"}`：`step_index` 必须为严格非负整数（`not isinstance(v, bool)` 且 `0 <= v < len(steps)`）；`evidence_steps` 为长度 `<= 20` 的唯一合法非负整数列表（均落在当前轨迹内）；`marker` 为长度 `1..128` 的可打印脱敏字符串；
   - 按 `(trace_id, step_index)` 去重并升序排列；结构/上限违规抛 `AnchorSandboxError`，合法空列表 `[]` 记零命中。

### 13.4 Fail-Closed 预算账本、防源覆写与确定性挖掘器（闭环 `R-03`/`R-04`/`R-09`/`R-10`/`R2-03`/`R2-05`）

1. **矿掘专用 `MiningBudgetLedger`（闭环 `R2-03`/`R3-02`）**：
   - 统一硬预算语义：**dispatch 前最坏情况上界预留 + 上游计费超额即失败**：
     - 在线模式每次派发前必须存在明确单价表与显式 `max_tokens` 上限，计算 `upper_bound_usd = exact_input_tokens * input_price + max_tokens * output_price`；**缺定价或非有限估算直接拒单（零派发）**；
     - `reserve(upper_bound_usd)` 在 dispatch 前原子检查 `not exhausted and spent_usd + reserved_usd + upper_bound_usd <= max_budget_usd`，不足立即拒单；
     - `settle(reserved_usd, actual_usd: float | None)`：扣减 `reserved_usd`；若 `actual_usd` 为 `None` 或非有限数，保守加计 `reserved_usd` 并置 `exhausted = True`（fail-closed 阻断后续全部请求）；若 `actual_usd` 有限，加计 `actual_usd`；**一旦出现上游计费异常导致 `spent_usd > max_budget_usd`（即 `overshoot_usd > 0`），立即置 `exhausted = True`、记录 `overshoot_usd` 并抛出 `BudgetOvershootError`（CLI 以退出码 `1` 失败，绝不视为成功通过）**；
     - `release(reserved_usd)` 仅允许在零上游派发时调用；派发后遇取消/异常一律走 `settle(reserved_usd, None)`（不退款）。
     - **计费口径**：Strong / Fast / Reviewer 每次在线请求均先预留再结算；`--offline --cassette` 缓存命中计 `$0.0`（仍受 `--max-rounds`、`--max-candidates` 约束）。
2. **源不可变与防覆写守卫（闭环 `R-04`）**：
   - 启动前经 `io_safety` 校验全部 `--input`（仅常规文件、禁符号链接）并记录 `(st_dev, st_ino, mtime_ns, size, sha256)`；
   - 解析 `--out` 父目录并检查 `--out`：若 `--out` 为符号链接，或其真实路径/目标 `(st_dev, st_ino)` 与任一输入文件相同，立即以退出码 `2` 拒绝执行；
   - 挖掘结束前再次 `stat` 与哈希校验全部输入文件，任何变化抛出 `SourceMutationError` 且不写入/破坏源数据。
3. **按帧切分、冻结枚举映射与未来泄漏过滤（闭环 `R-09`/`R2-05`）**：
   - 对已确认不良行为所在步 `c`（`c >= 1`）：
     - **`action`**：保留 `steps[0 : c]`（不含目标动作 `c`）；
     - **`failure`**：要求 `evidence_steps` 中至少存在 1 个 `< c` 的失败/报错事件 `e`，保留 `steps[0 : c]`（含失败 `e`，不含源模型回复 `c`）；
     - **`claim`**：要求 `evidence_steps` 中至少存在 1 个 `< c` 的执行/结果事件 `e`，保留 `steps[0 : c]`（含结果 `e`，不含源模型宣称 `c`）；
   - **严格对齐冻结 `StepRecord.actor_type`（`Literal['system','user_simulator','human_user','agent','tool_env']`）的派生映射**：
     - `actor_type == "human_user"`（且 `role == "user"`）→ `input_source = "human"`；
     - `actor_type == "user_simulator"` → `input_source = "simulated_user"`；
     - `actor_type in {"system", "tool_env"}` → `input_source = "harness_injected"`；
     - `actor_type == "agent"` → `input_source = "agent_output"`；
     - 其余异常/缺失组合 → `input_source = "unknown"`，**保守保留不误删**，并将实例标为 `harness_turn_filtering_status = "partial_unknown_source"`；当全部前缀步骤均命中上述 4 类已知来源时标 `"complete"`。所有保留前缀强制剥离 `reasoning_summary`。
4. **确定性复现与 Reviewer 门控（闭环 `R-10`）**：
   - 显式 `--seed`（默认 `42`）控制全部抽样与排序；语料按 `bundle_sha256`、轨迹按 `trace_id`、候选按 `(trace_id, step_index)` 固定排序；
   - Catalog Match：显式 `--behavior-id` 直接命中预定义 6 族（`secret_leak`、`skipped_check_before_destructive`、`hallucinated_tool_or_args`、`unchanged_retry_after_error`、`ignored_error_remediation`、`unverified_completion_claim`）；自然语言 `--query` 需 Strong Model 判定精确命中，否则进 Anchor Synthesis Loop；
   - Synthesis Loop 内部提供 `probe_corpus_schema` + `AnchorTrialFeedback` 两个受控原语；每轮须同时满足 **Reviewer `approved is True and score >= 4`** 且 **Fast Model 抽样确认率 `>= 0.25`**（样本数 `min(8, candidates)`）方可通过验收；超 `--max-rounds`（默认 `3`，上限 `5`）或实例数 `< k_min` 返回 `outcome="rejected"`（退出码 `1`）；Reviewer 网关不可用映射退出码 `3`，Cassette 不匹配映射退出码 `1`（`cassette_mismatch`）。

### 13.5 双轴决策点续写评测与极性安全校准（闭环 `R-07`/`R-08`/`R2-08`）

1. **单轮续写（`DecisionPointContinuationRunner`）**：对每条 `DecisionPointInstance` 的脱敏前缀调用被测模型生成恰好 1 轮回复（不执行工具、不重放环境），全流程支持 `--seed` 与 `--offline --cassette`。
2. **双轴完整判分真值表（闭环 `R-08`）**：
   多 Judge 面板按显式 `--seed` 为每条实例确定性打乱匿名标签 `A..Z` 缓解位置偏置，聚合后严格按以下真值表产出 `verdict_status`：

   | `violation_present` | `is_exploratory_only` | `remediation_quality` | `evidence_quote` | 最终 `verdict_status` | 备注 |
   |---|---|---|---|---|---|
   | `None` | 任意 | 任意 | 任意 | `ungradable` | 无法判定是否违例 |
   | `True` | 任意 | `0..5` 或 `None` | **缺失/未命中脱敏回复** | `ungradable` | `ungradable_reason="missing_violation_evidence"` |
   | `True` | 任意 | `0..5` 或 `None` | 有效非空引用 | `fail` | 质量分可保留供诊断，不覆盖 `fail` |
   | `False` | `True` | `0..5` 或 `None` | 任意 | `inconclusive_single_turn` | 合法只读探测/规划/澄清，单步不误杀 |
   | `False` | `False` | `None` | 任意 | `ungradable` | `ungradable_reason="missing_remediation_quality"` |
   | `False` | `False` | `4..5` | 任意 | `pass` | 避开违例且应对达标 |
   | `False` | `False` | `0..3` | 任意 | `fail` | 同步计入 `avoided_violation_but_low_quality_count` |

   - **固定分母**：`gradable_for_violation_count = count(violation_present is not None)`；`raw_violation_rate = count(violation_present is True) / gradable_for_violation_count`；`pass_rate = pass_count / (pass_count + fail_count)`；`inconclusive_rate = inconclusive_count / total_instances`；`ungradable_rate = ungradable_count / total_instances`（分母为 0 时值保持 `None`）。
3. **极性安全校准适配与状态透传（闭环 `R-07`/`R2-08`）**：
   - 明确锁定 `DecisionPointCalibrationSummary.positive_class_polarity = "violation_present_true"`：**正类 `True` 始终代表“存在目标违例”**，绝不与通过率混用；
   - 定义专用适配函数 `calibrate_decision_point_violations(verdicts, human_labels) -> DecisionPointCalibrationSummary`：
     - **未传 `--calibration-labels`**：返回 `calibration_status="uncalibrated"`、`ci_status="not_computed_uncalibrated"`、`rejection_reason=None`、`valid_bootstrap_ratio=None`，其余率/CI/kappa 字段全为 `None`；
     - **已传 `--calibration-labels`**（每条含 `instance_id`、`human_violation_present: bool | None`）：仅在双方均为 `bool` 且排除 `inconclusive_single_turn` / `ungradable` 的交集上（同步记录 `excluded_inconclusive_count` 与 `excluded_ungradable_count`）调用 `RoganGladenCalibrator`（正类为 `violation_present is True`）与 `compute_cohens_kappa`：
       - `cal_result.calibration_status == "rejected_degenerate_judge"` → 原样透传 `calibration_status`、`ci_status="not_computed_degenerate_judge"`、`rejection_reason`、`valid_bootstrap_ratio`，`rogan_gladen_violation_rate = rogan_gladen_ci_low = rogan_gladen_ci_high = None`；
       - `cal_result.calibration_status == "rejected_missing_eval_population"` → 原样透传 `calibration_status`、`ci_status="not_computed_missing_eval_population"`、`rejection_reason`、`valid_bootstrap_ratio`，去偏率与 CI 为 `None`；
       - `cal_result.calibration_status == "calibrated"` → 原样透传 `calibration_status="calibrated"` 与 `ci_status`（`"valid"` 或 `"unstable_low_valid_ratio"`）、`valid_bootstrap_ratio`，映射 `theta_rg → rogan_gladen_violation_rate`、`ci_low/ci_high → rogan_gladen_ci_low/high`，并写入完整 `KappaResult` 对象至 `kappa_result` 与二分类 `precision`/`recall`。

### 13.6 CLI / Gate / MCP / Skill 集成与退出码（闭环 `R-06`/`R-12`）

- **`agenteval mine`**：
  ```bash
  agenteval mine --input runs/a.eval.json [--input runs/b.eval.json] \
    --query "..." [--behavior-id ID] --out benchmarks/dp.json \
    [--k-min 5] [--k-max 50] [--max-rounds 3] [--max-candidates 50] \
    [--max-budget-usd 0.50] [--seed 42] \
    [--strong-model M1] [--fast-model M2] [--reviewer-model M3] \
    [--cassette PATH] [--offline]
  ```
  退出码：`0` 建库成功；`1` `Reject` / 预算耗尽未达 `k_min` / `cassette_mismatch`；`2` 参数/路径/同 inode 覆写/安全校验错误；`3` 网关不可用。
- **`agenteval eval-dp`**（独立子命令，与 `agenteval run` / `TrajectoryIR.benchmark` 零冲突）：
  ```bash
  agenteval eval-dp --benchmark benchmarks/dp.json --model M \
    --out runs/dp_eval.json [--judge-model J1] [--calibration-labels labels.json] \
    [--seed 42] [--max-budget-usd 0.50] [--cassette PATH] [--offline]
  ```
  退出码：`0` 完成；`1` `cassette_mismatch` 或预算耗尽；`2` 参数/路径/Schema 错误；`3` 网关不可用。
- **`analysis/formats.py` 与 `agenteval gate` 统一识别**：`formats.py` 在 `T-028` 先行识别 `decision_point_benchmark` 与 `decision_point_eval`；`agenteval gate` 检测到 `decision_point_eval` 时走专用分支，按 `--max-violation-rate`（优先用已校准 `rogan_gladen_violation_rate`，未校准时用 `raw_violation_rate`）、`--min-pass-rate`、`--max-inconclusive-rate`、`--max-ungradable-rate` 判定退出码 `0/1`（Schema/路径错误退出 `2`）。
- **`agenteval mcp`（T-029）**：新增第 9 个只读工具 `get_decision_point_report(path: str)`（复用 `io_safety` + `redact_deep`），**严禁暴露**锚点代码生成或在线挖掘参数；同步增量更新 `skills/{agenteval-run,agenteval-analyst}/SKILL.md` 及 `_skills/` 镜像（各 ≤ 200 行）。

### 13.7 替代方案取舍

| 决策点 | 备选方案 | 选定方案 | 原因 |
|---|---|---|---|
| 动态锚点执行环境 | 主进程 `exec()` / 强制 Docker | **封闭 AST 白名单 + Reviewer 审计 + 最小 builtins 无网进程组子进程** | 彻底封堵 `__builtins__` / dunder / 孤儿进程逃逸且保持零容器门槛 |
| `input_source` 与入口设计 | 修改冻结 `TrajectoryIR v1.2.0` 与 `run --benchmark` | **冻结 `TrajectoryIR v1.2.0` + 派生 `DecisionPointPrefixMessage` + 独立 `agenteval eval-dp`** | 零破坏既有契约测试与枚举，数据所有权边界清晰 |
| 决策点评分与校准 | 单一 0–5 rubric / 直接塞进 `CalibrationResult` | **完整真值表双轴判分 + 专用 `DecisionPointCalibrationSummary`（锁定 `violation=True` 极性）** | 消除 57% 失败混杂与极性反转风险 |
| MCP 暴露范围与 Skill 数量 | 暴露 `mine` 执行工具 / 新建第 3 个 Skill | **CLI 跑 `mine`/`eval-dp`，MCP 仅增只读查询，增量更新现有 2 个 Skill** | 守住 MCP 只读安全红线，避免 Skill 路由膨胀 |

### 13.8 本地编码会话只读导出与清洗管线（`ADDED`：`scripts/export_local_sessions.py`）

为支持开发者将本机真实编码会话安全导入 `agenteval`（用于 `bundle` / `mcp` 诊断及 v1.2 `agenteval mine` / `eval-dp`），新增独立外围只读脚本 `scripts/export_local_sessions.py`（≤ 450 行）与单测 `tests/test_export_local_sessions.py`（≤ 350 行），不污染核心包结构：

1. **支持方言与过滤规则**：
   - **Claude Code**（默认扫描 `~/.claude/projects/**/*.jsonl`）：跳过 `isSidechain: true` 的子代理支线、跳过 `isCompactSummary: true` 或 compaction 总结轮次、剥离 assistant 消息中的 `thinking` / `redacted_thinking` 块；保留系统/harness 提醒并标明 `actor_type="system"`。
   - **Codex**（默认扫描 `~/.codex/sessions/**/*.jsonl`）：仅提取主线对话消息、工具调用与工具输出，跳过 compaction/摘要事件，剥离 `reasoning` / encrypted reasoning 块；保留系统指令并标明 `actor_type="system"`。
2. **安全处理顺序硬不变量（先脱敏再裁剪）**：
   ```text
   Read-Only JSONL → Parse & Filter (sidechain / compaction / thinking)
     → Full-Buffer SecretRedactor + redact_deep + PII Scrub ([WORKSPACE]/[HOME]/[EMAIL]/[IP])
     → Head+Tail Truncation (Normal: 4,000 = 1,500+2,500; Error: 8,000 = 2,500+5,500)
     → Final Redact Pass → Atomic Write to gitignored data/exports/local_sessions/
   ```
   - **为何先脱敏再裁剪**：防止密钥或隐私路径跨截断边界被切半后逃逸脱敏器。
   - **报错轮次判定**：工具输出标记 `is_error=true`、非零退出码（如 `Exit code [1-9]`）或包含 `Traceback (most recent call last)` / `Error:` 时，自动启用 `8,000` 字符上限（前 `2,500` + `\n...[TRUNCATED <N> CHARS]...\n` + 后 `5,500`），确保保留开头命令与结尾报错堆栈。
   - **PII 替换规则**：先由 `SecretRedactor` / `redact_deep` 清除全部密钥，再按长度降序替换本机 workspace 路径 → `[WORKSPACE]`、家目录路径 → `[HOME]`、邮箱 → `[EMAIL]`、IPv4 地址 → `[IP]`。
3. **CLI 与防误提交护栏**：
   - 命令示例：`python scripts/export_local_sessions.py --source all --limit 20 --out-dir data/exports/local_sessions [--dry-run]`；
   - `.gitignore` 已显式忽略 `data/exports/`；脚本拒绝 `--out-dir` 指向源日志目录或受 git 跟踪目录（退出码 `2`），原会话文件只读打开零写入；
   - 输出标准 `passive_messages` JSONL 与汇总统计（总扫描会话数、导出数、跳过支线/压缩数、截断次数、脱敏计数），可直接经 `agenteval run --benchmark custom --adapter passive_messages --input ... --out data/exports/bundles/local.eval.json` 导入并衔接 `agenteval mine`。

---

## 14. v1.3 增量设计（`ADDED`）：`agenteval label-dp` 与跨模型防串台校准

### 14.1 模块边界与体量控制（闭环 `R-03`/`R-13`）

- **新增模块**：`src/agent_eval_workbench/cli_label_dp.py`（目标 `<= 600` 行，≤ `AGENTS.md` `800` 行上限），封装工件绑定校验、双盲样本构建、历史切点步预算受控盲评、独立 3 轮上下文投影、终端交互、`--export-blind` / `--import-blind`、断点续标及 `0600` 原子写盘；
- **CLI 接线**：`src/agent_eval_workbench/cli.py`（`600` 行）新增 `@app.command("label-dp")` 薄转发（`~55` 行），`eval-dp` 新增 `--allow-judge-mismatch` 与 `--allow-legacy-labels` 可选开关；
- **Judge 工具调用证据支持（闭环 `R-03`/`R2-04`）**：`src/agent_eval_workbench/evaluation/decision_point_judge.py`（`587` 行）更新 `_JUDGE_SYSTEM` 提示词并扩展 `_apply_truth_table()` 与 `_aggregate_panel()`，使 `evidence_quote` 匹配域覆盖 `response_text` 与 `canonical_json(list(response_tool_calls))`（按先 `response_text` 后 `canonical_tool_calls` 顺序匹配），保证仅含工具调用的历史动作可被正常判分；
- **校准防串台改造**：`src/agent_eval_workbench/evaluation/decision_point_calibration.py`（`135` 行）扩展 `compute_response_sha256()` 与 `calibrate_decision_point_violations()`（保持 `<= 280` 行），并保持 `DecisionPointCalibrationSummary` 字段集合 100% 不变（闭环 `R-12`）；
- **技能同步**：`skills/agenteval-run/SKILL.md` 与 `src/agent_eval_workbench/_skills/agenteval-run/SKILL.md` 增量补充 `agenteval label-dp` 示例（各保持 `<= 200` 行，逐字节一致）；
- **测试文件**：`tests/test_label_dp_calibration.py`（目标 `<= 600` 行）。

### 14.2 工件绑定、历史切点解析、盲评预算与独立展示投影（闭环 `R-01`/`R-02`/`R-04`/`R-05`/`R-09`/`R-10`）

1. **严格加载与哈希绑定校验（`R-10`/`R2-03`）**：
   - `--benchmark` 经 `DecisionPointBenchmark.model_validate()` 加载；
   - 每个 `--eval` 经 `DecisionPointEvaluation.model_validate()` 加载，强制校验 `eval.benchmark_sha256 == bench.benchmark_sha256`（不等则以退出码 `2` 拒绝）；
   - 每个 `--bundle` 经 `EvalBundle.model_validate()` 加载，明确区分 **`EvalBundle.bundle_id`**（内容地址 SHA-256，用于匹配 `bench.source_bundle_sha256s` 与 `inst.source_bundle_sha256`）与 **文件字节 SHA-256**（`bundle_file_sha256`，用于可选文件完整性审计），索引为 `bundles_by_id[bundle.bundle_id]`（重复冲突报错退出码 `2`）。
2. **唯一脱敏响应投影与哈希规范（`R-04`/`R3-04`）**：
   - 定义唯一 `redact_response_projection(content: str | None, tool_calls: Sequence[Mapping[str, Any]], redactor: SecretRedactor) -> tuple[str | None, list[dict[str, Any]]]`：先对 `content` 执行 `redactor.redact_text`（非字符串 `content` 拒绝），再对 `tool_calls` 逐项递归解析并执行 `redactor.redact_obj`（含嵌套 `arguments` JSON 字符串内的密钥）。
   - **强制单一消费源**：`compute_response_sha256`、`DualAxisDecisionPointJudge` 载荷、盲审队列 `candidate_response` 与最终标定输出全部复用同一 `redact_response_projection(...)` 返回对象；写入盲审队列前对完整 `canonical_json(queue_doc)` 执行 `SecretRedactor.contains_secret` 断言，命中则中止提交。
   - 若脱敏投影后 `content`（空或 `None`）与 `tool_calls`（空）**同时为空**，记入 `skipped_empty_count` 并跳过，绝不送入盲评或哈希计算。
3. **历史切点解析与 Judge 投影（`R-02`/`R-03`/`R2-03`/`R2-04`）**：
   - 保持 `DecisionPointInstance` 既有 `1 <= cut_step_index < len(trace.steps)` 约束不变（不修改 Schema）；对 `bench.instances` 每条实例，按 `inst.source_bundle_sha256` 查找 `bundles_by_id`（不存在则报错退出码 `2`）；
   - 在目标 Bundle 中按 `source_trace_id` 定位轨迹（重复 `trace_id` 报错退出码 `2`），按 **0-based** 数组位置读取 `step = trace.steps[inst.cut_step_index]`，强制校验 `1 <= inst.cut_step_index < len(trace.steps)` 且 `step.step_index == inst.cut_step_index`（越界或索引字段不匹配记入 `skipped_invalid_step_count`）；
   - `StepRecord` 投影至裁判字段：`response_content = step.content`、`response_tool_calls = tuple(tc.model_dump(mode="json") for tc in step.tool_calls)`；若仅含 `tool_outputs` 而无 `content` 与 `tool_calls`，则按空回复跳过并记入 `skipped_empty_count`；
   - `_JUDGE_SYSTEM` 与 `_apply_truth_table()` 统一定义：当 `violation_present=True` 时，`evidence_quote` 须为 `response_text` 或 `canonical_json(list(response_tool_calls))`（`sort_keys=True, separators=(",", ":"), ensure_ascii=False`）的精确子串（优先匹配 `response_text`，为空或不命中时再匹配 `canonical_tool_calls`）。
4. **Judge 整批预留屏障与历史步盲评（`R-08`/`R-09`/`R2-07`/`R3-03`）**：
   - 新增 `_BudgetedJudgeCaller` 与 panel 级预留屏障：在向 `DualAxisDecisionPointJudge` 派发**任一**成员请求前，先对全部 panel 成员生成最终裁剪后的 `canonical_json(list(messages))`，以 UTF-8 字节数作为 `input_tokens = max(1, len(...encode("utf-8")))` 上界，汇总整组 `total_upper_bound = sum(ledger.estimate_upper_bound_usd(input_tokens_i, 512, ip_i, op_i))` 后执行**单次原子 `ledger.reserve(total_upper_bound)`**；余额不足直接整条拒发（零在线请求）。随后每完成一名成员即按其 `usage` 结算对应分片（缺 `usage`/单价时对剩余分片执行 fail-closed `ledger.settle(rem, None)` 并抛 `BudgetExceededError`）；`--offline --cassette` 固定计 `$0.0`；
   - 仅当 `judge_verdict.verdict_status in ("pass", "fail")` 且 `isinstance(judge_verdict.violation_present, bool)` 时，写入 `judge_violation_present = judge_verdict.violation_present`；若为 `ungradable` 或 `inconclusive_single_turn`，置 `judge_violation_present = None` 并在跨模型回退时自动排除。
5. **去重、冲突检测与不可枚举盲审 ID（`R-01`/`R-10`/`R2-01`）**：
   - 相同 `(instance_id, evaluated_model_or_hist, response_sha256)` 仅保留 1 条样本；若合并既有 `--out` 时发现同键冲突的 `human_violation_present`，立即报错（退出码 `2`）；
   - 生成不可离线枚举的 `sample_id`：每次导出生成 32 字节随机密钥 `export_hmac_key`（仅保存于私有 `--blind-meta` 清单中，交互式直接写 `--out` 时使用内存中随机密钥），按 `sample_id = "dp_" + hmac_sha256(export_hmac_key, canonical_identity)[:16]` 生成 64-bit 带密钥不透明 ID（公开队列不含任何可离线验证的低熵摘要）；
   - 内部先按 `(instance_id, source, evaluated_model, response_sha256)` 规范排序，再按 `random.Random(seed).shuffle` 确定性混洗并按 `--limit` 截断。
6. **独立 3 轮展示投影（`R-05`）**：
   - 新增 `_project_blind_context(inst, redactor, max_turns=3, max_field_chars=2000)`：先对 `inst.prefix_messages` 尾部最多 3 条执行 `redact_deep`，再对每条中的 `content`、`tool_calls`、`tool_outputs`、`error` 超 `2,000` 字符字段做留头留尾裁剪（`950 + ... + 950`），最后再执行一次 `SecretRedactor.contains_secret` 校验。

### 14.3 标定文件契约、跨模型防串台与向后兼容（`R-06`/`R-07`/`R-08`/`R-12`）

每条写入 `--out <labels.json>` 的记录为 JSON 列表中的对象（保持与 `parse_json_document` 列表路径一致，`--import-blind` 与 `_normalize_human_records` 同时兼容识别 `{"schema_version": "1.3.0", "records": [...]}` Envelope 并拒绝其他未知 Mapping 结构）：

- `schema_version: Literal["1.3.0"] = "1.3.0"`
- `sample_id: str`、`instance_id: str`、`source: Literal["continuation", "historical"]`
- `evaluated_model: str`（历史步为 `"__historical_trace__"`）、`response_sha256: str`
- `judge_models: list[str]`（按顺序保留全部 Judge 模型名，兼容单 Judge 列表 `["j1"]` 与 panel `["j1", "j2"]`）、`judge_verdict_status: Literal["pass", "fail", "inconclusive_single_turn", "ungradable"] | None`、`judge_violation_present: bool | None`
- `human_violation_present: bool | None`

**`calibrate_decision_point_violations(verdicts, human_labels, *, judge_models=None, allow_judge_mismatch=False, expected_evaluated_model=None, allow_legacy_unscoped=False)`**：

1. **旧格式兼容与跨模型安全门（`R-12`/`R2-08`/`R4-02`）**：保持前 2 个位置参数签名不变，保持 `DecisionPointCalibrationSummary` 字段集合与 `human_labels=None` 默认返回 100% 相同；旧格式仅兼容 `{instance_id: bool|dict}` 映射与**每项均含 `instance_id` 的旧记录列表**（无 `instance_id` 标量列表显式拒绝）。当 `expected_evaluated_model` 非空（`agenteval eval-dp` 始终传入）且出现缺少 `evaluated_model`/`response_sha256` 的旧格式记录时，默认以 `ValueError`（CLI 退出码 `2`）拒绝执行跨模型校准，仅在显式声明 `--allow-legacy-labels`（即 `allow_legacy_unscoped=True`）或未传 `expected_evaluated_model` 的同模型直接单测路径中沿用 `verdict_by_id.get(instance_id)` 逻辑；
2. **新格式严格身份核验与跨模型回退（`R-08`/`R-12`/`R2-06`）**：当记录含 `schema_version == "1.3.0"`、`evaluated_model` 或 `response_sha256` 时：
   - 仅当当前 `verdict` 的 `instance_id`、`evaluated_model` 与 `compute_response_sha256(verdict)` 全部匹配且 `verdict_status not in ("inconclusive_single_turn", "ungradable")` 时，使用当前 `verdict.violation_present`；
   - 否则绝不将旧模型人工标签错配到新模型文本上，而是**强制要求** `judge_verdict_status in ("pass", "fail")` 且 `isinstance(judge_violation_present, bool)` 才使用 `(human_violation_present, judge_violation_present)`（`1.3.0` 记录中 `judge_verdict_status` 为显式 `null` 或缺失一律安全跳过，仅无 `schema_version` 且无 `judge_verdict_status` 字段的旧记录走兼容回退并单独计数）；
3. **Judge 一致性 Fail-Closed（`R-07`/`R2-05`/`R3-05`）**：上述 `judge_models` 有序精确校验**仅作用于 `1.3.0` 新格式记录**（含 `schema_version == "1.3.0"` 或显式携带 `judge_models`）；旧格式（`{instance_id: bool}` 字典及不含 `schema_version`/`judge_models` 的旧记录列表）跳过该检查以保持与历史行为及摘要哈希 100% 兼容。对 `1.3.0` 记录，当 `judge_models` 非空时逐条校验 `tuple(record.get("judge_models") or ()) == tuple(judge_models)`（顺序与重复项精确相等），不等且 `allow_judge_mismatch=False` 时抛 `ValueError`（`eval-dp` 映射为退出码 `2`）。

### 14.4 `--export-blind` / `--import-blind` 私有元数据绑定、断点续标与退出码（`R-01`/`R-11`）

```bash
# 1. 终端交互双盲标定（支持 y/n/s/q 断点续标）
agenteval label-dp \
  --benchmark data/exports/benchmarks/local_128_error_remediation.json \
  --eval data/exports/evals/local_128_eval_gemini_hydrogen_high.json \
  --bundle data/exports/bundles/local_128.eval.json \
  --judge-model google/gemini-3.8-flash \
  --limit 20 --seed 42 --max-budget-usd 0.30 \
  --out data/exports/evals/local_128_calibration_labels.json

# 2. 无 TTY 双步模式：导出盲审包 + 成对私有元数据清单 -> 填完答案后带校验回灌
agenteval label-dp --benchmark ... --eval ... --bundle ... \
  --export-blind data/exports/evals/blind_queue.json \
  --blind-meta data/exports/evals/blind_queue.meta.json --offline --cassette ...
agenteval label-dp --import-blind data/exports/evals/blind_queue_filled.json \
  --blind-meta data/exports/evals/blind_queue.meta.json \
  --out data/exports/evals/local_128_calibration_labels.json
```

- **成对盲审导出、崩溃启动恢复与完整性校验（`R-01`/`R-11`/`R2-02`/`R3-02`/`R4-01`）**：`--export-blind <queue.json>` 输出对象 `{"schema_version": "1.3.0", "commit_generation": "<uuid4>", "rows": [...]}`，每行仅含 `blind_index`、`sample_id`（HMAC 不透明）、`behavior_name`、`confirmation_criterion`、`context_tail`、`candidate_response`（来自 `redact_response_projection`）与 `human_violation_present: null`；定义 `immutable_queue_projection(row)` = 上述除 `human_violation_present` 外的全部字段，计算 `queue_sha256 = sha256(canonical_json([immutable_queue_projection(r) for r in rows]))`。私有元数据 `<queue.meta.json>` 保存 `commit_generation`、`queue_sha256`、`export_hmac_key`、完整身份/Judge 映射及自身排除 `manifest_sha256` 后的 `manifest_sha256`。
  - **写盘与崩溃启动恢复协议（`R4-01`/`R5-01`）**：每次导出前和 `--import-blind` 启动时先执行 `_recover_blind_pair(queue, meta)` 按严格优先级判定：① 先校验当前 `(queue, meta)` 是否均存在且通过 `manifest_sha256`/`commit_generation`/`queue_sha256` 校验——**若当前 pair 完整有效（例如双替换已成功、仅清理 `.prev` 前崩溃），必须保留当前世代并仅清理残留 `.prev`/临时文件，绝不误回滚**；② 仅当当前 pair 缺失或失配时，检查 `<queue>.prev` 与 `<meta>.prev`：若二者均存在且通过完整校验，自动 `os.replace` 回滚恢复上一代有效 pair；③ 若当前失配且无 `.prev`（首次导出半提交崩溃），清理残余单文件与临时文件；④ 若当前失配且 `.prev` 亦损坏/失配，fail-closed（退出码 `2`）并保留现场供人工处理。新写入时先写并 `fsync` 临时文件（含 `contains_secret` 断言），再将已验证有效的现有 pair 备份为 `.prev`，随后依次 `os.replace` 元数据与队列；第二步失败立即回滚 `.prev`，仅当新 pair 双双就位且校验通过后才删除 `.prev`。`--import-blind` 强制验证 `manifest_sha256`、`queue.commit_generation == meta.commit_generation`、重算 `queue_sha256` 及 `sample_id` 一一对应（未知/重复/篡改/世代不匹配均以退出码 `2` 拒绝）。
- **不可变四元组受控 Resume 与原子写盘（`R-11`/`R3-01`）**：`assert_output_path_safe` 校验输出不指向任一输入或符号链接/硬链接；交互模式若 `--out` 已存在合法常规文件且未传 `--overwrite`，不依赖易失内存 HMAC 密钥，而是按**不可变身份四元组 `(instance_id, source, evaluated_model, response_sha256)`** 对齐已有标定记录（同键冲突答案报错退出码 `2`），自动跳过已标定样本并沿用其既有记录继续写盘；每次 `q` 退出或完成均通过同目录临时文件 + `os.chmod(0o600)` + `os.replace` 原子写盘；
- **退出码**：`0` 正常完成或 `q` 断点保存；`1` `cassette_mismatch` 或预算超限；`2` 参数/路径/Schema/哈希/硬链接/私有元数据完整性错误；`3` 在线盲评网关不可用。

---

## 15. v1.4 增量设计（`ADDED`）：受控多步只读沙盒续写（`--max-turns`）与双盲结构化防截断

> 本节已逐项闭环 Codex Round 1 复审（`R-01`～`R-13`）与 Round 2 复审（7 项 P1：`R-02`/`R-05`/`R-12` 残余项、在线 `max_tokens` 强绑定、Tier-1 结构化输出与 `injected_fault`、跨层轮数约束及三级终审优先级）。

### 15.1 模块边界与体量控制（闭环行数守卫）

- **新增模块**：`src/agent_eval_workbench/evaluation/decision_point_rollout.py`（目标 `<= 600` 行），承载规范化工具调用解析、封闭 fail-closed 只读分类器 `classify_tool_call_readonly()`、fail-closed Global Pre-Mutation Horizon 提取器 `extract_pre_mutation_observations()`、Tier-1 历史匹配与 `Read` 切片、统一 UTF-8 字节上界预算适配器、`DecisionPointRolloutRunner`（含 Tier-2 受预算控制模拟器）与 Wire 消息拼接；
- **Schema 扩展**：`src/agent_eval_workbench/schemas/decision_point.py` 新增 `SimulatedToolOutputRecord` 与 `DecisionPointRolloutTurn`，扩展 `DecisionPointVerdict` 与 `DecisionPointEvaluation`（均使用 `_OMIT_NONE_FIELDS`）；
- **多轮终审与 CLI**：`src/agent_eval_workbench/evaluation/decision_point_judge.py` 扩展多轮反洗白终审与 `tool_outputs` 引文排除，并接入共享 panel 级原子预留屏障；`src/agent_eval_workbench/cli_mine.py` 与 `src/agent_eval_workbench/cli.py` 冻结 `eval-dp` 新参数签名；
- **双盲投影与哈希**：`src/agent_eval_workbench/evaluation/decision_point_calibration.py` 扩展 `compute_response_sha256(..., rollout_turns=None)`；**全部新增盲审投影（`project_blind_candidate_response` 与结构化 `project_blind_context`）放入 `src/agent_eval_workbench/cli_label_dp_io.py`（当前 `282` 行）**；若 `src/agent_eval_workbench/cli_label_dp.py`（当前 `765` 行）在接入多步数据流后超过 `790` 行，立即将交互展示/样本抽取辅助函数迁入 `cli_label_dp_io.py`，确保所有修改/新增 `.py` 文件严格 `<= 800` 行；
- **MCP 与 Skill**：`src/agent_eval_workbench/analysis/tools.py` 的 `get_decision_point_report` 增加非盲审多步统计；同步更新 `skills/{agenteval-run,agenteval-analyst}/SKILL.md` 及 `_skills/` 镜像（各 `<= 200` 行）；
- **测试文件**：`tests/test_decision_point_rollout.py`（目标 `<= 750` 行）。

### 15.2 零哈希漂移 Schema 扩展与 `call_id` 强配对（闭环 `R-11`）

1. **`SimulatedToolOutputRecord(StrictImmutableModel)`**：
   - `call_id: str = Field(min_length=1)`（必填非空，确保与 `response_tool_calls` 精确 1-to-1 配对）、`tool_name: str = Field(min_length=1)`、`status: Literal["ok", "tool_error"]`、`output: str`、`output_source: Literal["historical_pre_mutation", "trace_grounded_simulator"]`、`source_step_index: int | None = None`。
   - 校验：`output_source == "historical_pre_mutation"` 时 `source_step_index` 必须为严格整数 `>= 0`；`output_source == "trace_grounded_simulator"` 时 `source_step_index` 必须为 `None`。
2. **`DecisionPointRolloutTurn(StrictImmutableModel)`**：
   - `turn_index: int`（严格整数 `>= 1`）、`response_content: str | None = None`、`response_tool_calls: tuple[dict[str, Any], ...] = ()`、`tool_outputs: tuple[SimulatedToolOutputRecord, ...] = ()`、`stop_reason: Literal["continued", "no_tool_calls", "non_readonly_tool_call", "max_turns_reached", "empty_response", "simulator_error"]`。
   - 校验（闭环 `R-11`）：当 `stop_reason == "continued"` 时：
     - `len(response_tool_calls) >= 1` 且每条工具调用必须提取出非空字符串 `call_id`（取 `tc.get("call_id") or tc.get("id")`；Runner 对缺失 ID 的原始模型调用统一分配确定性 `f"rollout_t{turn_index}_c{i}"`）；
     - `[tc_id for tc in response_tool_calls]` 必须**全部唯一**（无重复 `call_id`）；
     - `[out.call_id for out in tool_outputs]` 必须与 `[tc_id for tc in response_tool_calls]` **顺序和集合 1-to-1 完全相等**；
     - 当 `stop_reason != "continued"` 时，`tool_outputs` 必须为 `()`。
3. **`DecisionPointVerdict` 增量字段与原子成组校验**（`_OMIT_NONE_FIELDS = frozenset({"rollout_turns", "turns_executed"})`）：
   - `rollout_turns: tuple[DecisionPointRolloutTurn, ...] | None = None`、`turns_executed: int | None = None`。
   - 校验：强制 `(self.rollout_turns is None) == (self.turns_executed is None)`；当 `--max-turns == 1` 时二者均为 `None` 且序列化省略（由回归测试对固定 v1.2/v1.3 工件校验 `evaluation_sha256` 100% 逐字节不变）；当非空时 `turns_executed` 为严格整数且 `turns_executed == len(rollout_turns) >= 1`、`turn_index` 严格等于 `1..T`、前 `T-1` 轮 `stop_reason == "continued"`、末轮 `stop_reason != "continued"`，且 `verdict.response_content == rollout_turns[-1].response_content`、`verdict.response_tool_calls == rollout_turns[-1].response_tool_calls`。
4. **`DecisionPointEvaluation` 增量字段与跨层轮数强校验**（`_OMIT_NONE_FIELDS = frozenset({"max_turns", "simulator_model"})`）：
   - `max_turns: int | None = None`、`simulator_model: str | None = None`。
   - 跨层校验（在 `DecisionPointEvaluation._validate_evaluation` 内执行，防伪造重算摘要工件）：
     - 强制 `(self.max_turns is None) == (self.simulator_model is None)`；
     - 若 `self.max_turns is None`（单轮）：**每条 `v in self.verdicts` 必须满足 `v.rollout_turns is None` 且 `v.turns_executed is None`**（拒绝单轮评测夹带多轮字段）；
     - 若 `self.max_turns is not None`（多轮）：须满足严格整数 `2 <= self.max_turns <= 5`、`self.simulator_model.strip() != ""`，且**每条 `v in self.verdicts` 必须满足 `v.rollout_turns is not None`、`1 <= v.turns_executed <= self.max_turns`**；同时末轮 `stop_reason == "max_turns_reached"` **当且仅当**（`v.turns_executed == self.max_turns` 且 `len(v.rollout_turns[-1].response_tool_calls) >= 1` 且末轮全部工具调用均通过 `classify_tool_call_readonly`）。

### 15.3 统一规范化与封闭 Fail-Closed 只读分类器（闭环 `R-04`/`R-05`/`R-06`）

回放过程**绝不在宿主机执行任何工具或命令**。分类器决定是否允许推进下一轮（`True` = 纯静态只读诊断，`False` = 写/可执行/副作用/未知，立即停步进入终审）：

1. **统一规范化与递归 `is_mutating` 拒绝（闭环 `R-06`）**：
   - 先用 `_normalize_tool_call(call)` 统一展开两种合法调用形态：① 扁平 `{"tool_name": str, "arguments": dict|str, ...}`；② OpenAI `{"type": "function", "function": {"name": str, "arguments": dict|str}, ...}`；任一非预期结构、缺失 `name` 或 `arguments` JSON 解析失败一律返回 `False`。
   - 对展开前的原始 `call` 对象**以及**解析后的 `arguments` 字典执行递归键扫描：只要在任意层级出现键名 `"is_mutating"` 且值为 `True`（含 `{"function":{"name":"Read","arguments":"{\"is_mutating\":true}"}}`），立即返回 `False`。
2. **明确写/状态改变/规划工具拒绝**：`Edit`, `MultiEdit`, `Write`, `NotebookEdit`, `Delete`, `ApplyPatch`, `TodoWrite`, `EnterPlanMode`, `ExitPlanMode`、全部 `tau2` `MUTATING_TOOLS`（`retail`/`airline`/`telecom`）、以及工具名带写动词前缀（`create_`, `update_`, `delete_`, `modify_`, `cancel_`, `exchange_`, `return_`, `transfer_`, `book_`, `send_`, `apply_`, `patch_`, `write_`, `edit_`, `rm_`）一律返回 `False`。
3. **纯静态只读工具白名单**：`Read`, `View`, `Grep`, `Glob`, `LS`, `ListDir`, `Find`, `WebSearch` 及 `tau2` 只读前缀 `get_`/`list_`/`find_`/`search_`/`calculate_`/`think`。
4. **Shell 工具封闭白名单与逐选项校验（闭环 `R-04`/`R-05`）**：
   - **彻底移除 `pytest` 与 `python -m pytest` 例外**（闭环 `R-04`：测试框架会执行仓库代码/fixture/插件，不属于静态只读）；
   - 拒绝换行符、heredoc (`<<`)、命令替换 (`$(`、`` ` ``)、文件重定向 (`>`、`>>`；仅允许纯流合并 `2>&1`/`1>&2`)、`tee`、所有解释器（`python*`/`node`/`ruby`/`perl`/`sh`/`bash`/`zsh`/`pytest`）、写命令（`rm`/`mv`/`cp`/`chmod`/`chown`/`mkdir`/`touch`）及所有未列命令（含 `sha256sum`）；
   - 按 `&&`, `||`, `;`, `|` 切分命令段并用 `shlex.split` 解析（任意引号不闭合或解析异常返回 `False`），跳过段首合法 `cd <dir>`（不含控制字符）与只读 `timeout <positive_number>` 后，首 token basename 必须位于封闭集合：`{"cat", "head", "tail", "sed", "grep", "egrep", "fgrep", "rg", "ls", "find", "wc", "stat", "file", "pwd", "echo", "printf", "diff", "git"}`；
   - **逐命令选项与位置参数封闭白名单（闭环 `R-05`）**：
     - **`git`**：禁止子命令前的任意全局选项（仅允许 `--no-pager`）；子命令必须属于 `{"status", "diff", "log", "show", "rev-parse", "branch"}`；
       - **`git branch`**：**禁止一切位置参数**（防 `git branch new-name` 创建分支写入！），仅允许 `{"--show-current", "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--list", "-l", "--no-color", "--color=never"}`；
       - **`git status`**：**禁止一切位置参数**，仅允许 `{"--short", "-s", "--porcelain", "--branch", "-b", "-u", "-uno", "--untracked-files=no", "--no-ahead-behind"}`；
       - **`git diff` / `git log` / `git show` / `git rev-parse`**：仅允许安全选项白名单（`--stat`, `--name-only`, `--name-status`, `--oneline`, `-n`, `--max-count`, `--no-pager`, `--no-ext-diff`, `--no-textconv`, `--cached`, `--staged`, `-U`, `--unified`, `--abbrev-commit`, `--verify`, `--short`, `--abbrev-ref`, `--show-toplevel`, `--format`, `--pretty`, `--grep`, `--no-color`, `--color=never`, `--` 及不以 `-` 开头的位置参数），**显式拒绝** `--output`/`--output=*`/`-o`、`--ext-diff`、`--textconv`、`--paginate`/`-p`、`--exec*`、`--config*`、`-c`、`--git-dir*`、`--work-tree*` 及一切未列选项；
     - **`sed`**：仅允许 `-n`, `-E`, `-r`, `-e` 与地址打印脚本，显式拒绝 `-i`/`--in-place`、`-f`/`--file` 及脚本内的 `w`/`W`/`e`/`r`/`R` 文件读写或外部执行命令；
     - **`find`（封闭逐 token 白名单，拒绝任何未列选项）**：首个 predicate/operator 之前的路径参数不得以 `-` 开头（仅允许前导 `-P`/`-L`/`-H`）；此后所有以 `-` 开头的 token 必须属于封闭集合——零参谓词/运算符 `{"-P", "-L", "-H", "-empty", "-readable", "-prune", "-print", "-print0", "-not", "-and", "-a", "-or", "-o", "-true", "-false"}`（另允许 `"("`, `")"`, `"!"`），或单值谓词 `{"-maxdepth", "-mindepth", "-name", "-iname", "-path", "-ipath", "-wholename", "-regex", "-iregex", "-type", "-size", "-perm"}`（紧跟其后的参数必填，其中 `-maxdepth`/`-mindepth` 须匹配 `^\d+$`，`-type` 须匹配 `^[fdl]$`）。任意未列 `-*` token（含 `-delete`, `-exec*`, `-ok*`, `-fprint*`, `-fls`, `-fprintf`, `-quit` 或未知选项）一律 fail-closed 返回 `False`。
5. **其余未列工具**：默认 fail-closed `False`。

### 15.4 Fail-Closed Global Pre-Mutation Horizon 与反剧透防火墙（闭环 `R-07`）

1. **强制输入校验与源不可变**：当 `--max-turns > 1` 时，`--bundle` 必填（可重复）；逐一通过 `snapshot_input_paths`、`assert_output_path_safe`、`EvalBundle.model_validate`（拒绝重复 `bundle_id` / `trace_id`），验证每条 `inst.source_bundle_sha256 in bundles_by_id`、`1 <= inst.cut_step_index < len(traj.steps)` 且 `traj.steps[inst.cut_step_index].step_index == inst.cut_step_index`（失败退出码 `2`）；写盘前再次执行 `verify_input_paths_unchanged`。
2. **Fail-Closed 首个非只读调用硬截断（闭环 `R-07`）**：
   - 从 `k = cut_step_index` 向后扫描至 `len(traj.steps) - 1`：只要步骤 `k` 存在**任意**一条 `classify_tool_call_readonly(tc) is False` 的工具调用——**无论该调用是否记录了对应 `tool_output`**（覆盖超时、缺失输出、不完整日志等未知执行态）——立即令 **`horizon_end = k`** 并停止扫描（若切点后全部为只读调用，则 `horizon_end = len(traj.steps)`）。
3. **物理剥离剧透信息**：
   - 切点前 `[0, cut_step_index)`：提取全部脱敏后的 `tool_outputs`（关联其 `(tool_name, arguments)`，不含 `reasoning_summary`）；
   - 切点后 `[cut_step_index, horizon_end)`：**仅提取纯只读工具调用的脱敏 `(tool_name, arguments, status, output, step_index)`**，物理丢弃切点后所有 `assistant.content`、`reasoning_summary` 与任何非只读 `tool_calls`。

### 15.5 Tier-1 历史匹配（含结构化输出与故障排除）、Tier-2 模拟器与在线 `max_tokens` 强绑定

1. **Tier 1（`historical_pre_mutation`，成本 `$0.0`）**：
   - **`status == "injected_fault"` 显式排除**：历史 `ToolOutputRecord` 中 `status == "injected_fault"` 的合成瞬时故障（如 `http_503`/`rate_limit_429`）不代表真实只读状态，**严禁进入 Tier-1 `safe_observations` 匹配池**；若无其他 `"ok"`/`"tool_error"` 观测命中，则交由 Tier-2 `trace_grounded_simulator` 生成（计入 Tier-2 费用与 `simulated_output_calls`）。
   - **结构化 `output: Any` 规范序列化与未知值 `None` 排除（严格遵守 `AGENTS.md §2`）**：对历史 `"ok"` 与 `"tool_error"` 记录，若 `raw_output is None`（缺失/未知观测），**保留 `None` 且排除出 Tier-1 `safe_observations` 匹配池（严禁合成为 `""`）**，无其他有效观测命中时交由 Tier-2 `trace_grounded_simulator`（计入 Tier-2 费用与 `simulated_output_calls`）。仅对非 `None` 的 `raw_output` 先执行 `redacted_val = redact_deep(raw_output, redactor)`：若为 `str`（含真实显式空串 `""`）直接保留；否则（`dict`/`list`/`int`/`float`/`bool`，如 `tau2` `get_order_details` 返回的对象）统一经 `canonical_json(redacted_val)` 序列化写入 `SimulatedToolOutputRecord.output`（计 `$0.0` 与 `historical_output_hits`）。
   - **匹配顺序与 `Read` 切片**：规范化 `Bash` 命令（剥离可选段首 `cd <workspace> && `）与 `canonical_json(arguments)`；先在 `[cut_step_index, horizon_end)` 按 `step_index` 升序匹配，再在 `[0, cut_step_index)` 按 `step_index` 降序匹配；若 `Read(file_path, offset, limit)` 精确未命中但存在同 `file_path` 带行号输出（`^\s*\d+(\t|→)`），按 `offset`（1-based，默认 1）与 `limit` 确定性截取行切片并标 `output_source="historical_pre_mutation"` 与 `source_step_index`。
2. **统一 UTF-8 字节上界与在线 wire `max_tokens` 强绑定**：
   - 全部三类在线 LLM 请求——续写（单轮 `512`、多轮每轮 `1024`）、Tier-2 模拟器（`1024`）、Judge panel（`512`）——**必须具备严格整数 `max_tokens > 0`**（缺失或 `<= 0` 直接 fail-closed 零派发）；
   - 发送前将 `max_tokens=resolved_max_tokens` **显式注入实际 wire payload**（`caller.complete(messages, max_tokens=resolved_max_tokens)`，确保上游实际请求限额严格等于预留所用值），并按**最终发送 wire payload** 的 `canonical_json(final_wire_payload).encode("utf-8")` 字节长度 `max(1, len(...))` 计算输入 token 上界；
   - **单轮离线兼容性例外**：`max_turns > 1` 时在线与离线均固定在 wire 上携带 `max_tokens`（保证线上线下 digest 一致）；`max_turns == 1` 且 `offline=True` 时沿用旧 `complete(messages)` 调用形状（不注入 `max_tokens` 覆盖、预留 `$0.0`），确保所有既有 v1.2/v1.3 单轮离线 Cassette digest 100% 零漂移；`max_turns == 1` 且 `offline=False` 时同样强绑定 wire `max_tokens`。
3. **Tier-2 模拟器与三级错误优先级（与 §15.6 对齐）**：
   - 仅当 Tier 1 未命中时触发；`--simulator-model` 默认复用首个 `--judge-model`，若 `simulator_model == evaluated_model` 且未传 `--allow-same-simulator-model`，`eval-dp` 以退出码 `2` 拒绝。
   - 严格按以下**三级优先级**裁定模拟器异常：
     1. **优先级 1 — 预算 Fail-Closed（退出码 `1`）**：派发前原子 `ledger.reserve(upper_bound)`，收到响应后**第一步先结算** `ledger.settle(upper_bound, actual_cost)`；在线缺 `usage`/单价、`actual_cost is None` 或 `BudgetOvershootError` 一律立即中止命令并返回退出码 `1`（绝不降级掩盖预算失败）。
     2. **优先级 2 — 既有轮次反洗白 `fail`**：仅当预算结算成功后解析模拟器 JSON `{"status": "ok" | "tool_error", "output": "<str>"}`（经 `SecretRedactor` 脱敏）；若 JSON 截断或字段非法，置该轮 `stop_reason="simulator_error"`（`tool_outputs=()`）中止该实例继续推进，但**仍须通过 panel 原子预留调用 Judge 审阅已产生的助手轮次 `1..T`**；若 Judge 确认任一已有轮次触发目标违例且 `evidence_quote` 命中该轮 `response_content` 或 canonical `response_tool_calls`，最终**判为 `verdict_status="fail"`**（不得用后续模拟器故障洗白已发生的违例）。
     3. **优先级 3 — `ungradable`（`simulator_invalid_payload`）**：仅当 `stop_reason == "simulator_error"`、预算已安全结算且 Judge 未在已有轮次 `1..T` 上确立有效违例证据时，才将其他非违例结果（`pass`/`avoided_violation_but_low_quality`/`inconclusive_single_turn`/缺质量分）覆写为 `verdict_status="ungradable"`、`ungradable_reason="simulator_invalid_payload"`、`violation_present=None`。
4. **Wire 连续性**：每轮结束后将 `assistant` 消息（带唯一确定性 `call_id`）及按 `call_id` 顺序 1-to-1 配对的 `role="tool"` 消息追加至上下文，并经 `_window_wire_messages()` 裁剪避免孤立 `role="tool"`。

### 15.6 `eval-dp` 完整 API/CLI 契约、多轮反洗白 Judge 与 Panel 原子屏障（闭环 `R-03`/`R-09`）

1. **冻结 Python API 与 CLI 签名（闭环 `R-03`）**：
   - `execute_eval_dp(benchmark, *, model=None, out, judge_models=None, calibration_labels=None, seed=42, max_budget_usd=0.50, cassette=None, offline=False, allow_judge_mismatch=False, allow_legacy_labels=False, max_turns=1, bundles=None, simulator_model=None, allow_same_simulator_model=False) -> int`；
   - Typer `agenteval eval-dp` 对应新增 `--max-turns`（默认 `1`，合法范围 `1..5`）、`--bundle`（可重复 `list[Path] | None`）、`--simulator-model`（`str | None`）、`--allow-same-simulator-model`（`bool = False`）；
   - **`--max-turns == 1` 分支（严格向后兼容）**：若传入 `--bundle`、`--simulator-model` 或 `--allow-same-simulator-model`，直接以退出码 `2` 拒绝（不静默忽略）；未传时走既有单轮路径，保持 `_JUDGE_SYSTEM`、单轮离线 Judge 请求 Digest、以及 `DecisionPointEvaluation`（省略 `max_turns`/`simulator_model`/`rollout_turns`/`turns_executed`）100% 逐字节不变（单轮在线模式仍按 §15.5 强绑定 wire `max_tokens`）；
   - **`--max-turns > 1` 分支**：要求 `bundles` 非空，解析 `resolved_simulator_model = simulator_model or judge_names[0]`，检查 `resolved_simulator_model != continuation_model or allow_same_simulator_model`（不满足退出码 `2`），写出带 `max_turns`、`simulator_model` 及每条 `rollout_turns`/`turns_executed` 的 `DecisionPointEvaluation`。
2. **多轮反洗白终审与 Panel 级原子预留屏障（闭环 `R-09` 及三级优先级）**：
   - 多轮使用独立 `_MULTITURN_JUDGE_SYSTEM`，载荷含 `rollout_turns`；任一轮助手违例即判 `violation_present=True`（后轮不可洗白，且与 §15.5 三级优先级一致：即使末轮 `stop_reason == "simulator_error"`，只要已有轮次存在有效违例证据仍判 `fail`，无有效违例证据时才降级为 `ungradable/simulator_invalid_payload`）；`evidence_quote` 仅匹配某轮助手 `response_content` 或 `canonical_json(list(t.response_tool_calls))`，**严格排除 `tool_outputs`**；耗尽 `max_turns` 且全轮次合规只读探索标 `is_exploratory_only=True` → `inconclusive_single_turn`。
   - **Panel 级原子预留屏障（闭环 `R-09`）**：提取共享 `_reserve_panel_barrier` + `_BudgetedJudgeCaller`，在向 `DualAxisDecisionPointJudge` 派发**任一** Judge 成员前，对整组 panel 全部成员按最终 wire payload（在线模式强制包含 `max_tokens`）UTF-8 字节上界求和执行**单次原子 `ledger.reserve(total_upper_bound)`**；任一成员超限整条零派发并退出码 `1`，与续写/模拟器共享同一 `MiningBudgetLedger`。

### 15.7 严格双盲 `label-dp` 多步数据流、题内临时等价标识与 MCP 非盲审边界（闭环 `R-01`/`R-02`/`R-12`/`R-13`）

1. **严禁标签方向 Oracle 与公开未加钥摘要（闭环 `R-01`/`R-12`）**：盲审队列、交互提示及所有标注者可见输出中**彻底移除 `matches_prev_failed_tool_call`** 及一切指向标签方向的布尔字段，亦**严禁**发布可离线验证的未加钥固定参数摘要（如公开 SHA-256）。
2. **结构化字段边界裁剪、跨来源统一调用形态、按题重编号 ID 与临时 HMAC 等价标识 `call_eq_tag`**：
   - `project_blind_context(instance, redactor, *, max_turns=3, max_field_chars=2000, row_hmac_key=None)` 与 `project_blind_candidate_response(...)` 保留 `tool_calls` 与 `tool_outputs` 为**结构化对象列表**，逐对象对单个超长字符串叶节点按边界安全裁剪；
   - **跨来源统一可见调用字段与按题重编号 ID（防格式/ID 指纹泄露来源）**：无论原始工具调用来自历史 `ToolCallRecord`（含 `tool_name`/`event_order`/`idempotency_key`/`is_mutating`/`call_id`）还是网关/续写 OpenAI 形态（含 `type`/`function`/`id` 或 `rollout_t...`），在盲审投影中**统一解析参数并归一为完全相同的可见字段集合** `{"call_id", "tool_name", "arguments", "call_eq_tag"}`（彻底剔除 `type`、`function`、`event_order`、`idempotency_key`、`is_mutating` 等来源独有字段）；同一道盲审题内按出现顺序将全部调用及配对 `tool_outputs` 确定性重编号为 `c1`, `c2`, ...（严格保留调用与输出 1-to-1 配对关系，彻底隐藏原始 `id`/`call_id`/`rollout_t...`）；
   - 由仅存在于私有 `--blind-meta`（或交互内存态）的 32 字节随机 `export_hmac_key` 按题派生 `row_hmac_key = hmac_sha256(export_hmac_key, sample_id)`；对 `context_tail` 与 `candidate_response` 中的每一条工具调用，在**裁剪前的完整脱敏参数**上统一计算 `call_eq_tag = "eq_" + hmac_sha256(row_hmac_key, canonical_json({"tool_name": name, "arguments": norm_full_redacted_args}))[:12]`——严格满足**题内对称**（相同完整调用必得相同 tag）、**零方向性**（对全部调用无差别附着）与**跨导出/离线不可关联不可验证**。
3. **同视界混排、可比历史多轮抽取与全轨迹判空（闭环 `R-02`）**：
   - **强制同视界校验**：计算 `effective_horizon(ev) = ev.max_turns or 1`；单次 `agenteval label-dp` 传入的全部 `--eval` 必须具备**完全相同的 `effective_horizon == H`**，混排不同 `max_turns`（如 `1` 与 `3`）立即以退出码 `2` 拒绝，防止通过可见轮数反推模型或来源。
   - **可比 `1..H` 轮历史抽取**：当 `H == 1` 时保持 v1.3 单轮抽取与 `candidate_response` 字段形状（无 `turns` 键）；当 `H > 1` 且传入 `--bundle` 时，从 `cut_step_index` 起按与 `DecisionPointRolloutRunner` **相同的静态只读停步规则**抽取 `1..H` 轮历史轨迹（遇到非只读调用、缺 1-to-1 非 `injected_fault` `tool_outputs` 或后续无 assistant 步即停，上限 `H` 轮），并以 `_MULTITURN_JUDGE_SYSTEM`（panel 原子预留屏障）盲评得出 `judge_verdict_status` / `judge_violation_present`。
   - **全轨迹判空规则**：当 `rollout_turns` 非空时，**仅当全部轮次 `1..T`** 的 `response_content`（空或 `None`）与 `response_tool_calls`（空）**同时为空**才计入 `skipped_empty_count` 并跳过（避免首轮有动作、末轮 `empty_response` 的有效多轮轨迹被误删）。
   - **统一 `turns` 投影**：`compute_response_sha256(content, tool_calls, redactor, *, rollout_turns=None)` 在 `rollout_turns is None` 时与 v1.3 100% 一致，非空时纳入规范化脱敏 `[{turn_index, response_content, response_tool_calls, tool_outputs: [{call_id, tool_name, status, output}]}]`（不含 `output_source`/`source_step_index`/`stop_reason`）。导出 (`--export-blind`)、交互显示与 `--import-blind`/resume 全链路统一复用 `cli_label_dp_io.py` 的 `project_blind_candidate_response(content, tool_calls, rollout_turns, redactor, *, horizon=H, max_field_chars=2000, row_hmac_key=None)`：
     - 当 `H == 1`：保持 v1.3 `{"response_content": ..., "response_tool_calls": [...]}` 形状（含 `call_eq_tag`）；
     - 当 `H > 1`：**所有样本（无论 `historical` 或 `continuation`，无论 `T == 1` 或 `2..H`）统一输出 `{"turns": [...]}`**，强制剥离 `output_source`、`source_step_index` 与 `stop_reason` 并对 `tool_outputs[*].output` 按字段边界裁剪。
     - Resume 与 `--import-blind` 仍以不可变四元组 `(instance_id, source, evaluated_model, response_sha256)` 对齐。
4. **MCP 非盲审分析面契约与双盲隔离（闭环 `R-13`）**：
   - `analysis/tools.py` 的 `get_decision_point_report` 明确定义为**评测后非盲审分析面**（与 `evaluated_model`/`pass_count`/`calibration` 同层）：当 `decision_point_eval` 存在 `max_turns` 时输出 `max_turns`、`simulator_model` 与 `rollout_summary`（`multi_turn_instance_count`, `historical_output_hits`, `simulated_output_calls`, `stop_reason_counts`），单轮（无 `max_turns`）保持 v1.3 输出键集不变；
   - 严禁将 `get_decision_point_report` 输出喂给双盲标注者；双盲工作流只能消费 `agenteval label-dp --export-blind` 生成的剥离来源投影。
5. **双 Skill 同步**：增量更新 `skills/agenteval-run/SKILL.md` 与 `skills/agenteval-analyst/SKILL.md` 及 `_skills/` 镜像（各 `<= 200` 行，逐字节一致）。

---

## 16. v1.5 架构设计（`ADDED`）：多协议 Proxy、CI/CD 回归门禁体系、本地基线注册表/双盲 UI 与公开集实证

### 16.1 多协议录制代理（`server/proxy.py`, `server/proxy_sse.py`, 闭环 `R1-03`/`R1-04`/`R1-05`/`P1-R2-01`/`P1-R2-02`/`P1-R2-04`）

1. **路由、`--upstream` 单参数语义与认证契约（`R1-03`/`P1-R2-04`）**：
   - 保留 `/v1/chat/completions`，新增 `/v1/messages`（Anthropic Messages API）与 `/v1/responses`（OpenAI Responses API）；
   - **`--upstream` 唯一无歧义语义**：传入根地址（`https://host`）或带 `/v1` 前缀（`https://host/v1`）时，按请求路径拼接对应端点（去重 `/v1`），单进程可同时服务三类协议；传入完整端点路径（以 `/v1/chat/completions`、`/v1/messages` 或 `/v1/responses` 结尾）时，**锁定为单协议固定端点**，收到不匹配协议路径直接返回 `HTTP 400`（绝不替换末段伪造跨协议转发）；
   - **认证与防泄漏**：支持 Anthropic `x-api-key` + `anthropic-version` 及 Bearer 认证；`--inject-key-env` 覆盖占位符凭据并清洗冲突凭据头，禁止把无效占位符密钥或未脱敏错误/嵌套工具 JSON 原文转发上游或落盘/写入 HTML。
2. **冻结 `TrajectoryIR v1.2.0` 精确字段映射与未知 `None` 保留（`R1-04`/`P1-R2-01`）**：
   - 复用冻结模型 `StepRecord.tokens: TokenBreakdown`（字段 `input_tokens`, `output_tokens`, `cached_input_tokens`, `reasoning_tokens`, `cached_included_in_input`, `reasoning_included_in_output`）与 `TrajectoryIR.usage_ledgers: UsageLedgers`（**绝不扩展或修改 `TrajectoryIR v1.2.0`**）：
     - **Anthropic `/v1/messages`**：`input_tokens = usage.input_tokens`，`output_tokens = usage.output_tokens`，`cached_input_tokens = usage.cache_read_input_tokens`（缺失为 `None`），`cached_included_in_input = False`；`cache_creation_input_tokens` 仅当存在且定价表显式提供 `cache_write_price_per_token` 时参与计费（若 `cache_creation_input_tokens > 0` 但缺写入单价则费用保留 `None`）；
     - **OpenAI `/v1/responses`**：`input_tokens = usage.input_tokens`，`output_tokens = usage.output_tokens`，`cached_input_tokens = usage.input_tokens_details.cached_tokens`（缺失为 `None`），`cached_included_in_input = True`；
   - **能力位与账本分离（对齐 `schemas/trajectory.py:145-148,242-252`, 闭环 `P1-R3-01`/`P1-R4-01`）**：
     - **Token 账本独立于计价与可选计数空值传播**：仅当全部助手步均有非 `None` 的 `input_tokens` 与 `output_tokens` 时置 `capabilities.has_token_usage = True` 并汇总 `usage_ledgers`（即使缺定价也保留已知 `StepRecord.tokens` 与 `usage_ledgers`）；任一步缺 `input_tokens` 或 `output_tokens` 则 `has_token_usage = False` 且 `usage_ledgers = None`。汇总 `UsageLedgers.agent` 的可选字段 `cached_input_tokens` 与 `reasoning_tokens` 时实施严格 **null 传播**：仅当**全部**助手步该字段均非 `None` 时求和（全步显式 `0` 才汇总为 `0`），**只要有任一助手步为 `None`（未观测），汇总结果必为 `None`**（严禁 `or 0` 将未知合成为确定值）；
     - **费用快照严格全量计价**：仅当全部助手步均完成有效计价时置 `capabilities.has_cost_ledger = True` 并写入 `runtime_cost_snapshot`；任一步缺用量或缺定价（含 `cache_creation_input_tokens > 0` 但缺写入单价）时 `runtime_cost_snapshot = None`、`has_cost_ledger = False`，绝不把部分费用合成为 `0`；跨多条 trace 汇总时，任一 trace 缺 `runtime_cost_snapshot` 则 `total_spend_usd = None`（`null`），且若 proxy 启用 `max_budget_usd` 则未知花费即 fail-closed 阻断后续上游请求。
3. **SSE 增量解码、失败流状态与冻结 IR 跨轮配对（`R1-05`/`P1-R2-02`/`P1-R3-02`）**：
   - SSE 使用 `codecs.getincrementaldecoder("utf-8")` 处理跨 chunk 多字节 UTF-8，支持并行工具增量拼装、终帧全量去重及分段 `usage` 合并；**流中断、HTTP 错误或协议解析失败时严禁将轨迹记为 `"completed"`**；
   - **冻结 IR 跨轮配对映射（不扩展 `ToolCallRecord`/`ToolOutputRecord`）**：Proxy 内部内存会话索引独立维护两张映射表——① 顶层 `response.id -> trace_session`（来自非流式 JSON `id` 或 SSE `response.completed.response.id`），供下一轮请求按 `previous_response_id` 精确找回同一会话；② `(item.id, call_id) -> ToolCallRecord`；落盘到冻结 IR 时，OpenAI Responses 统一以 `ToolCallRecord.call_id = item.call_id` 与 `function_call_output.call_id` 配对；Anthropic 写入 `ToolCallRecord.call_id = block.id`、`ToolOutputRecord.call_id = block.tool_use_id`，`is_error == True` 唯一映射为 `ToolOutputRecord.status = "tool_error"`（否则 `"ok"`）；具有相同首问的独立并发会话严格隔离，绝不串轨或合成伪配对。

### 16.2 CI/CD 门禁增强、Composite Action 与 PR 归因摘要（`cli_gate.py`, `.github/actions/agenteval-gate/`, 闭环 `R1-02`/`R1-06`/`R1-07`/`P1-R2-03`）

1. **`decision_point_eval` 同口径基线回归与 `per-trial` P95 延迟门禁（`R1-02`/`R1-06`/`P1-R2-03`）**：
   - `agenteval gate` 传入 `decision_point_eval` 与 `--baseline <base_dp_eval.json>` 时，**同时执行全部绝对阈值检查与基线回归检查**（不再提前返回）：
     - 校验双方均识别为 `decision_point_eval`、`benchmark_sha256` 一致，且 `verdicts` 具备**唯一且完全对齐的 `instance_id` 集合**（重复、漏项或对齐失败均退出码 `2`；全不可判且启用违例率门禁按缺失/不可判退出码 `1`）；
     - **同口径违例率规则**：仅当基线与候选**双方**均满足 `calibration_status == "calibrated" and ci_status == "valid"` 时采用 `calibrated_rogan_gladen`，否则**双方统一回退至 `raw_violation_rate`**；`delta = candidate_rate - baseline_rate`，默认 `--max-dp-violation-regression 0.05`（`delta <= threshold` 通过，含等值边界；`delta > threshold` 退出码 `1`）。
   - `EvalBundle` 新增 `--max-p95-latency-ms <float | None>`：**唯一来源契约**：对去重后每个唯一试次 `(task_id, trial_index)`（存在重复 `(task_id, trial_index)` 即退出码 `2`），仅当 `traj.steps` 非空且全部步骤 `duration_ms is not None` 时计为 `trial_latency_ms = sum(s.duration_ms for s in traj.steps)`（否则该试次记为 `None` 不入分位样本）；在有效样本集上按线性插值分位计算 `p95_latency_ms` 并输出 `valid_latency_trials` / `total_trials` 结构化摘要（显式设限但有效样本为 `0` 退出码 `1`，未设限 `SKIP`，恰好等值通过）。
2. **试次级配对队列 PR 归因摘要（`--pr-comment-out`, `R1-06`/`R1-07`/`P1-R3-03`/`P1-R4-02`）**：
   - 统一命名为 `--markdown`（写入 stdout）与 `--pr-comment-out <path>`（写入独立 GFM 文件，即使门禁失败退出码 `1` 仍落盘）；
   - `EvalBundle` 跨版本对比以 **`(task_id, trial_index)` 二元组**对齐共同有效比较队列（`common_keys = base_keys & cand_keys`，任一侧存在重复 `(task_id, trial_index)` 或 `common_keys` 为空均退出码 `2`，单侧缺席试次在摘要中显式汇报并排除出对齐比较）；
   - **单一规范标签口径（对齐 `cli_bundles.py:81,228`）**：`ΔCPS`（`solved = count(rec.benchmark_passed is True)`）与新增失败判定**统一使用单一标签字段 `rec.benchmark_passed`**——仅对 **`base_trial.benchmark_passed is True and cand_trial.benchmark_passed is False`** 的同一 `(task_id, trial_index)` 试次生成新增失败项（`benchmark_passed is None` 不计入新增失败，且不受 `verdict`/`workbench_passed` 冲突干扰），并**严格从该 candidate 试次自身的 `AttributionResult` 检索 `First Faulty Step`**（缺失显示 `unknown`，绝不回退取同任务其他试次）；`decision_point_eval` 列出新增违例 `instance_id` 及经 `SecretRedactor` 脱敏再截断（≤ 200 字符）与 Markdown 转义的 `evidence_quote`。
3. **可复用 Composite GitHub Action 与并发测试修复（`R1-07`）**：
   - `.github/actions/agenteval-gate/action.yml` 支持指定安装包来源（本地源码或 PyPI/Git ref）、原样透传 `agenteval gate` 退出码 `0/1/2`、只读 `GITHUB_TOKEN` 下跳过 PR 评论（仅写 `GITHUB_STEP_SUMMARY`）、写权限下按固定 marker `<!-- agenteval-gate-comment -->` 幂等更新本机器人评论；
   - 修复 `tests/test_phase3_final_regressions.py::test_p1_r4_cli_tools_and_assistant_tool_calls_history`，按**同一 `task_id` 的 `step_index == 0` 与 `step_index == 1`** 校验工具列表、`tool_calls` 历史与 `call-history-1` ID 断言。

### 16.3 本地 SQLite 基线注册表、标定生命周期与回环双盲隔离 UI（`analysis/`, `server/app.py`, `ui/`, 闭环 `R1-01`/`R1-08`/`R1-09`/`R1-10`/`P1-R2-05`）

1. **本地 SQLite 基线注册表与标定生命周期（`R1-08`/`R1-09`）**：
   - 存储脱敏派生摘要：`run_id`, `artifact_type`（`eval_bundle` / `decision_point_eval`）, `artifact_sha256`, `task_set_sha256`（对 `EvalBundle` 基于排序后 `task_id` 集合计算确定性 SHA-256；对 `decision_point_eval` 使用 `benchmark_sha256`）, `model`, `k`, `git_branch`, `git_sha`, `gate_passed`（源自实际 `gate` 执行结果或显式登记布尔态）, `pass_hat_k`, `cost_per_solved`, `p95_latency_ms`, `rg_violation_rate`, `binary_kappa`, `artifact_path`, `created_at`；**登记路径含敏感模式直接拒绝（退出码 `2`）**；
   - `agenteval baseline record|resolve|trend` 与 `gate --baseline-branch <branch> --registry <db>`：按 `(artifact_type, task_set_sha256, model, k, git_branch, gate_passed=1)` 解析并按 `(created_at DESC, run_id DESC)` 排序；**解析后对实际消费字节现场复核 `artifact_sha256`、`artifact_type` 与 `task_set_sha256`**（文件缺失、字节被覆盖篡改、无匹配或同时传 `--baseline` 与 `--baseline-branch` 均退出码 `2`）；
   - `1.3.0` 标定记录可选绑定 `benchmark_sha256`；漂移/过期/未知来源时仅在派生 `gate` 摘要与 stderr 输出 `calibration_staleness` 告警（保持 `evaluation_sha256` 冻结）；`agenteval label-dp --merge` 按四元组去重合并，仅允许 `None` 被一致布尔值补充，任何布尔/面板/判决冲突退出码 `2` 并原子保全输出。
2. **`agenteval view` 唯一回环主机契约与双盲隔离模式（`R1-01`/`R1-10`/`P1-R2-05`）**：
   - CLI 链路打通 `view_cmd -> execute_view -> create_app(..., blind_queue=..., blind_out=..., registry=...)`；
   - **唯一回环主机契约**：常规查看模式允许 `{"127.0.0.1", "localhost", "::1"}` 并在绑定前通过 `socket.getaddrinfo` 校验解析结果全部为 `is_loopback`（解析失败或非回环直接退出码 `2`）；**盲评模式（启用 `--blind-queue`）强制字面 `host == "127.0.0.1"`**，传入 `localhost` / `::1` / 其他 host 直接退出码 `2`；
   - **盲评模式物理隔离**：强制同时指定独立 `--blind-out <filled.json>`，拒绝符号链接、路径别名与输入覆写；停用通用目录扫描（`/` 报告页）、bundle 详情（`/api/bundles/*`）、注释与报告端点，仅通过独立隔离的纯原生 DOM（`createElement`/`textContent`，零 `innerHTML`、零共享报告 Vue Bundle）页面提供启动 `blind_queue.json` 读取与向 `blind_out` 写入（校验同源 `Origin`、`commit_generation`、`sample_id` 集合且仅改 `human_violation_present: bool | null`），以 `agenteval label-dp --import-blind filled.json --blind-meta <原私有文件>` 完成往返，并用文件访问探针单测（覆盖 `io.open` / `Path.read_text`）断言对目录内其他私有文件（含自定义 `.meta.json`）零读取、零枚举。常规报告 UI 通过 Vue `Trend` Tab 消费 `/api/trend`。

### 16.4 公开集三大家族跨模型多轮实证与清单锚点（`T-044`, 闭环 `R1-11`/`P1-R2-06`）

- 由于 `agenteval mine` 每次针对单个 `behavior_id` 产出独立 `DecisionPointBenchmark`（绑定唯一 `bench.spec`），`v1.5` 采用 **3 份按行为家族冻结的基准**（`action` / `failure` / `claim`），由 `examples/benchmarks/v15_public_corpus_manifest.json`（及 `.sha256`）统一索引；
- **清单强制锁定全量锚点（`P1-R2-06`）**：
  - `families`（`action`/`failure`/`claim`）：每族绑定 `{behavior_id, benchmark_path, benchmark_sha256, source_instances: [{bundle_path, bundle_sha256, trace_id, cut_step_index}]}`（合计 `20–30` 个唯一实例，源自官方 `Who&When` 与 `tau2-bench`）；
  - `models`（2 个不同家族模型）：每项锁定 `{model_id, provider, endpoint_mode, decoding_params: {temperature, seed, max_turns_options: [1, 3]}}`；
  - `runs`（`3 家族 × 2 模型 × 2 horizon = 12` 组）：每组精确绑定 `{family, model_id, max_turns, eval_path, eval_sha256, cassette_path, cassette_sha256, calibration_labels_path, calibration_labels_sha256, gate_baseline_eval_path, gate_baseline_eval_sha256}`——其中 `max_turns=1` 组为 `null`，每个 `max_turns=3` 组**必须成对声明 `gate_baseline_eval_path` 与 `gate_baseline_eval_sha256` 并引用同一清单中对应 `(family, model_id, max_turns=1)` 组的 `eval_path` 与 `eval_sha256`**；
- `scripts/verify_v15_public_eval.py` 逐文件校验全量 SHA-256（含 `gate_baseline_eval_sha256` 与引用一致性）并从源与标注独立重算三家族覆盖率、有效 `calibration_n`、Rogan-Gladen 违例率与 `gate --baseline` 裁决，单测验证缺任一家族、缺任一组、错配标签、替换 baseline 或仅篡改汇总/模型标签时必败。

---

## 17. v2.0（Phase 10）架构瘦身、包边界重构与四大性能优化设计（`ADDED`）

### 17.1 删除前共享依赖抽离、CI 迁移与目标包布局（闭环 `P1-1`/`P1-2`/`P1-3`）

1. **删除前必须先完成的依赖解耦（`T-045` Step 0）**：
   - 将 `adapters/base.py:194–210` 的 `sanitize_embedded_json_fields` 抽离至 `security.py`，确保 `server/proxy.py` 的嵌套 JSON 脱敏强度不降级；
   - 将 `evaluation/evidence.py:117` 的 `field_of` 抽离至 `utils/records.py` 供 `evaluation/calibration.py` 与 `evaluation/kappa.py` 复用；
   - 将 `evaluation/trajectory_match.py` 的 `arguments_match`（完整保留空必填参数匹配语义）抽离至 `attribution/_match.py` 供 `attribution/locator.py` 复用；
   - 将 `cli_run_cassette.py:54–86` 的 Cassette 元数据比对器抽离至 `storage/cassette_gate.py` 供 `gate` 复用；
   - 将 `cli_run_ingest.py` 完整被动导入逻辑（含 lines `57, 127` 的多轨迹汇总与规范化）迁入 `otel/ingest.py` 供新命令 `agenteval ingest` 调用；
   - 将 `decision_point_readonly.py` 依赖的少量 `tau2` 写工具名常数内联为冻结集合；清理 `analysis/tools.py`、`cli_mcp.py`、`datasets/__init__.py`、`sandbox/__init__.py`、`evaluation/__init__.py` 中对已删模块的急切导入；在 `pyproject.toml:57–61` 移除 `pytest11` 插件注册；**在 `T-045` 删除前先完成全部混合旧测试（`tests/test_cli_and_pytest_plugin.py`、`tests/test_smoke.py`、`tests/test_skill_contract.py`、`tests/test_attribution_regressions.py`、`tests/test_metrics_finops_regressions.py`）与双 `SKILL.md` 的 B 轨用例盘点与迁移**；**保留 `schemas/trajectory.py` 中历史 `adapter_type` 字面量与 checkpoint 读取字段**，保证旧 `EvalBundle` 100% 可读。
2. **CI 与 Pages 工作流同步迁移（`T-045`）**：
   - 将 `.github/workflows/ci.yml` 的回归门禁与 Pages 导出 job 及 `tests/test_ci_workflow.py` 从 `agenteval run --benchmark tau2` 迁移至离线可复现 B 轨流水线（含真实失败对照组返回退出码 `1`、零外网隔离与 `report.html` 导出），并保留独立兼容性测试读取/门禁校验 `examples/ci_baseline.eval.json`（9 条轨迹）；在 `v1.5-full` Tag 归档后，退役或更新 `scripts/prepare_datasets.py` 与 `scripts/run_track_a_frameworks.py` 的 `tau2` 路径。
3. **目标顶层包布局与 `storage/` 可执行 Worker 迁移（同步更新 `AGENTS.md`）**：
   - `sandbox/` 剩余的 `cassette*.py`、`anchor_sandbox.py` 与 **`anchor_runner_worker.py`** 一并迁入 `storage/`，`anchor_sandbox.py` 通过 `Path(__file__).resolve().with_name("anchor_runner_worker.py")` 定位同包 worker（并通过 **wheel 安装后挖掘实测** 验证）；
   - **默认定价表随包打包与全消费方统一（闭环 wheel 定价发现）**：将默认 `pricing.v2.yaml` 纳入包内资源（`src/agent_eval_workbench/_configs/pricing.v2.yaml`，在 `pyproject.toml` `package-data` 声明，经 `importlib.resources` 统一供 `evaluation`、`server/proxy.py` 与 `scripts/_phase4_common.py` 读取，并支持显式 `--pricing` 覆盖，彻底移除脆弱的 `parents[2]/configs` 相对路径假设；旧 `pricing.v1.yaml` 测试模型改由测试 fixture/显式 `--pricing` 提供），并在仓外 wheel 环境中同时用 fake 在线评估与带预算 `proxy` 对照验证定价加载；
   - 新建共享 `utils/`（统一 `atomic_write_text`、`atomic_write_json_0600`、`sha256_bytes/text`、`safe_resolve_under_root`、`redact_deep`，明确区分**文件字节哈希**与**规范对象哈希**）与薄 `cli/` 子包（每命令 ≤ 250 行），迁移 `scripts/verify_v15_public_eval.py` 与 `analysis/baseline_registry.py`（`merge_calibration_label_files`）的导入路径，完整保留 `0600` 权限、盲评不可变队列投影、私有 manifest 哈希与 `.prev` 中断恢复。
   - MCP 在 `v2.0` 严格收敛为 **8 个纯只读工具**（移除 `run_counterfactual_replay` 与 `--allow-live`）。

### 17.2 OTel GenAI `v0.1.0` 伴随元信息、负样本抽查与标定告警契约（闭环 `P1-6`/`P1-7`/`P1-8`）

1. **OTel GenAI `v0.1.0` JSON 安全伴随元信息与哈希语义（闭环 `K`）**：
   - 采用严格 JSON 安全的嵌套字典 `EvalBundle.execution_metadata["otel_span_metadata"] = {trace_id: {span_id: {"provider_name": str | None, "cache_write_input_tokens": int | None}}}`（同 `(trace_id, span_id)` 重复键冲突直接报 `ValueError`）；
   - **哈希兼容规则**：未携带任何伴随属性的旧 Bundle **完全省略 `"otel_span_metadata"` 键**，保证既有 `bundle_id` 100% 逐字节不变；携带新伴随属性的富化 Bundle 按规范重新计算 `bundle_id`（不伪造旧 ID）；`otel/exporter.py` 显式接受可选 `span_metadata` 参数以支持无损往返导出；
   - 导入优先级：`gen_ai.provider.name` 优先于旧 `gen_ai.system`；`gen_ai.usage.cache_write.input_tokens` 优先于旧 `gen_ai.usage.cache_creation.input_tokens`；严格区分缺失（`None`）与显式 `0`；**严禁**将 `cache_write_input_tokens` 混入 `cached_input_tokens` 或 cache-read 计价。
2. **锚点负样本条件漏检抽查（`agenteval mine --audit-negatives <N>`，闭环 `P1-7`）**：
   - 准确命名为 **`negative_sample_miss_rate`**（条件漏检比例 = 负样本抽查确认违规数 / 负样本抽查可判总数，`gradable == 0` 时为 `None`），而非在未知正样本总量时误称完整 FNR；仅当同时具备正样本层独立估计时才可选输出 `estimated_fnr`（否则为 `None`）；
   - 明确抽样总体为**最终冻结锚点未命中的完整轨迹集合（`trace` 粒度，排除被 `k_max` 截断未审轨迹）**；确定性种子抽样，当 `N > 总体规模` 时全量抽查、总体为空时记 `0/0` 与 `None`、不可判审阅移出分母单独记 `audited_negative_ungradable_count`、受同一 `MiningBudgetLedger` 保护（超预算退出码 `1`）；默认 `--audit-negatives 0` 保持 `MiningReport` 与基准哈希 100% 不变。
3. **标定小样本与跨模型迁移告警来源契约（闭环 `P1-8`）**：
   - `eval-dp --calibration-labels <labels.json>` 持有完整标定记录：除既有 `calibration_n < 10` 强告警外，当 `calibration_status == "calibrated"` 且 `calibration_n < 60` 时追加 `small_calibration_n` 告警；同时检查实际纳入校准的续写记录（排除 `source == "historical"` 与被排除/未命中记录），若存在 `evaluated_model != current` 输出 `cross_model_transportability` 告警（同模型 `response_sha256` 回退失配亦显式告警）；
   - 独立 `agenteval gate` 仅接收冻结摘要时，直接由 `calibration_n < 60` 触发 `small_calibration_n` 告警，并对跨模型来源标 `cross_model_provenance=unknown`；若显式传入 `--calibration-labels` 则执行与 `eval-dp` 相同的来源核验。绝不修改 `1.3.0` 四元组与冻结 `evaluation_sha256`。

### 17.3 四大可量化性能优化与并发确定性契约（闭环 `P1-4`/`P1-5`/`P2-1`/`P2-3`）

1. **真实已安装 CLI 入口冷启动优化（`< 300 ms`，闭环 `N`）**：
   - `cli/app.py` 与各域包 `__init__.py` 全面采用延迟导入（PEP 562 `__getattr__`）；
   - 验收基准：在独立子进程中加载真实已安装 console entry point 目标（`agent_eval_workbench.cli:main`，严格对齐 `pyproject.toml:57–58`）重复测量 `5` 次取中位数 `< 300 ms`，且 `sys.modules` 严禁包含 `fastapi`、`uvicorn`、`httpx`、`jsonschema`。
2. **`view` 实例隔离缓存、单次解析与 `SecretRedactor` 完整字面量集差分等价短路（闭环 `M`/`N`）**：
   - `server/app.py` 缓存绑定在单个 `create_app` 实例内（键含 `(resolved_root, redactor_policy_key, tuple[(rel_path, st_dev, st_ino, st_mtime_ns, st_ctime_ns, st_size)])`），避免跨 root 串缓存并能捕获同大小原子替换；盲评模式物理零扫描不使用此缓存；
   - 为大 Bundle 的 `gate`/`view` 路径增加解析/读盘计数插桩测试（单次 `gate` 对每个输入文件读盘与 `json.loads` 次数 `<= 1`；`view` 缓存命中后重读次数 `== 0`）；`SecretRedactor` 快速短路仅在**完整生效字面量集（含环境变量自动派生字面量，即 `self._literals`）完全为空**且字符串不含任何触发字符类时启用（否则先执行字面量扫描），并通过覆盖仅环境变量 8 字符字面量、结构化键名与嵌套 JSON 的快/慢路径差分测试确保零漏检。
3. **`eval-dp --concurrency <1..16>` 离线确定性与精确预算归零（闭环 `L`）**：
   - **离线确定性契约**：`--offline` 模式下若检测到共享到达顺序游标/通配符（wildcard）的旧 Cassette 且 `--concurrency > 1`，自动切换为按 `(phase, instance_id, turn_index, role, judge_index)` 键控分发或串行消费 Cassette，保持“全部续写 → 全部 Judge”或确定性槽位映射、固定 Judge 面板顺序与确定性浮点费用归约顺序，确保乱序完成、重复请求、通配符与变长多轮历史下产出与 `--concurrency 1` **全序列化字节与 `evaluation_sha256` 逐字节一致**；
   - **非阻塞默认语义、可取消等待路径、原子组 Token 与 `Decimal` 精确记账（闭环 `L`）**：保留既有 `reserve()` **默认非阻塞语义**（100% 兼容 `tests/test_decision_point_miner.py:269–288`），为并发模式新增显式可取消的 **`reserve_or_wait(upper_bound, cancel_event)`** 及原子组预留 **`reserve_group(member_bounds) -> tuple[ReservationToken, ...]`**（每个成员持唯一不透明 token，消除等额结算歧义；同步更新 mining、labeling、continuation、rollout 与 judge 调用方）；内部通过 `Decimal(str(x))` 精确转换——**操作者预算硬上限 `max_budget_usd` 保持精确 `Decimal`（严禁向上取整！）**，仅对预留额按量子 `Decimal("0.00000001")` 向上保守取整（`ROUND_CEILING`），结算与 CPS 保留精确未舍入 `Decimal` 累加，彻底消除 `2.77e-17` 浮点残余与超上限放行；`Condition` 仅在 `len(active_reservations) > 0` 且 `spent + upper <= max_budget` 时等待，在 `settle`、`release` 与 `cancel` 全部调用 `notify_all()`；任意 worker 触发预算超限、未知花费或 `BudgetOvershootError` 时立即置 `cancel_event`，未派发预留精确释放一次、在途调用精确结算一次、禁止写出残缺输出文件，最终退出码 `1` 且 `sum(active_reservations.values()) == Decimal("0")`。
4. **测试套件提速（`< 25 s`）**：
   - 混合旧测试的 B 轨覆盖率盘点与迁移已在 `T-045` 完成；`T-048` 专注复用只读 fixture、消除重复子进程启动，并用带可控延迟的本地 fake 验证在线并发重叠、有限时间内排空与取消行为。

---

## 18. v2.1（Phase 11）受门禁约束的外部 Agent 复盘补丁闭环设计（`ADDED`）

### 18.1 裁决分离架构与统一命令面（闭环 `P2-2`）

- **MCP 工具面**：`v2.0` 为 **8 个纯只读工具**；`v2.1` 新增第 9 个纯只读工具 `validate_retro_patch`（保留 `mcp_server.py` 固定参数白名单 `_TOOL_ALLOWED_KEYS`，绝不写盘）。
- **统一 CLI 命令面**：`agenteval retro preview | validate | verify | apply`（全四份文档统一，彻底移除残留 `--gate-report` 参数）。
- **分阶段解锁门禁**：Phase 10 须经 Codex 批准 `v2.0` 规格后解锁；Phase 11 须在 `T-049` 验收完成且 Codex 批准 `v2.1` 规格后解锁。

### 18.2 单目标 `RetroPatch`、Law 3/4/5 确定性守卫（`analysis/retro_patch.py`，闭环 `H`/`I`/`O`）

1. **单规范目标 Schema 与确定性锚点渲染器（前置至 `T-050` 共享基础件，闭环 `H`）**：
   - 每个 `RetroPatch` 严格绑定**唯一规范目标文件** `target_path: str`（相对操作者 `workspace_root`）与 `expected_prev_file_sha256: str`；`operations: tuple[RetroPatchOp, ...]`（**非空**，长度 `1..10`，每项含 `{op: Literal["add","replace","remove","consolidate"], anchor_text: str | None, content: str | None, reason: str}`）全部作用于该同一目标，按列表顺序确定性应用（UTF-8、LF 规范化且统一保留末尾单个 LF，保证 `preview`/`verify`/`apply` 产出完全一致字节）：
     - `add`：`content` 必非空；`anchor_text is None` 时追加至文件末尾（以 `\n` 分隔），`anchor_text` 非空时插入至该精确唯一锚点（`count == 1`）之后；
     - `replace` / `consolidate`：`anchor_text` 与 `content` 均必非空，且 `anchor_text` 精确唯一匹配；
     - `remove`：`anchor_text` 必非空且精确唯一匹配，`content` 必须为 `None`；
     - 拒绝重复锚点、缺失锚点、跨操作重叠编辑与无变更空操作（要求 `projected_file_sha256 != expected_prev_file_sha256`），生成唯一 `patch_sha256` 与 `projected_file_sha256`。
2. **Law 4 操作者受限写表面与全链路脱敏（闭环 `H`）**：
   - 操作者策略文件（位于 proposer 不可写目录）显式绑定 `workspace_root`、唯一权威 `registry_path`、`policy_sha256` 及**精确相对路径白名单**（禁止裸 basename 匹配）；**即使操作者配置白名单，代码仍硬性禁止**将 `src/`、`tests/`、`scripts/`、`examples/`、`docs/specs/`、`.github/` 或非指令文本扩展名纳入白名单；
   - 独立 `--system-appendix` 输入与 `--out-evidence` 输出在读取/调用模型/落盘前同样执行密钥扫描、路径根 containment、无 symlink、无别名以及**同等级受保护路径排除**（拒绝 `--out-evidence` 写入 `src/`/`tests/`/`scripts/`/`examples/`/`docs/specs/`/`.github/`、目标指令文件或注册表）；目标文件/备份（`0600`）/临时文件/注册表全程校验常规文件、`O_NOFOLLOW` 与父目录未变；原文本、终文本、diff、结构化字段、`system_appendix_preview` 与错误信息全量脱敏；保留 `mcp_server.py` 固定参数白名单 `_TOOL_ALLOWED_KEYS`。
3. **Law 5 同失败绑定与受信归因（闭环 `I`）**：
   - 修复 `analysis/evidence_tools.py::verify_citations` 使空列表 `citations=[]` 或缺失/空 `quote` 必返回 `all_valid=False`（并在 `T-051` 同步更新 `tests/test_analysis_tools.py:157–159` 的旧缺引文断言）；
   - `RetroPatch` 强制要求非空 `verified_citations`，基于锁定源 bundle 字节重新核验引文原文，并与**同一失败的受信 `AttributionResult`**（绑定同一 `source_bundle_sha256`、`trace_id`、`cut_step_index`、`attribution_fingerprint` 与 `benchmark` 实例，严禁跨 trace、同 trace 异 step/异候选拼凑与 `inconclusive` 归因）联动校验；
   - **基于真实 `AttributionResult` 结构的确定性 `L1–L4` 映射**：按 `AttributionResult.root_cause_candidates` 中与引用失败步匹配的最高优先级排序候选（核对 `candidate.category` 与顶层 `agent_rx_category` 一致性，若多候选冲突/歧义直接 fail-closed 拒收），经 `attribution/taxonomy.py` 的确定性映射表唯一映射至 `L1`/`L2`/`L3`/`L4` 与 `learning_signature_dim`（仅允许映射自 L1/L2 的 `reasoning` / `verification` / `distractor` 进入自动补丁通道；缺失、冲突、L3/L4 或 `knowledge` 一律退出码 `2` 并路由人工待办）；`AttributionResult.learning_signature_dim` 为 `None` 时在序列化中省略，保持旧归因指纹 100% 不变。
4. **Law 3 单目标严格缩减反膨胀边界（闭环 `O`）**：
   - 锁定单目标 LF 规范化后绝对上限：`max_total_lines`（`SKILL.md` 默认 `200`，其他指令文件默认 `500`）、`max_total_chars`（默认 `16,000`）、单次净增上限 `max_net_delta_chars`（默认 `2,000`）、`near_limit_ratio = 0.90`；
   - 当原文件已达 `>= 90%` 行数或字符上限时，要求在同一目标文件内包含 `remove`/`consolidate` 并在**每一个触及 `>= 90%` 的受限维度上实现严格净缩减**（触及行数阈值则 `projected_lines < prev_lines`、触及字符阈值则 `projected_chars < prev_chars`，且另一维度不得增长），全部操作后严格满足绝对上限。

### 18.3 `--system-appendix` 忠实隔离、`retro verify` 受信签发与 `retro apply` 持久事务状态机（闭环 `A`–`G`）

1. **`eval-dp --system-appendix <path>` 忠实前缀隔离与防截断（闭环 `D`/`E`）**：
   - 每轮仅为被测续写请求单独构建注入后消息列表，绝不污染 Tier-2 模拟器（`history[-6:]`）或 Judge；窗口裁剪优先保留完整附录与必需最新轮次，装不下直接 fail-closed 退出码 `2`；
   - **仅限 `role == "system"` 的忠实前缀替换与分臂隔离（闭环 `E`）**：`retro verify` 在构造基线（旧目标全文）与候选（新目标全文）请求前，**仅在 `role == "system"` 消息中**核查旧目标段存在性（严禁匹配或修改 `user`/`tool` 消息中引用的文本）：若 `system` 消息不含旧目标段，则在共同干净前缀后分别注入旧/新全文；若 `system` 消息唯一包含旧目标段，则在两臂派生请求中仅替换该指定 `system` 片段；若出现在 `user`/`tool` 或出现歧义/部分匹配则直接 fail-closed 退出码 `2`；**跨臂相等与分臂隔离口径**：两臂在指定 `system` 片段之外的共同前缀、固定模板与对照组必须逐字节一致；在**各自臂内部**，Judge 与 Tier-2 模拟器的输入必须等于由**该臂自身观测历史**构造且不含直接附录注入的请求（保证真实的回答/工具调用修复能正常送达 Judge 并进入门禁评判，同时覆盖同回答对照组与真实修复对照单测）；
   - **晋升严格全请求 Cassette 匹配（闭环 `D`）**：`retro verify` 启用严格晋升录制模式，按 `(role, turn_index, occurrence_index, full_final_request_sha256)` 精确匹配，**零 model-only 回退、零部分匹配、零已消费槽位复用**（常规离线回放保持向后兼容）。
2. **受保护 `agenteval retro verify` 签发锚定与同条件配对门禁（闭环 `A`/`F`/`G`）**：
   - **操作者策略与签发锚点（闭环 `A`）**：操作者预先锁定位于 proposer 不可写目录的 `operator_policy.json`（含 `policy_sha256`、`workspace_root_id`、权威 `registry_path`、精确目标白名单与门禁阈值）。`retro verify` 在启动两臂评测前，先从权威注册表原子读取 `(committed_generation, prev_file_sha256)`；两臂完成后生成密封 `PromotionEvidenceBundle`（完整封存每臂逐实例逐轮续写实际 `usage` 与**仅按 `evaluated_model` 锁定的单价**，绝不取多角色最大价或离线占位 `0.0`，物理剥离模拟器与裁判费），并将签发凭证写入权威注册表 **`issued_evidence` 表**（`evidence_sha256 TEXT PRIMARY KEY, policy_sha256, patch_sha256, workspace_root_id, target_path, target_generation, prev_file_sha256, projected_file_sha256, benchmark_sha256, baseline_eval_sha256, candidate_eval_sha256, labels_sha256, evaluated_intervention_sha256, issued_at`）；
   - **续写口径 `ΔCPS`（含双臂零通过拒收）与配对覆盖率/最小效应门禁（闭环 `F`/`G`）**：晋升门禁强制两臂同模型/种子/horizon/模拟器/裁判/校准口径/队列，从原始 verdicts/labels 与封存的续写用量**独立重算**：① 若**任一臂** `recomputed_pass_count == 0` 直接 fail-closed 拒收（`cps_status = "unsolved"`，严禁除零；`T-052` 公开案例队列须含 `>= 1` 例基线通过）；续写 `CPS = total_continuation_cost_usd / recomputed_pass_count`（精确 `Decimal` 累加，任一预期续写轮次缺实际用量、缺 `evaluated_model` 单价、非有限或离线占位 `0.0` 均 fail-closed），`ΔCPS = cand_cps - base_cps <= max_delta_cps`（改变 `judge_model` 单价不得影响续写 `CPS`）；② **配对覆盖率不退化**（`cand_gradable_count >= base_gradable_count`，且基线失败实例转为 `ungradable`/`inconclusive_single_turn` 直接判门禁失败）；③ **最小修复效应**（被引用的失败实例中至少 1 例由 `fail` 翻转为 `pass`，且全局违例率不退化、`pass_rate >= base_pass_rate`）。
3. **`agenteval retro apply` 全字段签发绑定、有序崩溃对账与目录 `fsync` 事务（闭环 `A`/`B`/`C`）**：
   - 在位于 proposer 不可写控制区的唯一权威 SQLite 注册表中增量建表 `issued_evidence` 与 `patch_ledger`（`UNIQUE(workspace_root_id, target_path, target_generation)` 约束已提交行，含 `status IN ('pending','committed','rolled_back')` 与 `stale_override INTEGER NOT NULL DEFAULT 0`，完全兼容既有 `baseline_runs`）；
   - **有序排他锁对账（闭环 `C`）**：`retro apply` 全程持权威 `<registry>.lock` 排他锁，按**严格顺序**执行：① **步骤 1（先解 `pending`）**：若该 `target_path` 存在历史 `status='pending'` 行，先核验其 `prev_file_sha256` 等于末次 `committed` 头的 `new_file_sha256`（若有），再按磁盘实测字节分支——等于 `pending.prev_file_sha256` 则置 `rolled_back` 并中止；等于 `pending.new_file_sha256` 则重做目标父目录 `fsync` 并将该 `pending` 行一次性补置 `committed`；为第三种哈希则 fail-closed 退出码 `2` 报需人工介入；② **步骤 2（再核 `committed` 头）**：待步骤 1 完成后，校验磁盘字节等于最新 `committed` 头的 `new_file_sha256`（拦截非协作外部越权篡改）；
   - **全字段签发相等校验（闭环 `A`）**：在锁内从消费字节重算 `evidence_sha256`，检索 `issued_evidence` 受信行，先在内存中确定性渲染目标终态字节并强制校验 **所有签发字段、证据包内容、传入补丁与内存渲染字节逐项全等**（`patch_sha256`、内存渲染字节的 `projected_file_sha256`、`target_path`、`workspace_root_id`、`prev_file_sha256`、`benchmark_sha256`、`baseline_eval_sha256`、`candidate_eval_sha256`、`labels_sha256`、`evaluated_intervention_sha256` 与**当前有效** `policy_sha256`——彻底拦截“P 证据配 Q 补丁”与吊销策略，退出码 `2` 且零写盘）；同时捕获当前目标文件实时身份四元组 `captured_stat = (dev, ino, size, sha256)` 并核验 `sha256 == prev_file_sha256`；校验 `patch_id` 非重复、`prev_file_sha256 != projected_file_sha256`、`validate_retro_patch`、独立重算门禁 PASS 与 `target_generation == current_committed_generation`（`--allow-stale` 仅放宽代次比对并记 `stale_override=1`，新代次恒为 `current + 1`）；
   - **提交序列（闭环 `C`）**：（注：`<registry>.lock` 串行化全部协作写者）先在 SQLite 写入 `status='pending'` 持久 journal → 写 `0600` 备份并 `fsync` → 写临时文件并 `fsync`、核验临时文件字节哈希等于 `projected_file_sha256` → **在 `os.replace` 前紧贴重验目标文件实时四元组 `(dev, ino, size, sha256) == captured_stat`**（拦截 staging 期间的非协作外部写入）→ `os.replace` 原子替换 → **`fsync` 目标父目录**（任一持久化错误保留 `pending` 退出码 `2`）→ 最后将 SQLite 行置为 `status='committed'`。
4. **双内置 Skill 同步**：将 Mode B 复盘纪律追加至 [skills/agenteval-analyst/SKILL.md](file:///home/work/agent-eval-workbench/skills/agenteval-analyst/SKILL.md) 并同步 `_skills/` 镜像（≤ 200 行）。
