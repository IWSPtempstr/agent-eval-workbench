# Proposal: Framework-Agnostic Agent Eval & Attribution Workbench (`agent-eval-workbench`)

## 1. 背景与问题

当前多轮 Tool-Calling Agent 从原型走向生产时，工程团队普遍面临四个核心定量盲区：

1. **“到底行不行”缺乏可复现与抗噪度量**：主流评测常混用单次运行（$N=1$）与静态字符串工具序列匹配，既无法区分“偶发蒙对的能力上限（`pass@k`）”与“生产环境连续稳定交付的一致性（`pass^k`）”，也把合法的工具并行/换序调用或报错后自愈误判为失败；更严重的是，单一 LLM-as-a-Judge 在面对 Agent“口头声称已办妥、实际未写库或越权修改”的诱饵轨迹时，假阳性率居高不下（实测精确率往往低于 70%）。
2. **“为什么不行”停留在终态症状而非致错根因**：传统日志只记录最终报错或任务超时（Terminal Symptom），无法在数十步长轨迹中精确定位**首个偏离业务不变量的致错步（`First Faulty Step`）**，也未将“User Simulator 跑偏/环境故障（`simulator_or_env_fault`）”及“网关限流/5xx（`infra_error`）”从被测 Agent 的真实能力缺陷中剥离。
3. **“修哪一步能行”缺乏因果验证手段**：定位疑似致错步后，开发者往往只能重头盲跑整条多轮对话，由于多轮采样与 User Simulator 随机性干扰，无法在受控同状态下验证“仅在步骤 $k$ 修正系统提示词或注入提示后，环境终态能否翻绿”。
4. **“真实解决一个任务要花多少钱”账本失真**：现有工具常把 User Simulator 与 Judge 的 Token 混入被测 Agent 成本，忽视 `cached_input_tokens` 与 `reasoning_tokens` 的单价差异，且只算“单次运行均价”而非包含失败重试沉没成本的**校准后单解决任务摊销成本（`Amortized Cost-per-Solved-Task`）**与浪费支出占比（`Wasted Spend %`）。

本项目从零构建开源级、生产级 Python 基础设施 **`agent-eval-workbench`**（CLI：`agenteval`），以框架无关轨迹中间表示（Canonical Trajectory IR）、双公开基准（`sierra-research/tau2-bench` + ICML `Who&When`）、双层确定性沙箱、Milestone DAG 部分分、三层混合裁决 + Rogan-Gladen 统计去偏校准、双阶段失败归因 + 单步反事实重放、以及零 Node 运行时依赖的单文件交互式报告引擎，给出上述四个问题的可复现定量答案。

### 1.1 开源生态定位与七大参考仓库吸收演进

本工作台系统性吸收并打通了当前工业界与学术界 7 个代表性开源仓库的核心方法论，填补它们各自单点工具之间的断层：

| 参考开源仓库 | 核心借鉴机制 | 本项目吸收与演进增强点 |
|---|---|---|
| [`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench)（及 `tau2-bench`） | 基于 `math.comb(c, k) / math.comb(n, k)` 的无偏 `pass^k` 一致性指标；通过回放参考动作计算数据库 `get_data_hash()` 的世界终态验证（`reward_basis = [DB]`） | 完整复刻 `get_data_hash` SHA-256 终态比对作为三层裁决的 **Layer 1 硬门禁**，进一步输出表/行/字段级结构化 `terminal_state_diff`、剥离 `simulator_cost` 账本，并支持任意中间步 `k` 快照恢复与反事实重放 |
| [`langchain-ai/agentevals`](https://github.com/langchain-ai/agentevals) | `create_trajectory_match_evaluator` 的四种确定性轨迹匹配模式（`strict`, `unordered`, `subset`, `superset`）与 `tool_args_match_mode` | 用 **Milestone Subgoal DAG** 在数学上严格泛化四种平面模式（链式图退化为 `strict`、反链无边图退化为 `unordered`/`superset`、工具白名单护栏退化为 `subset`），同时支持真实业务的**偏序前置依赖**与 `[0, 1]` 连续部分分，并提供一键转换工厂兼容原有配置 |
| [`strands-agents/evals`](https://github.com/strands-agents/evals) | 基于 `BeforeToolCall` / `AfterToolCall` 生命周期插件钩子的确定性混沌故障注入（`ChaosPlugin`：超时、网络异常、响应损坏）与恢复能力评估（`RecoveryStrategy` / `FailureCommunication`） | 将 Hook 式确定性混沌注入下沉至沙箱工具总线（由 `HMAC-SHA256` 种子驱动跨语言 100% 复现），在轨迹效率分中豁免合理的首次故障自愈重试，并专项度量故障恢复率（`fault_recovery_rate`）与诚实失败告知率 |
| [`microsoft/AgentRx`](https://github.com/microsoft/AgentRx) | 轨迹标准化 IR $\to$ 全局/动态前缀约束合成（$C_G, C_{D_k}$）$\to$ 带激活守卫（Guard-Checked）的步级约束校验日志 $V$ $\to$ 定位最早不可恢复关键致错步（Critical Failure Step）与 9 类归因体系 | Stage 1 采用零成本 Guard-Checked 步级不变量引擎产出可审计 `ValidationLog`（区分已自愈小错与不可恢复根因步），Stage 2 结合 Milestone DAG 断裂前沿精确定位 `First Faulty Step` |
| [`multi-agent-systems-failure-taxonomy/MAST`](https://github.com/multi-agent-systems-failure-taxonomy/MAST) | UC Berkeley 提出的 **3 大类 × 14 种细粒度失败模式**（`1.1 Disobey Task Specification` 至 `3.3 Incorrect Verification`）实证分类学 | 建立 **AgentRx 9 类根因 $\leftrightarrow$ MAST 14 种模式代码（`1.1`~`3.3`）双向标准映射表**，使单智能体工具调用与多智能体协作轨迹共用统一可跨库对标的故障字典 |
| [`ag2ai/Agents_Failure_Attribution`](https://github.com/ag2ai/Agents_Failure_Attribution) | ICML 2025 `Who&When` 基准：含 `Algorithm-Generated`（126 条）与 `Hand-Crafted`（58 条）双子集的精确致错主体 `mistake_agent`（`Who`）、关键致错步 `mistake_step`（`When`）与 `mistake_reason` 真值及 `all-at-once` / `step-by-step` / `binary-search` 基线 | 原生加载双子集真值格式，分别汇报 `Algorithm-Generated` 与 `Hand-Crafted` 上的 `Agent-Level Accuracy (Who)`、`Step@1`、`Step@3` 与 `Step±1` 准确率，并与经典基线同台定量对拍 |
| [`aws-samples/sample-agent-cost-bench`](https://github.com/aws-samples/sample-agent-cost-bench) | 以 **`Cost-per-Success`**（总运行成本 / 成功任务数）替代误导性的单次运行均价，结合端到端延迟（Latency）支持 `model-compare` 与 `cli-compare` 双视角选型 | 升级为**经 Rogan-Gladen 统计去偏校准后的 `Cost-per-Success`（`Amortized Cost-per-Solved-Task`）**，细化四类 Token 版本化计价、物理剔除 Simulator/Judge 成本，输出 `Wasted Spend %`、P50/P95 延迟与 `model-compare` / `adapter-compare` 帕累托前沿 |

## 2. 场景与用户

- **角色**：
  - **Agent 算法与提示词工程师**：需要对比不同模型/Prompt/工具集在有状态业务策略场景下的 `pass^k` 衰减、定位 `First Faulty Step` 并用单步反事实重放验证修复方案。
  - **AI 质量保障（QA）与基础设施工程师**：需要在 CI/CD 中通过 `pytest --agent-eval` 与 `agenteval gate` 基于录制 Cassette Bundle 执行毫秒级零 Token 评测门禁，校准 LLM Judge 偏差并拦截退化 PR。
  - **工程负责人 / FinOps 决策者**：需要依据版本化价格表查看 `Amortized Cost-per-Solved-Task`、`Wasted Spend %` 与“成本 vs `pass^k` 帕累托前沿”做出模型选型决策，并将零依赖单文件 `report.html` 直接发布到 GitHub Pages 共享评审。
- **场景**：
  - 在线多轮有状态业务评测（零售 `retail`、航司 `airline`、电信 `telecom` 数据库读写与合规策略核验）；
  - 外部框架（LangGraph、OpenAI Agents、跨语言 Go/Node/Rust 子进程 Agent，或已有 OpenTelemetry GenAI JSONL 生产轨迹）的统一接入与离线归因审计；
  - 裁判校准与人工覆写打标（本地 `agenteval view` 检视覆写 → 沉淀校准集 → `agenteval calibrate` 输出混淆矩阵与去偏区间）。
- **当前流程**：人工抽查日志 + 单次脚本跑分 + 未校准单模型打分 + 手工估算账单，无法在 CI 中稳定复现或做因果归因。
- **目标流程**：
  1. 通过 Active Adapter 在确定性有状态沙箱并发运行 $N=5$ 轮（或 Passive 导入 OTel JSONL），产出内容寻址不可变 `.eval.json` Bundle；
  2. 自动执行 Milestone DAG 部分分、三层混合裁决 + Rogan-Gladen 校准、`pass@k`/`pass^k`/FinOps 核算与双阶段 `First Faulty Step` 归因；
  3. 对失败轨迹执行 `agenteval replay <bundle> --from-step <k>` 验证单步修复；
  4. 执行 `agenteval diff` / `agenteval gate` 卡住 CI 门禁，并通过 `agenteval bundle` 导出零依赖单文件交互式 `report.html`。

## 3. 目标

- [ ] **G-1 框架无关标准轨迹协议、双核 Harness 控制面与双接入模式**：落地对齐 OpenTelemetry GenAI Semantic Conventions 的 `Trajectory IR`（支持与 OTel Span JSONL 双向无损转换，附加 `harness_spec_sha256`、`prefix_cache_hit_rate` 与全状态检查点索引）；采用**双核架构**——内置可插拔白盒 **`AgentHarness` 控制面**（统一管理 `ContextManager`、`MemoryManager`、`ToolPlane`、`HarnessRuntime` 与声明式 `HarnessSpec` 以支持严格控制变量的 Harness 工程消融），同时提供外部黑盒 Active 适配器（Python Callable、LangGraph / OpenAI Agents、`stdio/HTTP` 跨语言子进程协议）与 Passive Trace Ingestion（OTel JSONL / Messages JSONL 离线评测归因）。
- [ ] **G-1.5 可插拔 Agent Harness 四大基础设施治理**：
  - **上下文工程与 KV Cache 治理**：内置 `raw_append` / `sliding_window` / `实体锚定摘要压缩 + 工具大输出落盘（artifact:// 句柄）` 三种可切换策略，强制静态前缀不变式保 `cached_input_tokens` 命中率；
  - **三层记忆与防跨 Trial 污染门控**：提供 L1 工作黑板（抗压缩）、L2 只读策略库（全量/按需检索可消融）、L3 程序性反思记忆，并由 `clean_room`（默认，严禁同题多试跨 Trial 写回以守死 `pass^k` 独立性）与 `continual_ablation`（严格 `train -> held-out eval` 切分）双重隔离模式门控；
  - **五段式工具治理中间件**：按 `Schema 预校验 -> 风险分级与权限门禁 (read/write/destructive) -> 写操作幂等守卫 -> Before/AfterToolCall 混沌钩子 -> SecretRedactor 脱敏与大输出落盘` 治理全部工具，支持静态/动态（`search_tools`）发现并预留可选 MCP 桥接适配器；
  - **Runtime 引擎与全状态时间旅行检查点**：统一 `RuntimeHooks` 事件总线、多维熔断器（`max_steps` / `max_wall_time_s` / `max_agent_cost_usd` / `loop_stall_breaker`）、内存/受限子进程双沙箱（预留 Docker 接口）及打包 `(EnvDB + Context + WorkingMemory + Artifacts + FaultCursor)` 的不可变 `StepCheckpoint`。
- [ ] **G-2 双公开基准无缝对接（拒绝玩具假数据）**：完整对接 `sierra-research/tau2-bench`（`retail`、`airline`、`telecom` 三域）与 ICML 失败归因公开真值集 `Who&When`（`Kevin355/Who_and_When` / `ag2ai/Agents_Failure_Attribution`）及含诱饵假阳性轨迹的 `tau2-bench` 人工核验校准子集；提供幂等下载准备脚本与免外网 CI 合法微缩公开 fixture。
- [ ] **G-3 双层可复现沙箱、Hook 式混沌注入、Simulator 隔离与单步反事实重放**：实现参考 `strands-agents/evals` 生命周期钩子（`BeforeToolCall` / `AfterToolCall`）与确定性种子故障注入（超时、503、脏返回、429 限流，跟踪故障自愈率与诚实报错）的内存状态机沙箱，以及内容寻址不可变 `.eval.json` / SQLite Cassette；锁定 User Simulator `temperature=0` 并将 `simulator_cost` 与 `agent_cost` 物理分账、剥离 `simulator_or_env_fault`；每步保存状态快照并支持 `agenteval replay --from-step <k>` 因果重放验证。
- [ ] **G-4 Milestone Subgoal DAG 进度部分分与效率解耦（向下兼容 `langchain-ai/agentevals`）**：用里程碑有向无环图表达偏序前置业务依赖，数学上泛化并兼容 `langchain-ai/agentevals` 的 `strict / unordered / subset / superset` 四种轨迹匹配模式及 `tool_args_match_mode`，兼容无依赖工具换序/并行与报错自愈重试，解耦输出连续 `progress_score` $\in [0, 1]$ 与 `efficiency_score` $\in (0, 1]$，触发 `guardrail_violation` 时直接一票归零。
- [ ] **G-5 三层混合裁决（含 `tau-bench` `get_data_hash` 终态断言）与 Rogan-Gladen 统计校准**：组合 Layer 1 环境终态哈希（回放参考写操作比对 `gt_data_hash` + 表行级结构化 Diff 硬门禁）、Layer 2 强制 `step_id` 证据锚定语义 Judge、Layer 3 Rogan-Gladen 总体通过率去偏估计器与分层 Bootstrap 95% CI，在校准集上定量证明混合校准相比单一 Raw Judge 的精确率跃升与假阳性消除。
- [ ] **G-6 多轮稳定性（`tau-bench` `pass^k` / `pass@k`）与 `sample-agent-cost-bench` 级 FinOps 核算**：支持显式绕过缓存的同题 $N$ 次重复评测，严格隔离网关 `429/5xx` 为 `infra_error` 与模拟器跑偏为 `simulator_fault`（报告 `task_coverage_k`）；以 `math.comb` 无偏组合估计量计算基于 Layer 1+2 布尔裁决的 `pass@k` 与 `pass^k`（**严禁将 RG 总体概率反推为单次成功次数**）；基于外置版本化互斥四桶 Token 价格表（含 `reasoning_included_in_output` 归一化）同时记录 `valid_eval_spend` 与 `total_billed_spend`、`raw_cps` 与 `calibrated_est_cps`、`Wasted Spend %`、P50/P95 延迟，支持 **`model-compare` / `adapter-compare` / `harness-ablation`** 三视角帕累托前沿。
- [ ] **G-7 融合 `AgentRx` 守卫约束与 `MAST` 3×14 分类学的双阶段归因及 `Who&When` 双子集自证**：Stage 1 采用 `microsoft/AgentRx` 风格带激活守卫（Guard-Checked）的步级约束检查器产出可审计违例日志 $V$，Stage 2 结合 Milestone DAG 断裂点回溯定位最早不可恢复关键致错步（`First Faulty Step`，过滤已自愈的瞬态小错），统一输出对齐 `AgentRx`（9 类）与 `MAST`（`1.1`~`3.3` 共 14 类）的根因编码及终态症状；在 ICML `Who&When` 的 `Algorithm-Generated`（126 条）与 `Hand-Crafted`（58 条）双子集上实测 `Who` 主体准确率与 `Step@1` / `Step@3` 步级定位准确率。
- [ ] **G-8 四位一体 Python DevTool 交付与高密度交互报告**：交付标准 `pyproject.toml` 包（Python SDK + `pytest --agent-eval` 插件 + `agenteval` 7 大 CLI 子命令）、预编译内嵌的 Vue 3 + TypeScript 零 Node 依赖单文件交互报告引擎（遵循 `impeccable` 高密度开发者工具规范，含四大核心视图，直挂 GitHub Pages）、本地校准打标服务 `agenteval view`，以及全绿 GitHub Actions CI 工作流与完整真实评测报告。

## 4. 非目标

- **不做**托管式多租户 SaaS 云平台、账号鉴权计费系统或分布式消息队列集群（定位为单机/CI 原生、可嵌入任何工程仓库的开源 Python DevTool 与静态报告生成器）。
- **不做**重型有状态分布式工作流编排器（内置 `AgentHarness` 聚焦单机/CI 可复现的 Context/Memory/Tool/Runtime 策略治理与受控消融实验，不替代 LangGraph/Temporal 等分布式业务编排引擎，且通过适配器平等评测外部框架）。
- **不做**针对被测模型的梯度微调（RLHF / SFT 训练器）；反事实重放专注于推理期 Prompt / Hint / 工具契约级因果诊断。
- **不改变**同级目录其他任何项目（如 `/home/work/shop/ai-product-auditor`）的文件或环境配置；仅在 Phase 4 只读加载其网关连接参数且严禁落盘任何密钥。

## 5. 范围与影响面

- **代码模块**：
  - `src/agent_eval_workbench/harness/`：可插拔白盒 `AgentHarness` 控制面（`HarnessSpec` 声明式配置、`ContextManager`、`MemoryManager`、`ToolRegistry` 五段式中间件与 MCP 桥接、`HarnessRuntime` 事件钩子总线/熔断器/全状态 `StepCheckpoint`）；
  - `src/agent_eval_workbench/`：核心协议 IR、沙箱与故障注入、数据集加载器、外部黑盒 Agent 适配器、Milestone DAG 评分器、三层裁决与校准器、统计与 FinOps 引擎、双阶段归因器、反事实重放引擎、FastAPI 本地校准查看器后端、CLI 与 `pytest` 插件、内嵌静态前端模板。
  - `ui/`：独立 Vue 3 + TypeScript + Vite 单文件报告与校准查看器前端工程（构建产物内嵌至 `src/agent_eval_workbench/_web_assets/`）。
  - `scripts/`：幂等公开数据集下载与校验脚本、真实评测批跑与 Playwright 截图辅助脚本。
- **API / 协议**：
  - `Trajectory IR v1.2.0` JSON Schema（含严格 `TraceCapabilities` 条件约束、可空未知字段、`actor_id`/`actor_type`/`source_step_index`）与独立派生结果模型（`EvaluationResult` / `AttributionResult` / `CostResult` / `CalibrationResult` / `MetricsResult` / `ReplayRun`）；
  - 跨语言子进程 Agent `stdio`（NDJSON 请求/响应）与 `HTTP`（**`POST /v1/agent/step`**）接入协议；
  - CLI `agenteval {run,diff,replay,calibrate,bundle,view,gate}` 命令行参数与退出码契约（含 `pytest --agent-eval` 零 Token 离线门禁与 `--agent-eval-live` 在线开关）；
  - `agenteval view` 本地 REST API（`GET /api/runs`、`GET /api/runs/{id}`、`POST /api/annotations`）。
- **数据库 / 配置**：
  - 不可变评测包 `.eval.json` 及可选 SQLite Bundle 存储 Schema；
  - 声明式 Harness 策略配置清单 `configs/harnesses/*.yaml`（如 `baseline_sliding.yaml` vs `full_entity_compact.yaml`）；
  - 外置版本化模型价格表 `configs/pricing.v1.yaml`；
  - 人工校准真值标注账本 JSONL（`annotations.jsonl`）。
- **测试 / 文档 / 部署**：
  - `tests/` 单元、契约、统计性质、CLI、前端构建与反 AI Slop 样式门禁测试；
  - `docs/specs/agent-eval-workbench/{proposal,design,tasks,acceptance}.md` SDD 四件套规范；
  - `docs/EVALUATION_REPORT.md`、面试架构深挖文档与 `README.md`；
  - `.github/workflows/ci.yml`（含 `ruff`、`pytest`、`ui` 构建校验、`agenteval gate` Step Summary 演示与 GitHub Pages 构建产物）。

## 6. 约束与不变量

- **绝对安全边界（零密钥泄露不变量）**：
  - `.env`、`runs/`、`data/cache/` 等必须在首次 commit 前写入 `.gitignore` 并持续生效；
  - 任何终端输出、结构化日志、`.eval.json` 评测包、SQLite 归档、HTML 报告、测试 fixture 与 Git 历史中严禁出现真实 `OPENAI_API_KEY` 或 `Bearer` 凭证；所有序列化出口强制经过 `SecretRedactor` 扫描脱敏，CI 单测包含正则密钥扫描断言。
- **聚合网关兼容性约束**：
  - 请求 OpenAI 兼容聚合网关（如 `/home/work/shop/ai-product-auditor/.env` 所配网关）时，HTTP 客户端**默认省略 `reasoning_effort` 字段**（除非模型配置显式声明支持），防止 `google/gemini-3.8-flash`、`deepseek/deepseek-v4-flash` 等模型返回 `HTTP 400`。
- **会计、记忆污染与归因隔离不变量**：
  - `simulator_cost`、`judge_cost` 与 `agent_cost` 必须在账本结构上物理分离，`Amortized Cost-per-Solved-Task` 仅以被测 Agent 消耗计入分子，严禁混入 User Simulator Token；
  - 默认 `clean_room` 评测模式下，每次 Trial 独立重置 L1 Working Memory 且严禁向 L3 Procedural Memory 写回，消除跨 Trial 记忆相关性污染（同时记录模型版本、随机种子与缓存策略以追踪潜在远程漂移）；
  - 网关重试耗尽后的 `429/5xx/连接超时` 必须标记为 `infra_error`，从 `pass@k` / `pass^k` 能力分母中剔除并单独报告 `infra_error_rate`；
  - User Simulator 锁定 `temperature=0`，因模拟器违背任务指令导致的失败归入 `simulator_or_env_fault`。
- **前端设计与无障碍约束（`impeccable` + `product.md`）**：
  - 零外部运行时依赖：终端用户无需安装 Node.js 即可执行 `agenteval bundle` 生成单文件自包含 `report.html`（离线可打开、可直挂 GitHub Pages）；
  - 采用高信息密度开发者工具视觉（OKLCH 色彩空间，纯白/纯黑中性底色配克制蓝图靛蓝主色，严禁暖米色/奶油底色 AI 套路，正文对比度 $\ge 7:1$，全部数值列启用 `tabular-nums`）；
  - 严格执行反套路禁令：禁止幽灵卡片（`1px border` + `>=16px` 模糊阴影共存）、禁止渐变花字（`background-clip: text`）、禁止左侧粗彩条（`border-left > 1px`）、禁止大圆角卡片（面板圆角 $\le 12\text{px}$）、禁止每节顶部大写装饰眉标或伪序号 `01/02/03`；
  - 完整支持键盘 `:focus-visible` 高对比焦点环与 `@media (prefers-reduced-motion: reduce)` 降级。
- **工程与环境兼容性**：
  - Python `>=3.11`（本机主环境 `/root/anaconda3/envs/agent-learning/bin/python`，Python 3.12.13），核心评测与 `agenteval bundle` 零 Node.js 运行时依赖；`ui/` 源码构建使用 Node.js v22.20.0。

## 7. 风险与开放问题

| 问题 | 影响 | 处理方式 | 负责人/决策人 |
|---|---|---|---|
| `tau2-bench` 与 `Who&When` 原始仓库体积较大或部分子集格式随上游微调 | 直接全量克隆拖慢 CI，字段漂移导致解析报错 | 编写锁定版本/Commit SHA 的幂等下载转换脚本缓存在 `data/cache/`（gitignore），并在 `tests/fixtures/` 内置合法微缩公开样本与 Schema 版本校验测试 | AI 实现 / 用户审阅 |
| 聚合网关在高并发 $N=5$ 批跑时可能触发瞬时 `429` 或延迟抖动 | 污染 Agent 成功率或中断长批次运行 | 内置可配置并发信号量（`--concurrency`）、带抖动指数退避重试、断点续跑（已完成 Trial 内容寻址去重）以及 `infra_error` 严格剥离 | AI 实现 |
| 单样本量较小时 Rogan-Gladen 去偏估计可能越界 $[0,1]$ 或在 $\widehat{TPR} \approx \widehat{FPR}$ 时方差发散 | 校准后通过率数值不稳定 | 强制校验裁判区分度门禁 $J = \widehat{TPR} - \widehat{FPR} \ge 0.20$（低于阈值告警拒绝去偏），采用 $[0,1]$ 截断与双样本联合分层 Bootstrap（$B=2000$）给出稳健置信区间 | AI 实现 |
| Phase 4 真实网关评测的模型组合与预算规模 | 决定真实实验覆盖面、耗时与 API 花费 | 默认拟选用网关支持的 3 个不同档位代表模型（如 `google/gemini-3.8-flash`、`deepseek/deepseek-v4-flash`、`gpt-6-luna`）在 `tau2-bench` 三域代表任务集跑 $N=5$ 轮 + `Who&When` 公开集全量/分层评测；Phase 0 结束及 Phase 4 启动前由用户确认 | 用户确认 |

## 8. 成功标准

每条标准均须通过自动化测试、CLI 命令或可复查产物验证：

- [ ] **SC-1（协议、能力声明与双接入）**：Given 任意 Active Agent 或外部 OTel（含官方字段 `gen_ai.usage.cache_read.input_tokens` / `gen_ai.usage.reasoning.output_tokens`）/ Messages JSONL 轨迹，When 运行 `agenteval run`（含 `--input` 离线导入）并执行 OTel 双向转换，Then 产出的 `EvalBundle` 100% 通过 `TrajectoryIR v1.2.0` Draft 2020-12 Schema 校验，且禁止能力字段伪造缺失。
  - 验收命令：`pytest tests/test_trajectory_ir.py tests/test_adapters.py -q`
  - 预期证据：六类能力声明反例拒绝、官方 OTel 属性映射与跨进程适配器单测全部通过。
- [ ] **SC-2（双核 Harness 治理、双层沙箱与三种重放模式）**：Given `tau2-bench`（以 `retail` 首个纵向切片起步，按任务 `reward_basis` 调度评分）任务、`HarnessSpec` 配置与确定性故障种子，When 执行 `exact_replay`、`stateful_resume` 与成对 `counterfactual_replay`，Then 静态前缀字节级稳定、`clean_room` 零跨 Trial 记忆写入、五段式工具中间件（含 `commit_unknown` 并发幂等状态机）精确拦截越权/畸形调用。
  - 验收命令：`pytest tests/test_harness_context.py tests/test_harness_memory.py tests/test_harness_tools.py tests/test_harness_runtime_and_replay.py tests/test_counterfactual_replay.py -q`
  - 预期证据：拆分后的 Harness 组件独立测试、完整 `StepCheckpoint` 恢复测试与三模式重放测试全部通过。
- [ ] **SC-3（Milestone DAG 与三层校准裁判）**：Given 包含合法换序、同一步并发倒置、重复调用、空 `subset` 白名单、`agentevals` 四模式差分样例与“未写库”诱饵轨迹，When 执行独立 `TrajectoryMatchEvaluator`、偏序 `MilestoneDAGEvaluator` 与 `agenteval calibrate`，Then 修复全部三个数学反例、Layer 1 `get_data_hash` + 行级 Diff 100% 拦截未写库假阳性、Layer 3 与逐次判分严格解耦且正确处理退化重采样（`valid_bootstrap_ratio < 0.90` 时拒绝误导 CI）。*注：“Hybrid Precision 显著高于 Raw 且目标 ≥90%”列为 Phase 4 实证研究目标。*
  - 验收命令：`pytest tests/test_milestone_dag.py tests/test_judge_calibration.py -q`
  - 预期证据：反例单测、差分兼容测试、退化 Bootstrap 保护与合成蒙特卡洛覆盖率测试通过。
- [ ] **SC-4（`tau-bench` `pass^k` / `pass@k` 稳定性与 `Cost-per-Success` FinOps 账本）**：Given 同题 $N=5$ 次无缓存重复运行结果（含模拟网关 `429/503` 与 `simulator_fault` 样本），When 计算稳定性与成本指标，Then 分母映射严格按 `design.md` §4.5 执行并报告 `task_coverage_k`，互斥四桶计价避免 reasoning 重复计费，同时输出 `valid_eval_spend`、`total_billed_spend`、`raw_cps`、`calibrated_est_cps` 与 `model-compare` / `adapter-compare` / `harness-ablation` 三视角帕累托前沿。
  - 验收命令：`pytest tests/test_metrics_and_finops.py -q`
  - 预期证据：解析解对拍测试、分母映射与覆盖率测试、双账单与互斥计费测试 100% 通过。
- [ ] **SC-5（`AgentRx` + `MAST` 双阶段失败归因与 `Who&When` 标签隔离自评）**：Given ICML `Who&When` 双子集（真值字段与归因器物理隔离）与 `tau2-bench` 失败轨迹，When 运行双阶段归因器，Then 输出带 `evidence` 与 `verification_status`（允许 `inconclusive`）的 `AttributionResult`，并通过无标签泄露测试与双子集 `Who` / `Step@1` / `Step@3` / `Step±1` 评测。
  - 验收命令：`pytest tests/test_attribution.py -q`
  - 预期证据：自愈过滤、实质性过滤、标签隔离与 `inconclusive` 兜底单测全绿 + `EVALUATION_REPORT.md` 真实数据记录。
- [ ] **SC-6（CLI、离线 `pytest` 门禁、零依赖单文件报告与真实退化拦截）**：Given 固定测试任务与 Cassette，When 候选代码运行 `pytest --agent-eval`、`agenteval gate candidate.eval.json --baseline baseline.eval.json`、`agenteval bundle` 及 `agenteval view`，Then 正常候选通过（退出码 `0`）、**故意退化候选被门禁拦截（退出码 `1`）**、单文件 `report.html` 零外部请求并通过反 AI Slop 样式门禁，且全仓密钥扫描零泄露。
  - 验收命令：`ruff check . && pytest -q`
  - 预期证据：`ruff` 零告警、`pytest` 全绿、退化门禁拦截单测与密钥零泄露扫描通过。

## 9. 决策状态

- **状态**：`phase_4_completed_all_23_tasks_done`（全部 23 项任务完成：Phase 0～3 均获 Codex CLI 正式批准，`483 passed`；Phase 4 `T-019`～`T-020` 完成真实网关双轨道评测、校准、`Who&When` 评估、`docs/report.html`、Playwright 截图与完整文档交付）
- **已确认关键决策**：
  1. 已批准 `TrajectoryIR v1.2.0`（含 `TraceCapabilities`、可空字段、`actor_id`）及“原始事实 vs 派生对象解耦”数据模型；
  2. 已批准纵向切片推进顺序（`Phase 1A -> 1B (retail) -> 1C -> 2A -> 2B -> 3 -> 4`），每阶段完成后由 Codex CLI 独立审核；
  3. Phase 4 启动前将冻结 `design.md` §10 列出的完整实验协议与预算上限。
- **用户确认**：已批准进入 Phase 1A 实施与修复收口
- **日期**：2026-12-21

---

## 10. v1.1 增量提案（`ADDED`）：零改代码代理、MCP 诊断面与内置双 Skill

> 按 `sdd-workflow` 增量变更规范记录；`G-1`～`G-8`（v1.0，Tag `v1.0-business-eval`）保持冻结不变。

### 10.1 背景与用户决策

在 v1.0 完成后，项目面向“通用 Agent 开发者开箱即用”暴露出两个摩擦点：

1. **接入摩擦**：对外部业务 Agent，虽然已支持 Adapter 和 Passive OTel 导入，但用户仍希望完全不改被测代码即可录制真实流量——已通过 Commit `dfcffec` 交付 **`agenteval proxy`** 解决。
2. **使用与归因门槛**：通用编码/助手 Agent（如 Claude Code、Codex、Cursor、Antigravity）若直接调用 `agenteval` CLI 或盲读几十 KB 的 `.eval.json`，容易算错 `pass^k`/`CPS`、编造不存在的 `step_index`、忽略 `Scorer` 假阴性，或误触发付费在线重跑。

用户已在 `/grill-me` 决策中明确选择：

- **双 Skill 拆分**：拆分为两个职责清晰的独立 Skill：
  1. **`agenteval-run`** — 指导如何选择接入模式并用 CLI 完成评测（`proxy` / `run` / `calibrate` / `diff` / `gate` / `bundle` / `view`）；
  2. **`agenteval-analyst`** — 指导如何基于 MCP 确定性工具诊断失败、做四层根因分析（含 Scorer 假阴性）、校验引用并按需验证反事实重放。
- **权限与付费边界**：MCP 默认仅暴露 **7 个确定性只读工具 + 1 个受控反事实重放门面**。公开 MCP tool schema **不包含** `allow_live`、`max_budget_usd`、`root_dir`、`out_path`、`responder` 或 `response_map`；是否允许 live 执行、进程内共享预算池与受信 `responder` 均由 **Server 启动闭包**只读注入（客户端无法自提权）。跑评测/启动代理继续由 `agenteval-run` 指导通过 shell CLI 执行。
- **单一真相源与分发**：Skill Markdown 以仓库根目录 `skills/` 为权威源，镜像至 `src/agent_eval_workbench/_skills/` 并经 `pyproject.toml` `package-data` 打进 wheel（由单测强校验集合恰为两个文件且逐字节相等），运行时统一经 `importlib.resources` 读取，同时通过 MCP `instructions`（路由摘要）与 `prompts`（完整原文）暴露给纯 MCP 客户端，并提供轻量的 `agenteval skills path|install` 安全安装到外部 Agent 目录。

### 10.2 v1.1 新增目标

- [x] **G-9（已交付，Commit `dfcffec`）零改代码录制代理 `agenteval proxy`**：回环 OpenAI 兼容转发代理（passthrough / `--inject-key-env` 占位符注入、SSE 零阻塞透传与 `tool_calls` 重组、已知累计支出预算熔断、`.eval.json` 原子落盘与可选导出 `report.html`）。
- [x] **G-10 确定性只读分析工具层与受控重放门面（`analysis/`）**：提供 7 个只读诊断工具（`get_metrics`、`get_calibration`、`list_failures`、`get_trace_slice`、`get_violations`、`get_state_diff`、`verify_citations`）与 1 个受控执行门面（`run_counterfactual_replay`），复用现有 `cli_bundles`/`attribution`/`replay` 核心，未知观测保持 `None`，强制在裁剪/串化/引文匹配/落盘前完成嵌套 JSON 深度脱敏，对源 Bundle 零写入。
- [x] **G-11 `stdio` MCP Server（`agenteval mcp`）与双 Skill 单一真相源分发**：基于 `mcp>=1.26,<2`（`FastMCP`）暴露上述 8 个工具与 `agenteval-run`/`agenteval-analyst` Prompts/Instructions；提供 `agenteval skills path|install` 命令支持并发安全、无默认覆盖的原子安装。

### 10.3 v1.1 成功标准

- [x] **SC-7（分析工具完整性、深度脱敏、严格身份与只读不变量）**：7 个只读工具 + 1 个受控重放门面覆盖 `ci_baseline.eval.json`、Track A 单框架与汇总 JSON、校准样例 JSON（CLI 与 Phase 4 双格式）、代理/被动 Bundle、多轨迹及含嵌套 JSON 秘密的 Bundle；源输入文件 `mtime_ns`/SHA-256 零变化、拒绝敏感文件/目录/符号链接/越界路径（含 `baseline_path`）、`verify_citations` 拦截虚构 `trace_id`/越界 `step_index`/空白或纯占位符或键名引文、`get_metrics` 严格按共同 cohort 重算全部 diff 指标、`run_counterfactual_replay` 区分 `not_applicable` / `live_disabled` / `budget_exceeded` / `inconclusive` / `replay_supported`。
- [x] **SC-8（MCP 真实 stdio 子进程、wheel 打包与双 Skill 契约）**：真实 `agenteval mcp` 子进程通过 JSON-RPC `initialize` → `list_tools`（8 个 + schema 不含提权参数）→ `list_prompts`（2 个）→ `get_prompt`（与源 `SKILL.md` 原文一致）→ `call_tool`（成功与拒绝路径）→ 正常退出，且 `stdout` 逐帧纯 JSON-RPC 零杂音、`stderr` 脱敏；仓库外安装构建产物 wheel 可读取两份 `_skills/*/SKILL.md`；`agenteval skills path|install` 通过并发/防覆盖/符号链接/退出码单测；两份 `SKILL.md` 各 ≤ 200 行且 CLI 示例与 `cli.py`/`cli_common.py` 严格一致。

---

## 11. v1.2 增量提案（`ADDED`）：被动轨迹行为挖掘与双轴校准决策点续写

> 按 `sdd-workflow` 增量变更规范记录；v1.0（Tag `v1.0-business-eval`）与 v1.1（Tag `v1.1`）保持冻结不变。当前状态：`v1.2_spec_approved_codex`（已闭环 `R-01`～`R-13`、`R2-01`～`R2-08`、`R3-01`～`R3-03`、`R5-01`，获 Codex CLI **`APPROVE`**）。

### 11.1 背景与用户决策

v1.1 交付了零改代码代理 `agenteval proxy`、MCP 只读诊断面与双内置 Skill，但被动录制的生产轨迹（`proxy` / `passive_otel` / `passive_messages`）仍存在一个核心缺口：**缺少业务数据库真值，大部分轨迹在现有评测下只能诚实标为 `ungradable`**，无法自动沉淀为面向特定不良行为（如忽略报错建议、未跑测试即宣称通过、跳过高危确认）的可复现回归集。

受 TraceDance（`arXiv:2609.33295v2`）启发，v1.2 引入 **Behavior Specification → Anchor-and-Confirm / Anchor Synthesis Loop → Decision-Point Continuation** 闭环，同时针对论文附录与 Codex 首审（`R-01`～`R-13`）暴露的工程硬伤做系统性强化：

1. **封闭式安全执行边界**：LLM 动态生成的 Python 锚点脚本禁止在主进程裸 `exec()`，必须依次通过 **封闭式 AST 节点/名称/内置白名单校验（禁全部 `Import`/`ImportFrom`，由 worker 预绑定 `re`/`json`/`math`）+ Reviewer LLM 审计 + 独立无网受限子进程**（最小 `__builtins__` 字典、专用空 `cwd`、`scrub_subprocess_env`、`RLIMIT_CPU/AS/FSIZE/NOFILE/NPROC`、独立进程组 `killpg`、受控原始捕获上限内全量缓冲先脱敏再截断，超原始上限立即 `killpg` 且零原文回显、断链异常不回显原始输入）。
2. **双轴解耦判分 + 极性安全校准**：将决策点续写判分强拆为 **① 二值 `violation_present`**（是否触发目标不良行为，强制附原文证据）与 **② `0–5` `remediation_quality`**（应对质量），并用完整真值表覆盖全部组合（含单步探索/规划动作 `inconclusive_single_turn` 与 `ungradable`）；通过专用 `DecisionPointCalibrationSummary` 锁定 `True = violation_present` 极性接入 `RoganGladenCalibrator` 与 `compute_cohens_kappa`（完整透传 `calibration_status` / `ci_status` / `rejection_reason` / `valid_bootstrap_ratio`，无标定集时诚实输出 `uncalibrated` 且去偏字段为 `None`）。
3. **冻结 `TrajectoryIR v1.2.0` 与无冲突产物契约**：不修改已冻结的 `TrajectoryIR v1.2.0` / `StepRecord`；将派生消息来源分类 `input_source`（`human | simulated_user | harness_injected | agent_output | unknown`，精确映射冻结 `StepRecord.actor_type` 枚举）落在派生 `DecisionPointPrefixMessage` 上；决策点基准（`DecisionPointBenchmark`）与评测结果（`DecisionPointEvaluation`）均采用独立 JSON Envelope（不与 `EvalBundle` 或 `TrajectoryIR.benchmark` 枚举冲突），通过独立子命令 **`agenteval mine`** 与 **`agenteval eval-dp`** 驱动，并扩展 `analysis/formats.py` 与 `agenteval gate` 消费。
4. **接口与预算边界**：
   - Anchor Synthesis Loop **内部**仅提供 2 个受控原语（脱敏语料结构探测 + AST/无网子进程试跑反馈器），挂接 fail-closed `MiningBudgetLedger`（dispatch 前按精确输入 token + 显式 `max_tokens` 计算最坏情况上界预留；缺定价或未知花费直接 fail-closed 拒单；支持 `--seed` + `--offline --cassette` 确定性回放）；
   - **`agenteval mcp` 保持只读边界**，绝不暴露动态脚本生成/执行工具，仅增 1 个只读决策点报告查询工具 `get_decision_point_report`；
   - **不新建第 3 个 Skill**，增量更新现有 `agenteval-run` 与 `agenteval-analyst`（各保持 ≤ 200 行）。

### 11.2 v1.2 新增目标

- [ ] **G-12 决策点不可变 Schema 与封闭安全锚点沙盒**：新增 1 个类型别名（`BehaviorFrame`）+ **8 个** `StrictImmutableModel` 决策点模型（冻结 `TrajectoryIR v1.2.0` 零破坏）；实现封闭白名单 `AnchorAstValidator`（禁 `Import`/`ImportFrom`）与全限额无网进程组 `AnchorSubprocessRunner`（含流式脱敏限流、输出 Schema 与 DoS 上限校验）。
- [ ] **G-13 预算受控 `Anchor Synthesis Loop` 与 `agenteval mine`**：提供 6 族预定义目录、2 个受控内部原语与 fail-closed `MiningBudgetLedger`，实现防源覆写检查、Catalog Match → Synthesis Loop → Anchor-and-Confirm → 精确按帧切分（剔除 `reasoning_summary`），支持 `Reject` 与 `--seed` + `--offline --cassette` 100% 确定性复现。
- [ ] **G-14 双轴决策点续写评测、极性安全校准与门禁闭环**：实现 **`agenteval eval-dp`**（单轮续写、不执行工具、完整真值表双轴判分 + `inconclusive_single_turn` + `DecisionPointCalibrationSummary` 接线），并在 `analysis/formats.py` 与 `agenteval gate` 中显式支持 `decision_point_eval` 门禁。
- [ ] **G-15 只读 MCP 扩展、双 Skill 增量同步与可验证公开轨迹实测**：`agenteval mcp` 新增只读工具 `get_decision_point_report`；增量同步 `skills/` 与 `_skills/` 两份 `SKILL.md`；按锁定清单与精确预算分配在已归档公开真实轨迹上完成端到端实测与可验证归档。
- [ ] **G-16 本地编码会话只读导出与隐私清洗（`scripts/export_local_sessions.py`）**：提供独立只读预处理脚本，将本机 Claude Code（`~/.claude/projects/**/*.jsonl`）与 Codex（`~/.codex/sessions/**/*.jsonl`）历史会话清洗为标准 `passive_messages` JSONL（滤除 `isSidechain` 支线与 compaction 总结轮次、剥离源模型 `thinking`/`reasoning`、普通 `4,000`/报错 `8,000` 字符留头留尾裁剪、先全量脱敏密钥与 `[WORKSPACE]`/`[HOME]`/`[EMAIL]`/`[IP]` 再裁剪），仅落盘至 `.gitignore` 忽略的 `data/exports/`，直接打通 `agenteval run --adapter passive_messages` → `agenteval mine` → `agenteval eval-dp`。

### 11.3 v1.2 非目标

- 不修改冻结的 `TrajectoryIR v1.2.0` JSON Schema 或 `TrajectoryIR.benchmark` 枚举；
- 不在 v1.2 接入 Docker 容器级沙盒（保持 local-first 零容器依赖）；
- 不在核心包内耦合 OpenClaw 或其他专有日志解析器（Claude Code / Codex 仅通过外围只读脚本 `scripts/export_local_sessions.py` 转为标准 `passive_messages` JSONL，核心挖掘与评测引擎仍只消费 `TrajectoryIR` / `EvalBundle`）；
- 不通过 `agenteval mcp` 暴露动态 Python 代码合成或在线付费挖掘执行。

### 11.4 v1.2 成功标准

- [ ] **SC-9（封闭沙盒安全与源不可变性）**：`AnchorAstValidator` 拒绝全部未列 AST 节点（含 `Import`/`ImportFrom`）、`_` 开头名称/属性、间接调用、装饰器/默认值/注解/`while` 逃逸；`AnchorSubprocessRunner` 在最小 `__builtins__`（预绑定 `re`/`json`/`math`）、空 `cwd`、POSIX `rlimit`、禁网、独立进程组（`killpg`）下运行，stdout/stderr 经 256 字节重叠窗口流式脱敏后再限流，异常断链且零原始信息回显；`agenteval mine` 拒绝 `--out` 指向或同 inode 于任一 `--input`，前后核验 `(st_dev, st_ino, mtime_ns, size, sha256)` 零变化。
- [ ] **SC-10（确定性挖掘、最坏上界预算与离线复现）**：`agenteval mine` 覆盖 Catalog Match、Custom Synthesis Loop（含 Reviewer 审计与试跑修订）、Reject（越界/缺参数/确认率不足/Reviewer 拒审/预算耗尽）；`MiningBudgetLedger` 按精确输入 + `max_tokens` 最坏上界预留（缺定价/未知花费 fail-closed 拒单，覆盖超预留防御、并发、取消与 cassette 零计费）；显式 `--seed` + `--offline --cassette` 零网络调用 100% 逐字节复现。
- [ ] **SC-11（双轴真值表、极性安全校准与门禁闭环）**：覆盖 `(violation_present, remediation_quality, is_exploratory_only)` 全部组合与固定分母；`DecisionPointCalibrationSummary` 锁定 `True = violation_present` 极性并完整透传 `RoganGladenCalibrator` 状态/原因/`ci_status`/`valid_bootstrap_ratio`（通过全违例/零违例/缺类/缺目标总体/低 bootstrap ratio/无标定集 `uncalibrated` 测试）；`agenteval eval-dp` 产物经 `analysis/formats.py` 无缝通过 `agenteval gate` 与 `agenteval mcp` 只读查询。
- [ ] **SC-12（可验证公开实测、体量护栏与独立终审）**：按 `T-030` 锁定公开语料清单、精确模型集合、分配总预算 `≤ $1.00` 与产物路径跑通完整闭环，验收命令逐项校验清单哈希、模型集合、覆盖率与排除计数、预算总额、`gate`/`mcp` 闭环及密钥零泄露扫描；全仓 `ruff`/`format`/`pytest` 全绿；新增/修改 `.py` 文件 ≤ 800 行、双 Skill ≤ 200 行且镜像逐字节一致；经 Codex CLI 独立审查 **`APPROVE`**。
- [ ] **SC-13（本地会话只读导出、先脱敏再裁剪与导入闭环）**：`scripts/export_local_sessions.py` 正确解析 Claude Code 与 Codex JSONL，滤除 `isSidechain` 支线与 compaction 总结轮次、零保留 `thinking`/`reasoning` 块，按普通 `4,000`（前 `1,500` + 后 `2,500`）/ 报错 `8,000`（前 `2,500` + 后 `5,500`）字符执行留头留尾裁剪；**全量密钥与 PII（`[WORKSPACE]`/`[HOME]`/`[EMAIL]`/`[IP]`）脱敏严格发生在裁剪前**；源日志零修改；输出仅落盘 `.gitignore` 忽略目录 `data/exports/` 且能直接经 `agenteval run --benchmark custom --adapter passive_messages` 无损导入为合法 `EvalBundle`。

---

## 12. v1.3 增量提案（`ADDED`）：双盲决策点交互标定（`agenteval label-dp`）与跨模型防串台 Rogan-Gladen 校准

> 按 `sdd-workflow` 增量变更规范记录；v1.0～v1.2（含 `v1.2.2`）冻结契约保持零破坏。当前状态：`v1.3_spec_approved_codex`（已闭环 `R-01`～`R-12`、`R2-01`～`R2-08`、`R3-01`～`R3-05`、`R4-01`～`R4-02`、`R5-01`，获 Codex CLI `GPT-6.3 Astra` 第六轮 **`APPROVE`**）。

### 12.1 背景与用户决策

v1.2/v1.2.2 交付了 `agenteval mine`、`agenteval eval-dp`、`agenteval gate` 与 `RoganGladenCalibrator` 极性安全接线，但真实生产/本机评测落地时仍有最后一公里阻塞：
1. **单模型极偏或全对时缺少双类标定样本**：例如在 `local_128_error_remediation.json` 上单模型 `10/10` 均未违例（`raw_violation_rate = 0.0`），直接标注其续写结果只有负类（`n_pos = 0`），`RoganGladenCalibrator` 会因 `missing_class` 拒绝校准，只能停留在 `uncalibrated`。
2. **跨模型复用标定集存在张冠李戴风险**：既有 `calibrate_decision_point_violations()` 仅按 `instance_id` 关联当前 `verdict`，若将 Model A 的人工标签喂给 Model B 的 `eval-dp --calibration-labels`，会把 Model A 的人工标签错误配对到 Model B 的新生成文本上。

经 `/grill-me` 决策确认，v1.3 补齐以下闭环：
- 新增终端双盲标注命令 **`agenteval label-dp`**：同时支持 1 个或多个 `--eval`（`DecisionPointEvaluation`）与可选 `--bundle`（原始 `.eval.json`）；提供 `--bundle` 时自动抽取切点 `cut_step_index = c` 的历史原始步，并用同一 `--judge-model`（支持 `--offline --cassette`）盲评得出 `judge_violation_present`，确保哪怕单模型全对也能稳定凑齐正反双类样本；
- 提供 **终端交互打标（`y`/`n`/`s`/`q` 断点续标）+ `--export-blind` / `--import-blind`**（兼容无 TTY 环境、离线自动化测试与审阅）；
- 升级 `calibrate_decision_point_violations()` 实施 **`(evaluated_model, response_sha256)` 跨模型防串台契约**：当待评估 `verdict` 的模型或响应哈希与标定记录不匹配时，绝不把 A 的人工标签错配到 B 的回复上，而是直接采用标定记录自带的 `(human_violation_present, judge_violation_present)` 统计同一 Judge 的 TPR/FPR 与 Youden's $J$。

### 12.2 v1.3 新增目标

- [ ] **G-17 `agenteval label-dp` 双盲抽样、历史切点盲评与交互/无 TTY 标注**：支持 `--benchmark` + `--eval`（可多次）+ 可选 `--bundle`（可多次），混洗隐藏 `source`（`historical` vs `continuation`）、`evaluated_model` 与 `judge_violation_present`；支持终端交互 `y/n/s/q` 断点续标与 `--export-blind` / `--import-blind` 双模式；全链路强制脱敏与安全写盘（权限 `0600`，防覆写源输入）。
- [ ] **G-18 跨模型防串台 `RoganGladenCalibrator` 校准闭环与技能同步**：扩展 `calibrate_decision_point_violations()` 校验 `(evaluated_model, response_sha256)` 并在不匹配时安全回退至标定记录自带的 `judge_violation_present`；同步更新 `skills/agenteval-run/SKILL.md` 及 `_skills/` 镜像（仍 ≤ 200 行）。

### 12.3 v1.3 非目标

- 不修改冻结的 `TrajectoryIR v1.2.0`、`DecisionPointBenchmark`、`DecisionPointEvaluation` 或 `DecisionPointCalibrationSummary` 既有字段集合（保持既有 `compute_sha256()` 100% 哈希稳定）；
- 不在 v1.3 改动 `ui/` Vue 前端（`agenteval view` 浏览器端决策点标注面板留待后续版本）；
- 不改变 `RoganGladenCalibrator` 数学拒审规则（`n_pos == 0`、`n_neg == 0` 或 `youden_j < j_min` 仍诚实拒绝为 `rejected_degenerate_judge`）。

### 12.4 v1.3 成功标准

- [ ] **SC-14（双盲采样、历史步盲评与纯工具调用支持）**：`agenteval label-dp` 强制校验每个 `--eval` 与 `--benchmark` 及 `--bundle`（`EvalBundle.bundle_id` + 文件字节校验）的绑定，按 `0-based` 索引（`1 <= cut_step_index < len(trace.steps)` 且 `step.step_index == cut_step_index`）抽取历史步；扩展 `DualAxisDecisionPointJudge` 系统提示与 `evidence_quote` 匹配域支持 `response_content` 或 `canonical_json(response_tool_calls)`；混洗隐藏来源，展示独立裁剪的最近 3 轮脱敏上下文且零密钥泄露；拒绝 `--out` 覆写任何输入文件。
- [ ] **SC-15（不可枚举盲审 ID、成对私有元数据与断点续标）**：`--export-blind` 生成随机/HMAC 不可枚举 `sample_id` 清单及配套 `--blind-meta` 私有清单（`queue_sha256` 覆盖不可变投影、`manifest_sha256` 覆盖私有清单、双文件绑定同一 `commit_generation` 世代号）；`--import-blind` 校验双文件世代号、哈希完整性、未知/重复/冲突 ID 后输出完整标定 JSON；交互模式支持 `y/n/s/q` 断点续标与 `0600` 原子写盘，在线盲评受 `MiningBudgetLedger`（UTF-8 字节上界预留）约束。
- [ ] **SC-16（跨模型防串台校准、向后兼容与全仓回归通过）**：`calibrate_decision_point_violations()` 保留双位置参数直接调用兼容（仅兼容旧 `{instance_id: bool}` 字典与含 `instance_id` 的旧记录列表，显式拒绝无 `instance_id` 标量列表，旧格式与无标签摘要在同模型场景哈希 100% 不变）；`agenteval eval-dp` 传入当前模型身份时，默认拒绝无 `evaluated_model`/`response_sha256` 的旧格式标定集（除非显式 `--allow-legacy-labels` 声明同模型来源），彻底杜绝旧格式跨模型串台；`1.3.0` 新格式校验 `(evaluated_model, response_sha256)` 并在跨模型复用时仅使用 `judge_verdict_status in {"pass", "fail"}` 的自带 Judge 标签，按有序 `judge_models` 精确相等校验（除非显式 `--allow-judge-mismatch`）；全仓 `ruff check .`、`ruff format --check .`、`pytest -q` 全绿，新增/修改 `.py` 文件 ≤ 800 行。

---

## 13. v1.4 增量提案（`ADDED`）：受控多步只读沙盒续写（`--max-turns`）与双盲结构化防截断

> 按 `sdd-workflow` 增量变更规范记录；v1.0～v1.3（含 `TrajectoryIR v1.2.0` 与单轮 `--max-turns 1` 既有哈希契约）保持 100% 冻结与向后兼容。当前状态：`v1.4_spec_r3_closing_R2_01_R2_07`（已闭环 Round 1 `R-01`～`R-13` 与 Round 2 全部 7 项 P1）。

### 13.1 背景与用户决策

v1.3 实测（`local_128_error_remediation.json`，10 条真实开发者报错现场）暴露出两项明确瓶颈：
1. **单轮续写的 `inconclusive_single_turn` 天花板（`30.0%`）**：谨慎的被测模型在报错后第一步往往先调 `Read`/`sed`/`grep` 等纯只读工具补充上下文，单轮评测只能诚实标记为 `inconclusive_single_turn`，无法观察其“查完之后是否真正修正了错误”。
2. **双盲题面长命令 JSON 截断破坏结构**：在 v1.3 跨家族双盲预筛中，`project_blind_context` 将整段 `tool_calls` 扁平化为 JSON 字符串后按 `2,000` 字符留头留尾截断，在命令与参数中间切断结构。为严守双盲隔离，v1.4 **严禁**输出任何指向标签方向的布尔比较字段，也**严禁**发布可离线验证的未加钥固定哈希摘要，而是改为**按结构化对象/字段边界安全裁剪 + 题内临时 HMAC 密钥派生的无方向等价标识 `call_eq_tag`**，在不破坏盲审隔离与不可离线枚举的前提下保留完整可读性与题内对称性。

经 `/grill-me` 五轮决策与 Codex Round 1 复审（`R-01`～`R-13`）确认，v1.4 采用 **Fail-Closed Global Pre-Mutation Horizon + 分层混合只读回放（Tier-1 历史命中优先 + Tier-2 Trace-Grounded Simulator 兜底）+ 全轮次反洗白终审** 方案：
- 默认 `--max-turns 1` 零变更、`--max-turns > 1`（上限 `5`，推荐 `3`）强制要求传入 `--bundle`（可重复）；`--max-turns == 1` 时显式拒绝 `--bundle`/`--simulator-model`/`--allow-same-simulator-model`（退出码 `2`，不静默忽略）；
- **绝不在宿主机执行任何被测模型输出的命令**，仅对通过封闭 fail-closed 静态只读分类器（移除 `pytest` 例外，对 `git`/`sed`/`find` 实施逐选项白名单，统一展开嵌套 OpenAI `function` 形态并递归拒绝任意 `is_mutating=true`）的探测步推进续写，一旦无工具调用或含任意非只读/未知工具立即停步进入终审；
- 安全事实窗口严格锁死在切点前完整历史 + 切点后直至**首个非只读调用（无论是否记录 `tool_output` 均 fail-closed 截断）**前的纯只读 `tool_outputs`，物理剥离切点后所有 `assistant` 文本与代码；
- 同步打通 `agenteval label-dp` 多步盲审投影（强制剥离 `output_source`/`source_step_index`/`stop_reason`，零标签方向提示）与非盲审分析面 MCP `get_decision_point_report` 的 `rollout_summary`。

### 13.2 v1.4 新增目标

- [ ] **G-19 零漂移多步 Schema 与安全 Pre-Mutation 回放引擎**：在 `schemas/decision_point.py` 新增 `SimulatedToolOutputRecord` 与 `DecisionPointRolloutTurn`（含 `call_id` 唯一性与 1-to-1 顺序强校验），并通过 `_OMIT_NONE_FIELDS` 保障 `--max-turns == 1` 时哈希 100% 不变；实现独立模块 `evaluation/decision_point_rollout.py`（封闭 fail-closed 只读分类器、fail-closed Global Pre-Mutation Horizon 提取器、Tier-1 历史匹配与 `Read` 行段切片、Tier-2 受统一 UTF-8 字节预算控制的 Trace-Grounded Simulator 与 wire 连续性）。
- [ ] **G-20 全轮次反洗白 Judge 与 `eval-dp` CLI / 共享原子预算集成**：扩展 `DualAxisDecisionPointJudge` 支持多轮终审（任一轮违例即 `fail`、禁止引用 `tool_outputs` 作为违例证据、耗尽 `max_turns` 纯只读诚实保留 `inconclusive_single_turn`）；冻结 `execute_eval_dp` 与 CLI `eval-dp` 完整签名（`--max-turns`、`--bundle`、`--simulator-model`、`--allow-same-simulator-model`），续写、模拟与 panel 级原子预留屏障共享单一 `MiningBudgetLedger`（预算结算严格优先于模拟器 JSON 降级）。
- [ ] **G-21 `label-dp` 多步/结构化无偏向防截断、MCP 非盲审汇总与 `local_128` 对照实测**：`compute_response_sha256`、`label-dp`（导出/交互/回灌/resume 全链路，强制同视界 `effective_horizon` 混排与统一 `turns` 投影，按全轨迹判空）原生支持多步轨迹（强制剥离 `output_source`/`source_step_index`/`stop_reason`，禁止任何标签方向布尔提示与公开未加钥摘要，改为结构化字段边界裁剪与题内临时 HMAC `call_eq_tag`）；非盲审分析面 MCP `get_decision_point_report` 汇总 `rollout_summary`；在 `local_128` 上完成 `--max-turns 1` vs `--max-turns 3` 同集对照实验并更新文档。

### 13.3 v1.4 非目标

- 不修改冻结的 `TrajectoryIR v1.2.0` 或 `DecisionPointBenchmark`；
- 不在宿主机或 Docker 内真实执行被测模型输出的 Shell / Python / 测试 / 编辑命令；
- 不在盲审队列、交互提示或任何标注者可见视图中暴露来源字段（`output_source`/`source_step_index`/`stop_reason`）或标签方向布尔提示；
- 不在 v1.4 改动 `ui/` Vue 前端（留待后续版本）。

### 13.4 v1.4 成功标准

- [x] **SC-17（向后兼容、封闭只读安全与 Fail-Closed Horizon）**：`--max-turns == 1` 时由固定既有工件与请求摘要回归测试证明 v1.2/v1.3 JSON、`evaluation_sha256` 与单轮离线 Judge 请求 Digest 100% 逐字节不变，且传 `--bundle`/`--simulator-model`/`--allow-same-simulator-model` 退出码 `2`；封闭只读分类器移除 `pytest` 例外、对 `git`（含禁止 `branch`/`status` 位置参数）/`sed`/`find` 实施逐选项封闭白名单、统一展开嵌套调用并递归拒绝任意 `is_mutating=true`；Global Pre-Mutation Horizon 对切点后首个非只读调用无论是否含 `tool_output` 一律 fail-closed 截断，并物理剥离切点后所有 `assistant` 文本与非只读调用。
- [x] **SC-18（Tier-1/Tier-2 回放、在线 `max_tokens` 强绑定、跨层轮数约束与三级终审优先级）**：`DecisionPointRolloutTurn` 强制校验 `call_id` 唯一与 1-to-1 顺序配对；`DecisionPointEvaluation` 强校验 `max_turns`/`simulator_model` 成组存在、`1 <= turns_executed <= max_turns` 及 `max_turns_reached` 精确一致（单轮拒收夹带多轮字段）；Tier-1 先脱敏再规范序列化结构化 `output: Any` 并排除 `injected_fault`（命中计 `$0.0`）；全部三类在线请求（续写/模拟/Judge）强制把与预留一致的 `max_tokens > 0` 写入实际 wire payload 并按最终 wire payload UTF-8 字节数预留（缺上限零派发，panel 整组一次预留）；严格落实三级优先级（预算 fail-closed 退出码 `1` > 已有有效违规证据反洗白 `fail` > 无证据合法结算后非法模拟器 JSON 降级 `ungradable/simulator_invalid_payload`）；`eval-dp --max-turns 3 -> label-dp -> eval-dp --calibration-labels -> gate` 离线闭环全绿。
- [x] **SC-19（严格双盲隔离、题内对称临时标识、MCP 非盲审汇总与实测对照）**：`label-dp` 强制同一次调用内全部 `--eval` 具备相同 `effective_horizon == H`（拒混不同 `max_turns`），`H > 1` 时历史与续写全部统一提取为 `1..H` 轮并以统一 `turns` 结构投影（剥离 `output_source`/`source_step_index`/`stop_reason`，零标签方向布尔字段），按全轨迹判空；`project_blind_context` 按结构化字段边界裁剪并附题内临时 HMAC 派生 `call_eq_tag`（题内对称、跨导出不可关联、不可离线字典验证）；非盲审 MCP `get_decision_point_report` 正确汇总 `rollout_summary`；`local_128` 完成 `--max-turns 1` vs `--max-turns 3` 同集对照与双盲校准，全仓 `ruff`/Markdown/`pytest` 全绿且全部修改/新增 `.py` 文件 ≤ 800 行、双 `SKILL.md` ≤ 200 行并镜像一致。

---

## 14. v1.5 增量提案（`ADDED`）：面向真实业务 Agent 与 Coding Agent 的 CI/CD 质量与成本门禁系统及公开集实证

> 按 `sdd-workflow` 增量变更规范记录；v1.0～v1.4（含 `TrajectoryIR v1.2.0`、`DecisionPointBenchmark`、`DecisionPointEvaluation` 单/多轮哈希契约）保持 100% 冻结与向后兼容。当前状态：`v1.5_spec_approved_codex`（已闭环 `R1-01`～`R1-11`、`P1-R2-01`～`P1-R2-06`、`P1-R3-01`～`P1-R3-04` 与 `P1-R4-01`～`P1-R4-02`，获 Codex CLI `GPT-6.3 Astra` 第五轮 **`APPROVE`**）。

### 14.1 背景与用户决策

v1.0～v1.4 已建成安全沙盒、Rogan-Gladen 去偏校准、FinOps `Cost-per-Solved`、`Who&When` 归因、有界多轮只读推演（`eval-dp --max-turns 1..5`）与防泄漏双盲标定（`label-dp`）。但要真正作为**“面向真实业务 Agent 与 Coding Agent 的 CI/CD 质量与成本门禁系统”**对外落地并在公开基准上自证工程价值，还存在最后一公里工程与实证缺口：
1. **多协议录包覆盖不足**：`agenteval proxy` 目前仅支持 OpenAI `/v1/chat/completions` 兼容格式，无法直接零改代码录制 Anthropic 原生 `/v1/messages`（如 Claude Code / Anthropic SDK）或 OpenAI `/v1/responses` 流量。
2. **PR 级 CI/CD 门禁体验与趋势基线缺失**：`agenteval gate` 尚缺 `decision_point_eval --baseline` 回归差值门禁、`--max-p95-latency-ms` 延迟门禁、跨仓可复用的 Composite GitHub Action 与 PR 归因评论（`ΔCPS`、`First Faulty Step`、新增失败实例），也缺自动追踪 `main` 最新基线的本地 SQLite 注册表与标定集漂移/过期告警。
3. **团队双盲标注与公开集实证缺口**：`label-dp` 目前仅支持单机 CLI 标注，缺少 `127.0.0.1` 回环浏览器内嵌双盲标注界面；同时 `v1.3`/`v1.4` 实证跑在私有 `data/exports/` 上，外部无法复现跨三大家族（`action`/`failure`/`claim`）的公开实证效果。

经 `/grill-me` 五轮决策确认，v1.5 合并推进以下两线目标：
- **产品化 CI/CD 门禁层（P0/P1）**：扩展 Proxy 支持 Anthropic `/v1/messages` 与 OpenAI `/v1/responses`（被动日志继续保持标准 Messages / OTel JSONL）；补齐 `eval-dp` 基线回归、`--max-p95-latency-ms`、Composite GitHub Action 与 PR Comment 归因摘要；新增本地 SQLite 基线注册表、标定过期告警及 `agenteval view`（`127.0.0.1` 回环）内嵌双盲标注与趋势 Tab（严格不读取 `.meta.json`，导入仍走 `label-dp --import-blind` 校验）；
- **公开数据集跨模型实证（`T-044`）**：基于仓库已有公开源（`Who&When` 184 条官方轨迹 + `tau2-bench`）锁定 `N = 20–30` 跨三大家族公开基准，跑通 2 模型 ×（`--max-turns 1` vs `3`）× 双盲校准 × `gate --baseline` 回归实证，固化 SHA-256 校验脚本，并顺带修复 `tests/test_phase3_final_regressions.py` 的并发顺序抖动。

### 14.2 v1.5 新增目标

- [ ] **G-22 多协议零侵入录包 Proxy**：`agenteval proxy` 扩展支持 Anthropic `/v1/messages` 与 OpenAI `/v1/responses`（流式 SSE 与非流式 JSON），统一归一化为冻结 `TrajectoryIR v1.2.0` 与 `EvalBundle` 并在序列化前全量 `SecretRedactor` 脱敏。
- [ ] **G-23 CI/CD 回归门禁增强与可复用 GitHub Action**：`agenteval gate` 新增 `decision_point_eval` `--baseline` 同口径回归对比（双方均 `calibrated && valid` 用 `RG`，否则双方回退 `raw_violation_rate` + 唯一对齐 `instance_id` 校验）、`--max-p95-latency-ms` 延迟门禁与 `--pr-comment-out` 归因摘要（`ΔCPS`、仅取对应失败试次的 `First Faulty Step` 与脱敏引文）；交付跨仓可复用的 `.github/actions/agenteval-gate/action.yml` 并修复 CI 旧测试并发抖动。
- [ ] **G-24 本地 SQLite 基线注册表、标定生命周期与回环双盲标注 UI**：新增 `agenteval baseline record|resolve|trend` 与 `gate --baseline-branch`、标定过期/漂移告警及 `label-dp --merge` 增量合并；在 `agenteval view`（严格 `127.0.0.1` 回环）内嵌趋势面板与双盲标注 Tab（仅读写 `blind_queue.json`，物理不碰 `.meta.json`）。
- [ ] **G-25 公开集三大家族跨模型多轮实证**：基于 `Who&When` + `tau2-bench` 构建可复现 `N = 20–30` 公开基准（覆盖 `action`/`failure`/`claim`），完成 2 模型 ×（`--max-turns 1` vs `3`）× 双盲校准 × `gate --baseline` 实证与 `scripts/verify_v15_public_eval.py` SHA-256 校验闭环。

### 14.3 v1.5 非目标

- 不修改冻结的 `TrajectoryIR v1.2.0` 或既有 `DecisionPointBenchmark` / `DecisionPointEvaluation` 哈希契约；
- 不引入非标业务日志自动猜测/LLM 映射器（被动日志保持标准 Messages / OTel JSONL）；
- 不在 `agenteval view` 内建立多用户远程鉴权/网络暴露服务（严格限定 `127.0.0.1` 回环且绝不向前端暴露 `.meta.json`）。

### 14.4 v1.5 成功标准

- [ ] **SC-20（多协议 Proxy 与 CI 回归稳定性）**：Anthropic `/v1/messages` 与 OpenAI `/v1/responses`（流式与非流式）均通过离线录制单测并产出合法 `EvalBundle`（密钥与 `token` 全量脱敏）；`tests/test_phase3_final_regressions.py` 按 `step_index == 1` 消除并发顺序假设并稳定通过。
- [ ] **SC-21（增强门禁、Composite Action 与 SQLite 基线/双盲 UI）**：`agenteval gate` 同口径执行绝对与回归门禁、按试次 `latency_ms` 执行 P95 延迟拦截并输出含 `ΔCPS` / 失败试次 `First Faulty Step` 的 `--pr-comment-out` GFM；`.github/actions/agenteval-gate/action.yml` 经离线 0/1/2 退出码、只读令牌跳过评论与幂等 marker 校验；SQLite 基线注册表校验 `task_set_sha256` + 消费字节 SHA-256 复核且零密钥存储；`agenteval view` 盲评模式停用通用扫描/详情接口、物理零读取其他文件并产出可被 `label-dp --import-blind filled.json --blind-meta <原私有文件>` 校验通过的输出。
- [ ] **SC-22（公开集三大家族跨模型多轮实证与全仓校验）**：`v15_public_corpus_manifest.json`（及 `.sha256`）通过 `scripts/verify_v15_public_eval.py` 独立重算校验，公开实证结果归档至 `docs/EVALUATION_REPORT.md` §12 与 `README.md`，全仓 `ruff`/`format`/Markdown/`pytest`/UI `vue-tsc` + `vite build` 全绿，新增/修改 `.py` ≤ 800 行、双 `SKILL.md` ≤ 200 行并镜像一致。

---

## 15. v2.0 & v2.1 增量提案（`ADDED`）：架构破立瘦身、性能优化与外部 Agent 复盘补丁闭环

> 按 `sdd-workflow` 增量变更规范记录；`v1.5` 收尾继续按 §14 独立推进。本节定义 **`v1.5` 之后的下一代两阶段演进路线**（**Phase 10 / `v2.0`**：彻底瘦身重构与四大性能优化；**Phase 11 / `v2.1`**：在干净底座上增量落地外部 Agent 复盘补丁闭环）。当前状态：`v2.0_v2.1_spec_approved_codex`（已历经 5 轮 Codex CLI `GPT-6.3 Astra` 独立复审闭环全部 P0/P1/P2，获 **`APPROVE`**，`scratch/codex_v20_spec_r5.md`）。

### 15.1 背景、实测痛点与用户决策

对 `v1.5` 代码库实测审计发现三类结构性问题：
1. **双轨定位撕裂与历史包袱过重**：全仓 `src/` 已膨胀至 **132 文件、45,034 行**，同时背负两套并行的评测体系——**A 轨（v1.0 主动沙箱 / `harness/` / `adapters/` / `replay/` / `tau2` 模拟环境 / 旧全轨迹 `judge` 与 `milestone_dag`）** 与 **B 轨（v1.2–v1.5 被动 `proxy` & `otel` 采集 / `mine` / `eval-dp` / `label-dp` / `gate` / SQLite `baseline` / MCP）**，造成“两套 Judge、两套校准命令（`calibrate` vs `label-dp`）、两套运行入口”的定位混乱。
2. **根目录 `cli_*.py` 堆积与工具函数重复**：包根目录堆了 **23 个 `cli_*.py`（10,814 行，占全仓 24%）**，大量业务逻辑为了规避 800 行上限被横向切进 CLI 层；`atomic_write`、`_sha256`、Bundle/格式加载与脱敏逻辑在多个模块重复实现。
3. **冷启动与运行性能瓶颈**：实测 `import agent_eval_workbench.cli` 耗时 **1,553 ms（墙钟 ~2.0s）**，其中 `cli -> cli_baseline -> analysis/__init__ -> replay_tool -> harness -> jsonschema` 一条隐藏导入链就吃掉 **1,128 ms（72%）**；此外 `server/app.py` 每次访问 `/` 重复全目录扫盘重建 HTML，大 Bundle 多次重复 `json.loads` 与递归脱敏，`eval-dp` 多实例续写与多 Judge 评审纯串行，全量 `pytest` 约 80s。

经 `/grill-me` 五轮决策确认，锁定以下两阶段路线：
- **Phase 10（`v2.0` 破立瘦身与性能重构）**：
  - 在打 `v1.5-full` 历史留存 Tag 后，先抽离保留路径依赖的共享函数（内嵌 JSON 脱敏、`field_of`、`arguments_match`、Cassette 元数据比较、被动导入器）并迁移 CI/Pages 工作流，再彻底移除 A 轨主动跑题引擎与冗余旧全轨迹评分器，预计净裁剪 **~1.5 万～1.7 万行（~37%）**；
  - 保留 B 轨全部核心资产，新增纯被动 `agenteval ingest` 取代 `agenteval run --ingest-*`，MCP 收敛为 **纯只读 8 工具**（移除 `run_counterfactual_replay` 与 `--allow-live`）；
  - 彻底整理包边界（同步更新 `AGENTS.md`）：新建 `cli/` 薄命令子包、`utils/` 共享原语与 `storage/`（含随包安装的 `anchor_runner_worker.py`）；同步 OTel GenAI `v0.1.0` 伴随元信息、负样本条件漏检抽查与小样本/跨模型标定告警；
  - 交付四项可量化性能优化（真实 CLI 入口冷启动 `< 300 ms`、`view` 缓存与单次解析/差分等价快速脱敏、`eval-dp --concurrency` 确定性并发、全量 `pytest < 25 s`）。
- **Phase 11（`v2.1` 外部 Agent 复盘补丁闭环）**：
  - 结合 MetaRSI-v1 裁决分离原则（Law 1–5），以 **MCP 受保护内核（升至 9 个纯只读工具，新增 `validate_retro_patch`）+ CLI 确定性子命令（`agenteval retro preview|validate|verify|apply`）** 借力宿主 Agent（Claude Code / Codex / Cursor），维持 **双内置 Skill 极简格局**（`agenteval-run` + `agenteval-analyst`，各 ≤ 200 行）；
  - 写表面严格限定为操作者显式白名单内的**单目标**外部 Agent 指令文件（`SKILL.md` / `CLAUDE.md` / `prompts/*.md|txt`）；由受保护 `agenteval retro verify` 基于配对 `--system-appendix` 运行产出密封晋升证据包，经 `agenteval retro apply` 在文件锁与 SQLite `patch_ledger` 持久日志保护下重算全部指标、核验同条件配对门禁（含 `ΔCPS`）与单调代次（Law 2 硬状态机）后原子落盘。

### 15.2 新增目标

- [ ] **G-26（`v2.0` 单主干产品瘦身与 OTel/标定/召回补强）**：在打 `v1.5-full` 里程碑 Tag 并抽离共享依赖/迁移 CI 后，移除全部 A 轨主动跑题引擎与冗余旧全轨迹评分器，确立单一清晰主干；保持既有磁盘工件 **100% 向后兼容**；同步补齐 OTel GenAI `v0.1.0` 伴随元信息双向兼容、`agenteval mine --audit-negatives <N>` 负样本条件漏检抽查（`negative_sample_miss_rate`），以及 `calibration_n < 60` 与跨模型标定复用显式统计前提告警。
- [ ] **G-27（`v2.0` 包边界重构与公共原语去重）**：消除根目录 23 个 `cli_*.py`，收拢为薄 `cli/` 子包、`utils/` 共享底层原语与 `storage/`（含 `anchor_runner_worker.py`），同步迁移调用方并更新 `AGENTS.md` 顶层包契约。
- [ ] **G-28（`v2.0` 四大可量化性能优化）**：落地真实 CLI 入口懒加载冷启动中位数 `< 300 ms`、`server/app.py` 实例化隔离缓存与单次解析/差分等价快速脱敏、`eval-dp --concurrency <1..16>` 受预算锁与条件变量保护的确定性并发、以及在盘点保留覆盖率前提下将全量 `pytest` 压至 `< 25 s`。
- [ ] **G-29（`v2.1` `eval-dp --system-appendix` 隔离干预评测与受保护配对验证）**：为 `eval-dp` 增加可选 `--system-appendix <file>`（按轮仅注入被测续写请求、隔离 Tier-2 模拟器且防窗口截断，无参路径逐字节零漂移），并由受保护 `agenteval retro verify` 产出绑定真实字节哈希与同条件配对门禁（含 `ΔCPS`）的密封 `PromotionEvidenceBundle`。
- [ ] **G-30（`v2.1` 单目标 `RetroPatch`、SQLite `patch_ledger` 事务与 Law 2/3/4/5 硬守卫）**：定义单目标 `RetroPatch` Schema 与确定性校验器（操作者精确路径白名单、单目标绝对上限与同文件腾挪反膨胀 $B_{\mathcal{H}}$、绑定受信 `AttributionResult` 拦截 L3/L4/$\kappa_k$、非空 `verified_citations` 与全量脱敏）；在 MCP 新增第 9 个只读工具 `validate_retro_patch`；在 SQLite `baseline_registry` 新增带单调代次与持久 pending journal 的 `patch_ledger`（实现 Law 2 硬状态机与崩溃恢复对账）；融合复盘纪律至 `agenteval-analyst/SKILL.md`（≤ 200 行）并完成 1 例公开失败族端到端前后对比实证。

### 15.3 非目标

- 不重新引入 GPU 权重训练（`Model-RSI`）、内置 Agent 推理循环或自研多框架运行时；
- 不破坏冻结的 `TrajectoryIR v1.2.0` 磁盘 Schema 与既有 `examples/` / `local_128` / `1.3.0` 标定工件兼容性；
- MCP 层绝不开放直接改写仓库源码、测试集、评测器或 `gate` 阈值的写权限（严守 Law 4）。

### 15.4 成功标准

- [ ] **SC-23（`v2.0` 瘦身、依赖迁移、标准对齐与数据兼容）**：删除 A 轨前已打 `v1.5-full` Tag；共享依赖先抽离、CI/Pages 工作流迁移至 B 轨；A 轨与冗余旧全轨迹评分器完整移除（`src/` 净减 ≥ 14,000 行），根目录无散落 `cli_*.py`，MCP 收敛为 **8 个纯只读工具**；`agenteval ingest` 与 OTel GenAI `v0.1.0` 伴随元信息双向映射通过测试；`mine --audit-negatives <N>` 诚实输出 `negative_sample_miss_rate`；`calibration_n < 60` 与跨模型复用标定触发显式告警；既有 `examples/ci_baseline.eval.json`、`decision_point_*`、`1.3.0` 合并与 SQLite 注册表 100% 无损兼容。
- [ ] **SC-24（`v2.0` 四项性能红线实测达标）**：5 次子进程重复测量真实已安装入口（`agent_eval_workbench.cli:main`，对齐 `pyproject.toml`）导入中位数 `< 300 ms` 且 `sys.modules` 不含 `fastapi`/`uvicorn`/`httpx`/`jsonschema`；`agenteval view` 同根重复请求命中缓存、同大小原子替换立即失效且盲评模式零扫描；`SecretRedactor` 快速路径（仅在含环境变量派生的完整字面量集为空时启用）与慢路径差分测试 100% 等价；`eval-dp --concurrency 4` 在乱序完成与多轮历史下产出与 `--concurrency 1` 逐字节一致的 JSON 与 `evaluation_sha256`，精确追踪在途预留（释放后 `reserved == 0` 零浮点残余），预算超限退出码 `1`；覆盖率盘点在 `T-045` 完成，全量 `pytest -q < 25 s`。
- [ ] **SC-25（`v2.1` 受信签发晋升闭环、持久事务与 Law 1–5 硬守卫）**：`eval-dp --system-appendix` 隔离模拟器、防截断、无旧规则残留且无参路径零漂移；`validate_retro_patch`（MCP 第 9 只读工具与 CLI）拒绝非精确白名单/受保护路径、重复或重叠锚点、临近上限无严格净缩减的伪合并、跨 trace 拼凑或 L3/L4/`knowledge` 越界补丁及含密钥内容；`agenteval retro verify` 在操作者锁定注册表锚定签发记录 `issued_evidence`（绑定现行 `policy_sha256`、逐轮续写用量/成本与严格全请求匹配 Cassette）；`retro apply` 持排他锁核验签发锚点、现行策略、独立重算门禁（含配对覆盖率不降、至少修复 1 例引用失败与续写口径 `ΔCPS`）及单调 `target_generation`，经 `fsync` 备份+临时文件+目标目录后原子提交并支持崩溃与末次提交对账；留存 1 份公开失败族端到端前后对比案例；双 `SKILL.md` ≤ 200 行且镜像一致。
- [ ] **SC-26（全仓护栏与分阶段独立审核门禁）**：`v2.0` 与 `v2.1` 规格分别经 Codex 独立复审 **`APPROVE`** 后方可解锁对应阶段编码；实施后全仓 `ruff check`、`ruff format --check`、`pytest -q`、`vue-tsc` + `vite build` 与 wheel 安装测试全绿，所有 `.py` 文件 ≤ 800 行，零密钥泄露。
