# Acceptance Checklist & Verification Ledger: `agent-eval-workbench`

> 遵循 `sdd-workflow` 准则：**确定性代码验证（Deterministic Checks）**与**模型/裁判实证评估（Empirical Model & Judge Evaluations）**分开记录；任何未实际运行的检查严禁勾选为通过。

---

## 1. 需求与范围核查

- [x] 每个 `proposal.md` 目标（`G-1` ~ `G-8`）均在 `design.md` 中有明确模块/公式/Schema 设计，并在 `tasks.md`（`T-001` ~ `T-020`，含 `T-003B`、`T-003C`、`T-004B`）中有独立验收项
- [x] 非目标（多租户 SaaS、通用编排框架替代、RLHF 训练器、污染同级项目目录）未被隐式引入
- [x] 待用户确认的开放问题与阶段审批点已在 `proposal.md` §7/§9 记录

## 2. 确定性实现质量门禁（随阶段推进逐项勾选）

- [x] Phase 0：`ruff check .` 与 `ruff format --check .` 静态检查通过
- [x] Phase 0：`pyproject.toml` 可编辑安装、`agenteval --version` 与 `pytest` 冒烟单测（含密钥脱敏与 `.gitignore` 护栏断言）通过
- [x] Phase 0.5：初版 `TrajectoryIR v1.1.0` 解耦与阶段重拆分（Commit `ffda37e`）
- [x] Phase 0.6：Draft 2020-12 `TrajectoryIR v1.2.0` Schema 契约测试（覆盖全部 P0-01 反例、纯原始事实与派生结果解耦、OTel 官方属性映射）通过
- [x] Phase 1A：`TrajectoryIR v1.2.0`、派生结果 Schema（含三态裁决）、`EvalBundle`、`CassetteStore`、OTel 双向桥、`tests/test_security.py` 与 `T-004B`（`R-01`～`R-12` 及 `F-01`～`F-06` 修复及模块化拆分）通过本地验证并获 Codex CLI 独立复审批准（Commit `8c69785`，`171 passed`）
- [x] Phase 1B：`retail` 单域纵向切片（执行 → 记录 → 按 `reward_basis` 调度的三态评分 / `get_data_hash` + 行级深冻结 Diff）与 `Before/AfterToolCall` 同种子故障复现通过并获 Codex CLI 正式批准（`244 passed`，P0:0 / P1:0 / P2:0）
- [x] Phase 1C：`ContextManager`、`MemoryManager`（`clean_room` / `continual_ablation`）、五段式 `ToolRegistry`（并发幂等状态机 + `commit_unknown`）与 `HarnessRuntime`（并发预算预留/结算、完整 `StepCheckpoint`、`exact_replay` / `stateful_resume`）独立单测通过并获 Codex CLI 正式批准（Commit `9f73908`，`290 passed`）
- [x] Phase 2A：独立 `TrajectoryMatchEvaluator` 与修复三大反例后的 `MilestoneDAGEvaluator`、三层混合裁决（分离逐次判分与 RG 总体去偏 + 退化重采样保护）、`pass@k`/`pass^k` 分母覆盖率与双账单互斥 FinOps 单测通过并获 Codex CLI 正式批准（Commit `ae17183`，`364 passed`）
- [x] Phase 2B：Guard-Checked 失败归因（自愈/实质性过滤、`inconclusive`、`Who&When` 防泄露防火墙）与成对 `counterfactual_replay` 单测通过并获 Codex CLI 正式批准（Commit `1588da4`，`410 passed`）
- [x] Phase 3：全适配器（含 `openai_agents`、`stdio`、`HTTP /v1/agent/step`）、三域、Vue 3 单文件报告、7 大 CLI、`pytest --agent-eval`/`--agent-eval-live` 及 **CI 故意退化候选拦截（退出码 `1`）**测试通过并获 Codex CLI 正式批准（Commit `00f2f98`，`483 passed`）

## 3. 真实网关与公开集实证评估（Phase 4 专项记录，与确定性单测严格分离）

- [ ] `sierra-research/tau2-bench`（`retail`, `airline`, `telecom`）2~3 个真实模型 $N=5$ 轮无缓存稳定性（`pass^k`）、校准后通过率与 `Cost-per-Success` 摊销成本实测完成（`model-compare`）
- [ ] 锁死同一真实模型执行**单变量逐步叠加消融**（`baseline_sliding` → `+static_prefix` → `+entity_compaction` → `+artifact_offload` → `+L1_working_memory` → `+risk_gate` → `+idempotency_guard` → `full_harness`）
- [ ] 校准集上单一 Raw LLM Judge vs 三层 Hybrid Judge：Accuracy 配对 **McNemar** 检验、Precision **配对 Bootstrap $\Delta\text{Precision}$** 95% CI，以及 Recall / FPR / 预测正例数
- [ ] ICML `Who&When`（`ag2ai/Agents_Failure_Attribution`：`Algorithm-Generated` 126 条与 `Hand-Crafted` 58 条双子集）上 `Who` 主体准确率、`Step@1`、`Step@3`、`Step±1` 与 `AgentRx`/`MAST` 根因分类实测完成，并附 `tau2-bench` 失败轨迹成对 `counterfactual_replay`（Control vs Treatment，如实记录改善/无变化/恶化）实证
- [x] Playwright 无头浏览器加载 `docs/report.html` 零控制台错误并产出四大核心交互视图真实高清截图

## 4. 运行安全与密钥红线

- [x] `.env`、`runs/`、`data/cache/` 等已在首次 commit 前写入 `.gitignore`
- [x] `GatewayLLMClient` 默认剥离 `reasoning_effort` 字段与指数退避重试路径已通过单测验证（Phase 1B，`B-02`/`B-02a` 脱敏闭环）
- [x] 本地校准服务 `agenteval view` 严格绑定 `127.0.0.1` 已验证（Phase 3，Commit `00f2f98`）
- [x] 全仓源码、测试 fixture、`.eval.json`、HTML 报告及 Git 历史经自动化密钥扫描确认 **0 真实 API Key / Bearer Token 泄露**

## 5. 文档一致性与交接台账

- [x] `proposal.md`、`design.md`、`tasks.md`、`acceptance.md` 已完成 `P0-02`/`P0-03`/`P1-01`～`P1-06` 同步对齐（待 Codex CLI 独立复核）
- [x] 重要架构取舍（Milestone DAG vs 序列匹配、三层校准裁判、零 Node 依赖预编译单文件报告、`pass@k` vs `pass^k`）已在 `design.md` §8 记录
- [x] `tasks.md` 状态与实际代码及测试证据完全同步
- [x] 新会话仅阅读 `docs/specs/agent-eval-workbench/` 四份文件即可无损接续开发

---

## 6. 验证执行证据记录（Verification Run Log）

| 时间 (UTC+8) | 阶段 / 任务 | 执行命令 | 结果摘要 | 详细日志/产物位置 |
|---|---|---|---|---|
| 2026-12-18 22:20 | Phase 0 / `T-001` | `git init -b main` & Python/Node 版本核验 | 成功：Python 3.12.13, Node v22.20.0, npm 10.9.3, Git 2.56.0；`.gitignore` 已写入并经 `git check-ignore` 验证 | `/home/work/agent-eval-workbench/.gitignore` |
| 2026-12-18 22:26 | Phase 0 / `T-002` | SDD 四件套落盘检查 | 成功：`proposal.md`, `design.md`, `tasks.md`, `acceptance.md` 落盘 | `docs/specs/agent-eval-workbench/` |
| 2026-12-18 22:31 | Phase 0 / `T-003` | `pip install --no-build-isolation --no-deps -e .` & `ruff check` & `ruff format --check` & `pytest` & `agenteval --version` | 成功：`ruff` 0 告警，`pytest` 6 passed in 0.12s（`pytest11` 插件自动加载 + 全仓密钥扫描 0 泄露），`agenteval 0.1.0` 正常输出 | `pyproject.toml`, `tests/test_smoke.py` |
| 2026-12-18 22:34 | Phase 0 / `T-002` 规范深化 | 融合 7 大开源参考库完善 `proposal.md`, `design.md`, `tasks.md`, `acceptance.md`, `README.md` 并重跑 `pytest` | 成功：四份规范与 README 一致性及全仓零密钥扫描通过 | `docs/specs/agent-eval-workbench/`, `README.md` |
| 2026-12-18 22:48 | Phase 0 / `/grill-me` Harness 决策落盘 | 将双核 `AgentHarness` 控制面（Context/Memory/Tools/Runtime/`HarnessSpec`）回写全部 SDD 规范并重跑 `pytest` | 成功：规范上下游一致，全仓零密钥扫描通过 | `docs/specs/agent-eval-workbench/`, `README.md` |
| 2026-12-19 | Phase 0.5 / `T-003B` | `ruff check .` & `ruff format --check .` & `pytest -q` | 成功：`ruff` 0 告警、6 files formatted、`pytest` **14 passed in 1.02s**（含 Draft 2020-12 Schema 与能力门控反例测试、C-01/C-05/C-07 自动化一致性校验及全仓零密钥扫描） | `tests/test_schema_contract.py` |
| 2026-12-19 | Phase 0.6 / `T-003C` | `ruff check .` & `ruff format --check .` & `pytest -q` | 成功：`ruff` 0 告警、6 files formatted、`pytest` **18 passed in 1.19s**（验证 `TrajectoryIR v1.2.0` P0-01 全部 Schema 反例、P0-02 派生字段剥离、P0-03 OTel 官方属性名、`T-004` 结构化所有权及零密钥扫描） | `tests/test_schema_contract.py`, `pyproject.toml` |
| 2026-12-19 | Docs / `docs/ref/11 Agent评测.md` 吸收 | 增补 `design.md` §4.7 与 `README.md` 交叉引用 | 成功：补强六维元评测标准、基础集/专项集分离、四层清洗、三态 Mode A/B Judge、三大偏见治理、四层异常排查、`TTFT`/`TPOT`/`false_refusal_rate` 与 L1–L5 成熟度定位 | `design.md` §4.7, `README.md` |
| 2026-12-19 | Phase 1A / `T-004` | `ruff check .` & `ruff format --check .` & `pytest -q` & `pytest tests/test_trajectory_ir.py tests/test_security.py -q` | 成功：`ruff` 0 告警、15 files formatted、`pytest` **76 passed in 1.19s**、targeted **58 passed in 0.91s**（初版 Commit `09b94b3`，Codex 审核指出 `R-01`～`R-12`，转入 `T-004B` 修复） | `src/agent_eval_workbench/{schemas,otel,sandbox}/`, `tests/test_trajectory_ir.py`, `tests/test_security.py` |
| 2026-12-20 | Phase 1A / `T-004B` + 文档收口 | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、31 files formatted、`pytest` **97 passed**；全仓 21 个源文件 ≤400L、10 个测试文件 ≤450L；Codex 复审指出 `F-01`～`F-06` 及 3 项 P2 | `AGENTS.md`, `src/agent_eval_workbench/{schemas,otel,sandbox}/`, `tests/`, `docs/specs/agent-eval-workbench/` |
| 2026-12-20 | Phase 1A / `F-01`～`F-06` + P2 闭环 | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、32 files formatted、`pytest` **161 passed in 1.38s**；全仓 21 个源文件 ≤400L、11 个测试文件 ≤450L；闭环 `F-01`～`F-06` 及 P2-01～P2-03（待 Codex 最终定向复审） | `src/agent_eval_workbench/{schemas,otel,sandbox}/`, `tests/`, `docs/specs/agent-eval-workbench/` |
| 2026-12-20 | Phase 1A 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q`（Commit `8c69785`） | **批准通过**：`ruff` 0 告警、32 files formatted、`pytest` **171 passed in 1.33s**；`F-01`～`F-06` 与 `P2-01`～`P2-03` 全部闭环，解锁 Phase 1B（`T-005`） | `src/agent_eval_workbench/schemas/results.py`, `tests/test_result_schemas.py` |
| 2026-12-20 | Phase 1B / `T-005`（本地验证） | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、42 files formatted、`pytest` **187 passed in 1.80s**；初版 Commit `7136244`，Codex 审核指出 `B-01`～`B-13` | `src/agent_eval_workbench/{gateway,datasets,sandbox}/`, `tests/{test_gateway_and_faults,test_sandbox_core}.py` |
| 2026-12-21 | Phase 1B 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q` & `git diff --check` | **正式批准通过**：`ruff` 0 告警、49 files formatted、`pytest` **244 passed in 1.97s**；33 个源文件 ≤400L、16 个测试文件 ≤443L；`B-01`～`B-13` 及 `B-02a`/`B-05a`/`B-08a`/`B-11a`/`B-13a` 全部闭环（P0:0/P1:0/P2:0），解锁 Phase 1C（`T-006`～`T-009`） | `src/agent_eval_workbench/{gateway,datasets,sandbox}/`, `tests/test_phase1b*.py`, `tests/test_tau2_reward_regressions.py` |
| 2026-12-21 | Phase 1C / `T-006`～`T-009`（本地验证） | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、64 files formatted、`pytest` **279 passed in 1.83s**；初版 Commit `f7f4437`，Codex 复审指出 `P1-01`～`P1-05` 及 3 项 P2 | `configs/harnesses/`, `src/agent_eval_workbench/{harness,replay}/`, `tests/test_harness_*.py` |
| 2026-12-21 | Phase 1C 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q`（Commit `9f73908`） | **正式批准通过**：`ruff` 0 告警、65 files formatted、`pytest` **290 passed in 2.00s**；`P1-01`～`P1-06` 与 `P2-01a`～`P2-03` 全部闭环，解锁 Phase 2A（`T-010`～`T-012`） | `src/agent_eval_workbench/{harness,replay}/`, `tests/test_phase1c_regressions.py` |
| 2026-12-21 | Phase 2A / `T-010`～`T-012`（本地验证） | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、79 files formatted、`pytest` **333 passed in 2.41s**；初版 Commit `8b97ef2`，Codex 审核指出 `A-01`～`A-17` | `configs/pricing.v1.yaml`, `src/agent_eval_workbench/{evaluation,metrics,datasets/calibration_set}/`, `tests/test_{milestone_dag,judge_calibration,metrics_and_finops}.py` |
| 2026-12-21 | Phase 2A 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q`（Commit `ae17183`） | **正式批准通过**：`ruff` 0 告警、87 files formatted、`pytest` **364 passed in 2.32s**；`A-01`～`A-17` 与 `P1-01`/`P1-02` 全部闭环，解锁 Phase 2B（`T-013`～`T-014`） | `src/agent_eval_workbench/{evaluation,metrics,datasets/calibration_set}/`, `tests/test_*_regressions.py` |
| 2026-12-21 | Phase 2B / `T-013`～`T-014`（本地验证） | `ruff check .` & `ruff format --check .` & `pytest -q` & `wc -l` | 成功：`ruff` 0 告警、96 files formatted、`pytest` **383 passed in 2.43s**；初版提交 `a4733c6`/`9fc1f0c`，经 Codex 审核后完成 `D-01`～`D-17` 修复 | `src/agent_eval_workbench/{attribution,datasets/who_and_when,replay}/`, `tests/test_{attribution,counterfactual_replay}.py` |
| 2026-12-21 | Phase 2B 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q`（Commit `1588da4`） | **正式批准通过**：`ruff` 0 告警、99 files formatted、`pytest` **410 passed in 3.79s**；`D-01`～`D-17` 与 Hand-Crafted 184/184 官方 JSON 解析及 D-09 空映射反例全部闭环，解锁 Phase 3（`T-015`～`T-018`） | `src/agent_eval_workbench/{attribution,datasets/who_and_when,harness/runtime,replay}/`, `tests/test_attribution_regressions.py` |
| 2026-12-22 | Phase 3 最终审批（Codex CLI） | `ruff check .` & `ruff format --check .` & `pytest -q` & `vue-tsc`/`vite build`（Commit `00f2f98`） | **正式批准通过**：`ruff` 0 告警、139 files formatted、`pytest` **483 passed in 13.45s**；`P0-01`/`P0-02`/`P0-R1`/`P1-01`–`P1-09`/`P1-R1`–`P1-R4`/`P2-01`–`P2-05` 全部闭环，解锁 Phase 4（`T-019`～`T-020`） | `src/agent_eval_workbench/{adapters,bundle,cli*,server,pytest_plugin}/`, `.github/workflows/ci.yml`, `ui/`, `examples/` |
| 2026-12-22 | Phase 4 / `T-019`～`T-020` | 真实网关评测 + Playwright 截图 + 密钥扫描 + `ruff` + `pytest` | **全部完成**：Track A 180 次（4 框架，`pass^3=66.67%`，`smolagents` CPS 为 `builtin_harness_full` 的 2.06×）、Track B `Pi` 3/3 PASS（86.91% 缓存命中）、校准（Precision `60%→100%`，`p=0.007812`）、`Who&When`（184 规则弃权 + 40 LLM）、总花费 **\$0.17841**，5 张截图 0 错误，0 密钥泄露 | `configs/experiments/phase4_protocol.yaml`, `examples/benchmarks/`, `docs/report.html`, `docs/assets/`, `docs/EVALUATION_REPORT.md`, `README.md` |
| 2026-12-22 | v1.1 / `T-021`（`dfcffec`） | `ruff` + `pytest` + 真实网关 smoke | **完成**：`agenteval proxy`（683L）交付（passthrough / `--inject-key-env` / SSE / 已知累计开销预算熔断 / JSON 原子替换与可选 HTML `write_text`），**488 passed in 11.75s**，真实网关 smoke 零密钥泄露 | `src/agent_eval_workbench/server/{proxy,proxy_sse}.py`, `tests/test_proxy.py` |
| 2026-12-22 | v1.1 规范三轮审核（Codex CLI） | 只读源码/离线反例核验 | **APPROVE**：`R-01`～`R-13` 全部闭环（首审 BLOCK → 二审剩 1 P0 + 5 P1 → 三审 **`APPROVE`**），批准启动 `T-022`/`T-023` → `T-024` → `T-025` | `scratch/codex_v11_spec_review.md`, `scratch/codex_v11_spec_rereview.md`, `scratch/codex_v11_spec_r3.md` |
| 2026-12-22 | v1.1 实现三轮终审（Codex CLI） | `ruff` + `format` + `pytest` + 仓库外 wheel 安装 + 真实 `stdio` round-trip | **`APPROVE`**：`F-01`～`F-09` 全部闭环（首审 2 P0 + 7 P1 + 1 P2 → 二审剩 3 P1 → 三审 **`APPROVE`**）；`511 passed in 15.33s`、`ruff`/格式（161 files）/`git diff --check` 全过；P2 `F-10` 注明 `io_safety.py` 267L / `formats.py` 403L 符合 800L 通用护栏 | `scratch/codex_v11_code_review.md`, `scratch/codex_v11_code_r2.md`, `scratch/codex_v11_code_r3.md` |
| 2026-12-23 | v1.2 / 公开语料清单锚点冻结 | `sha256sum examples/benchmarks/v12_public_corpus_manifest.json` | 冻结公开语料清单 `examples/benchmarks/v12_public_corpus_manifest.json`（含 `examples/ci_baseline.eval.json`，SHA-256 `899187c0dfb3cabe0d2b28da80e65da3480a380f31442ccd8c5c2873ffeca01b`），固定清单 SHA-256 = `01b3d59ac18ddcfa389f1e62f7be3877fb0988e5d2e718dec31d456da9433e69` | `examples/benchmarks/v12_public_corpus_manifest.json`, `examples/benchmarks/v12_public_corpus_manifest.sha256` |
| 2026-12-23 | v1.2 规范独立审验（Codex CLI） | 只读对抗式规范审验（7 轮） | **`APPROVE`**：`R-01`～`R-13`、`R2-01`～`R2-08`、`R3-01`～`R3-03`、`R5-01` 全部闭环，零 P0/P1 阻断项，正式解锁 Phase 6（`T-026`～`T-030`） | `scratch/codex_v12_spec_r1.md`～`r7.md` |
| 2026-12-23 | v1.2 实现与公开实测终审（Codex CLI） | `ruff` + `format` + `pytest` + `verify_v12_public_eval.py` + `agenteval gate` + 反例探针（2 轮） | **`APPROVE`**：`F-01`～`F-07` 全部闭环，**601 passed in 41.18s**（v1.2 定向 102 passed），`verify_v12_public_eval.py` 通过（`eligible=9, excluded=0, coverage_rate=1.0`），实测总花费 **\$0.0201**（`overshoot=0.0`），零密钥泄露 | `scratch/codex_v12_code_r1.md`, `scratch/codex_v12_code_r2.md`, `examples/benchmarks/v12_dp_*.json` |

---

## 7. v1.1（Phase 5：`T-021`～`T-025`）增量验收清单

- [x] `T-021`：`agenteval proxy` 单测与真实网关 smoke 通过（Commit `dfcffec`，`488 passed`）
- [x] v1.1 规范增量（闭环 `R-01`～`R-13` 后）经 Codex CLI（`work2:1.1`）第三轮复审 **`APPROVE`**
- [x] `T-022`：7 只读工具 + 受控 `run_counterfactual_replay` 门面通过 `tests/test_analysis_tools.py`（含嵌套 JSON 深度脱敏、只读零写盘、全路径/符号链接/FIFO/敏感名拒绝、`source_format` 双格式分派、common-cohort 重算、严格引用、`ReplayPolicy` 共享预算池）
- [x] `T-023`：`skills/` 与 `_skills/` 恰含 2 份 `SKILL.md`、逐字节一致、各 ≤ 200 行、**既有 CLI 示例**解析验证与离线 cassette 实测退出码 `0` 通过且零密钥（`tests/test_skill_contract.py`）
- [x] `T-024`：真实 `agenteval mcp` 子进程 `stdio` round-trip 验证 8 工具 schema 无提权参数、2 prompts 原文一致、原始 `stdout` 纯 JSON-RPC 零杂音、`stderr` 脱敏、`--allow-live` 缺配置退出码 `2`（非未知命令）；`agenteval skills path|install` 默认两份、并发无覆盖/符号链接/退出码通过（`tests/test_mcp_server.py`, `tests/test_skills_cli.py`）
- [x] `T-025`：wheel 仓库外安装验证 `_skills/*/SKILL.md`、`AGENTS.md`/`README.md` 同步、新增/修改 `.py` 文件 ≤ 800 行、全量 `ruff`/`format`/`pytest` 全绿（`511 passed`）并经 Codex CLI（`work2:1.1`）终审 **`APPROVE`**

---

## 8. v1.2（Phase 6：`T-026`～`T-030`）增量验收清单

- [x] v1.2 规范增量（闭环 `R-01`～`R-13`、`R2-01`～`R2-08`、`R3-01`～`R3-03` 与 `R5-01` 后的 `proposal.md` §11、`design.md` §13、`tasks.md` Phase 6、`acceptance.md` §8）经 Codex CLI 独立复审 **`APPROVE`**
- [x] `T-026`：`TrajectoryIR v1.2.0` 保持 100% 冻结不变；1 个类型别名（`BehaviorFrame`）+ **8 个**决策点不可变模型、禁 `Import`/`ImportFrom` 的封闭白名单 `AnchorAstValidator` 与固定引导器 `AnchorSubprocessRunner`（预绑定 `re`/`json`/`math`、最小 `__builtins__`、禁网、进程组 `killpg`、1MiB/64KiB 硬原始上限内全量先脱敏再截断、超上限零原文回显、断链异常、返回 DoS 上限）全部通过 `tests/test_anchor_sandbox.py`
- [x] `T-027`：6 族预定义目录、硬预算 `MiningBudgetLedger`（最坏上界预留、缺定价/未知花费阻断、超额即 `BudgetOvershootError` 失败、并发/取消/cassette 零计费）、防同 inode/符号链接覆写及前后 `(st_dev, st_ino, mtime_ns, size, sha256)` 校验、`StepRecord.actor_type` 完整 5 枚举映射、`BehaviorMiner`（Catalog Match / Synthesis Loop + Reviewer 门控 / Reject / `--seed` 100% 离线复现）全部通过 `tests/test_decision_point_miner.py`
- [x] `T-028`：完整真值表双轴判分（含 `inconclusive_single_turn` 与 `avoided_violation_but_low_quality_count`）、极性安全 `DecisionPointCalibrationSummary`（完整透传 `calibration_status`/`ci_status`/`rejection_reason`/`valid_bootstrap_ratio`，覆盖全违例/零违例/缺类/缺目标总体/低 bootstrap ratio/`uncalibrated`）、`analysis/formats.py`、`agenteval mine`、`agenteval eval-dp` 与 `agenteval gate` 专用分支通过 `tests/test_decision_point_eval.py`
- [x] `T-029`：MCP 新增第 9 个只读工具 `get_decision_point_report`（零动态代码执行参数）通过真实 `stdio` round-trip；双内置 Skill 增量更新、各 ≤ 200 行且 `skills/` 与 `_skills/` 逐字节一致
- [x] `T-030`：落盘受审计 `v12_public_corpus_manifest.json` 及固定哈希文件 `v12_public_corpus_manifest.sha256`（同步记录于 §6 审计表，零未定义环境变量依赖），产出 `v12_dp_benchmark.json` / `v12_dp_eval_{deepseek,gpt6luna}.json` / `v12_dp_eval_summary.json`，由 `scripts/verify_v12_public_eval.py` 现场核验 `.sha256` 文件、manifest 及源 SHA-256、从源轨迹独立重算 `eligible_trace_ids` / `coverage_rate == 1.0` / `excluded_trace_count` 并对拍 benchmark 与 summary、验证 `overshoot_usd == 0.0` 且 `total_spend_usd <= 1.00`，通过 `tests/test_v12_public_eval_verifier.py` 6 类失败反例、实际运行 `agenteval gate` 与 `agenteval mcp` `stdio` 查询、密钥零泄露扫描及全仓 `ruff`/`format`/`pytest`（新增/修改 `.py` 文件 ≤ 800 行），并经 Codex CLI 终审 **`APPROVE`**
- [x] `T-031`：`.gitignore` 忽略 `data/exports/`；`scripts/export_local_sessions.py` 通过 `tests/test_export_local_sessions.py`（Claude Code + Codex 解析、支线/压缩/思考链剥离、先全量密钥+PII 脱敏再普通 `4,000`/报错 `8,000` 留头留尾裁剪、原文件只读零修改、端到端导入 `passive_messages` 合法 `EvalBundle`）

---

## 9. v1.3（Phase 7：`T-032`～`T-034`）增量验收清单

- [x] v1.3 规范增量（`proposal.md` §12、`design.md` §14、`tasks.md` Phase 7、`acceptance.md` §9）经 Codex CLI（`work:1.1`）第六轮独立复审 **`APPROVE`**
- [x] `T-032`：`calibrate_decision_point_violations()` 完成 `(evaluated_model, response_sha256)` 跨模型防串台校验、有序 `judge_models` 精确一致 fail-closed、`eval-dp` 默认拒绝无模型身份旧标签（`--allow-legacy-labels` 显式放行）、回退仅采信 `pass/fail`、纯工具调用 `canonical_json` 证据匹配及同模型旧字典/含 ID 列表/拒绝标量列表/无标签哈希稳定性测试
- [x] `T-033`：`agenteval label-dp` 通过 `bundle_id` 绑定、`1 <= cut_step_index < len(steps)` 历史切点抽取与唯一 `redact_response_projection`（含嵌套 JSON 密钥脱敏）、panel 整批原子预留屏障、HMAC 不可枚举 `sample_id` + 私有 `--blind-meta`（`_recover_blind_pair` 优先保留已完整提交的新 pair、失配时 `.prev` 回滚、`queue_sha256`/`manifest_sha256`/`commit_generation`）成对导出与防篡改回灌、按不可变四元组受控断点续标及 `label-dp -> eval-dp --calibration-labels -> gate` 端到端离线 `calibrated` 闭环测试
- [x] `T-034`：`agenteval-run/SKILL.md` 双端镜像 ≤ 200 行（131 行）且契约测试通过；全仓 `ruff`/`format`/`pytest` 全绿；本地 `local_128` 试跑（跨家族双盲预筛 `16/20`、`κ=0.600` + 人工终审 `4` 分歧题后 `ungradable_count=0`, `pass_count=7`, `fail_count=0`, `inconclusive_count=3`, `calibration_n=16`, `binary_kappa=0.871`, `precision=1.0`, `recall=0.9`, `rogan_gladen_violation_rate=0.0`, `valid_bootstrap_ratio=1.0`, `agenteval gate` PASS）产出 `calibrated` 且零密钥泄露

---

## 10. v1.4（Phase 8：`T-035`～`T-038`）增量验收清单

- [x] v1.4 规范增量（闭环 Round 1 `R-01`～`R-13`、Round 2 七项 P1 与 Round 3 两项残余 P1 后的 `proposal.md` §13、`design.md` §15、`tasks.md` Phase 8、`acceptance.md` §10）经 Codex CLI（`work:1.1`）第四轮独立复审 **`APPROVE`**（`scratch/codex_v14_spec_r4.md`）
- [ ] `T-035`：零漂移 Schema（含 `call_id` 唯一与 1-to-1 顺序配对、跨层轮数强校验、重算摘要非法工件拒收与固定旧工件 SHA-256 不变）、fail-closed 静态只读分类器（移除 `pytest` 例外、`git branch`/`status` 禁位置参数、`git`/`sed`/`find` 逐 token 封闭白名单、嵌套 `is_mutating=true` 递归拒绝）、fail-closed Global Pre-Mutation Horizon、Tier-1 历史命中（排除 `injected_fault` 与 `raw_output is None` 未知值、保留显式空串 `""`、结构化非 `None` `output: Any` 规范序列化与 `Read` 切片，含来源计数与费用验证）及在线 wire `max_tokens` 强绑定全部通过 `tests/test_decision_point_rollout.py`
- [ ] `T-036`：多轮反洗白 Judge（固定单轮离线 cassette Digest 不变、三级优先级：预算 fail-closed 退出码 `1` > 已有轮次违例证据 `fail` > 无证据结算后非法模拟器 JSON `ungradable/simulator_invalid_payload`、禁止引用 `tool_outputs` 作为违例证据）、Panel 级原子预留屏障及 `eval-dp --max-turns / --bundle / --simulator-model` 冻结签名（含 `--max-turns 1` 拒绝新参数、同名拒绝与缺 `max_tokens` 零派发）全绿
- [ ] `T-037`：`label-dp` 强制同视界 `effective_horizon` 混排与可比 `1..H` 轮历史抽取、全轨迹判空、全路径统一 `turns` 投影（剥离 `output_source`/`source_step_index`/`stop_reason`、跨来源统一可见调用字段 `{"call_id","tool_name","arguments","call_eq_tag"}` 并按题重编号 `c1`/`c2`/... 隐藏原 ID、零标签方向布尔字段）、结构化字段边界 `project_blind_context` + 题内临时 HMAC `call_eq_tag`（题内对称、跨导出不可关联）、非盲审 MCP `get_decision_point_report` `rollout_summary` 与双 `SKILL.md` 镜像（≤ 200 行）通过全套契约与闭环测试；全部修改/新增 `.py` ≤ 800 行
- [x] `T-038`：`local_128` 完成 `--max-turns 1` vs `--max-turns 3` 同集对照与双盲校准门禁（`3/10` 条样本推进至 2–3 轮，`6` 次 Tier-1 历史命中 + `7` 次 `Gemini Neon (XHigh)` Tier-2 模拟，`calibration_n=14`、`binary_kappa=0.8511`、`precision=1.0000`、`recall=0.8889`、`RG=0.0000 [0.0000, 0.0000]`，`agenteval gate` PASS），文档（`README.md`、`EVALUATION_REPORT.md` §11）仅记录脱敏聚合指标，全仓 `ruff`/Markdown/`pytest`（`651 passed`）/`verify_v12_public_eval.py` 与 CI 全绿
