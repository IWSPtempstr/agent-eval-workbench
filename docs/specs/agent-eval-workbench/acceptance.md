# Acceptance Checklist & Verification Ledger: `agent-eval-workbench`

> 遵循 `sdd-workflow` 准则：**确定性代码验证（Deterministic Checks）**与**模型/裁判实证评估（Empirical Model & Judge Evaluations）**分开记录；任何未实际运行的检查严禁勾选为通过。

---

## 1. 需求与范围核查

- [x] 每个 `proposal.md` 目标（`G-1` ~ `G-8`）均在 `design.md` 中有明确模块/公式/Schema 设计，并在 `tasks.md`（`T-001` ~ `T-016`）中有独立验收项
- [x] 非目标（多租户 SaaS、通用编排框架替代、RLHF 训练器、污染同级项目目录）未被隐式引入
- [x] 待用户确认的开放问题与阶段审批点已在 `proposal.md` §7/§9 记录

## 2. 确定性实现质量门禁（随阶段推进逐项勾选）

- [x] Phase 0：`ruff check .` 与 `ruff format --check .` 静态检查通过
- [x] Phase 0：`pyproject.toml` 可编辑安装、`agenteval --version` 与 `pytest` 冒烟单测（含密钥脱敏与 `.gitignore` 护栏断言）通过
- [ ] Phase 1：`TrajectoryIR` JSON Schema 校验、OTel Span JSONL 无损往返与四大 Active 适配器（含跨进程 `stdio/HTTP`）单测通过
- [ ] Phase 1：可插拔 `AgentHarness` 控制面单测通过（`HarnessSpec` SHA-256、静态前缀 KV Cache 稳定性、工具大输出 `artifact://` 落盘回读、`clean_room` 跨 Trial 记忆防污染门控、五段式工具中间件与多维熔断器）
- [ ] Phase 1：双层沙箱 `Before/AfterToolCall` 钩子同种子混沌故障复现、`simulator_cost` 物理分账、全状态 `StepCheckpoint`（DB+Context+Memory+Artifacts）与 `agenteval replay --from-step k`（含 `--patch-memory` / `--override-context-policy`）反事实重放单测通过
- [ ] Phase 2：Milestone Subgoal DAG 换序兼容、`langchain-ai/agentevals` 四模式退化等价、进度部分分、效率分解耦与 `guardrail_violation` 一票归零单测通过
- [ ] Phase 2：三层混合裁决（Layer 1 `tau-bench` `get_data_hash` + 行级 Diff 拦截未写库假阳性、Layer 2 无步骤证据拒收）与 Rogan-Gladen 双样本 Bootstrap 95% CI 数学性质单测通过
- [ ] Phase 2：`tau-bench` `math.comb` 无偏 `pass@k` / `pass^k`、`infra_error` 剥离、`sample-agent-cost-bench` 口径校准后 `Cost-per-Success`、P50/P95 延迟与双模式帕累托前沿单测通过
- [ ] Phase 2：双阶段失败归因（`AgentRx` Guard-Checked 步级验证日志与自愈过滤 + `MAST` `1.1`~`3.3` 双向分类映射 + 根因 vs 终态症状分离 + `Who&When` 双子集指标计算）单测通过
- [ ] Phase 3：Vue 3 + TS `ui/` 构建通过，纯 Python 零 Node 依赖 `agenteval bundle` 单文件导出、反 AI Slop 样式门禁、7 大 CLI 子命令与 `pytest --agent-eval` 插件测试通过
- [ ] Phase 3：`.github/workflows/ci.yml` 本地全流程模拟与 `agenteval gate --markdown` 回归门禁验证通过

## 3. 真实网关与公开集实证评估（Phase 4 专项记录，与确定性单测严格分离）

- [ ] `sierra-research/tau2-bench`（`retail`, `airline`, `telecom`）2~3 个真实模型 $N=5$ 轮无缓存稳定性（`pass^k`）、校准后通过率与 `Cost-per-Success` 摊销成本实测完成（`model-compare`）
- [ ] 锁死同一真实模型执行 `baseline_sliding.yaml` vs `full_entity_compact.yaml` 的 `harness-ablation` 控制变量消融实测完成（量化 $\Delta\text{pass}\text{\textasciicircum}k$、$\Delta\text{Cost-per-Success}$、$\Delta\text{prefix\_cache\_hit\_rate}$ 与 $\Delta\text{MAST 1.4}$）
- [ ] 校准集上单一 Raw LLM Judge vs 三层 Hybrid Judge 精确率（Precision）、$\widehat{TPR}$、$\widehat{FPR}$ 与 Rogan-Gladen 去偏区间实测对比完成
- [ ] ICML `Who&When`（`ag2ai/Agents_Failure_Attribution`：`Algorithm-Generated` 126 条与 `Hand-Crafted` 58 条双子集）上 `Who` 主体准确率、`Step@1`、`Step@3`、`Step±1` 与 `AgentRx`/`MAST` 根因分类实测完成，并附 `tau2-bench` 失败轨迹单步反事实翻绿实证
- [ ] Playwright 无头浏览器加载 `docs/report.html` 零控制台错误并产出四大核心交互视图真实高清截图

## 4. 运行安全与密钥红线

- [x] `.env`、`runs/`、`data/cache/` 等已在首次 commit 前写入 `.gitignore`
- [ ] `GatewayLLMClient` 默认剥离 `reasoning_effort` 字段与指数退避重试路径已通过单测验证（Phase 1）
- [ ] 本地校准服务 `agenteval view` 严格绑定 `127.0.0.1` 已验证（Phase 3）
- [ ] 全仓源码、测试 fixture、`.eval.json`、HTML 报告及 Git 历史经自动化密钥扫描确认 **0 真实 API Key / Bearer Token 泄露**

## 5. 文档一致性与交接台账

- [x] `proposal.md`、`design.md`、`tasks.md`、`acceptance.md` 互相一致，无冲突定义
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
