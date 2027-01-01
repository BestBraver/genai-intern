# 变更说明（CHANGELOG）

按逐日迭代记录项目变更，格式参考 [Keep a Changelog](https://keepachangelog.com/)。
学习过程记录见 `WEEK1.md`，项目总览见 `README.md`。

## [Day 39 下半段] - 2027-01-01 — 21 题冷/热缓存链路对照与索引失效验证

### Added
- `scripts/evaluate_cache_live.py`：复用 Day 32 的 21 题集做冷/热双链路对照，输出延迟、API 调用、token、命中率、答案逐字一致与语义 hit 稳定率，并在临时索引副本上验证索引变更失效；`data/eval/cache_live_report.json` 记录完整结果。
- `tests/test_cache.py` 新增冷/热指标纯函数单测（收益量化与逐字/语义一致性分离）。

### Notes
- 固定 RAG：冷 1.007s / 37 API → 热 0.001s / 0 API，21/21 全命中、1007x 加速、答案逐字一致 1.000；冷刷 hit 0.524 与 Day 32 基线一致。
- Agent：冷 1.988s / 55 API → 热 1.653s / 46 API，节省 9 次 embed（16.4%）、1.20x 加速；9/21 题命中工具缓存，hit 稳定率 1.000，但逐字一致率 0.333（模型采样波动）；chat 调用数不变。
- 索引失效验证 `passed=true`；全量离线测试 **146 → 147/147 通过**。

## [Day 39 上半段] - 2027-01-01 — TTL + LRU 缓存层跑通

### Added
- `src/cache.py`：`TTLLRUCache`（TTL + LRU、可注入 clock、命中统计）、`cache_key()`、`index_fingerprint()`（stat 快路径 + 内容哈希）、`rag_cache_key()` / `tool_cache_key()`、`get_default_cache()` / `resolve_cache()`。
- `config.py`：新增 `CACHE_ENABLED=True`、`CACHE_MAX_SIZE=256`、`CACHE_TTL_SEC=300`，`parse_env()` 支持布尔解析、`validate()` 覆盖范围检查；`.env.example` 补齐空值模板。
- `tests/test_cache.py`：9 个离线单测，覆盖 TTL/LRU、key 维度、索引重建失效、拒答缓存、工具错误不缓存与 Agent trace 命中。

### Changed
- `src/rag.py`：`ask(..., cache=None)` 接入缓存，返回 `cache` 命中信息；自定义 store 与 `cache=False` 绕过。
- `src/tools.py`：`ToolRegistry` 支持 `cacheable` 工具与 `last_cache_status`，`knowledge_search` 标记可缓存，错误结果不缓存。
- `src/agent.py`：trace 条目新增 `cache_hit` / `cache`，`done` 与 `run()` 新增 `cache_hits`，`state_summary()` 新增缓存统计。
- `scripts/api_server.py`：`/health` 返回缓存统计，`/agent` 返回 `cache_hits`。

### Notes
- 全量测试 **137 → 146/146 通过**；真实链路两遍冒烟 5 题冷刷 6.18s → 热刷 0.00s、答案逐字一致；Day 32 的 21 题冷热对照留待 Day 39 下半段。

## [Day 38 下半段] - 2027-01-01 — 错误分类透传进 Agent trace

### Added
- `src/retry.py` 新增 `error_metadata(exc)`：统一提取 `error_class` / `attempts` / `status_code`，兼容普通异常与旧式 `[class]` 前缀文案。
- `tests/test_error_trace.py`：7 个离线故障注入单测，覆盖工具、Agent trace、SSE 与 HTTP API 的分类透传。

### Changed
- `src/tools.py`：`_error_result()` 与 `ToolRegistry.call()` 给所有工具错误附分类，`knowledge_search` 透传 `ApiError` 元数据，裸错误字典补默认 `fatal` / 1。
- `src/agent.py`：`_trace_entry()` 把失败分类提到 trace 顶层；LLM 失败事件与 `errors` 字段带分类与尝试次数；`max_steps` 截断摘要显示失败分类统计。
- `scripts/api_server.py`：`/agent` 返回 `errors`，SSE 兜底 `error` 事件带分类元数据。

### Notes
- 全量测试 **130 → 137/137 通过**；真实链路冒烟 `validate=live`、`Agent.run` 正常、工具除零错误分类为 `fatal / attempts=1`。

## [Day 38 上半段] - 2027-01-01 — 统一超时、错误分类与指数退避重试

### Added
- `src/retry.py`：`open_with_retry()` 统一请求层超时与重试；`ApiError` 携带 `error_class`（retryable / fatal / budget）、`attempts`、`status_code`；`classify_http_error()` 与 `backoff_delay()` 纯函数。
- `tests/test_retry.py`：11 个离线故障注入单测，注入 sleep 与 mock urlopen，不消耗真实密钥。

### Changed
- `src/llm.py`（`_post_chat` / `_iter_stream_deltas`）与 `src/embeddings.py`（`_api_embedding`）接入统一重试；观测事件新增 `attempts` 字段；流式仅在首包前重试连接建立。

### Notes
- 全量测试 **119 → 130/130 通过**；真实链路冒烟 `validate=live`、`chat → OK`、`embed dim=2048`。错误分类写入 Agent trace 留待 Day 38 下半段。

## [Day 37] - 2026-12-31 — 统一配置与环境边界：参数入口、启动自检与显式降级

### Added
- `config.py`：新增 8 个运行参数（`API_TIMEOUT_SEC` / `EMBED_TIMEOUT_SEC` / `MAX_RETRIES` / `RETRY_BASE_DELAY_SEC` / `LOG_LEVEL` / `AGENT_MAX_STEPS` / `AGENT_MAX_HISTORY_TURNS` / `AGENT_CONTEXT_TOKEN_BUDGET`），默认值与现有实现一致；新增纯函数 `parse_env()` 做非法值回退与告警。
- `config.validate(env, root)`：三态自检 `live` / `mock` / `degraded`，检查凭据、索引模式一致性、TOP_K 与切分参数、新增参数范围；`format_report()` 输出可读启动日志。
- `.env.example`：补齐新增字段空值模板。
- `tests/test_config_validation.py`：10 个离线单测，全部隔离真实 `.env` 与真实索引。

### Changed
- `scripts/api_server.py`：启动时打印 `config.format_report()`，无密钥 / 无索引时明确提示降级路径与重建命令。

### Notes
- 全量测试 **119/119 通过**；隔离目录模拟无 `.env` 确认输出 `mode=mock` 与构建提示，真实目录输出 `mode=live` 且索引模式一致。新增参数本日仅建入口，Day 38 接入请求层超时与重试。

## [Day 33] - 2026-12-24 — W6 周报与 GitHub 同步

### Added
- `COMMITS_W6.md`：整理 Day 29–32 共 46 个 commit（按天分组，附 SHA / message / UTC 时间与关键结果），以及推送核对快照。
- `WEEK1.md`：新增「第六周周报（2026-12-21 ~ 12-27）」，含做了什么 / 卡在哪 / 下周改什么 / 验收口径，并勾选 Day 33。

### Notes
- Day 29–32 已推送并核对：80/80 清单文件与远程 blob SHA 0 差异，远程 96 个 blob，无 `.env` / `index_api.json`。
- 全量测试维持 **109/109 通过**；Day 33 文档待下次 `python push_via_api.py` 同步。

## [Day 32] - 2026-12-24 — Agent vs 固定工作流 RAG：真实链路成本/质量对照

### Added
- `src/observability.py`：默认关闭的轻量请求观测钩子（`observe` / `set_listener`），记录真实外部请求的 kind、耗时与 usage，异常不影响主流程；在 `src/llm.py`（`_post_chat` / `_iter_stream_deltas`）与 `src/embeddings.py`（`_api_embedding`）埋点。
- `scripts/evaluate_cost_quality_live.py`、`data/eval/cost_quality_live_cases.json`：21 题同题双链路对照（kb_simple 7、kb_reasoning 3、negative 3、tool_only 6、chitchat 2），比较 `rag.ask()` 固定工作流与 `Agent.run()` 真实 LLM 决策的质量、拒答率、延迟、API 调用次数与 chat/embed token。
- `data/eval/cost_quality_live_report.json`、`data/eval/cost_quality_live_judge.json`：完整对照报告与失分题语义复核；含按组拆分、逐题对比、oracle 分流上界与示例关键词路由分析。
- `tests/test_cost_quality.py`：14 个离线单测，覆盖观测钩子、成本聚合、正负样本隔离、判官口径与路由计算。

### Notes
- 主口径（确定性判据）：固定 RAG `hit=0.524`、负样本拒答 `1.000`、非负样本误拒答 `0.556`、平均延迟 `1.08s`、chat `0.76` 次/题；Agent `hit=1.000`、负样本拒答 `1.000`、误拒答 `0.000`、平均延迟 `2.00s`（1.85x）、chat `2.05` 次/题（2.69x）。两者 `agent_only=10`、`fixed_only=0`。
- 语义复核改判 2 题（`kb_overlap`、`opinion_emb` 开头写「资料中没有直接解释」但实质答对），修正后固定 RAG `hit=0.619`；主口径不改以保证历史可比。
- chat token（usage 完整覆盖 21/21 题）：固定 RAG `8454 prompt + 1168 completion`，Agent `68817 prompt + 3268 completion`；prompt 放大 8.14x、completion 仅 2.8x，说明 Agent 主要成本来自每轮重复发送工具 schema 与历史上下文，而非生成长度。chat 与 embed token 分列，因计费单价不同。
- 示例路由把 6 道工具题交给 Agent、其余走固定 RAG：chat 调用从 43 降到 29（-32.6%），`hit=0.810`、平均延迟 `1.29s`；报告明确区分 oracle 上界与可落地关键词规则。
- 全量测试 **109/109 通过**。

## [Day 31] - 2026-12-24 — SSE 接入真实模型：逐 token 输出与工具轨迹实时推送

### Added
- `src/llm.py`：`chat_stream()` 与 `_accumulate_stream()`，OpenAI 兼容 `stream=True` 逐行解析，合并按 `index` 分片的 `delta.tool_calls`。
- `src/agent.py`：`run_stream()` 产出 `delta` / `tool_call` / `tool_result` / `done` / `error` 事件；`run()` 改为消费同一生成器的 `done` 事件；`max_steps` 截断摘要也作为 `delta` 推送。
- `scripts/evaluate_stream_live.py`、`data/eval/agent_stream_live_cases.json`、`data/eval/agent_stream_live_report.json`：5 场景真实流式评测，5/5 通过、0 次 mock 回退。
- `tests/test_stream_live.py`：7 个离线单测（分片合并、事件顺序、轨迹配对、终态一致、截断推送）。

### Changed
- `scripts/api_server.py`：`/agent/stream` 逐事件转发 `run_stream()`；`chunk_answer` 复用 `src.agent.chunk_text`；`/agent` 同步响应补充 `steps` / `fallbacks`。

### Notes
- 平均首事件 0.68s、首 token 1.75s、同步耗时 1.88s；旧伪流式首字延迟约等于总耗时。
- 硬约束为 delta 拼接与 `done.answer` 逐字一致、流式工具事件与 `done.trace` 配对；同步/流式逐字一致率仅作观察指标（真实模型 temperature=0 仍有措辞与工具次数波动）。全量测试 95/95 通过。

## [Day 30] - 2026-12-24 — 工具失败传播与 max_steps 截断（下半段）

### Added
- `scripts/evaluate_failure_live.py`、`data/eval/agent_failure_live_cases.json`：7 个真实 LLM 用例，覆盖自然报错、ToolRegistry 故障注入（永久/瞬时、calculator/knowledge_search）、`max_steps` 截断，含同构离线 mock 对照。
- `data/eval/agent_failure_live_report.json`：7/7 通过、0 次 mock 回退、平均 2.14 步；`ungrounded_answer` 与 `partial_side_effect` 单独记录为观察字段。
- `tests/test_failure_live.py`：5 个离线回归测试（故障次数语义、不补算、截断轨迹保留、防编造检出、记忆精确匹配）。

### Changed
- `src/agent.py`：新增 `Agent._truncation_answer()`，`max_steps` 截断时附带最近 5 次工具轨迹、错误与当前记忆状态，保留原有「达到最大步数」提示前缀。

### Notes
- 错误可见 ≠ 不越权补位：知识库工具失败时真实模型拒答且不编造 FAISS/Chroma；计算工具永久失败时虽报工具不可用，仍用内建算术口算 84。若业务要求可溯源，需按工具类型分别约束并回归。
- 仅首次失败时模型自动重试 calculator 并接回「算→记→读」依赖链。
- 全量测试 88/88 通过。

## [Day 30] - 2026-12-24 — 真实 LLM「算→记→读」数据依赖链（上半段）

### Added
- `scripts/evaluate_multistep_live.py`、`data/eval/agent_multistep_live_cases.json`：4 条真实 LLM 多步链评测（自由 key / 严格契约 / 泛化表达式 / 四级依赖），从 trace 独立校验 `equals` / `contains` / `result_equals` 三类依赖。
- `data/eval/agent_multistep_live_report.json`：4/4 通过、0 次 mock 回退、平均 3.25 步，含 mock 与真实模型的写入参数对照。
- `tests/test_multistep_live.py`：5 个离线回归测试，覆盖依赖校验、断链检测、字段缺失安全处理、严格契约与同义组。

### Notes
- 真实模型会语义化工具参数：裸提示下自选 key `calc_result`、value `'12*(3+4) = 84'`；明确 key/value 格式后严格契约 100% 遵守。评测据此区分严格契约与自由契约。
- `chain_four_hop` 第 4 步 `calculator` 参数 `84+16` 的 `84` 来自第 3 步 `recall` 返回值，四级依赖成立。
- 答案关键词支持同义组，修正「回读」vs「读回」造成的字符串假阴性。全量测试 83/83 通过。

## [Day 29] - 2026-12-24 — 真实 LLM 驱动 Agent 决策

### Added
- `config.py`：`API_INDEX_PATH` 与 `active_index_path()` 按 `LOCAL_EMBED_MODE` 选索引；`AGENT_KB_SCOPE` 注入知识库覆盖范围。
- `scripts/evaluate_agent_live.py`、`data/eval/agent_live_cases.json`：19 题真实 LLM Agent 决策评测（前 10 题与离线基线同题），输出检索决策、工具精确匹配、答案命中、FP/FN、mock 回退数与平均步数，支持 `--no-scope` 复现 A 组。
- `data/eval/agent_live_report.json`（B 组正式报告）、`agent_live_noscope_report.json` / `agent_live_noscope_judge.json`（A 组与判官复核）。
- `tests/test_agent_live_prep.py`：6 个离线回归测试，覆盖按模式选索引、工具层证据门、kb_scope 开关、fallback 计数。

### Changed
- `src/tools.py`：`knowledge_search()` 读 `config.active_index_path()` 并复用 `evidence_gate()`，无证据返回空列表。
- `src/rag.py`：`build_index()` 默认写当前模式对应索引；`ask()` 默认读当前模式对应索引。
- `scripts/build_index.py`：打印实际模式与索引路径。
- `src/agent.py`：system prompt 优先原生 function calling 并明确检索/拒答边界；新增 `kb_scope` 与 `fallbacks` / `steps` 返回字段。
- `README.md`、`WEEK1.md`：补 W6 清单、Day 29 A/B 对照表与面试话术。

### Notes
- 修复静默错配：api 模式下 2048 维 query 曾搜 256 维 bigram 索引，仅产生 `RuntimeWarning` 不报错。
- 19 题 A/B 对照：无范围说明 0.947/0.947/1.000（FP=0、FN=1）；注入知识库范围后 1.000/1.000/1.000（FP=0、FN=0、mock 回退 0、平均 0.89 步、约 41 秒）。
- 离线关键词规则与真实 LLM 的误差结构互换：规则 FP=1/FN=0，真实 LLM 无范围时 FP=0/FN=1；全量测试 78/78 通过。

## [Day 26] - 2026-12-15 — 真实 LLM 评测（DeepSeek + 智谱 embedding-3）

### Added
- `scripts/evaluate_live.py`：同评测集三组对照（bigram+mock / api向量+mock / api向量+真实生成），报告独立落盘不覆盖历史基线。
- `data/eval/questions_v3_api_mock_report.json`、`data/eval/questions_v3_live_report.json`：K=4 下的隔离组与完整链路报告。
- `data/eval/questions_v3_live_judge.json`：LLM-as-judge 对失分题的复核记录。

### Changed
- `tests/test_eval_layered.py`、`tests/test_evidence_gate.py`、`tests/test_index_consistency.py`：用 `patch.multiple` 固定 `API_KEY` / `EMBED_KEY` / `EMBED_MODEL` / `LOCAL_EMBED_MODE` / `TOP_K=3`，消除本地 `.env` 对测试的污染。
- `evaluate_live.py` 显式设 `TOP_K=4`；仓库默认与零依赖基线保持 `TOP_K=3` 不变。
- `README.md`、`WEEK1.md`：补 Day26 三组对照表、TOP_K 重扫、失分题诊断与面试话术。

### Notes
- 完整链路 56 题全部真实调用、0 次 mock 回退：recall 1.000 / answer_hit 1.000 / rejection 1.000（K=4）。
- K=3 时两道失分题：含 FAISS 片段排真实向量第 4 被截断（真失败）；"不会受"vs"不受"被关键词字符串匹配判 0（假阴性，LLM 判官确认语义一致，不改历史口径）。
- 测试隔离修复前：6 失败、304 秒、真联网；修复后：72/72、6.1 秒。

## [Day 25] - 2026-12-15 — 负样本拒答（证据门）

### Added
- `config.EVIDENCE_GATE_THRESHOLD=0.10`：query 内容词覆盖率阈值，实测零误杀帕累托点。
- `src/rag.py` 的 `evidence_coverage()` / `evidence_gate()`：零依赖证据门，覆盖率不足时清空 contexts。
- `src/llm.py` 的 `REFUSAL_ANSWER`：空 contexts 时 mock 与真实 API 统一短路拒答。
- `tests/test_evidence_gate.py`：13 个测试（覆盖率判据、阈值行为、拒答短路、端到端非回归）。

### Changed
- `ask()` 在检索后接证据门；生成层不再拿空资料硬答。
- v3 指标：rejection 0 → 0.556（5/9），positive recall 0.894 / hit 0.809 不变，legacy hit 0.679 → 0.768。

### Notes
- 扫阈值 0→0.5 全曲线：0.10 零误杀拒对 5/9；0.425 虽全拒对但误杀 14/47 正样本，刻意不选。
- 4 个漏拒负样本（Embedding 模型 / 评测集条数 / 月调用费用 / token 单价）词面与库重合但无答案，是 hash embedding 能力边界，如实记录，待真实向量方案改善。

## [Day 24 补丁] - 2026-12-14 — 索引模式一致性校验

### Added
- `VectorStore.save()` 写入 `embed_mode` 元数据；`check_embed_mode()` 提供 ok/mismatch/unknown 三态判定。
- `tests/test_index_consistency.py`：8 个测试覆盖元数据写入、三态判定、load 告警/静默、真实索引向量指纹。

### Changed
- `VectorStore.load()` 在索引模式与 config 不符时发 `RuntimeWarning`，提示重建索引；旧索引无元数据判 unknown 不告警，向后兼容。
- 重建 `data/index.json`（bigram），修复落盘索引仍是 char 的错配；评测报告恢复到 0.75/0.894，向量指纹相似度 1.0。

### Fixed
- 修复"config 默认改 bigram 但落盘索引仍是 char"导致检索结果不可信、评测数字与文档对不上的问题。

## [Day 24] - 2026-12-14 — 零依赖检索优化 char → bigram

> 主题：Day23 量化出同义改写 recall 仅 0.2，用零依赖的 bigram + 同义词归一把它提到 0.8，保持 TOP_K=3 不变。

### 变更
- `config.py`：默认 `LOCAL_EMBED_MODE` 从 `char` 改为 `bigram`，三种模式均保留；注释说明切回 char 可复现 W2 历史基线。
- `data/index.json`：用 bigram 模式重建索引（10 chunk）。
- `tests/test_eval_layered.py`：新增 4 个测试——char/bigram 分模式基线、同义改写提升、默认模式、同义词归一；用 `unittest.mock.patch` 在内存建索引，避免模式错配。

### 结果（v3，56 题）
- 正样本 recall：0.83（char）→ **0.894**（bigram）
- 同义改写 recall：0.2（char）→ **0.8**（bigram）
- v2 基线（33 题）：0.788/0.697（char）→ 0.848/0.788（bigram）
- 分层：comparison / trap / reasoning 1.0、detail 0.85、definition 0.833、synonym 0.8
- 本地全量 50/50 通过（从 46 增至 50）。

### 设计取舍
- 对比 char/bigram × TOP_K 3/5/8 四种组合，bigram + TOP_K=3 最优：无需扩大召回窗口（不增加 token 成本）即可达到最优 recall。
- 向后兼容：切回 `LOCAL_EMBED_MODE=char` 重建索引即可复现 W2 的 0.788/0.697。
- 测试踩坑：文档向量化与查询向量化必须用同一模式，否则 char 基线错乱为 0.606；已用 `run_with_mode()` 统一 patch 修复。
- 生成层 hit 仍受 mock 局限（只拼 contexts 前 2 段），负样本 rejection 仍为 0，留待 Day 25。

## [Day 23] - 2026-12-14 — RAG 评测集扩容 + 分层指标

> 主题：把 RAG 两层评测做扎实——评测集从 33 题扩到 56 题，指标按正负样本分层，暴露并量化检索层弱点。

### 新增
- `data/eval/questions_v3.json`：56 题（v2 为 33），9 负样本 / 7 陷阱题 / 5 同义改写 / 7 推理题，每题带 `type` 与 `difficulty`。所有答案关键词均先在 10 个真实 chunk 里核对存在。
- `data/eval/questions_v3_report.json`：v3 分层评测结果，独立于旧的 `eval_report.json`。
- `tests/test_eval_layered.py`：10 个测试，覆盖正负样本隔离、数据完整性、legacy 口径不变、报告文件有效。

### 变更
- `src/evaluate.py`：保留 legacy 全样本 recall/hit（W2 基线 0.788 / 0.697 可复现）；新增 `positive_recall@k`、`positive_answer_hit`、`rejection`，以及 `by_type` / `by_difficulty` 分层聚合。负样本 recall 不再拉低正样本指标。
- `scripts/evaluate.py`：打印分层指标；指定评测集时报告写入 `data/eval/<名字>_report.json`，不覆盖历史文件。

### 结果
- [legacy 全样本] recall@3 = 0.696，answer_hit = 0.607（含 9 个负样本，负样本 recall 恒 0）
- [正样本 47] recall@3 = 0.83，answer_hit = 0.723
- [负样本 9] rejection = 0.0（mock 回答不会拒答，真实 API 下应能拒答；Day 25 处理）
- 分层：detail 0.9 / comparison 1.0 / trap 1.0 / reasoning 1.0/ definition 0.667 / synonym **0.2**
- 本地全量 46/46 测试通过（从 36 增至 46）。

### 已知问题
- 同义改写 recall 仅 0.2：本地哈希 embedding 不理解同义词（overlap/重叠、嵌入/Embedding、切块/chunk），是哈希 embedding 的固有弱点，Day 24 做检索优化。
- 负样本 rejection = 0：mock 模式直接拼接 contexts 前 2 段，不会拒答，Day 25 加检索层阈值。
- 远程 SSH 12-14 连接超时，远程同步待网络恢复补做，不阻塞本地进度。

## [Day 22] - 2026-12-09 — 多步评测扩展 + W4 周报

> 主题：把 Day 19 的多步演示沉淀成独立评测集，用五类指标量化工具链，而不是只看 final 答案。

### 新增

- `data/eval/agent_multistep_cases.json`：3 个场景——正常数据依赖链、失败传播、步数上限；用声明式占位符描述「下一步参数来自哪一步结果」，不把 lambda 写进 JSON。
- `src/evaluate_multistep.py`：解析器 + 评测核心。`resolve()` 支持 `from_result` / `template`；`evaluate_case()` 从真实 trace 独立校验数据依赖、记忆、错误可见性与步数上限。
- `scripts/evaluate_multistep.py`：命令行入口，结果写入 `data/eval/multistep_decision.json`。
- `tests/test_multistep_eval.py`：6 个测试，覆盖占位符解析、用例标签、三个场景指标与汇总。

### 设计要点

1. **不污染单步评测**：Day 15 的 `agent_cases.json` 只评「该不该检索」；多步链单独成集，指标单独定义。
2. **不信任脚本声明**：数据依赖从真实 `trace` 取参数与前序结果逐字段比对，测的是执行轨迹而不是 callable 的存在。
3. **指标拆开看**：工具顺序、数据依赖、短期记忆、错误可见性、步数上限、答案关键词分别统计，避免一次「碰巧蒙对」掩盖链路错误。

### 验证

- `python scripts/evaluate_multistep.py`：3/3 场景 OK；工具顺序、数据依赖、记忆、错误可见性、步数上限、答案关键词各适用项准确率均为 1.0。
- `python -m unittest discover -s tests`：36/36 通过（从 30 个增至 36 个）。

### 文档

- `WEEK1.md`：Day 22 清单勾选 + 记录；新增第四周周报。
- `README.md`：新增「多步评测」段落、里程碑勾选 Day 22，下一步改为 Day 23。

## [Day 21] - 2026-12-08 — 本地容器部署实测

> 主题：本地 Docker 镜像跑通，真实容器内验证健康检查、普通接口与 SSE 流式接口。

### 验证

- 启动容器：`docker run --rm -d --name genai-api -p 8000:8000 genai-intern-api:day20`，`docker ps` 显示 `(healthy)`，HEALTHCHECK 生效。
- `/health` → `{"status":"ok","agent":true,"stream":true}`。
- `/agent` → `{"answer":"计算结果是 84。","trace":[...calculator...],"history_turns":1}`。
- `/agent/stream` → 3 个 `delta` 事件拼接为「计算结果是 84。」，`done` 事件带 `trace` 与 `history_turns: 2`；轮数递增证明容器内共享 Agent 实例，状态跨请求保留。

### 排错

- PowerShell 5.1 下 `curl.exe -d '{"question":"..."}'` 吞双引号 → 改用 `$json` 变量 + `[System.IO.File]::WriteAllText(..., [System.Text.UTF8Encoding]::new($false))` 写无 BOM 的 `req.json`。
- PowerShell 5.1 把 `--data-binary @req.json` 的 `@` 当展开运算符 → 必须写成 `--data-binary "@req.json"`。
- `Get-Content` 默认 ANSI/GBK 读 UTF-8 会乱码 → 用 `Get-Content -Raw -Encoding UTF8 req.json`。
- 以上安全写法已写入 `README.md` 容器化段落。

### 限制

- 远程服务器部署仍未做：`whj28` 不在 `docker` 组（`permission denied` 且无免密 sudo），需管理员加组并重新登录。

## [Day 20] - 2026-12-08 — 容器化

> 主题：把 Agent HTTP 服务打包成 Docker 镜像，用显式 COPY 和 .dockerignore 守住密钥边界。

### 新增

- `Dockerfile`：`python:3.12-slim` 基础镜像、非 root 用户（`useradd -u 10001`）、`PYTHONUNBUFFERED=1`、HEALTHCHECK（容器内请求 `/health`）、`EXPOSE 8000`。
- `.dockerignore`：排除 `.env` / `.env.*`（保留 `.env.example`）、`__pycache__/`、`_push/`、`tests/`、`comparison/`、`cv-portfolio/`、`data/eval/` 等。

### 设计要点

1. **显式 COPY 四个路径**而非 `COPY .`：只拷 `config.py`、`src/`、`scripts/api_server.py`、`data/index.json` + `data/raw/`。密钥与作品集天然进不了镜像，即使 `.dockerignore` 写漏也安全（纵深防御）。
2. **CMD 不写 `--mock`**：容器无 `API_KEY` 时 Agent 自动回退规则 mock；`-e API_KEY=...` 注入后自动走真实模型。一个镜像覆盖两种场景。
3. **`--host 0.0.0.0` 必需**：服务默认 `127.0.0.1` 只监听容器 loopback，`docker run -p` 后宿主机仍访问不到。
4. `.env` 双保险：构建上下文用 `.dockerignore` 挡，镜像内容用显式 COPY 挡。

### 验证与限制

- 静态检查 8/8：基础镜像、非 root、无 `COPY .`、`0.0.0.0`、HEALTHCHECK、`PYTHONUNBUFFERED`、排除 `.env`、排除 `_push`。
- 本地 Windows 安装 Docker Desktop 并配置国内镜像源后，`docker pull python:3.12-slim` 成功；`docker build -t genai-intern-api:day20 .` 输出 13/13 FINISHED，生成镜像 `docker.io/library/genai-intern-api:day20`（2026-12-08）。中途 `auth.docker.io` IPv6 连接被重置，配置镜像源并预拉基础镜像后解决。
- 按 Dockerfile 的 COPY 清单在远程建模拟目录（14 个文件，确认无 `.env` / 权重），起服务实测三接口：`/health` → `{"status":"ok","agent":true,"stream":true}`；`/agent` 算出 84；`/agent/stream` 返回 delta 事件。
- 远程服务器仍因 `whj28` 不在 `docker` 组无法构建（socket 属 `docker` 组，`docker build` 报 `permission denied` 且 `sudo` 无免密）；若要远程部署，需管理员执行 `sudo usermod -aG docker whj28` 并重新登录。Day 21 可在本地镜像上做 `docker run` + curl 验收。

### 文档

- `WEEK1.md`：Day 20 清单勾选 + 完整记录（含构建受阻的如实说明）。
- `README.md`：新增「容器化」段落与构建/运行命令；里程碑勾选 Day 20；下一步改为 Day 21。
- `push_via_api.py`：清单加入 `Dockerfile`、`.dockerignore`，共 35 个文件。

## [Day 19] - 2026-12-08 — 多步工具调用

> 主题：让 Agent 连续调用 ≥2 个工具，前一步结果回填后作为后一步参数，并覆盖多步链路的失败点。

### 新增

- `src/agent.py`
  - `_tool_results(messages)`：按回填顺序提取所有工具结果。兼容两种格式——原生 function calling 的 `role=tool` 消息，以及 JSON 文本协议的「工具 X 的结果：{...}。请基于结果回答...」user 消息。
  - `MultiStepMockLLM`：脚本驱动的多步 mock。每项为 `{"call": 工具名, "args": dict 或 callable(results)}` 或 `{"final": 字符串或 callable(results)}`。步数由已回填结果数决定，无需内部计数器。
- `scripts/agent_multistep.py`：三场景演示脚本。
  - `--scenario chain`：正常数据依赖链，3 次工具调用；
  - `--scenario error`：第 2 步故意漏传参数，观察 error 向后传播；
  - `--scenario limit`：`max_steps=2` 截断，防止工具互相调用死循环。

### 变更

- `src/tools.py`：`ToolRegistry.call()` 的参数错误提示由异常原文（会暴露 lambda 内部名）改为结构化提示 `参数不匹配：期望 ['key', 'value']，收到 ['wrong_key']`。
- `README.md`：新增「多步工具调用（W4 Day 19）」段落；里程碑勾选 Day 19；下一步更新为 W4 剩余安排。
- `WEEK1.md`：Day 19 清单全部勾选，追加 Day 19 记录（诊断、实现、失败点、验证）。
- `push_via_api.py`：推送清单由 31 扩到 33 个文件，相关 commit message 更新为 Day 19。

### 修复

- `src/agent.py`：`Agent.run()` 原生 function calling 分支，一次响应返回多个 `tool_calls` 时，旧代码对每个 call 都追加一次 assistant 消息，导致同一条消息重复进历史。改为 assistant 消息只追加一次、后面紧跟全部 tool 结果，符合 OpenAI 协议。

### 数据依赖链（核心行为）

| 步骤 | 工具 | 参数来源 | 结果 |
| --- | --- | --- | --- |
| 1 | `calculator` | 写死 `12*(3+4)` | `{"result": 84}` |
| 2 | `remember` | `value = str(r[0]["result"])` | 存入 `last_result = "84"` |
| 3 | `recall` | `key = r[1]["key"]` | 读回 `"84"` |
| final | — | 汇总 `r[0]` / `r[2]` | 计算结果 84 已存入 last_result，回读确认 84 |

每一步参数都来自上一步真实结果，不是写死的常量。

### 验证

- 本地：`python -m unittest discover -s tests` → **30/30 通过**（新增 5 个测试）。
- 远程 `whj28@10.152.147.1`：同步后 **30/30 通过**，`agent_multistep.py --scenario chain` 输出与本地一致。
- 新增测试：

| 测试 | 验证内容 |
| --- | --- |
| `test_multi_step_chain_order` | 工具顺序 calculator → remember → recall |
| `test_multi_step_data_dependency` | 第 2 步 value 来自第 1 步结果 |
| `test_multi_step_stops_at_max_steps` | max_steps=2 时停止，不无限调用 |
| `test_tool_error_propagates_to_next_step` | 工具 error 被下一步观察到 |
| `test_native_multiple_tool_calls_no_duplicate_assistant_message` | assistant 消息不重复进历史 |

### 待同步

- GitHub 尚未推送。本次需更新 7 个文件（含本文档）：
  `WEEK1.md`、`README.md`、`CHANGELOG.md`、`src/agent.py`、`src/tools.py`、`scripts/agent_multistep.py`（新增）、`tests/test_agent.py`。
- 推送方式：本地执行 `python push_via_api.py`，交互式输入 PAT；脚本会自动跳过内容未变的文件。

### 设计说明（面试可讲）

1. **先定位再动手**：Agent 循环本来就是 `for step in range(1, max_steps + 1)`，天然支持多步；演示不出来是 mock 看到工具结果就给 final。改错地方会白做一天。
2. **数据依赖 vs 硬编码**：`args` 支持 callable 是关键——第 2 步的 value 从第 1 步结果里取，而不是写死 `"84"`。这才是 tool-use agent 与固定工作流的本质区别。
3. **失败要可见**：工具返回 error 时不当异常吞掉，而是作为结果回填给下一步，让模型有机会降级回答。这是可观测性与鲁棒性的基础。
4. **步数上限是必需保护**：工具之间可能互相调用，没有 `max_steps` 就会死循环并持续消耗 token。
