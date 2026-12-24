# Day29–Day32 Commit 记录（W6 主线）

> 仓库：https://github.com/BestBraver/genai-intern
> 核对方式：GitHub 公开 API（2026-12-24 19:10 UTC+8）
> 时间标注：**UTC**（北京时间 = UTC + 8）
> 范围：Day 29 真实 LLM 决策 → Day 30 多步与失败传播 → Day 31 真流式 SSE → Day 32 成本/质量对照，共 **46 个 commit**
> 说明：`push_via_api.py` 按文件逐个提交，每条 commit 对应一个文件；commit message 即该文件本次变更摘要。另有 2 条历史文件同步提交（`5a1f037` Day22、`0102d95` Day26）。

## 总览

| 分组 | commit 数 | 日期（UTC） | 主题 | 核心结果 |
| --- | ---: | --- | --- | --- |
| Day 29 | 14 | 12-24 03:23–03:24 | 真实 LLM Agent 决策 + 索引修复 | B 组 19 题检索/工具/答案全 1.000，0 回退；A 组无范围说明 0.947，FN 1 |
| Day 30 | 12 | 12-24 03:57–03:58 | 多步数据依赖链 + 失败传播/截断 | 算→记→读 4/4；失败与截断 7/7，0 回退 |
| Day 31 | 10 | 12-24 10:40–10:41 | 真实模型 SSE 逐 token 流式 | 5/5 通过，首事件 0.68s、首 token 1.75s |
| Day 32 | 10 | 12-24 10:55–10:56 | Agent vs 固定工作流 RAG 成本/质量 | 21 题 hit 0.524→1.000，lat 1.08→2.00s，prompt token 8.14x |

---

## Day 29 — 真实 LLM 驱动 Agent 决策

**日期**：2026-12-24 03:23:59–03:24:56 UTC（北京 11:23–11:24）

**做了什么**：修复 `.env` 切到 `api` 模式后 `knowledge_search` 仍读 bigram 索引的静默错配，统一按 `active_index_path()` 选索引并把 W5 证据门下沉到工具层；在 system prompt 注入知识库覆盖范围 `AGENT_KB_SCOPE`，改原生 function calling 优先并加 fallback 计数；19 题真实决策 A/B 对照。

| # | SHA | Commit message | 时间（UTC） |
| ---: | --- | --- | --- |
| 1 | [`d8ce7b3`](https://github.com/BestBraver/genai-intern/commit/d8ce7b3) | Day 29: add W6 checklist and real LLM Agent decision experiment record | 03:23:59 |
| 2 | [`ae805e5`](https://github.com/BestBraver/genai-intern/commit/ae805e5) | Day 29: document real LLM driven Agent decision evaluation | 03:24:02 |
| 3 | [`145c90f`](https://github.com/BestBraver/genai-intern/commit/145c90f) | Day 29: add real LLM Agent decision changelog entry | 03:24:04 |
| 4 | [`47b4a84`](https://github.com/BestBraver/genai-intern/commit/47b4a84) | Day 29: add active_index_path and AGENT_KB_SCOPE for real LLM Agent | 03:24:07 |
| 5 | [`6be730d`](https://github.com/BestBraver/genai-intern/commit/6be730d) | Day 29: add kb_scope injection, real LLM prompt and fallback counter | 03:24:12 |
| 6 | [`6d6dffc`](https://github.com/BestBraver/genai-intern/commit/6d6dffc) | Day 29: select index by embed mode and apply evidence gate in knowledge_search | 03:24:15 |
| 7 | [`c224461`](https://github.com/BestBraver/genai-intern/commit/c224461) | Day 29: use mode-specific index path in build_index and ask | 03:24:21 |
| 8 | [`10dd58d`](https://github.com/BestBraver/genai-intern/commit/10dd58d) | Day 29: print actual embed mode and mode-specific index path | 03:24:29 |
| 9 | [`cfdccf4`](https://github.com/BestBraver/genai-intern/commit/cfdccf4) | Day 29: add live LLM Agent decision evaluation runner with A/B scope comparison | 03:24:31 |
| 10 | [`4e1e9be`](https://github.com/BestBraver/genai-intern/commit/4e1e9be) | Day 29: add 19-case live LLM Agent decision evaluation set | 03:24:36 |
| 11 | [`41e5d78`](https://github.com/BestBraver/genai-intern/commit/41e5d78) | Day 29: record perfect live Agent decision metrics with KB scope | 03:24:38 |
| 12 | [`5818524`](https://github.com/BestBraver/genai-intern/commit/5818524) | Day 29: record no-scope baseline exposing false negative decision | 03:24:41 |
| 13 | [`f45855f`](https://github.com/BestBraver/genai-intern/commit/f45855f) | Day 29: record LLM-as-judge review of no-scope Agent failure | 03:24:43 |
| 14 | [`722b8b5`](https://github.com/BestBraver/genai-intern/commit/722b8b5) | Day 29: add offline tests for index mode, tool evidence gate and fallback counter | 03:24:56 |

**关键结果**：B 组（带 `kb_scope`）检索决策 / 工具精确匹配 / 答案命中全 **1.000**，0 FP / FN / mock 回退；A 组（无范围说明）0.947 / 0.947 / 1.000，出现 1 例知识库边界假阴性。

---

## Day 30 — 多步数据依赖链 + 失败传播与截断

**日期**：2026-12-24 03:57:21–03:58:14 UTC（北京 11:57–11:58）

**做了什么**：构建 4 条「算→记→读」真实 LLM 依赖链，从 trace 独立校验参数来源而非只看最终答案；补 7 题故障注入（永久/瞬时、calculator/knowledge_search）与 `max_steps` 截断评测，新增 `_truncation_answer()` 暴露最近轨迹、错误与记忆状态。

| # | SHA | Commit message | 时间（UTC） |
| ---: | --- | --- | --- |
| 1 | [`c81ec20`](https://github.com/BestBraver/genai-intern/commit/c81ec20) | Day 30: record real LLM multistep dependency chain and failure propagation experiments | 03:57:21 |
| 2 | [`7e7bc58`](https://github.com/BestBraver/genai-intern/commit/7e7bc58) | Day 30: document real LLM multistep data dependency and failure propagation | 03:57:23 |
| 3 | [`5a5521a`](https://github.com/BestBraver/genai-intern/commit/5a5521a) | Day 30: add multistep chain and failure propagation changelog entries | 03:57:26 |
| 4 | [`12284ac`](https://github.com/BestBraver/genai-intern/commit/12284ac) | Day 30: add truncation trace summary; Day 29: kb_scope and fallback counter | 03:57:32 |
| 5 | [`75fe95e`](https://github.com/BestBraver/genai-intern/commit/75fe95e) | Day 30: add live LLM multistep dependency chain evaluator with trace checks | 03:57:46 |
| 6 | [`c205fd4`](https://github.com/BestBraver/genai-intern/commit/c205fd4) | Day 30: add live tool failure propagation and max_steps truncation evaluator | 03:57:48 |
| 7 | [`a0dcc91`](https://github.com/BestBraver/genai-intern/commit/a0dcc91) | Day 30: add four live LLM calc-remember-recall dependency chain cases | 03:57:56 |
| 8 | [`8787c03`](https://github.com/BestBraver/genai-intern/commit/8787c03) | Day 30: record 4/4 live multistep dependency chain results with mock comparison | 03:57:58 |
| 9 | [`0074fc1`](https://github.com/BestBraver/genai-intern/commit/0074fc1) | Day 30: add seven live tool failure and max_steps truncation cases | 03:58:00 |
| 10 | [`4a5a6a1`](https://github.com/BestBraver/genai-intern/commit/4a5a6a1) | Day 30: record 7/7 live failure propagation and truncation results | 03:58:03 |
| 11 | [`4ab2cc8`](https://github.com/BestBraver/genai-intern/commit/4ab2cc8) | Day 30: add offline tests for live multistep dependency checks | 03:58:12 |
| 12 | [`1f6a1d8`](https://github.com/BestBraver/genai-intern/commit/1f6a1d8) | Day 30: add offline tests for failure propagation and truncation checks | 03:58:14 |

**关键结果**：依赖链 4/4、平均 3.25 步；失败与截断 7/7、平均 2.14 步、15.3s；0 次 mock 回退。确认真实模型在裸提示下语义化工具参数、明确契约时严格遵守。

---

## Day 31 — 真实模型 SSE 流式

**日期**：2026-12-24 10:40:59–10:41:51 UTC（北京 18:40–18:41）

**做了什么**：`llm.chat_stream()` 逐行解析 OpenAI SSE，按 `index` 累积 `delta.tool_calls` 分片；`agent.run_stream()` 产出 `delta` / `tool_call` / `tool_result` / `done` / `error`，并让 `run()` 消费同一生成器的 `done` 事件，保证同步与流式终态同源；`/agent/stream` 逐事件转发。

| # | SHA | Commit message | 时间（UTC） |
| ---: | --- | --- | --- |
| 1 | [`aa8ac55`](https://github.com/BestBraver/genai-intern/commit/aa8ac55) | Day 31: add real SSE streaming record and interview talking points | 10:40:59 |
| 2 | [`c602970`](https://github.com/BestBraver/genai-intern/commit/c602970) | Day 31: document real token-level SSE streaming and live tool trace events | 10:41:02 |
| 3 | [`717df9f`](https://github.com/BestBraver/genai-intern/commit/717df9f) | Day 31: add SSE real streaming changelog entry | 10:41:05 |
| 4 | [`9b088c7`](https://github.com/BestBraver/genai-intern/commit/9b088c7) | Day 31: add chat_stream with SSE delta and tool_calls fragment accumulation | 10:41:10 |
| 5 | [`e3c5b5f`](https://github.com/BestBraver/genai-intern/commit/e3c5b5f) | Day 31: add run_stream event loop sharing terminal state with run; Day 30: truncation summary | 10:41:13 |
| 6 | [`5c22b27`](https://github.com/BestBraver/genai-intern/commit/5c22b27) | Day 31: forward /agent/stream events from run_stream; Day 18: add SSE endpoint | 10:41:21 |
| 7 | [`bd3b2e2`](https://github.com/BestBraver/genai-intern/commit/bd3b2e2) | Day 31: add live SSE token streaming and tool trace evaluator | 10:41:29 |
| 8 | [`b416ca7`](https://github.com/BestBraver/genai-intern/commit/b416ca7) | Day 31: add five live SSE streaming evaluation cases | 10:41:38 |
| 9 | [`eb0850c`](https://github.com/BestBraver/genai-intern/commit/eb0850c) | Day 31: record 5/5 live SSE streaming results with latency breakdown | 10:41:40 |
| 10 | [`ad503b7`](https://github.com/BestBraver/genai-intern/commit/ad503b7) | Day 31: add offline tests for streaming tool_calls accumulation and SSE events | 10:41:51 |

**关键结果**：5/5 通过、0 回退；delta 拼接 == `done.answer`、流式工具事件与 `done.trace` 配对均 1.000；平均首事件 0.68s、首 token 1.75s、同步 1.88s、流式总 1.90s。

---

## Day 32 — Agent vs 固定工作流 RAG 成本/质量对照

**日期**：2026-12-24 10:55:58–10:56:56 UTC（北京 18:55–18:56）

**做了什么**：新增默认关闭的 `src/observability.py` 请求观测钩子，在 chat / stream / embed 三处采集调用次数、耗时与 usage；21 题同题 A/B 对照固定 `rag.ask()` 与 `Agent.run()`，附失分题语义复核与分流收益分析。

| # | SHA | Commit message | 时间（UTC） |
| ---: | --- | --- | --- |
| 1 | [`3e37756`](https://github.com/BestBraver/genai-intern/commit/3e37756) | Day 32: add Agent vs fixed RAG cost/quality A/B record and interview talking points | 10:55:58 |
| 2 | [`5224541`](https://github.com/BestBraver/genai-intern/commit/5224541) | Day 32: document Agent vs fixed RAG cost/quality benchmark and milestone | 10:56:01 |
| 3 | [`b07f6f0`](https://github.com/BestBraver/genai-intern/commit/b07f6f0) | Day 32: add cost/quality benchmark and observability hook changelog entry | 10:56:04 |
| 4 | [`86c82bb`](https://github.com/BestBraver/genai-intern/commit/86c82bb) | Day 32: add observability hooks for chat and stream usage; Day 31: chat_stream | 10:56:09 |
| 5 | [`8d5cc61`](https://github.com/BestBraver/genai-intern/commit/8d5cc61) | Day 32: add lightweight request observability hook for cost benchmarking | 10:56:12 |
| 6 | [`c2415e0`](https://github.com/BestBraver/genai-intern/commit/c2415e0) | Day 32: add live Agent vs fixed RAG cost/quality A/B evaluator with semantic review | 10:56:28 |
| 7 | [`35f50b3`](https://github.com/BestBraver/genai-intern/commit/35f50b3) | Day 32: add 21 grouped cases for Agent vs fixed RAG A/B benchmark | 10:56:38 |
| 8 | [`d107171`](https://github.com/BestBraver/genai-intern/commit/d107171) | Day 32: record live cost/quality A/B results with token and routing analysis | 10:56:41 |
| 9 | [`75e48ac`](https://github.com/BestBraver/genai-intern/commit/75e48ac) | Day 32: record LLM judge semantic review on deterministic misses | 10:56:43 |
| 10 | [`7d42130`](https://github.com/BestBraver/genai-intern/commit/7d42130) | Day 32: add offline tests for observability, cost aggregation and semantic review | 10:56:56 |

**关键结果**：固定 RAG hit 0.524（语义复核 0.619）/ 延迟 1.08s / chat 0.76 次；Agent hit 1.000 / 延迟 2.00s / chat 2.05 次；prompt token 放大 8.14x、completion 仅 2.80x。全量测试 **109/109 通过**。

---

## 核对快照

- 头提交：`0102d95`（2026-12-24 10:57:03 UTC）
- 清单 80 文件与远程 blob SHA 0 差异，远程 96 个 blob，无 `.env` / `index_api.json` 等敏感文件。
