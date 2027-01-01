# GenAI 实习准备项目

主线（80%）：从零手写 RAG 全链路，再加 Agent 与评测，最终形成可投递的 GitHub 项目。
副线（20%）：PyTorch / CNN / 论文精读，保证面试能讲清一个 CV 项目。

核心代码只用 Python 标准库，**不装任何包也能跑**；真实 API 和 FAISS 是可选增强。

## 快速开始

```bash
python -m unittest discover -s tests
python scripts/build_index.py
python scripts/ask.py RAG 是什么
python scripts/evaluate.py
python scripts/agent.py --mock "计算 12*(3+4)"
```

Agent 在配置 `.env` 的 `API_KEY` 后自动走真实模型；没有 key 时用规则 mock 演示工具调用协议。

## 配置

复制 `.env.example` 为 `.env` 后填写：

- `API_BASE` / `API_KEY` / `MODEL`：OpenAI 兼容接口，留空则使用 mock 回答。当前用 DeepSeek `deepseek-chat`。
- `EMBED_BASE` / `EMBED_KEY` / `EMBED_MODEL`：独立的 embedding 接口，与 chat 分离。当前用智谱免费 `embedding-3`（2048 维）。
- `LOCAL_EMBED_MODE`：`char`（单字 hash，W2 基线）/ `bigram`（2-gram + 同义词归一，**W5 起默认，零依赖推荐**）/ `api`（真实向量）。切回 char 可复现 W2 历史数字：`LOCAL_EMBED_MODE=char python scripts/build_index.py`。
- `VECTOR_BACKEND`：`python`（默认，零依赖）或 `faiss`（需 `pip install faiss-cpu numpy`）。
- `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K`：切分与检索参数。

评测集切换：
- `python scripts/evaluate.py data/eval/questions_v2.json`（33 条，W2 基线）
- `python scripts/evaluate.py data/eval/questions_v3.json`（56 条，W5 扩容版，含正负样本分层指标）

不传参数则跑默认的 `questions.json`（20 条）。指定评测集时报告写入 `data/eval/<名字>_report.json`，不覆盖旧的 `eval_report.json`。

## 目录结构

```
genai-intern/
├── WEEK1.md              12 周逐日清单（当前记录到 W3 Day 16）
├── config.py             配置读取
├── src/
│   ├── loaders.py        文档加载
│   ├── chunking.py       文档切分
│   ├── embeddings.py     单字 hash / bigram / 真实 API 三种模式
│   ├── vectorstore.py    python / faiss 两种后端
│   ├── llm.py            OpenAI 兼容 Chat 接口 + tools 降级
│   ├── rag.py            建索引 + 问答管线
│   ├── evaluate.py       两层评测（正负样本分层 + 拒答判定）
│   ├── tools.py          工具注册表 + calculator/current_time/knowledge_search/记忆工具
│   └── agent.py          最小 Agent 循环：工具调用 → 结果回填 → 最终回答
├── scripts/              命令行入口（含 agent.py）
├── comparison/           LangChain 对照实现 + 七环节对照表
├── cv-portfolio/         CV 副线：灾难性遗忘 + ViT-MNIST + 消融实验（详见其 README）
├── data/raw/             3 篇知识库文档（md/txt）
├── data/eval/            评测问题（questions.json 20 / questions_v2.json 33 / questions_v3.json 56 条）
└── tests/                冒烟测试 + Agent 测试
```

## 远程 Linux（SSH）环境

远程命令用 `python3`，中文问题要加引号：

```bash
cd ~/genai-intern
python3 scripts/ask.py "RAG 是什么"
```

## 当前指标（W2 Day 10，DeepSeek 生成 + 智谱 embedding-3）

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 单元测试 | 8 个全过 | `python -m unittest discover -s tests` |
| 评测集 | 33 条 | 定义 / 细节 / 对比 / 同义 / 负样本 / 陷阱 / 推理七类 |
| 知识库 | 3 篇 / 21 chunk | `CHUNK_SIZE=150 / OVERLAP=80` |
| recall@3 | 0.879 | 检索层：相关片段是否被检索到 |
| answer_hit | 0.909 | 生成层：负样本按「正确拒答」计分 |

**检索优化三轮对比**（33 题，真实生成，recall / hit）：

| 方案 | recall@3 | answer_hit |
| --- | --- | --- |
| hash 单字（char，基线） | 0.758 | 0.758 |
| 2-gram + 同义词（bigram） | 0.788 | 0.788 |
| 智谱 embedding-3（api） | **0.879** | **0.848**\* |

\* Day 10 修正负样本评测口径后 hit 为 0.909。

**调试经验**（面试可讲）：

1. **两层诊断法**：先查 recall 定位在哪一层。recall=0 是检索层失败，改生成层无效；recall=1 但 hit=0 才是生成层问题。
2. **评测口径决定数字**：负样本的正确行为是拒答，必须单独判定，否则永远算 0。修正后 hit 从 0.848 涨到 0.909——不是模型变聪明，是指标算对了。
3. **真实 embedding 的价值**：语义向量天然理解 overlap≈重叠，recall 比 hash 高 12 个百分点；bigram + 同义词是零依赖下的有效折中。
4. **可复现性**：问答场景 `temperature=0`，连跑两次结果一致。

### 评测集扩容 + 分层指标（W5 Day 23）

`data/eval/questions_v3.json` 把评测集从 33 条扩到 56 条（9 负样本 / 7 陷阱题 / 5 同义改写 / 7 推理题），每条带 `type` 与 `difficulty`。指标按正负样本拆开（下表为 **Day25 拒答上线后**的当前值）：

| 口径 | recall@3 | answer_hit | rejection |
| --- | --- | --- | --- |
| legacy 全样本（含 9 负样本） | 0.75 | 0.768 | — |
| 正样本（47 条） | 0.894 | 0.809 | — |
| 负样本（9 条） | — | — | 0.556 |

**为什么负样本不能用 recall 口径**：负样本的问题在知识库里本就没有答案，检索层返回空/无关片段是正确行为，recall 恒为 0 不该算失败。把负样本混进 recall 会把正样本 0.894 拉到 0.75。所以正样本看 recall/hit，负样本单独看 rejection（正确拒答率）。legacy 全样本口径仍保留在报告里，W2 的 0.788/0.697 可通过切回 char 模式原样复现。

**分层看题型**（按 recall）：comparison / trap / reasoning 均 1.0、detail 0.85、definition 0.833、synonym 0.8。所有新增题的答案关键词都先在 10 个真实 chunk 里核对存在，避免"无解题"。负样本 rejection 从 0 提到 0.556，实现见下方 Day25 段落。

### 负样本拒答：检索层证据门（W5 Day 25）

rejection 0 的根因有两层：mock 无条件拼接 context 前 2 段；更根本的是 hash embedding 下正负样本 top1 相似度完全重叠（负 0.142–0.330 / 正 0.125–0.533），单靠分数阈值分不开。改用**query 内容词覆盖率**判据——内容词（bigram 去停用词）出现在 top3 片段里的比例，负样本 0.00–0.40 / 正样本 0.11–1.00，区分度更好。

| 阈值 | rejection | 拒对 | 误杀正样本 | 评价 |
| ---: | ---: | ---: | ---: | --- |
| **0.10** | **0.556** | **5/9** | **0** | **零误杀帕累托点（选用）** |
| 0.125–0.25 | 0.556 | 5/9 | 1→5 | 坏区间：拒答不涨、误杀涨 |
| 0.425 | 1.000 | 9/9 | 14 | 全拒对但正样本 recall 掉到约 0.70 |

实现：`config.EVIDENCE_GATE_THRESHOLD=0.10`；`src/rag.py` 的 `evidence_gate()` 在覆盖率不足时清空 contexts，空 contexts 由 `src/llm.py` 统一短路拒答（mock 与真实 API 一致，真实 API 省一次调用）。**正样本 recall 0.894 / hit 0.809 完全不变**，是本次改动的关键非回归证据。

4 个漏拒的负样本（Embedding 模型 / 评测集条数 / 月调用费用 / token 单价）词面在库里高频出现但库里确实没答案——hash embedding 分不出"词面重合"和"真有答案"，是能力边界，如实记录，待真实向量方案（api 模式）改善。面试话术：**拒答不能只靠提示词，检索层要先有证据门；选阈值讲帕累托——宁可漏拒不可误拒，误杀正样本是检索质量的真实退化。**

### 真实 LLM 评测：三组对照（W6 Day 26）

用 56 题 v3 评测集，同一套代码跑三组，报告分开保存、互不覆盖：

```bash
# 先在 .env 填好 API_KEY / EMBED_KEY（密钥文件永不提交）
python scripts/evaluate_live.py
```

| 组别 | 向量 | 生成 | recall@K | answer_hit | rejection |
| --- | --- | --- | --- | --- | --- |
| A 历史基线 | bigram hash（K=3） | mock | 0.894 | 0.809 | 0.556 |
| B 检索隔离 | embedding-3（K=4） | mock | 1.000 | 0.936 | 0.222 |
| **C 完整链路** | **embedding-3（K=4）** | **deepseek-chat** | **1.000** | **1.000** | **1.000** |

C 组 56 题全部真实调用、0 次 mock 回退，报告见 `data/eval/questions_v3_live_report.json`。两组对照的意义：**B 隔离检索层**，说明语义向量把 recall 从 0.894 拉到 1.000；**C 减去 B** 说明真实生成把 hit 从 0.936 拉到 1.000、负样本 rejection 从 0.222 拉到 1.000——生成层靠语义理解补上了检索层证据门拒不掉的边界题。

三个关键发现：

1. **TOP_K 的甜点随生成方式变化**。Day24 在 mock 下选 3（mock 只拼前 2 段，K≥3 后 hit 不再变化）；换成真实 LLM 后，含 FAISS 的片段在真实向量 top10 排第 4，K=3 直接漏掉。扫 K=3/4/5 后 K=4 收益饱和，K=5 无新增。脚本里显式设 `config.TOP_K=4`，仓库默认仍为 3，零依赖基线数字不受影响。
2. **关键词命中会制造假阴性**。模型答"不会受文本长短影响"，参考答案写的是"不受文本长短影响"，字符串包含匹配判 0。用 DeepSeek 当判官复核（`data/eval/questions_v3_live_judge.json`）确认语义一致。**不修改历史口径**，只在报告里标注，保住 W1–W5 全部数字的可比性。
3. **测试必须与本地 `.env` 隔离**。填完密钥后第一次跑测试出现 6 失败、304 秒——测试误用了真实 API 和 api 向量。修复方式是把测试里的 `API_KEY` / `EMBED_KEY` / `EMBED_MODEL` / `LOCAL_EMBED_MODE` / `TOP_K` 全部 `patch.multiple` 固定住，回到 72/72、6 秒。开发者本地配置不该改变测试结果。

### 零依赖检索优化：char → bigram（W5 Day 24）

Day23 的分层指标把同义改写的弱点量化出来：char 模式下 synonym recall 仅 **0.2**。根因是本地哈希 embedding 只做字符级切分，overlap/重叠、嵌入/Embedding、切块/chunk 被当成无关词。

**对比四种组合后选 bigram + TOP_K=3**（不扩大召回窗口、不增加 token 成本）：

| 模式 | 正样本 recall | synonym recall | v2 基线 recall/hit |
| --- | --- | --- | --- |
| char + TOP_K=3（W2 基线） | 0.83 | 0.2 | 0.788 / 0.697 |
| **bigram + TOP_K=3（当前默认）** | **0.894** | **0.8** | 0.848 / 0.788 |

bigram 零依赖：中文额外生成 2-gram 保留相邻字信息，再用 `SYNONYMS` 表把变体归一到代表词（overlap/重合 → 重叠）。三种模式都保留，切回 char 可复现历史数字。测试用 `unittest.mock.patch` 在内存里分别建索引，锁死两组指标——注意 query 与 index 必须用同一种 embedding，否则基线会错乱（测试里踩过这个坑）。

**面试话术**：零依赖不等于效果差。bigram + 手工同义词表是"没有语义向量时的最优折中"，在 TOP_K 不变的前提下把同义改写召回翻了 4 倍；真正的语义向量（api 模式）是下一步，但零依赖方案保证项目在任何环境都能跑出像样效果。

**为什么 TOP_K=3 而不是 5/8**：扫 1/2/3/5/8/10 后，正样本 recall 从 0.66 单调升到 1.0，但这是 `recall@k` 定义决定的——K 越大塞进来的片段越多越容易命中，K=全库时必然 1.0，不是检索真的变强。真正衡量生成质量的 answer_hit 在 K=2 就饱和到 0.679，之后再不动（mock 只拼前 2 段）。加上边际收益递减（K 3→5 的 recall 增幅 0.063，5→8 只剩 0.022）和 token 成本线性上涨，3 是 recall 够用、噪声可控、成本合理的甜点。面试可讲：TOP_K 要用下游答案质量选，不要用检索指标自身选。

### 索引模式一致性校验（W5 Day 24 补丁）

切到 bigram 后曾出现落盘 `index.json` 仍是 char 建的向量（相似度仅 0.26），导致评测数字与文档对不上、检索不可信。现加三层防护：`save()` 把 `embed_mode` 写进索引元数据；`check_embed_mode()` 提供 ok/mismatch/unknown 三态；`load()` 在模式不符时发 `RuntimeWarning` 提示重建。旧索引无字段判 unknown 不告警，向后兼容。8 个回归测试（`tests/test_index_consistency.py`）锁住这条，其中一条直接校验落盘索引元数据 + 向量指纹与当前 config 一致。改 `LOCAL_EMBED_MODE` 后必须 `python scripts/build_index.py` 重建索引。

## Agent 最小骨架（W3 Day 11）

```bash
python scripts/agent.py --mock "计算 12*(3+4)"
python scripts/agent.py --mock "现在几点"
```

已实现：

- `ToolRegistry`：注册工具、生成 OpenAI 兼容 schema、统一执行入口。
- 内置工具：`calculator`（ast 安全算术）、`current_time`、`knowledge_search`、`remember` / `recall`。
- 两种 function calling：
  - 真实模型支持 `tools` 时走原生 `tool_calls`；
  - 不支持时自动降级为 JSON 文本协议；
  - 没有 API_KEY 时用规则 mock 演示完整循环。
- `Agent.run()` 输出 `answer` + `trace`，可追踪每一步调用了什么工具、传了什么参数、返回了什么。

示例输出：

```text
回答： 计算结果是 84。

工具调用轨迹：
  第 1 步 | calculator | 参数 {"expression": "12*(3+4)"} | 结果 {"expression": "12*(3+4)", "result": 84}
```

**离线可跑**：单元测试会临时禁用外部 API，避免校园网连接失败造成误报；`llm.generate()` 和 `Agent._call_llm()` 遇到网络异常会打印 warning 并回退 mock。真实模型能力用 `scripts/ask.py` / `scripts/agent.py` 单独验证。

## 多轮对话与记忆（W3 Day 12）

```bash
python scripts/agent_chat.py --mock
```

示例对话：

```text
你> 记住方向是GenAI
Agent> 已记住：方向 = GenAI
  [tool] remember {"key": "方向", "value": "GenAI"} -> {"status": "ok", ...}

你> 方向是什么
Agent> 你之前告诉我：方向 是 GenAI
```

三层状态一定要分清：

| 状态 | 存在哪里 | 作用 | 是否回灌给模型 |
| --- | --- | --- | --- |
| 对话历史 `history` | `Agent.history` | 最近 N 轮 user/assistant | 是，作为消息传入 |
| 短期记忆 `memory` | `tools.memory` | 关键事实，跨轮保留 | 是，注入 system prompt |
| 工具轨迹 `trace` | `Agent.trace` | 本轮调用了什么工具 | 否，只用于调试 |

交互命令：`exit` 退出，`/memory` 看记忆，`/history` 看轮数，`/clear` 清空全部状态。

## Agent 版 RAG vs 固定工作流（W3 Day 13）

```bash
python scripts/compare_rag_agent.py
```

对比结果：

| 问题 | 类型 | 普通 RAG | Agent 决策 | 是否正确 |
| --- | --- | --- | --- | --- |
| RAG 是什么 | 知识库问答 | 固定检索 3 条 | 调用 `knowledge_search` | 正确 |
| 你好 | 寒暄 | 仍固定检索 3 条 | 不调用任何工具 | 正确 |

决策记录写入 `data/eval/agent_decision.json`，当前：

```json
{"total": 2, "correct": 2, "accuracy": 1.0, "false_positive": 0, "false_negative": 0}
```

关键区别：

- 固定工作流：人事先写死"先检索，再生成"，稳定但浪费。
- Agent：模型根据问题决定下一步，灵活但必须用评测集盯住误调用。
- 误调用分两类：`false_positive`（不该检索却检索）和 `false_negative`（该检索却没检索）。

## Agent HTTP API（W3 Day 14）

零第三方依赖，标准库 `http.server` 实现：

```bash
python scripts/api_server.py --mock --port 8000
```

远程服务器用 `python3`，并省略 `--mock`（网络异常时会自动回退）：

```bash
python3 scripts/api_server.py --port 8000
```

接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| GET | `/memory` | 查看 history / memory / trace 摘要 |
| POST | `/agent` | 提交问题，返回 `answer` + `trace` + `history_turns` |
| POST | `/agent/stream` | SSE 流式返回：真实模型逐 token 发 `delta`，工具调用实时发 `tool_call` / `tool_result`，`done` 带 `answer` + `trace` + `steps` + `fallbacks` + `history_turns` |

CMD 调用示例：

```cmd
echo {"question":"计算 12*(3+4)"} > req.json
curl -X POST http://127.0.0.1:8000/agent -H "Content-Type: application/json" -d @req.json
```

预期响应：

```json
{"answer": "计算结果是 84。", "trace": [{"step": 1, "tool": "calculator", ...}], "history_turns": 1}
```

服务级共享同一个 Agent 实例，所以多次请求之间能保留对话历史和短期记忆。

SSE 流式调用（curl `-N` 关闭缓冲，能看到逐块到达）：

```bash
curl -N -X POST http://127.0.0.1:8000/agent/stream \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"计算 12*(3+4)\"}"
```

真实模型下输出形如（工具轨迹在生成之前实时到达）：

```text
event: tool_call
data: {"step": 1, "tool": "calculator", "arguments": {"expression": "12*(3+4)"}}

event: tool_result
data: {"step": 1, "tool": "calculator", "result": {"expression": "12*(3+4)", "result": 84}}

event: delta
data: {"delta": "计算结果是 "}

event: delta
data: {"delta": "84。"}

event: done
data: {"answer": "计算结果是 84。", "trace": [...], "steps": 1, "fallbacks": 0, "history_turns": 1}
```

### 真流式改造与验证（W6 Day 31）

```bash
python scripts/evaluate_stream_live.py
```

`src/llm.py` 新增 `chat_stream()`：以 `stream=True` 请求 OpenAI 兼容接口，逐行解析 SSE，把文本片段直接 yield，把 `delta.tool_calls` 按 `index` 累积拼接成完整调用（首片带 id/name，后续片只带 arguments 片段）。`src/agent.py` 新增 `run_stream()` 生成 `delta` / `tool_call` / `tool_result` / `done` / `error` 事件，`run()` 改为消费同一生成器的 `done` 事件，保证同步与流式终态同源。离线 mock 或 `--mock` 模式仅发 `delta` + `done`（`--stream-chunk` / `--stream-delay` 控制切块演示），保持向后兼容。

评测集 `data/eval/agent_stream_live_cases.json` 5 个场景（算→记→读、知识库检索、知识外拒答、寒暄、`max_steps` 截断）**5/5 通过、0 次 mock 回退**：硬约束为逐 token delta、delta 拼接与 `done.answer` 逐字一致、`tool_call`/`tool_result` 与 `done.trace` 实时配对；同步/流式逐字一致率作为观察指标（真实模型 temperature=0 仍有措辞与工具次数波动）。平均首事件 0.68s、首 token 1.75s、同步耗时 1.88s——旧实现要先跑完整个 Agent 再切块，首字延迟约等于总耗时；此外截断摘要现在也会走 `delta` 推送，避免前端只渲染 delta 时出现空白。报告 `data/eval/agent_stream_live_report.json`，离线回归 `tests/test_stream_live.py`，全量 95/95 通过。

SSE 协议教学价值：单向、基于 HTTP、按 `event:` + `data:` + 空行分帧，与双向独立协议 WebSocket 的区别。

## Agent 评测（W3 Day 15）

```bash
python scripts/compare_rag_agent.py
```

评测集：`data/eval/agent_cases.json`（10 题），结果写入 `data/eval/agent_decision.json`。

三类指标分开看，避免"工具调错但答案碰巧蒙对"被误判为成功：

| 指标 | 含义 | 基线 | 扩展关键词后 |
| --- | --- | ---: | ---: |
| 检索决策准确率 | 该不该调用 `knowledge_search` | 0.7 | **0.9** |
| 工具选择准确率 | 实际工具集合 == 期望集合 | 0.7 | **0.9** |
| 答案正确率 | 回答含预期关键词 | 0.7 | **0.9** |

误调用分类：

- `false_positive`：不该检索却检索（观点题里出现 "RAG" 会误触发）；
- `false_negative`：该检索却没检索（问题无显性关键词）。

基线失败 3 例，扩展 `knowledge_keywords`（加入 `function calling` / `向量` / `embedding` / `chunk` 等）后 `false_negative` 清零；`opinion_rag` 误调用被**刻意保留**为已知缺陷——关键词规则无法做语义理解，评测集的作用是持续盯住这类边界。

## 多步工具调用（W4 Day 19）

```bash
python scripts/agent_multistep.py --scenario chain   # 正常链：算 → 记 → 读
python scripts/agent_multistep.py --scenario error   # 工具失败如何传播
python scripts/agent_multistep.py --scenario limit   # 最大步数截断
```

单步 Agent 一个问题最多调一次工具；多步 Agent 能连续调用 ≥2 个工具，**前一步结果回填后作为后一步参数**。演示链里 `calculator` 算出 84 → `remember` 把 `"84"` 存成 value → `recall` 按 key 读回 → final 汇总，每一步参数都来自上一步真实结果。

实现要点：

- `MultiStepMockLLM`：脚本驱动的多步 mock，`args` 传 callable 即可读取此前所有工具结果来构造下一步参数；步数由已回填结果数决定，无需内部计数器。
- `_tool_results(messages)` 兼容原生 `role=tool` 和 JSON 文本协议两种回填格式。
- 原生 function calling 一次返回多个 `tool_calls` 时，assistant 消息只追加一次、后面紧跟全部 tool 结果，符合 OpenAI 协议。

三类失败点都要能观察到：工具参数错误会作为 `error` 传给下一步（不静默吞掉）；`max_steps` 防止工具互相调用死循环；一次多 tool_calls 时消息不能重复进历史。

### 多步评测（W4 Day 22）

```bash
python scripts/evaluate_multistep.py
```

`data/eval/agent_multistep_cases.json` 单独收录 3 个多步场景，不混进 Day 15 的单步检索决策评测集：

| 场景 | 验证内容 |
| --- | --- |
| `chain_calc_remember_recall` | 工具顺序、两处数据依赖、`last_result` 短期记忆、答案关键词 |
| `error_remember_missing_value` | 第 2 步参数错误作为 `error` 向后传播，final 明确说失败 |
| `limit_two_steps` | `max_steps=2` 截断，答案含「最大步数」 |

评测集用声明式占位符描述参数来源，例如 `{"from_result": 0, "path": "result", "as_string": true}`；runner 负责解析成 `MultiStepMockLLM` 可执行脚本。关键点是**从真实 trace 独立校验数据依赖**，不信任脚本里的 callable 声明。

结果写入 `data/eval/multistep_decision.json`，当前 3/3 场景全部 OK：工具顺序、数据依赖、短期记忆、错误可见性、步数上限、答案关键词各适用项准确率均为 1.0。全量单元测试 36/36 通过。

### 真实 LLM 驱动 Agent 决策（W6 Day 29）

```bash
python scripts/evaluate_agent_live.py                 # 默认配置（含知识库范围说明）
python scripts/evaluate_agent_live.py --no-scope      # 复现无范围说明的 A 组基线
```

DeepSeek `deepseek-chat` 原生 function calling + 智谱 `embedding-3`，`TOP_K=4`。评测集 `data/eval/agent_live_cases.json` 19 题，前 10 题与 `agent_cases.json` 同题可直接对照离线基线。

| 组别 | n | 检索决策 | 工具精确匹配 | 答案命中 | 误检索 FP | 漏检索 FN | mock 回退 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 离线关键词 mock（历史基线，同 10 题） | 10 | 0.900 | 0.900 | 0.900 | 1 | 0 | 0 |
| A 真实 LLM，无范围说明 | 19 | 0.947 | 0.947 | 1.000 | 0 | 1 | 0 |
| **B 真实 LLM + 知识库范围（默认）** | **19** | **1.000** | **1.000** | **1.000** | **0** | **0** | **0** |

工程要点：

- **索引模式一致性覆盖所有入口**：`config.active_index_path()` 按 `LOCAL_EMBED_MODE` 选 `index_api.json` / `index.json`，`build_index()`、`ask()`、`knowledge_search()` 共用；否则 api 模式会用 2048 维 query 静默搜 256 维 bigram 索引（仅一条 `RuntimeWarning`，不报错）。
- **证据门下沉到工具层**：`knowledge_search()` 复用 `evidence_gate()`，无证据返回空列表，让真实模型拒答；固定 RAG 与 Agent 两条链路共用同一拒答判据。
- **误差结构互换**：规则关键词在观点题误检索（FP=1），真实 LLM 修掉 FP 却会凭自身知识答对而漏检索（FN=1）；注入 `config.AGENT_KB_SCOPE` 说明知识库覆盖范围后 FN 清零，且不把观点题重新推回 FP。
- **`fallbacks` 计数**：LLM API 失败回退 mock 时计数，评测可识别「假成功」；Day 29 正式报告 0 次回退、平均 0.89 步、约 41 秒。

报告：`data/eval/agent_live_report.json`（B 组）、`agent_live_noscope_report.json` 与 `agent_live_noscope_judge.json`（A 组及判官复核）。离线回归 `tests/test_agent_live_prep.py` 固定 mock 环境，全量 78/78 通过。

### 真实 LLM 多步数据依赖链（W6 Day 30 上半段）

```bash
python scripts/evaluate_multistep_live.py
```

把 Day 19/22 的「算→记→读」链交给 DeepSeek 原生 function calling 自主执行，评测集 `data/eval/agent_multistep_live_cases.json` 4 条链（自由 key / 严格契约 / 泛化表达式 / 四级依赖 算→记→读→再算）。校验器只读 `trace` 独立核对 `equals` / `contains` / `result_equals` 三类依赖，不信任最终回答里的自述。

结果 **4/4 全通过、0 次 mock 回退、平均 3.25 步**：工具顺序与数据依赖 100% 正确，但真实模型会「语义化」参数——同一裸提示下，mock 写 `{'key': 'last_result', 'value': '84'}`，真实 LLM 自选 `calc_result` 与 `'12*(3+4) = 84'`；明确 key/value 格式后严格契约 100% 遵守。因此评测区分「严格契约」与「自由契约」，答案关键词支持同义组避免「回读/读回」这类假阴性。报告 `data/eval/agent_multistep_live_report.json`，离线回归 `tests/test_multistep_live.py`，全量 83/83 通过。

### 工具失败传播与 max_steps 截断（W6 Day 30 下半段）

```bash
python scripts/evaluate_failure_live.py
```

评测集 `data/eval/agent_failure_live_cases.json` 7 个用例：真实工具自然报错（非法表达式、除零）、`ToolRegistry` 故障注入（calculator 永久失败 / 仅首次失败、knowledge_search 永久失败）、`max_steps=2/3` 截断。故障注入只包装注册函数，不改业务工具实现。校验器只读 trace 与记忆，独立判定 `error_visible` / `no_fabrication` / `retry_ok` / `memory_ok` / `max_steps_ok`，并把「无根据补位」与「截断副作用」记为观察字段。

结果 **7/7 通过、0 次 mock 回退、平均 2.14 步**。关键发现：错误可见 ≠ 不越权补位——知识库工具失败时模型严格拒答、不编造 FAISS/Chroma；计算工具永久失败时模型虽如实报告工具不可用，却仍用内建算术口算给出 84（离线脚本只报失败、不补算）。仅首次失败时模型会自动重试并接回「算→记→读」链。此外 `Agent._truncation_answer()` 在 `max_steps` 截断时附带最近 5 次工具轨迹与当前记忆状态，避免已落盘的写操作变成信息黑洞。报告 `data/eval/agent_failure_live_report.json`，离线回归 `tests/test_failure_live.py`，全量 88/88 通过。

## 容器化（W4 Day 20）

```bash
docker build -t genai-intern .
docker run -d -p 8000:8000 --name agent-api genai-intern
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/agent -H "Content-Type: application/json" -d "{\"question\":\"计算 12*(3+4)\"}"
```

Windows PowerShell 5.1 传中文 JSON 有两个坑：

1. 直接写 `-d '{"question":"..."}'` 会被吞掉双引号；
2. `--data-binary @req.json` 未加引号会把 `@` 当成展开运算符。

PowerShell 安全写法：

```powershell
$json = '{"question":"计算 12*(3+4)"}'
[System.IO.File]::WriteAllText((Join-Path $PWD "req.json"), $json, [System.Text.UTF8Encoding]::new($false))
Get-Content -Raw -Encoding UTF8 req.json
curl.exe -X POST http://127.0.0.1:8000/agent -H "Content-Type: application/json" --data-binary "@req.json"
curl.exe -N -X POST http://127.0.0.1:8000/agent/stream -H "Content-Type: application/json" --data-binary "@req.json"
```

`Dockerfile` 四个设计要点：

1. **显式 COPY 四个路径**（`config.py`、`src/`、`scripts/api_server.py`、`data/` 子集），不用 `COPY .`——密钥、推送暂存、CV 作品集天然进不了镜像，即使 `.dockerignore` 写漏也安全。
2. **CMD 不写 `--mock`**：容器默认无 `API_KEY` 时 Agent 自动回退规则 mock；`-e API_KEY=...` 注入密钥后自动走真实模型。一个镜像两种场景。
3. **`--host 0.0.0.0` 必需**：默认 `127.0.0.1` 只监听容器 loopback，`-p` 映射后宿主机仍访问不到。
4. 非 root 用户（`useradd -u 10001`）+ HEALTHCHECK + `PYTHONUNBUFFERED=1`（日志实时可见）。

`.dockerignore` 排除 `.env`、`.env.*`（保留 `.env.example`）、`__pycache__/`、`_push/`、`tests/`、`cv-portfolio/` 等。

**当前状态**：Dockerfile 静态检查 8/8 通过；本地 Windows Docker Desktop 已成功 `docker build -t genai-intern-api:day20 .`（13/13 FINISHED，镜像 `docker.io/library/genai-intern-api:day20`）；按 COPY 清单模拟镜像内容后，三个接口（`/health`、`/agent`、`/agent/stream`）在远程实测可用。远程服务器 `whj28` 仍不在 `docker` 组（`permission denied` 且无免密 sudo），如需远程构建需管理员加组；Day 21 可在本地镜像上做 `docker run` + curl 验收。

## CV 作品集（20% 副线）

主线之外收录三个此前完成的 PyTorch 项目，目标是"能讲清一个 CV 项目"，详见 `cv-portfolio/README.md`：

- **灾难性遗忘**（主推）：ResNet-18 + CIFAR-10 拆成 0-4 / 5-9 双任务，复现遗忘后对比 EWC / 重放 / 参数隔离三种缓解方法；基线 79.92%。
- **ViT from Scratch**：用 `torch.nn` 手搭 Vision Transformer 跑 MNIST，含完整 notebook 与训练权重。
- **Transformer 消融**：1500 步 × 3 种子、8 组实验，含 p 值显著性（`no_pe` / `no_residual` 显著掉点）。

大权重文件（43M/个）未提交，代码与结果图已收录。

## 当前里程碑

- [x] 骨架可运行（W1 Day 1）
- [x] RAG demo v1 + 评测表（W1 Day 4）
- [x] 真实 API + 检索优化 + 33 条分级评测（W2 Day 10）
- [x] Agent 工具调用骨架 + 调用轨迹（W3 Day 11）
- [x] 多轮对话 + 短期记忆 + 交互演示（W3 Day 12）
- [x] Agent 版 RAG + 检索决策记录（W3 Day 13）
- [x] Agent HTTP API 小工具（W3 Day 14）
- [x] Agent 评测 + 第三周周报（W3 Day 15）
- [x] CV 作品集：灾难性遗忘 + ViT-MNIST + 消融实验（W3 Day 16）
- [x] SSE 流式输出接口 `/agent/stream`（W4 Day 18）
- [x] 多步工具调用 + 数据依赖链 + 失败点演示（W4 Day 19）
- [x] 容器化 Dockerfile + .dockerignore（W4 Day 20，本地镜像构建成功）
- [x] 本地容器部署实测：/health + /agent + /agent/stream（W4 Day 21）
- [x] 多步工具调用评测集 + 五类指标 + 第四周周报（W4 Day 22）
- [x] RAG 评测集扩容至 56 题 + 正负样本分层指标（W5 Day 23）
- [x] 零依赖检索优化 bigram：同义改写 recall 0.2 → 0.8（W5 Day 24）
- [x] 索引模式一致性校验（W5 Day 24 补丁）
- [x] 负样本拒答证据门：rejection 0 → 0.556，零误杀（W5 Day 25）
- [x] 真实 LLM 评测：DeepSeek + 智谱 embedding-3 全链路 recall/hit/rejection 均 1.000（W6 Day 26）
- [x] 真实 LLM 驱动 Agent 决策：19 题检索/工具/答案全 1.000、0 次 mock 回退（W6 Day 29）
- [x] 真实 LLM 多步数据依赖链：算→记→读 4/4 通过、0 次 mock 回退（W6 Day 30 上半段）
- [x] 真实 LLM 工具失败传播与 max_steps 截断：7/7 通过、截断轨迹可审计（W6 Day 30 下半段）
- [x] 真实模型 SSE 逐 token 流式 + 工具轨迹实时推送：5/5 通过（W6 Day 31）
- [x] Agent vs 固定工作流 RAG 真实链路成本/质量对照：21 题 A/B，量化延迟、调用次数、token 与拒答率（W6 Day 32）
- [x] W6 周报 + GitHub 同步：46 个 commit 与 80 文件一致性核对，`COMMITS_W6.md`（W6 Day 33）
- [x] 统一配置与启动自检：live/mock/degraded 三态、显式降级提示与索引一致性检查（W7 Day 37）
- [x] 统一超时、错误三分类与指数退避重试：仅 429/5xx/网络抖动重试，4xx 与额度耗尽立即失败（W7 Day 38 上半段）
- [x] 错误分类透传进 Agent trace：工具失败可追溯 `error_class` / `attempts` / `status_code`（W7 Day 38 下半段）
- [x] TTL + LRU 缓存层与 21 题冷热对照：索引指纹与模型参数入 key、拒答缓存、错误不缓存、命中写进 trace；固定 RAG 热刷 0 API / 1007x，Agent 工具缓存省 16.4% API（W7 Day 39）
- [ ] 论文卡片（W9）
- [ ] 完整仓库 + 简历 + 投递（W12）

## 下一步

按 `WEEK1.md` 逐天推进。W5 主线是 RAG 评测深耕：Day 23 评测集扩容至 56 题 + 分层指标，Day 24 用 bigram 零依赖方案把同义改写 recall 从 0.2 提到 0.8 并加索引模式一致性校验，Day 25 用内容词覆盖率证据门把负样本 rejection 从 0 提到 0.556（零误杀）。W6 Day 26 已完成真实 LLM 评测：DeepSeek + 智谱 embedding-3 全链路拿到 recall / hit / rejection 均 1.000，并修好测试被本地 `.env` 污染的问题。Day 27 已写完第五周周报（见 `WEEK1.md`），并已把 Day 23–27 全部同步到 GitHub（12 个新 commit，公开 API 核对关键文件一致）。Day 29 已切到第六周主线「真实 LLM 驱动 Agent 决策」：修复知识检索工具索引错配并把证据门下沉到工具层，19 题真实 function calling 决策评测三项指标全 1.000；Day 30 已完成真实 LLM「算→记→读」数据依赖链（4/4）与工具失败传播 / `max_steps` 截断（7/7）；Day 31 已把 SSE `/agent/stream` 接入真实模型，实现逐 token 输出与工具轨迹实时推送（5/5 通过）；Day 32 完成 Agent 与固定工作流 RAG 的 21 题真实链路成本/质量对照（hit 0.524→1.000，chat 0.76→2.05 次/题，延迟 1.08→2.00s，prompt token 8.14x），并新增 `src/observability.py` 轻量调用观测。Day 31 与 Day 32 已同步 GitHub（80/80 清单文件与远程 96 个 blob 核对一致，W6 共 46 个 commit，见 `COMMITS_W6.md`）；Day 33 已完成 W6 周报与 commit 清单并同步 GitHub（81/81 清单文件与远程 97 个 blob 核对一致）。W7–W12（Day 37–84）逐日清单已排定，见 `WEEK1.md`；W7 Day 37 已完成统一配置、`validate()` 自检与显式降级提示；Day 38 已完成统一超时、错误三分类与指数退避重试，并把 `error_class` / `attempts` / `status_code` 一路透传到工具结果、Agent trace 与 SSE/HTTP 事件；Day 39 已完成 TTL + LRU 缓存层与 21 题冷/热链路对照：固定 RAG 冷刷 1.007s / 37 API → 热刷 0.001s / 0 API（1007x、答案逐字一致），Agent 冷刷 1.988s / 55 API → 热刷 1.653s / 46 API（工具缓存省 9 次 embed、hit 稳定率 1.000），临时索引副本上的失效验证通过，全量 147/147 测试通过；下一步 Day 40 做上下文裁剪与 token 预算。远程 SSH 于 12-14 连接超时，12-19 VPN 恢复后短暂可用，长连接会因校园网重置断开。远程 Docker 部署仍受 `docker` 组权限限制，需管理员加组后再做。
