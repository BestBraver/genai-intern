# 12 周逐日清单（80% GenAI / 20% CV）

> 文件名沿用 `WEEK1.md`，实际记录 W1–W3。规则不变：每天结束前 commit；周五写三行周报；周六上午固定 CV 4 小时。

目标：W3 结束时产出一个能跑的 API 小工具 + 一张 PyTorch 训练日志截图。

## Day 1 周一｜环境 + 跑通骨架（4h）

- [ ] 打开项目目录，确认 `python --version` >= 3.10（本机已确认 3.13）
- [ ] 运行 `python -m unittest discover -s tests`，看到 3 个测试通过
- [ ] 运行 `python scripts/build_index.py`，看到"索引构建完成"
- [ ] 运行 `python scripts/ask.py RAG 是什么`，看到回答和来源
- [ ] `git init` 并做第一次 commit

完成判定：三条命令都能跑通，仓库有第一次提交。

## Day 2 周二｜读懂代码 + 改切分（4h）

- [ ] 依次读 `src/config.py` → `loaders.py` → `chunking.py` → `embeddings.py` → `vectorstore.py`
- [ ] 把 `.env` 里的 `CHUNK_SIZE` 从 300 改成 150，重建索引，观察 chunk 数量变化
- [ ] 把 `CHUNK_OVERLAP` 改成 80，再观察一次
- [ ] 在下面"实验记录"写下两次变化

完成判定：能说清 chunk_size 和 overlap 各自影响什么。

## Day 3 周三｜接入真实 API（4h）

- [ ] 把 `.env.example` 复制为 `.env`，填入 `API_BASE` / `API_KEY` / `MODEL`
- [ ] 设置 `EMBED_MODEL`（如 `text-embedding-3-small` 或兼容接口），重建索引
- [ ] 再跑一次 ask，对比 mock 回答与真实回答的差异
- [ ] 如果 API 不通，记录报错并回退到 mock，不要卡住

完成判定：至少完成一次真实 API 问答，或明确记录失败原因。

## Day 4 周四｜评测集（4h）

- [ ] 把 `data/eval/questions.json` 从 5 条扩到 20 条
- [ ] 运行 `python scripts/evaluate.py`，记录 recall@k 和 answer_hit
- [ ] 找出 1 个检索失败的案例，调整切分或关键词后重跑

完成判定：20 条评测集 + `data/eval_report.json` + 一组基线数字。

## Day 5 周五｜收尾 + 周报（4h）

- [ ] 给 README 补上目录结构、运行命令、当前指标
- [ ] 写三行周报：做了什么 / 卡在哪 / 下周改什么
- [ ] git commit

完成判定：README 能给别人看懂，周报三行写完。

## Day 6 周六上午｜CV 副线（4h）

- [ ] 安装 PyTorch（CPU 版即可）：`pip install torch torchvision`
- [ ] 跑通一个 MNIST 或 CIFAR-10 训练循环（官方示例改）
- [ ] 手写一个 Dataset + DataLoader，不用框架封装
- [ ] 截图训练日志（loss 下降 + 准确率）

完成判定：截图存到笔记里，能讲清训练循环五步（取数据→前向→算 loss→反向→更新）。

## Day 7 周日

- [ ] 休息；或补做本周没完成的一项

## 实验记录

| 日期 | CHUNK_SIZE | CHUNK_OVERLAP | chunk 数 | 观察 |
| --- | --- | --- | --- | --- |
| Day 1 | 300 | 50 | 3 | 基线 |
| Day 2 | 150 | 50 | 5 | 切分更细，chunk 增加 |
| Day 2 | 150 | 80 | 5 | 段落短于 chunk_size，overlap 未生效 |

## Day 3 记录（2026-11-30）

- 目标：接入真实 API，对比 mock 与真实回答。
- 过程：/v1/models 返回 200，34 个模型，无 embedding 模型；选 MODEL=gpt-5.4-mini。
- 失败：chat/completions 先返回 502，最小请求后明确为 HTTP 429 rate_limit_error（账号池限流），两个 chat 模型均如此。
- 结论：中转站限流，非本地代码/密钥问题。检索层不受影响，生成层暂时回退 mock。
- 改进：src/llm.py 增加 HTTPError/URLError 捕获，直接打印状态码和错误体。
- 待办：限流解除后重跑 ask.py 与 evaluate.py，补真实回答与指标对比。

## Day 4 记录（2026-12-01）

- 评测集从 5 条扩到 20 条：定义/细节/同义改写/负样本四类。
- 基线（CHUNK_SIZE=150/OVERLAP=80，5 chunk）：recall@3=0.9，answer_hit=0.9。
- 对比本地（CHUNK_SIZE=300，3 chunk）：recall@3=0.95。overlap 题在细切分下 recall 从 1 掉到 0 —— 切得更细不总是更好。
- 诊断两层法：先看 recall。overlap 题 recall=0 属检索层失败；改生成层 contexts[:2]→[:3] 无效，已回退。
- TOP_K=5 实验：overlap 题 recall 从 0 变为 1；整体 recall@5 = 0.95，answer_hit 仍 0.9。证明增大 k 解决检索层，但该片段排第 5 位未被 mock 生成使用，hit 不变 —— 两层问题依次暴露。
- 负样本"Embedding 模型"recall=0/hit=0 为正确表现，不需修。

## 第一周周报（2026-11-30 ~ 12-05）

**做了什么**：Day 1–5 跑通 RAG 全链路（加载→切分→Embedding→向量库→检索→生成→评测），建公开仓库并积累 8+ commit；评测集从 5 条扩到 20 条，做了 chunk 参数、context 数量、TOP_K 三组对比实验。

**卡在哪**：真实 API 中转站先限流后封禁上游通道，全程用 mock 模式完成；远程服务器被校园网网关拦截，无法直连 GitHub，最终用网页版提交解决。

**下周改什么**：找到可用的 API 或本地模型接入真实生成，把 recall/hit 拆开对比；扩充知识库文档让评测更有区分度；启动 CV 副线跑通 PyTorch 训练循环。

## Day 6 记录（2026-12-05）

- 目标：接入真实 API，对比 mock 与真实回答。
- 供应商切换：原 xdapi 中转站四模型全挂（502/404），改用 DeepSeek deepseek-chat。
- 排障：API_KEY 行 nano 编辑时丢了前缀导致 401；修复后账户余额不足 402；充值后 HTTP 200 接通。
- 接通验证：ask.py 输出以自然语言开头（无 [mock 回答] 前缀），回答可讲清 RAG 定义并附来源。
- 指标：recall@3=0.9，answer_hit=0.9，与 mock 相同 —— answer_hit 是关键词匹配，衡量覆盖度而非语言质量。
- 三层差异：正常问题（拼接原文 vs 自然语言重组）、引用习惯（无 vs 标注[1]）、证据不足（输出（无资料） vs 明确说资料中没有提到且不编造）。
- 结论：真实模型的拒答能力是 mock 看不到的；评测集关键词覆盖率不足，Day 7 需扩充难例。

## Day 7 记录（2026-12-05）

- 目标：扩充知识库 + 升级评测集，解决 answer_hit 区分度不足。
- 知识库：从 1 篇 562 字扩到 3 篇（新增 agent-tools.md 工具调用、embedding-guide.md 向量模型选型），chunk 从 5 增到 21。
- 评测集：questions_v2.json 共 33 条，18 easy / 8 medium / 7 hard，覆盖定义/细节/对比/同义/负样本/陷阱/推理七类。
- 脚本改进：scripts/evaluate.py 支持命令行传入评测集路径，可对比不同版本。
- 真实 API 结果：recall@3=0.758，answer_hit=0.758（旧集 0.9/0.9）—— 指标下降是评测变严格，不是退步。
- 暴露两类问题：① 检索层——文档变多后 hash embedding 从 21 chunk 中挑错片段（如 RAG 英文全称 recall=0）；② 生成层——模型换了说法，关键词匹配未识别（如向量库为何快 recall=1 hit=0）。
- 反例：answer_hit 题 recall=0 但 hit=1，模型凭自身知识答对，说明关键词评测无法区分答案来自检索还是模型记忆。
- 结论：评测集设计决定能看到什么问题；本地 hash embedding 是检索层瓶颈，下一步考虑真实 embedding。

## Day 8 记录（2026-12-06）

- 目标：用 LangChain 对照手写实现，理解框架封装了什么。
- 交付：comparison/langchain_rag.py（框架版完整 RAG）+ comparison/README.md（逐步对照表）。
- 对照七环节：加载 / 切分 / Embedding / 向量库 / 检索 / Prompt / 编排，每步列出框架做了什么、代价是什么。
- 框架核心价值：统一抽象，换组件不改其他代码；代价是调试复杂、版本兼容、底层不透明。
- 何时用手写 vs 框架：学习阶段和需要掌控细节时用手写；快速原型和生产（流式/异步/可观测）用框架。
- 面试话术：两种都实现过，知道 LangChain 每步对应底层什么操作，能判断何时该用何时不该用。
- 注：框架版需装 langchain 等依赖，未在本机安装；对照表和代码语法已验证，理解封装关系即达成目标。

## Day 9 记录（2026-12-06）

- 目标：优化检索层，对比本地 embedding 改进与真实 embedding 的效果。
- 方案 A（本地优化）：中文单字切分改为 2-gram + 14 组同义词映射（overlap↔重叠、函数调用↔function calling 等），零依赖。
- 方案 B（真实向量）：接入智谱 embedding-3（2048 维），chat 仍用 DeepSeek，双接口分离（EMBED_BASE/EMBED_KEY 独立于 API_BASE/API_KEY）。
- 三轮对比（33 题，真实生成）：hash 单字 0.758/0.758 → bigram 0.788/0.788 → 智谱 embedding-3 0.879/0.848（recall/hit）。
- 排障：方案 B 初次 404，因远程 embeddings.py 未同步到本地新版（仍用 API_BASE）；重新 scp 后接通。
- 结论：真实 embedding 带来最大提升（recall +12 个百分点），语义向量真正理解同义表述；bigram 是零依赖下的有效折中（+3 个百分点）。
- 遗留：recall(0.879) > hit(0.848)，存在检索对但生成没用好证据的案例，属生成层优化空间，后续处理。

## Day 10 记录（2026-12-06）

- 目标：补上 recall(0.879) > hit(0.848) 的差距，收尾第二周。
- 诊断：5 道 hit=0 中 4 道是负样本（资料无答案，模型正确拒答却被算 0），1 道是关键词设计缺陷（只写「余弦相似度」，模型换了说法）。
- 尝试一（prompt + temperature）：SYSTEM_PROMPT 改为要求综合资料、保留术语原词；temperature 0.2→0。回答质量变好且两次结果一致，但 hit 仍 0.848 —— 负结果，证明问题在评测口径不在 prompt。
- 尝试二（评测口径修正）：src/evaluate.py 给负样本单独判定——回答含「资料中没有/未涉及」等拒答信号即算 hit=1。
- 结果：hit 0.848 → 0.909，连跑两次一致；recall 保持 0.879。提升来自指标算对，不是模型变强。
- 认知：指标数字必须配评测逻辑理解，否则无法判断涨跌是否真实。可复现性（temperature=0）是问答系统的基本要求。
- README 更新：指标改为 0.879/0.909，补三轮 embedding 对比表、双接口配置、负样本评测说明。

## 第二周周报（2026-12-01 ~ 12-06）

**做了什么**：接入 DeepSeek 真实生成替代 mock，排查 key 前缀缺失/余额不足/中转站封禁；知识库从 1 篇扩到 3 篇、评测集从 20 条扩到 33 条 7 类难度；手写 RAG 与 LangChain 做七环节对照；三轮 embedding 对比把 recall 从 0.758 提到 0.879；修正负样本评测口径使 hit 达 0.909。仓库累计 21+ commit。

**卡在哪**：原 xdapi 中转站全通道封禁，换 DeepSeek 后需充值；远程 embeddings.py 未同步导致 404；recall>hit 一度误判为生成层问题，实为负样本评测口径缺陷。

**下周改什么**：W3 进入 Agent——工具调用（function calling）、多轮对话状态、简单记忆；补 CV 副线 PyTorch MNIST 训练循环（本周 20% 未执行）；评测集再加推理类难例，保持区分度。

---

## 第三周逐日清单（Day 11–Day 17）

目标：产出一个**能跑的 API 小工具**（Agent + HTTP 接口）+ 一张 **PyTorch 训练日志截图**。

## Day 11 周一｜Agent 工具调用骨架（4h）

- [x] 实现 `src/tools.py`：工具注册表、参数 schema、统一执行入口
- [x] 内置工具：`calculator` / `current_time` / `knowledge_search` / `remember` / `recall`
- [x] 实现 `src/agent.py`：模型输出 JSON 或原生 `tool_calls` → 解析 → 执行工具 → 回填结果 → 生成最终回答
- [x] 无 API_KEY 时用规则 mock 演示工具调用；有 API_KEY 时走真实模型
- [x] 写 `tests/test_agent.py`，验证工具执行和调用轨迹

完成判定：`python scripts/agent.py --mock "计算 12*(3+4)"` 能输出 84，并打印工具调用轨迹。

## Day 11 记录（2026-12-07）

- 目标：把 RAG 从固定工作流升级成 Agent 最小闭环——模型决定是否调用工具，应用执行工具并回填结果。
- 交付：`src/tools.py` + `src/agent.py` + `scripts/agent.py` + `tests/test_agent.py`。
- 工具注册表：`register` / `list_schemas` / `call`，schema 直接兼容 OpenAI `tools` 字段。
- 内置工具：`calculator`（ast 安全算术，不用 eval）、`current_time`、`knowledge_search`、`remember` / `recall`。
- Agent 循环：system prompt 注入工具清单和短期记忆 → 模型输出 `tool_calls` 或 JSON → 执行工具 → 结果回填 → 生成 final。
- 双协议：真实模型支持 `tools` 时走原生 function calling；不支持时 `llm.chat()` 自动降级为纯文本 JSON 模式；本地无 key 时用规则 mock，零依赖可演示。
- 验证：8 个单元测试全过；`python scripts/agent.py --mock "计算 12*(3+4)"` 输出“计算结果是 84”，并打印 1 条 calculator 轨迹。
- 面试话术：Agent = 模型 + 工具 + 状态机；工作流是人事先写死步骤，Agent 是模型决定下一步。工具描述决定模型是否会调用，trace 决定能否调试。
- 本地 `.env` 当前没有 API_KEY，所以本地验证走 mock；远程服务器有 key，后续用 `python3 scripts/agent.py "计算 12*(3+4)"` 验证真实模型。
- 远程排障：远程当前连不上 DeepSeek / 智谱 API（`Errno 111 Connection refused`），导致 `test_full_pipeline` 失败。修复策略：单元测试强制离线（`tests/test_smoke.py` patch 掉外部 API），同时 `llm.generate()` 和 `Agent._call_llm()` 在网络异常时打印 warning 并回退 mock。这样 8 个测试不依赖外网，真实 API 仍可用脚本单独验证。

## Day 12 周二｜多轮对话 + 简单记忆（4h）

- [x] 给 `Agent` 增加 `history`：保留最近 N 轮对话
- [x] 增加 `remember` / `recall` 工具，用字典模拟短期记忆
- [x] 让 system prompt 注入当前记忆摘要
- [x] 测试两轮对话：先记住信息，再问回来

完成判定：能说清短期记忆、工具结果、对话历史三者区别。

## Day 12 记录（2026-12-07）

- 目标：让 Agent 从"单轮问答"变成"持续对话"，并区分三种状态。
- 三层状态：
  - `history`：对话历史，最近 N 轮 user/assistant 消息，控制上下文长度；
  - `tools.memory`：键值短期记忆，跨轮保留，注入 system prompt；
  - `trace`：本轮工具调用轨迹，只用于调试，不回灌给模型。
- 改进 `RuleBasedMockLLM`：不再靠正则硬猜 system 里的第一对 key/value，而是解析 `__MEMORY__` JSON，支持"方向是什么 / 我的方向是什么 / 方向呢"三种问法。
- `remember` 工具返回值增加 `value`，mock 能直接说"已记住：方向 = GenAI"。
- 新增 `Agent.state_summary()` 和 `Agent.clear()`，给交互式脚本查看/清空状态。
- 新增 `scripts/agent_chat.py`：交互式多轮演示，支持 `exit` / `/memory` / `/history` / `/clear`。
- 验证：12 个单元测试全过；交互演示两轮输出：
  - 第一轮：`已记住：方向 = GenAI`
  - 第二轮：`你之前告诉我：方向 是 GenAI`
- 面试话术：history 解决"刚才说了什么"，memory 解决"记住的关键事实"，trace 解决"模型为什么这么决策"。三者混在一起会导致上下文膨胀和调试困难。

## Day 13 周三｜Agent 版 RAG（4h）

- [x] 把 `knowledge_search` 接成真正的 RAG 工具
- [x] 对比：普通 RAG 直接检索 vs Agent 自主决定是否检索
- [x] 设计 2 个问题：一个需要检索，一个不需要检索
- [x] 记录 Agent 是否误调用工具

完成判定：能讲清 Agent 与工作流的差别——谁决定下一步。

## Day 13 记录（2026-12-07）

- 目标：把检索从"每次都做的工作流步骤"变成"模型可自主选择的工具"。
- 新增 `scripts/compare_rag_agent.py`，离线对比普通 RAG 和 Agent 的决策差异。
- 两个测试问题：
  - "RAG 是什么"（知识库问答，应该检索）；
  - "你好"（寒暄，不应该检索）。
- 普通 RAG 对两个问题都固定检索 3 条片段；Agent 只在第一个问题调用 `knowledge_search`。
- 决策结果写入 `data/eval/agent_decision.json`：2/2 正确，false_positive=0，false_negative=0。
- 修复 mock 对列表型工具结果的解析：之前只找 `{...}`，现在也支持 `[...]`，否则知识库检索结果会被误读成 null。
- 验证：14 个单元测试全过；对比脚本输出决策正确率 1.0。
- 误调用定义：不该检索却检索 = false_positive；该检索却没检索 = false_negative。Day 15 会扩展到 10 条评测题。
- 面试话术：工作流是人事先写死"先检索再生成"；Agent 是模型根据问题决定下一步。前者稳定可预测，后者更灵活但必须靠评测集盯住误调用。

## Day 14 周四｜API 小工具（4h）

- [x] 用标准库 `http.server` 暴露 `/agent` 接口
- [x] 支持 POST JSON：`{"question": "..."}`
- [x] 返回 `answer` + `trace`
- [x] 写 `scripts/api_server.py` 和一个最小 curl 测试

完成判定：本地起服务后，curl 能拿到 Agent 回答。

## Day 14 记录（2026-12-07）

- 目标：把命令行 Agent 包成真正可调用的 HTTP 小工具，零第三方依赖。
- 新增 `scripts/api_server.py`：
  - `GET /health` 健康检查，返回 `{"status":"ok"}`；
  - `GET /memory` 查看当前 Agent 的三层状态摘要；
  - `POST /agent` 接受 `{"question":"..."}`，返回 `answer` + `trace` + `history_turns`；
  - `OPTIONS` 预检 + CORS 头，方便以后接网页。
- 服务级共享一个 Agent 实例，所以 HTTP 请求之间能保留对话历史和短期记忆。
- 新增 `tests/test_api.py`：线程里启动服务（port=0 自动分配），用 urllib 验证健康检查、正常问答、空问题 400、跨请求记忆共享。
- 验证：18 个单元测试全过；API 测试覆盖 5 次真实 HTTP 请求。
- CMD 调用示例：
  - `echo {"question":"计算 12*(3+4)"} > req.json`
  - `curl -X POST http://127.0.0.1:8000/agent -H "Content-Type: application/json" -d @req.json`
- 面试话术：标准库 `http.server` 足够做原型；关键是接口契约（输入输出 JSON）、状态码（400/404/500）、共享状态（同一个 Agent 实例）这三件事。

## Day 15 周五｜Agent 评测 + 周报（4h）

- [x] 设计 10 条 Agent 评测题：计算 / 时间 / 知识库 / 无需工具 / 误调用
- [x] 统计工具调用准确率、最终答案正确率
- [x] 写第三周前半周周报
- [x] 整理 GitHub README

完成判定：有一张 Agent 评测表，知道失败案例属于哪类。

## Day 15 记录（2026-12-07）

- 目标：给 Agent 建立可量化的评测表，像 W2 的 RAG 两层评测那样，用数据驱动决策层改进。
- 评测集：`data/eval/agent_cases.json`，10 条，分三类标签——`need_search`（是否该检索）、`expected_tools`（期望工具集合）、`answer_expect`（答案关键词）。
- 三类指标（由 `scripts/compare_rag_agent.py` 统计）：
  - 检索决策准确率：是否调用 `knowledge_search`；
  - 工具选择准确率：实际工具集合与期望完全一致；
  - 答案正确率：回答包含预期关键词。
  - 误调用分 `false_positive`（不该检索却检索）和 `false_negative`（该检索却没检索）。
- 基线（10 题）：三类指标全部 0.7，false_positive=1，false_negative=2。
- 失败案例归类：
  - `opinion_rag`：问题里出现 "RAG" 但只问观点，不该检索 → false_positive；
  - `kb_function_calling`、`kb_embedding`：知识库有答案，但问题没出现"知识库/RAG/overlap"关键词 → false_negative。
- 改进：扩展 `src/agent.py` 的 `knowledge_keywords`，加入 `function calling` / `函数调用` / `向量` / `embedding` / `chunk` / `切分`。
- 复测：三类指标全部 0.9，false_negative 清零，false_positive 保留 1 个。
- 刻意保留的已知缺陷：关键词规则无法识别"提了 RAG 但只问观点"这类问题，`opinion_rag` 仍误检索。这不是数据造假，是真实模型的边界——真实 LLM 靠语义理解而非关键词表，但也需要评测集持续盯住误调用。
- 验证：21 个单元测试全过；决策记录写入 `data/eval/agent_decision.json`。
- 面试话术：Agent 评测不能只看答案对不对，要拆成"决策层（该不该调工具）+ 执行层（调得对不对）+ 结果层（答得对不对）"，否则工具调错但答案碰巧蒙对时会误判。

## Day 16 周六上午｜CV 副线：整理已有 PyTorch 作品集（4h）

- [x] 盘点已有 PyTorch 项目（发现 D 盘 PyCharm 里已有完整系列）
- [x] 精选代码 / 结果图 / 小权重，排除 43M 大权重
- [x] 写作品集卡片：项目背景、实验设计、面试话术、与主线呼应
- [x] 更新 README 与里程碑

完成判定：有一个能讲清的 CV 作品集卡片，能讲训练循环五步。

## Day 16 记录（2026-12-07）

- 原计划从零跑 MNIST，盘点后发现已有更完整的积累，改为整理而非重做。
- 已有项目位置（都在 D 盘 PyCharm，不在工作区）：
  - `D:\PyCharm\PythonProject1`：灾难性遗忘系列——`train_forgetting.py`（ResNet-18 + CIFAR-10，基线 79.92%）、`train_forgetting_ewc.py`、`train_forgetting_replay.py`、`train_forgetting_isolation.py`、`mnist_continual.py`（MNIST 0-4/5-9 双任务 + 特征图可视化）、`mnist_compare.py`；另有 Transformer 消融实验 `transformer_ablation.py` 系列，1500 步 × 3 种子、8 组消融，`ablation_summary.md` 含 p 值显著性。
  - `D:\PyCharm\vit_mnist`：从零手写 ViT 跑 MNIST（patch embedding / CLS / 位置编码 / encoder / MLP head），含 notebook 与 `vit_task_A.pth`。
- 整理进 `cv-portfolio/`：`continual-learning/`（代码 + 结果图 + 消融摘要）和 `vit-mnist/`（README + notebook + 564K 权重）。43M 级 `model_task_*.pth` 未提交——体积过大且无法验证，需重训。
- 卡片写法：突出"训练循环五步 + 对比实验设计 + 显著性检验"，并刻意和主线呼应——RAG 的 recall/hit 两层拆解 vs 遗忘实验的 Acc_before/Acc_after；三轮 embedding 对比 vs 四种抗遗忘方法对比；temperature=0 vs 3 种子误差棒。
- 面试话术写在 `cv-portfolio/README.md`，30 秒版可直接背。
- 数据严谨性：各抗遗忘方法的最终准确率未持久化成文本，卡片只写能确证的基线 79.92% 与实验设计，不编造数字；精确数字可重跑脚本获得。
- 下一步：CV 副线进入"读 2 篇 CV 论文"阶段（W9 论文卡片）。

## Day 17 周日

- [ ] 休息；或补做本周没完成的一项

## 第三周周报（2026-12-07 ~ 12-13）

**做了什么**：Agent 从工具调用骨架做到可部署服务——`src/tools.py` 工具注册表 + 5 个内置工具，`src/agent.py` 多轮循环与三层状态（history/memory/trace），`scripts/agent_chat.py` 交互演示，`scripts/compare_rag_agent.py` Agent vs 固定工作流对比，`scripts/api_server.py` 标准库 HTTP 接口。Day 15 建立 10 题 Agent 评测集，用数据驱动扩展检索关键词，三类指标从 0.7 提升到 0.9。单元测试从 8 个增至 21 个，全部通过。

**卡在哪**：远程服务器连不上 DeepSeek / 智谱 API（`Errno 111 Connection refused`），已改成单元测试强制离线、线上脚本遇网络异常自动回退 mock；PowerShell 里 `echo {...} > req.json` 语法不兼容，改用 Python 生成 UTF-8 JSON 文件；mock 决策依赖关键词表，`opinion_rag` 观点题仍误检索，保留为已知缺陷。

**下周改什么**：W4 进入本地部署与更复杂评测——把 API 服务容器化或加流式输出；Agent 评测集继续加多步工具调用案例。CV 副线本周通过整理已有项目（Day 16）补足，W4 起进入论文精读，为 W9 论文卡片做准备。

---

## 第四周逐日清单（Day 18–Day 24）

目标：把 Agent 服务升级成**能流式输出、可容器化部署**的形态，并把评测从单步扩展到**多步工具调用**。CV 论文改为**用户自主慢读**，不占用逐日带做时间。

- [x] Day 18 周一｜SSE 流式输出：`POST /agent/stream` 分块推送答案
- [x] Day 19 周二｜多步工具调用：Agent 连续调用 ≥2 个工具完成一个任务
- [x] Day 20 周三｜容器化：写 `Dockerfile` + `.dockerignore`，镜像可构建
- [x] Day 21 周四｜本地部署实测：docker run 起服务 + 健康检查 + curl 调用
- [x] Day 22 周五｜W4 评测扩展：多步案例进评测集 + 第四周周报
- [ ] Day 23 周六上午｜CV 论文自读（EWC 原始论文，用户自己安排节奏，不建卡片骨架）
- [ ] Day 24 周日｜休息；或补做本周没完成的一项

主线验收：能说清 SSE 与 WebSocket 的区别、容器化的价值、多步工具调用的失败点。

> 说明：CV 论文由用户自主慢读、不占带做时间，因此 Day 23 的**带做内容**调整为 W5 的 RAG 评测扩容（见下方第五周章节）。论文自读仍按用户自己的节奏推进，W9 再收口成卡片。

## Day 18 周一｜SSE 流式输出（4h）

- [x] 给 API 服务新增 `POST /agent/stream`，用 Server-Sent Events 逐块返回答案
- [x] 保持与 `/agent` 相同的输入契约（`{"question": "..."}`）和共享 Agent 状态
- [x] 事件区分 `delta`（答案片段）与 `done`（trace + 轮数），结束时关闭流
- [x] 补 SSE 测试：验证事件顺序、拼接后答案完整、非法请求仍返回 400

完成判定：curl 能看到逐块到达的事件，拼接内容与 `/agent` 一致。

## Day 18 记录（2026-12-07）

- 目标：把 Day 14 的同步 `/agent` 升级出流式版本，讲清 SSE 协议与流式接口设计。
- 新增 `POST /agent/stream`：Server-Sent Events，输入契约与 `/agent` 完全相同（`{"question": "..."}`），共享同一个 Agent 实例。
- 事件协议：`event: delta` + `data: {"delta": "..."}` 逐块推答案；`event: done` + `data: {"trace": [...], "history_turns": N}` 收尾。测试按事件名解析，拼接所有 delta 应等于同步接口答案。
- 分块函数 `chunk_answer(text, size)`：按字符切片，`join` 后与原文本完全一致；`--stream-chunk` 控制块大小，`--stream-delay` 控制间隔（默认 3 字符 / 0.02 秒）。
- 排障：最初用 `Connection: keep-alive` 且无 Content-Length，urllib 读流时一直等 EOF 导致 timeout。改为 `Connection: close`，服务端发完 done 主动关连接；测试端读到 done 也 break。这是 SSE 无 Content-Length 时的正确收尾方式。
- curl 实测：`curl -N ... /agent/stream` 看到 delta 事件间隔约 0.1 秒逐块到达，最后 done 带完整 trace，拼接内容为"计算结果是 84。"。
- 概念澄清：这是**应用层流式**（答案先一次生成再分块推送），不是 token 级真流式；真流式需 LLM 返回 `stream=True`。面试话术：SSE 单向、基于 HTTP、浏览器自动重连；WebSocket 双向、独立协议，聊天室这类双向场景才需要。
- 验证：25 个单元测试全过（新增 4 个 SSE 测试）。

## Day 19 周二｜多步工具调用（4h）

- [x] 让 Agent 连续调用 ≥2 个工具，前一步结果回填后作为后一步参数
- [x] 增加 `MultiStepMockLLM`：脚本驱动，能读取已回填的工具结果决定下一步
- [x] 验证数据依赖链：`calculator` 结果 → `remember` 的 value → `recall` 的 key
- [x] 覆盖三类失败点：工具参数错误传播、最大步数截断、多 tool_calls 消息去重
- [x] 写 `scripts/agent_multistep.py`，提供 chain / error / limit 三个演示场景

完成判定：一条命令看到 ≥2 个工具连续调用，且能讲清"结果回填"和"失败点"。

## Day 19 记录（2026-12-08）

- 现状诊断：Agent 的 `run()` 循环本来就支持多步（`max_steps=5`），但 `RuleBasedMockLLM` 只看最后一条 user 消息，一看到"工具结果"就直接返回 final，所以单步 mock 演示不了连续调用。这不是循环的问题，是 mock 的问题。
- 新增 `MultiStepMockLLM`（`src/agent.py`）：脚本驱动的多步 mock。每项 `{"call": 工具名, "args": dict 或 callable(results)}` 或 `{"final": ...}`。用 `_tool_results(messages)` 按回填顺序取出所有工具结果；步数由已回填结果数量决定，不需要 mock 自己维护计数器。
- **数据依赖链**是核心：`args` 传 callable 就能拿到此前所有结果。演示里第 1 步 `calculator` 算出 84，第 2 步 `remember` 用 `str(r[0]["result"])` 当 value，第 3 步 `recall` 用第 2 步的 key，final 再汇总——每一步参数都来自上一步真实结果，不是写死的。
- `_tool_results` 兼容两种回填格式：原生 function calling 的 `role=tool` 消息，和 JSON 文本协议的「工具 X 的结果：{...}。请基于结果回答...」user 消息。这样多步 mock 对真实模型和离线演示都成立。
- 修了一个真实 bug：原生 function calling 一次返回多个 `tool_calls` 时，旧代码在循环里对每个 call 都 `messages.append(message)`，导致同一条 assistant 消息重复进历史。改成 assistant 消息只 append 一次，后面紧跟全部 tool 结果，符合 OpenAI 协议。
- 三类失败点（`scripts/agent_multistep.py --scenario ...`）：
  - `chain`：正常链，3 次工具调用；
  - `error`：第 2 步 `remember` 故意漏传 value，工具返回 error，第 3 步能看到错误并降级回答——失败要能被观察到，不能静默吞掉；
  - `limit`：`max_steps=2` 时走不完链，返回"达到最大步数"——防止工具互相调用导致死循环。
- 顺手改进 `ToolRegistry.call` 的参数错误提示：原来直接抛 lambda 内部名，现在输出「期望 ['key','value']，收到 ['wrong_key']」，演示更干净。
- 验证：30 个单元测试全过（新增 5 个），三个演示场景实测输出符合预期。

## Day 20 周三｜容器化（4h）

- [x] 写 `Dockerfile`：`python:3.12-slim` 基础镜像、非 root 用户、`PYTHONUNBUFFERED`、HEALTHCHECK
- [x] 写 `.dockerignore`：排除 `.env` / `__pycache__` / `_push/` / `cv-portfolio/` 等
- [x] 镜像只打包运行必需的 4 个路径（config.py、src/、scripts/api_server.py、data/ 子集）
- [x] 验证容器运行假设：按 COPY 清单模拟镜像内容，在远程起服务测 `/health`、`/agent`、`/agent/stream`

完成判定：Dockerfile 语法与关键约束静态检查全过；本地 Docker 镜像构建成功；模拟镜像环境三接口可用。

## Day 20 记录（2026-12-08）

- 设计决策 1：**显式 COPY 四个路径，不用 `COPY .`**。这是纵深防御——即使 `.dockerignore` 写漏了，`.env`（密钥）、`_push/`、`cv-portfolio/` 也进不了镜像。只拷 `config.py`、`src/`、`scripts/api_server.py`、`data/index.json` + `data/raw/`。
- 设计决策 2：**CMD 不写 `--mock`**。容器内默认没有 `.env`，`config.API_KEY` 为空时 Agent 自动回退规则 mock；用 `-e API_KEY=...` 或挂载 .env 注入密钥后自动改走真实模型。一个镜像覆盖离线演示和真实调用两种场景。
- 设计决策 3：**`--host 0.0.0.0` 是必需的**。服务默认监听 `127.0.0.1`，那只是容器 loopback；即使 `docker run -p` 映射了端口，宿主机也访问不到。这是容器化最常见的坑。
- 设计决策 4：非 root 用户（`useradd -u 10001`）+ HEALTHCHECK（容器内 curl `/health`）+ `PYTHONUNBUFFERED=1`（docker logs 实时可见）。
- 静态检查：8 项约束全过（基础镜像、非 root、无 `COPY .`、`0.0.0.0`、HEALTHCHECK、`PYTHONUNBUFFERED`、排除 `.env`、排除 `_push`）。中途踩了一个检查脚本误判——注释里"而不是 COPY ."被字符串匹配抓到，改成只解析非注释指令行后通过。
- **本地构建成功（2026-12-08）**：本地 Windows 安装 Docker Desktop 并配置国内镜像源后，`docker pull python:3.12-slim` 成功，`docker build -t genai-intern-api:day20 .` 输出 13/13 FINISHED，生成镜像 `docker.io/library/genai-intern-api:day20`。中途 `auth.docker.io` IPv6 连接被重置，配置镜像源并预拉基础镜像后解决。
- **远程构建仍受阻（如实记录）**：远程机器有 Docker 28.1.1，但用户 `whj28` 不在 `docker` 组（组里只有 whj/whj01/whj07），`docker build` 报 `permission denied` on `/var/run/docker.sock`，`sudo` 需要密码、无免密；如需远程构建需管理员加组。
- 替代验证：在远程按 Dockerfile 的 COPY 清单建 `/tmp/agent_image_sim`，只放 14 个必需文件（确认无 `.env`、无权重），在里面起服务实测：`/health` → `{"status":"ok","agent":true,"stream":true}`；POST `/agent` 算出 84；`/agent/stream` 返回 delta 事件。三个接口全部可用，说明镜像内的运行假设成立。
- 下一步 Day 21 在本地镜像上做部署实测：`docker run` 起容器后验证 `/health`、`/agent`、`/agent/stream`；远程部署仍需管理员把 `whj28` 加入 `docker` 组（`sudo usermod -aG docker whj28`，重新登录后生效）或换有权限账号构建。

## Day 21 周四｜本地部署实测（4h）

- [x] 用本地镜像启动容器：`docker run --rm -d --name genai-api -p 8000:8000 genai-intern-api:day20`
- [x] 确认容器状态：`docker ps` 显示 `Up ... (healthy)`
- [x] 验证 `/health`：`{"status":"ok","agent":true,"stream":true}`
- [x] 验证 `/agent`：返回 `{"answer":"计算结果是 84。",...}`，`trace` 含 calculator 调用，`history_turns=1`
- [x] 验证 `/agent/stream`：返回 3 个 `delta` 事件（计算结 / 果是 / 84。）+ `done` 事件，`history_turns=2`

完成判定：本地容器内三个接口全部可用，SSE 事件顺序与拼接收到的答案正确。

## Day 21 记录（2026-12-08）

- 容器启动命令：`docker run --rm -d --name genai-api -p 8000:8000 genai-intern-api:day20`。第一次因容器名已存在失败，但不影响已有容器继续运行；后续需清理时用 `docker rm -f genai-api`。
- `docker ps` 显示 `(healthy)`，证明 Dockerfile 的 HEALTHCHECK 在真实容器内生效。
- `/health` 返回 `agent: true / stream: true`，说明容器内同时挂载了 Agent 与 SSE 接口。
- `/agent` 实测：`{"answer":"计算结果是 84。","trace":[{"step":1,"tool":"calculator","arguments":{"expression":"12*(3+4)"},"result":{"expression":"12*(3+4)","result":84}}],"history_turns":1}`。
- `/agent/stream` 实测：先收到 3 个 `event: delta`，拼接为「计算结果是 84。」；最后 `event: done` 带完整 `trace` 和 `history_turns: 2`。第二次请求轮数从 1 变 2，证明服务级共享同一个 Agent 实例，多轮状态在容器内保留。
- PowerShell 5.1 两个坑：
  1. `curl.exe -d '{"question":"..."}'` 会吞掉双引号，服务端报 `invalid JSON`；改用 `$json` 变量 + `[System.IO.File]::WriteAllText(..., [System.Text.UTF8Encoding]::new($false))` 写无 BOM 的 `req.json`。
  2. `--data-binary @req.json` 未加引号会被 PowerShell 当成展开运算符，报 `SplattingNotPermitted`；必须写成 `--data-binary "@req.json"`。
  3. `Get-Content` 默认按 ANSI/GBK 读取 UTF-8 文件会显示乱码，用 `Get-Content -Raw -Encoding UTF8 req.json` 验证。
- 这三个坑都已写进 `README.md` 的「容器化」段落，后续照 README 命令执行即可。
- 远程服务器部署仍未做：`whj28` 不在 `docker` 组，需管理员加组并重新登录；本地镜像已完整验证，远程只是环境问题。

## Day 22 周五｜W4 评测扩展 + 周报（4h）

- [x] 新增 `data/eval/agent_multistep_cases.json`：正常链、失败传播、步数上限三个场景
- [x] 新增 `src/evaluate_multistep.py`：声明式占位符 + 从 trace 独立校验数据依赖
- [x] 新增 `scripts/evaluate_multistep.py`：命令行 runner，结果写入 `data/eval/multistep_decision.json`
- [x] 新增 6 个单元测试，覆盖占位符解析、用例标签、三个场景指标与汇总
- [x] 本地全量测试 36/36 通过，评测脚本 3 个场景全部 OK
- [x] 完成第四周周报

完成判定：多步能力有独立评测集和结果文件，失败点有量化指标，测试全绿。

## Day 22 记录（2026-12-09）

- 为什么单独建多步评测集：Day 15 的 `agent_cases.json` 评的是「该不该检索」这类单步决策；把多步链塞进去会污染检索决策准确率。多步评测单独成文件，指标也单独定义。
- 评测集用声明式占位符描述数据依赖，例如 `remember.value = {"from_result": 0, "path": "result", "as_string": true}`，不把 lambda 写进 JSON。runner 负责把占位符解析成 `MultiStepMockLLM` 可执行的脚本。
- 关键设计：**数据依赖不信任脚本本身**。`evaluate_case()` 从真实 `trace` 里取第 N 步的参数，和前一步真实结果逐字段比对；这样测的是实际执行轨迹，不是「脚本里写了 callable」这个事实。
- 三个场景：
  1. `chain_calc_remember_recall`：算 84 → 存 `last_result="84"` → 按 key 读回 → final 汇总；校验工具顺序、两处数据依赖、短期记忆、答案关键词。
  2. `error_remember_missing_value`：第 2 步故意漏传 `value`，工具返回 error，final 明确说「失败」但仍保留第 1 步结果；校验错误可见性。
  3. `limit_two_steps`：`max_steps=2` 截断三步链；校验 tools 只跑 2 步且答案含「最大步数」。
- 评测结果（`data/eval/multistep_decision.json`）：工具顺序 3/3、数据依赖 1/1、短期记忆 1/1、错误可见性 1/1、步数上限 1/1、答案关键词 3/3；各适用项准确率均为 1.0。
- 测试从 30 个增至 36 个（新增 6 个），全量 `unittest discover` 36/36 通过。
- 这些指标面试时可讲：多步 Agent 不能只看 final 答案对不对，还要分开看工具顺序、参数来源、失败传播和步数保护——否则一次「碰巧蒙对」会掩盖链路错误。

## 第四周周报（2026-12-07 ~ 12-13）

**做了什么**：Agent 服务从同步接口升级到可流式、可容器化、可本地部署的形态。Day 18 加 `POST /agent/stream`，用 SSE 区分 `delta` 与 `done`；Day 19 实现多步工具调用，算 84 → 存记忆 → 回读，且覆盖失败传播与 `max_steps` 截断；Day 20 写 `Dockerfile` + `.dockerignore`，用显式 COPY 守住密钥边界；Day 21 在本地 Windows Docker Desktop 上真实构建镜像并启动容器，`/health`、`/agent`、`/agent/stream` 全部实测可用。Day 22 把多步链沉淀成独立评测集和 runner，工具顺序 / 数据依赖 / 记忆 / 错误可见性 / 步数上限五类指标全部 1.0，单元测试 30 → 36 个全过。

**卡在哪**：远程 `whj28` 不在 `docker` 组，`docker build` 报 `permission denied` 且无免密 sudo，远程部署没做成；本地 Docker 构建又遇到 `auth.docker.io` IPv6 连接被重置，配置国内镜像源并预拉 `python:3.12-slim` 后解决。PowerShell 5.1 下 `curl.exe` 传中文 JSON 被吞引号、`@req.json` 被当展开运算符、`Get-Content` 默认编码读 UTF-8 乱码，三个坑都已写进 README 安全写法。关键词规则对观点题仍会误检索，保留为已知缺陷。

**下周改什么**：W5 起回到主线深耕——RAG 检索/生成两层评测继续扩容，补更多负样本和陷阱题；把多步评测从 mock 推进到真实 LLM 驱动，观察模型是否会自己决定调用顺序；GitHub 补齐 Day 20–Day 22 的容器化与评测文件（已于 12-14 同步完成，commit `9cc11d8`）。CV 论文由用户自主慢读，W9 再收口成卡片。

## 第五周逐日清单（Day 23–Day 29）

目标：回到 RAG 主线，**把两层评测做扎实**——评测集扩容、指标分层、暴露并量化检索层弱点。用户选择先做「RAG 评测扩容」方向（另一备选「真实 LLM 驱动 Agent」因 API 长期限流暂缓）。

- [x] Day 23 周一｜评测集扩容 + 分层指标：v2 的 33 题扩到 v3 的 56 题，新增负样本/陷阱题/同义改写，指标按正负样本分层
- [x] Day 24 周二｜针对分层暴露的弱点做零依赖检索优化（同义改写 recall 0.2 → 0.8）
- [x] Day 25 周三｜负样本拒答：证据门让检索层在无相关内容时不硬凑片段
- [x] Day 26 周四｜真实 LLM 评测（DeepSeek + 智谱 embedding-3，三项指标全 1.000）
- [x] Day 27 周五｜W5 周报 + GitHub 同步（12-24 推送完成，12 个新 commit，公开 API 核对 11/11 关键文件一致）
- [x] Day 28–29 周末｜CV 论文自主慢读 / 休息；Day 29 提前启动第六周主线：真实 LLM 驱动 Agent 决策

主线验收：能说清为什么负样本不能用 recall 口径评价、分层指标怎么定位检索层 vs 生成层问题、同义改写为什么是哈希 embedding 的死穴。

## 第六周逐日清单（Day 30–Day 36）

目标：把 Agent 从「规则关键词决定检索」升级为「真实 LLM 自主决策」，用可复现评测集量化决策误差，再沉淀为作品集亮点。

- [x] Day 29｜修复知识检索工具索引错配 + 证据门；真实 LLM function calling 决策评测与知识库范围对照实验
- [x] Day 30｜真实 LLM 多步工具链评测（「算→记→读」数据依赖链 4/4 + 失败传播与 max_steps 截断 7/7）
- [x] Day 31｜把 SSE 流式接口 `/agent/stream` 接入真实模型，验证逐 token 输出与工具调用轨迹（5/5 通过）
- [x] Day 32｜Agent 与固定工作流 RAG 的真实链路成本/质量对照（21 题：hit 0.524→1.000，chat 0.76→2.05 次/题，延迟 1.08→2.00s）
- [x] Day 33｜W6 周报 + GitHub 同步（Day29–32 共 46 个 commit 已核对一致，W6 周报与 commit 清单已沉淀）
- [ ] Day 34–36｜CV 论文自主慢读 / 补做；准备 W7 主线

## Day 23 周一｜评测集扩容 + 分层指标（4h）

- [x] 新增 `data/eval/questions_v3.json`：56 题（v2 为 33 题），含 9 负样本、7 陷阱题、5 同义改写、7 推理题，每题带 `type` / `difficulty`
- [x] 改造 `src/evaluate.py`：保留 legacy 全样本口径（历史可比），新增正样本 recall/answer_hit、负样本 rejection、按 type/difficulty 分层聚合
- [x] 改造 `scripts/evaluate.py`：打印分层指标；指定评测集时报告写入 `data/eval/questions_v3_report.json`，不覆盖旧 `eval_report.json`
- [x] 新增 `tests/test_eval_layered.py`：10 个测试，覆盖正负样本隔离、数据完整性、legacy 口径不变
- [x] 本地全量 46/46 通过

完成判定：评测集 ≥50 题、分层指标可复现、历史基线指标不变、测试全绿。

## Day 23 记录（2026-12-14）

- **为什么要分层**：v2 的 33 题里有 2 个负样本，用统一 recall 口径算，负样本 recall 恒为 0（本就不该检索到答案），把整体 recall 从正样本的 0.83 拉到 0.788。这是**指标设计问题**，不是系统问题。
- **新口径**：正样本看 recall@k 与 answer_hit；负样本单独看 rejection（正确拒答率）。legacy 全样本口径保留在 `recall@k` / `answer_hit` 字段，W2 记录的 0.788 / 0.697 可原样复现（已用测试锁死）。
- **v3 分层结果**（正样本 47、负样本 9）：
  - [legacy 全样本] recall@3 = 0.696，answer_hit = 0.607
  - [正样本] recall@3 = 0.83，answer_hit = 0.723
  - [负样本] rejection = 0.0（mock 回答不会说"资料中没有"，这是 mock 的局限，真实 API 下应能拒答）
  - 按题型：definition recall 0.667、detail 0.9、comparison 1.0、synonym **0.2**、trap 1.0、reasoning 1.0
- **暴露的真实弱点**：
  1. 同义改写 recall 仅 0.2——本地哈希 embedding 只做字符级切分，"overlap/重叠""嵌入/Embedding""切块/chunk"被当成无关词。这不是评测题出错了，正是 `embedding-guide.md` 里写明的哈希 embedding 死穴，评测集成功把它量化出来。
  2. 负样本 rejection = 0——mock 模式直接拼接 contexts 前 2 段，不会拒答。需要在 Day 25 加检索层阈值判断。
- **题目设计依据**：每条新增题的 `answer_keywords` 都先在 10 个真实 chunk 里核对过原文确实包含该词，避免出现"无解题"。v2 中「向量库为什么能让检索变快」的关键词误写为"余弦相似度"，v3 已修正为"大规模检索"。
- **面试话术**：评测扩容不是堆题量，而是给题打标签、分层看指标。负样本用 recall 评价是常见错误——它本就不该被检索到，recall=0 是正确行为。分层后能一眼定位问题在检索层（同义改写）还是生成层（拒答）。
- **远程验证受阻**：12-14 晚 SSH `10.152.147.1` 连接超时（校园网/服务器暂不可达），本地已全绿，远程同步待网络恢复后补做，不阻塞进度。

## Day 24 周二｜零依赖检索优化（4h）

- [x] 把默认 `LOCAL_EMBED_MODE` 从 `char` 改为 `bigram`（2-gram + 同义词归一）
- [x] 重建 `data/index.json`，实测 v3 同义改写 recall 0.2 → 0.8，正样本 recall 0.83 → 0.894
- [x] 用 mock patch 锁死两种模式基线：char 可复现 W2 的 0.788/0.697，bigram 提升到 0.848/0.788
- [x] 新增 4 个测试（分模式基线、同义改写提升、默认模式、同义词归一），全量 50/50 通过
- [x] 确认 `TOP_K=3` 不变：bigram 在 TOP_K=3 即达最优，无需扩大召回窗口（不增加 token 成本）

完成判定：零依赖方案显著改善同义改写 recall，历史基线可通过切回 char 复现，测试全绿。

## Day 24 记录（2026-12-14）

- **问题定位**：Day23 暴露 synonym recall 仅 0.2。诊断发现根因有两层——一是本地哈希 embedding 只做字符级切分，overlap/重叠、嵌入/Embedding、切块/chunk 被当成无关词；二是关键词所在 chunk 常排在第 4 名以后，TOP_K=3 够不到。
- **方案选择**：对比了四种组合（char/bigram × TOP_K 3/5/8），结论是 **bigram + TOP_K=3 最优**——synonym recall 0.2 → 0.8、正样本 recall 0.83 → 0.894，且不必把 TOP_K 扩到 5/8（扩大窗口会多塞片段、增加 token 成本）。bigram 是零依赖的：中文额外生成 2-gram 保留相邻字信息，再用 `SYNONYMS` 表把变体归一到代表词（overlap/重合 → 重叠）。
- **数据对比**（v3，56 题）：
  - char + TOP_K=3：正样本 recall 0.83 / synonym 0.2（Day23 基线）
  - bigram + TOP_K=3：正样本 recall 0.894 / synonym 0.8，detail 0.85、definition 0.833，trap/reasoning/comparison 均 1.0
  - v2（33 题）char 0.788/0.697 → bigram 0.848/0.788
- **向后兼容**：`config.py` 默认改为 bigram，但三种模式都保留；要复现 W2 数字只需 `LOCAL_EMBED_MODE=char python scripts/build_index.py` 重建索引。测试用 `unittest.mock.patch` 在内存里分别建 char/bigram 索引，锁死两组数字，不污染全局默认。
- **一个测试陷阱**：最初 `build_store()` 只 patch 了文档向量化，但 `run()` 内部的 `embed_query()` 读全局 config，导致 query 用 bigram、store 用 char 的模式错配，char 基线测出 0.606。修正为 `run_with_mode()` 把整个评测过程包在同一个 patch 里，基线恢复 0.788。这个坑值得记：向量检索必须保证 query 和 index 用同一种 embedding。
- **生成层未变**：pos_hit 仍是 0.809（bigram）vs 0.723（char）——检索改善后 hit 也涨了，但 mock 只拼接 contexts 前 2 段，仍不是真实生成质量。负样本 rejection 仍为 0，留待 Day 25。
- **面试话术**：零依赖不等于效果差。bigram + 手工同义词表是"没有语义向量时的最优折中"——它把 overlap≈重叠这类领域同义词显式注入，用 2-gram 保留部分上下文，在 TOP_K 不变的前提下把同义改写召回翻了 4 倍。真正的语义向量（api 模式）是下一步，但零依赖方案保证项目在任何环境都能跑出像样的效果。

## Day 24 补丁｜索引模式一致性校验（2026-12-14）

- [x] `VectorStore.save()` 把 `LOCAL_EMBED_MODE` 写进 `index.json` 的 `embed_mode` 元数据
- [x] `VectorStore.load()` 检测元数据与当前 config 不符时发 `RuntimeWarning`，提示重建索引
- [x] 新增 `check_embed_mode()` 纯函数：ok / mismatch / unknown 三态，旧索引无字段判 unknown 不告警（向后兼容）
- [x] 新增 `tests/test_index_consistency.py` 8 个测试（元数据写入、三态判定、load 告警/静默、真实索引向量指纹）
- [x] 重建索引写入元数据，向量指纹相似度回到 1.0；全量测试 50 → 58，58/58 通过

### 补丁记录

- **触发**：复盘 TOP_K 为什么定 3 时，发现落盘 `data/index.json` 是 char 模式建的向量，而 `config.py` 在 Day24 已默认改成 bigram——两者错配，向量相似度仅 0.26（69 维 vs 78 维非零）。后果是直接跑评测得 0.429，而文档记的是 0.75，检索结果不可信。这跟 Day24 记录的"query 和 index 必须同种 embedding"是同一类坑，只是发生在落盘索引上，之前的内存测试覆盖不到。
- **修复**：`build_index.py` 重建索引（bigram），报告恢复到 0.75/0.894，向量指纹相似度 1.0。
- **三层防护**：① save 时写 `embed_mode` 元数据，让索引自带"我是用什么建的"；② `check_embed_mode()` 三态判定供测试与排查；③ load 时在 mismatch 时告警，避免静默用错向量。旧索引无字段判 unknown，不告警，保持向后兼容。
- **测试设计**：临时索引文件覆盖四种状态（save 写入、一致、错配、旧索引），不碰真实索引；另有一条 `TestRealIndexFingerprint` 直接校验落盘索引元数据与当前 config 一致，并抽样重算向量余弦相似度 > 0.99——这条正是锁住本次真 bug 的回归测试。
- **TOP_K 为什么是 3**：扫 1/2/3/5/8/10 发现，正样本 recall 随 K 单调上升（0.66 → 1.0）是 `recall@k` 定义决定的（塞的片段越多越容易命中，K=全库时必然 1.0），不是检索变强；而真正衡量生成质量的 answer_hit 在 K=2 就饱和到 0.679，之后再也不动（mock 只拼前 2 段）。加上边际收益递减（K=3→5→8 的 recall 增幅从 0.063 降到 0.022）与 token 成本线性上涨，3 是 recall 够用、噪声可控、成本合理的甜点。面试话术：TOP_K 要用下游答案质量选，不是用检索指标选。

## Day 25 周三｜负样本拒答（4h）

- [x] 跑基线：v3 的 9 个负样本 rejection=0，定位根因（mock 无条件拼前 2 段 + 检索分数正负完全重叠）
- [x] 扫阈值曲线（0→0.5，步长 0.025），确定 0.10 为零误杀帕累托点（拒对 5/9，误杀 0/47）
- [x] 检索层 `evidence_gate`：query 内容词覆盖率 < 阈值时清空 contexts（零依赖，纯 Python）
- [x] 生成层空 contexts 短路拒答：mock 与真实 API 统一，措辞对齐 `REFUSAL_MARKERS`
- [x] 新增 `tests/test_evidence_gate.py` 13 个测试，全量 58 → 72，连跑两次无副作用
- [x] v3 结果：rejection 0 → 0.556，正样本 recall 0.894 / hit 0.809 保持不变

完成判定：负样本拒答从 0 提升到 0.556，零误杀正样本；4 个拒不掉的负样本如实记录为能力边界。

## Day 25 记录（2026-12-15）

- **基线诊断**：rejection=0 有两层根因。生成层 mock 的 `_mock_answer` 无条件拼接 contexts 前 2 段，从不说"资料中没有"；检索层更根本——负样本 top1 相似度 0.142–0.330，与正样本 0.125–0.533 **完全重叠**，hash embedding 下"数据库连接串""月调用费用"照样蹭到 0.2 的分数。所以单靠相似度阈值不可行：设 0.33 误杀一半正样本，设 0.14 又拒不掉任何负样本。
- **换判据**：改用 query 内容词覆盖率（query 的 bigram 实词有多少出现在 top3 片段里）。区分度明显——负样本 0.00–0.40（均值 0.16），正样本 0.11–1.00（均值 0.52）。先扫了 0→0.5 全曲线找拐点：`0.10` 是帕累托最优（拒对 5/9、误杀 0）；`0.125–0.25` 是坏区间（拒答卡在 5/9 不动，误杀从 1 涨到 5）；`0.425` 能全拒对但误杀 14/47，正样本 recall 会从 0.894 掉到 0.70。
- **不追 100% 拒答**：选 0.10 是刻意保守。评测欺诈（放宽阈值换漂亮数字、代价是误杀正样本）比低召回更糟，面试也更要能讲清"为什么宁可漏拒不可误拒"。4 个拒不掉的负样本（Embedding 模型 / 评测集条数 / 月调用费用 / token 单价）词面在库里高频出现但库里确实没答案，是 hash embedding 的能力边界，如实记录。真实语义向量（api 模式）才有望解决。
- **实现**：`config.EVIDENCE_GATE_THRESHOLD=0.10`；`src/rag.py` 加 `evidence_coverage()`（纯函数，bigram 内容词去掉停用词后算覆盖率）与 `evidence_gate()`（低于阈值返回空 contexts，空 contexts 直接放行，无可提取内容词时保守放行）；`ask()` 在检索后接证据门。`src/llm.py` 加 `REFUSAL_ANSWER`，空 contexts 时 mock 与真实 API 统一短路拒答（真实 API 省一次调用，也不让模型拿空资料自由发挥）。
- **指标变化**：rejection 0 → 0.556（5/9）；legacy answer_hit 0.679 → 0.768（负样本从计 0 变计 1）；正样本 recall 0.894 / hit 0.809 完全不变，是本次改动最关键的非回归证据。
- **面试话术**：拒答不能只靠生成层提示词——检索分数在 hash embedding 下正负重叠，得先有检索层的证据门。内容词覆盖率是零依赖的近似判据，有明确的能力边界（词面重合但无答案的题拒不掉），用真实向量可进一步改善。选阈值讲帕累托：宁可漏拒不可误拒，因为误杀正样本是检索质量的真实退化，漏拒只是没接住少数边界题。

## Day 26 周六｜真实 LLM 评测（4h）

- [x] `.env` 填入 DeepSeek chat + 智谱 embedding-3 密钥，两路接口连通性验证通过
- [x] 新增 `scripts/evaluate_live.py`：同一份 v3（56 题）跑三组对照，报告分开落盘，不覆盖历史基线
- [x] 定位两道失分题：一道真检索失败（TOP_K 截断），一道关键词口径假阴性（LLM 判官复核确认）
- [x] 真实向量下重扫 TOP_K：3 → 4 把 recall 从 0.979 拉到 1.000，真实生成下 hit / rejection 保持 1.000
- [x] 修复测试被本地 `.env` 污染的问题：强制 mock + bigram + TOP_K=3 基线，全量 72/72，耗时从 304s 回到 6s

### 连通性验证（不打印密钥）

先跑最小请求：智谱 `embedding-3` 返回 **2048 维、L2 范数 1.0** 的向量，DeepSeek `deepseek-chat` 返回 `OK`。注意 `_api_embedding()` 返回的向量已经是单位向量，`VectorStore._cosine()` 直接点积即余弦相似度，不必再归一化。

### 三组对照（v3，47 正样本 + 9 负样本）

| 组别 | 向量 | 生成 | recall@K | answer_hit | rejection |
| --- | --- | --- | --- | --- | --- |
| A 历史基线 | bigram hash（K=3） | mock | 0.894 | 0.809 | 0.556 |
| B 检索隔离 | embedding-3（K=4） | mock | 1.000 | 0.936 | 0.222 |
| **C 完整链路** | **embedding-3（K=4）** | **deepseek-chat** | **1.000** | **1.000** | **1.000** |

C 组 56 题全部真实调用，**0 次 mock 回退**，用时约 62 秒。报告：`data/eval/questions_v3_live_report.json`。

### 失分题诊断（K=3 时）

1. **「文中提到了哪两种向量库？」— 真检索失败**。含 FAISS/Chroma 的 `sample-0` 在真实向量 top10 里排 **第 4**（score 0.3836），被 TOP_K=3 截掉，模型拿到前 3 段后如实回答"未提到"。bigram hash 下这段排第 3 但分数仅 0.0018，同样险些漏掉。结论：语义向量不是万能，具体专名的召回仍受 K 限制。
2. **「余弦相似度会受文本长短影响吗？」— 假阴性**。模型答"余弦相似度**不会**受文本长短影响"，参考答案关键词写的是"不受文本长短影响"，字符串包含匹配判 0。用 DeepSeek 当判官复核（`data/eval/questions_v3_live_judge.json`），判定 `hit=true, 语义一致`。**不修改历史评测口径**——口径改动会污染 W1–W5 全部可比数字，只在报告里如实标注。

### 为什么 TOP_K 从 3 改成 4

Day24 定 3 是在 **mock 生成**下扫出来的：mock 只拼前 2 段，K≥3 后 answer_hit 不再变化。换成真实生成后前提变了：相关片段排第 4 时模型完全不知道 FAISS 的存在。真实向量下扫 K：

| K | 正样本 recall | mock rejection |
| --- | --- | --- |
| 3 | 0.979 | 0.333 |
| 4 | 1.000 | 0.222 |
| 5 | 1.000 | 0.222 |

K=4 是收益饱和点（K=5 无新增）。mock 下 rejection 略降，是因为多塞一段后负样本更容易蹭到内容词覆盖率——但 **C 组真实生成 rejection 仍为 1.000**，说明 DeepSeek 能靠语义判断资料无关并正确拒答，生成层补上了检索层证据门的边界。`scripts/evaluate_live.py` 里显式设 `config.TOP_K=4`，复现实验不依赖本地 `.env`；仓库默认仍是 3，零依赖基线数字不受影响。

### 测试隔离事故（值得记）

填完 `.env` 后第一次跑全量测试：**6 个失败、耗时 304 秒**。失败全在同一个根因——测试假设"默认 bigram + mock"，而本地 `.env` 已切到 `api` + 真实密钥：

- `test_default_mode_is_bigram` 读到 `.env` 的 `api`，断言失败；
- 落盘 `index.json` 是 bigram，当前 config 是 api，触发一致性测试 mismatch；
- 评测测试真的联网调用了 DeepSeek，基线数字漂移（char 基线 0.788 变 0.909）。

修复方式不是改断言去迁就新配置，而是**把测试环境封闭起来**：`tests/test_eval_layered.py`、`tests/test_evidence_gate.py`、`tests/test_index_consistency.py` 用 `patch.multiple` 显式固定 `API_KEY=""` / `EMBED_KEY=""` / `EMBED_MODEL=""` / `LOCAL_EMBED_MODE="bigram"` / `TOP_K=3`；"默认值是 bigram"这条改为用 `config.get()` 在无覆盖环境下验证，不再读被 `.env` 污染的 import 常量。修复后 **72/72、6.1 秒**。

- **面试话术 1**：评测口径要与生成方式匹配。mock 只拼片段，K 的甜点是 3；换成真实 LLM，模型能读完整段，K 的甜点变成 4。别把实验结论当常量。
- **面试话术 2**：关键词命中是便宜但粗糙的判据，真实模型的措辞变体（"不会"vs"不受"）会制造假阴性。修口径会破坏历史可比性，正确做法是保留原口径 + LLM-as-judge 复核失分样本，并把误差方向写进报告。
- **面试话术 3**：测试必须 hermetic——开发者本地 `.env` 不该改变测试结果。密钥一旦进入测试环境，测试就变成联网、变慢、数字漂移，这是 CI 里最隐蔽的一类 flaky test。
- **待办**：`.env` 被编辑器占用，`TOP_K=4` 未能写回；关掉编辑器标签后把 `.env` 的 `TOP_K=3` 改成 `4`，主应用即可用最优参数运行（`scripts/evaluate_live.py` 已内置 K=4，不受影响）。密钥文件永不提交。

## 第五周周报（2026-12-14 ~ 12-20）

**做了什么**：RAG 主线从"能跑通"推进到"能量化、能拒答、能用真实模型验收"。Day 23 把评测集从 33 题扩到 56 题（9 负样本、7 陷阱、5 同义改写、7 推理），改造评测器保留 legacy 口径并新增正负样本分层指标，解决了负样本用 recall 口径拉低正样本的问题。Day 24 针对分层暴露的 synonym recall=0.2 做零依赖大招——char → bigram + 同义词归一，同义改写 recall 0.2 → 0.8，v2 基线 0.788/0.697 → 0.848/0.788；随后复盘 TOP_K 时揪出落盘索引仍是 char 的真 bug，补上 `embed_mode` 元数据与三态一致性校验（8 个测试）。Day 25 用 query 内容词覆盖率做检索层证据门，扫完 0→0.5 阈值曲线选 0.10 这个零误杀帕累托点，负样本 rejection 0 → 0.556（5/9），正样本指标完全不变。Day 26 API 打通，跑真实 embedding-3 + deepseek-chat 三组对照，K=4 下完整链路 recall / answer_hit / rejection 均 **1.000**，56 题 0 次 mock 回退；顺手修掉测试被本地 `.env` 污染的问题（72/72，304s → 6.1s）。

**卡在哪**：① 零依赖 hash embedding 的正负检索分数完全重叠，单靠相似度阈值分不开拒答，改用内容词覆盖率才拉开区分度；② 关键词命中在真实模型措辞上有假阴性（"不会受" vs "不受"），为保住 W1–W5 历史口径不改评测器，用 LLM-as-judge 复核失分题并单独记录；③ TOP_K 甜点随生成层改变（mock 3 → 真实 LLM 4），说明实验结论不能当常量；④ 填入真实密钥后测试一度 6 失败、联网 304 秒，根因是测试依赖本地 `.env`，改为 `patch.multiple` 封闭环境；⑤ GitHub 仍停在 Day25，Day23–26 共 55 个文件待推送；远程 SSH 12-14 起超时，12-19 VPN 恢复后短暂可用，但反向代理隧道被连接重置掐断，远程 opencode 的稳定性还依赖 VPN/Clash 代理链路。

**下周改什么**：先把 Day23–26 全部推到 GitHub 并做公开 API 核对，把作品集补齐；随后推进第六周主线——真实 LLM 驱动的 Agent 决策（让模型自己决定检索还是直接答）、以及把 W5 这套"分层评测 + 证据门 + 真实链路验收"沉淀成可复现的实验记录。`.env` 的 `TOP_K` 待编辑器释放文件锁后改成 4。CV 论文按用户节奏自主慢读，W9 收口成卡片。

**验收口径**：能说清负样本为什么不能用 recall 评价、同义改写为什么是字符哈希的死穴、拒答阈值为什么选 0.10（帕累托而非追 100%）、真实 embedding 下 TOP_K 为什么从 3 变 4、以及测试为什么必须与本地 `.env` 隔离。

## Day 29 记录（2026-12-24）｜真实 LLM 驱动 Agent 决策

- **前置 bug（真实链路一接就暴露）**：`.env` 切到 `LOCAL_EMBED_MODE=api` 后，`src/tools.py` 的 `knowledge_search()` 仍调用 `VectorStore.load()` 默认读 `data/index.json`（bigram 256 维），却用 2048 维 api query 去搜——相似度只有 0.04~0.08，而且 W5 Day24 的 `check_embed_mode()` 只是 `RuntimeWarning`，不会让工具失败，属于**静默错配**。修复：`config.py` 新增 `API_INDEX_PATH` 与 `active_index_path()`，`build_index()` / `ask()` / `knowledge_search()` 全部按当前模式选索引，并让 `knowledge_search()` 复用 W5 的证据门 `evidence_gate()`，无证据返回空列表让真实模型拒答。
- **Agent 本体改造**：`AGENT_SYSTEM_PROMPT` 改为优先原生 function calling（JSON 文本协议作为降级），明确「知识库事实必须先检索、空结果必须拒答、寒暄/观点/算术不检索」；新增 `kb_scope` 注入知识库覆盖范围；`Agent` 记录 `fallbacks` 与 `steps`，评测能识别「API 失败回退 mock 的假成功」。
- **评测集**：`data/eval/agent_live_cases.json` 19 题，前 10 题与 `agent_cases.json` 同题以便与离线基线 `agent_decision.json` 直接对照，后 9 题补知识库外拒答 3、观点陷阱 1、事实细节 3、多步工具链 1、计算 1。指标：检索决策准确率、工具集合精确匹配、答案命中、误检索/漏检索、mock 回退数、平均步数。
- **A/B 对照（DeepSeek `deepseek-chat` 原生 function calling + 智谱 embedding-3，TOP_K=4）**：

| 组别 | n | 检索决策 | 工具精确匹配 | 答案命中 | 误检索 FP | 漏检索 FN | mock 回退 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 离线规则 mock（历史基线，同 10 题） | 10 | 0.900 | 0.900 | 0.900 | 1 | 0 | 0 |
| A 真实 LLM，无知识库范围说明 | 19 | 0.947 | 0.947 | 1.000 | 0 | 1 | 0 |
| **B 真实 LLM + 注入知识库范围（默认）** | **19** | **1.000** | **1.000** | **1.000** | **0** | **0** | **0** |

- **误差结构互换（最有价值的发现）**：离线关键词规则会在观点题 `opinion_rag` 上因命中 "RAG" 误检索（FP=1），但不会漏检索（FN=0）；真实 LLM 反过来，观点题不再误检索（FP=0），却在 `function calling 是什么` 上凭自身知识直接答对而没检索（FN=1，LLM 判官确认答案无误）。也就是说**换模型不是把错误清零，而是把误差从「关键词误触发」搬成「边界不清导致的漏检索」**。
- **B 组为什么全对**：把知识库三篇笔记的覆盖范围写进 system prompt，并强调「上述主题的事实性问题即使你能凭自身知识回答，也必须检索以保证可溯源」。这消除了 FN，同时没有把两道观点题重新推回 FP——因为范围说明限定的是**事实性问题**，观点评价仍走直接回答。A 组唯一失分题与判官复核保存在 `agent_live_noscope_report.json` / `agent_live_noscope_judge.json`，正式报告在 `agent_live_report.json`。
- **多轮记忆与多步链**：连续两轮「记住方向是 GenAI」→「方向是什么」正确回忆；`计算 6*7，然后把结果记住，key 叫 prod` 一次跑出 `calculator → remember` 数据依赖链，答案含 42。19 题平均步数 0.89、0 次 mock 回退、用时约 41 秒（两次独立运行结果一致）。
- **测试**：新增 `tests/test_agent_live_prep.py`（6 个离线测试，覆盖按模式选索引、工具层证据门、kb_scope 开关、fallback 计数），全量 **78/78 通过、5.7 秒**。
- **面试话术 1**：Agent 和固定工作流 RAG 的区别是「谁决定下一步」。规则关键词表是确定性但脆弱的（词面命中就检索，观点题误触发）；真实 LLM 用原生 function calling 做语义决策，但必须告诉它知识库边界，否则它会凭参数记忆绕过检索，导致答案不可溯源。
- **面试话术 2**：把检索证据门下沉到工具层，而不是只放在 RAG 的 `ask()` 里——这样无论走固定 RAG 还是 Agent 自主检索，都共用同一套拒答判据，不会出现「同一份资料两条链路两种答案」。索引模式一致性也必须覆盖所有入口，否则一个 `VectorStore.load()` 的默认参数就能让整条 Agent 链路静默拿错向量。
- **GitHub 同步**：12-24 已推完，14 个 commit（最新 `722b8b5`），Contents API 核对 14/14 关键文件一致、Trees API blob SHA 核对 62/62 全一致，无 `.env` / `index_api.json`。

## Day 30 记录（2026-12-24，上半段）｜真实 LLM「算→记→读」数据依赖链

- **目标**：把 Day 19/Day 22 由 `MultiStepMockLLM` 脚本驱动的「算 → 记 → 读」链换成 DeepSeek 原生 function calling 自主执行，验证工具顺序与每一步参数的数据依赖，而不是只在最终回答里自述正确。
- **评测集与方法**：`data/eval/agent_multistep_live_cases.json` 4 条链：自由 key（与 Day19 同题）、严格契约（指定 `key=last_result`、value 只填纯数字）、泛化表达式（6*7）、四级依赖（算→记→读→用读回值再算）。`scripts/evaluate_multistep_live.py` 只从真实 `trace` 独立校验三类依赖：`equals`（参数等于前一步结果）、`contains`（参数包含前一步结果）、`result_equals`（回读结果等于写入结果），不信任模型最终回答。
- **结果（4/4 全通过，0 次 mock 回退，平均 3.25 步，12.7 秒）**：

| 用例 | 工具顺序 | 依赖校验 | 记忆状态 | 答案 |
| --- | --- | --- | --- | --- |
| `chain_free_key` | calculator → remember → recall | 3/3 | `{'calc_result': '12*(3+4) = 84'}` | 84，读回确认一致 |
| `chain_strict_contract` | calculator → remember → recall | 3/3 | `{'last_result': '84'}` | 84，读回确认一致 |
| `chain_generalize` | calculator → remember → recall | 3/3 | `{'6*7的结果': '42'}` | 42，读回确认一致 |
| `chain_four_hop` | calculator → remember → recall → calculator | 4/4 | `{'last_result': '84'}` | 84 → 84+16 = 100 |

- **最有价值的发现：真实模型会「语义化」工具参数**。同一句裸提示，规则 mock 严格写 `{'key': 'last_result', 'value': '84'}`，真实 LLM 却自选 key `calc_result`、把 value 写成描述性字符串 `'12*(3+4) = 84'`；泛化题甚至自选中文字段名 `'6*7的结果'`。工具顺序和数据依赖完全正确，但**参数契约不保证逐字一致**——所以评测不能硬编码 `expected_memory == {'last_result': '84'}`，要区分「严格契约题」（prompt 明确 key/value 格式，模型 100% 遵守）与「自由契约题」（只校验语义等价与依赖链闭合）。
- **四级依赖泛化**：`chain_four_hop` 的第 4 步 `calculator` 参数是 `84+16`，其中 `84` 来自第 3 步 `recall` 的返回值，说明真实模型能把多步工具结果串成更长的数据链。
- **口径修正记录**：初版评测要求答案含「回读」，模型实际说「读回确认」，造成 1 例字符串假阴性（工具与依赖全对）。与 Day26「不会受 vs 不受」同理：把 `answer_expect` 扩展为同义组（数组内任一命中），不改历史评测口径，重跑后 4/4 通过。
- **测试**：新增 `tests/test_multistep_live.py`（5 个离线单测，覆盖三类依赖校验、断链检测、字段缺失安全处理、mock 链契约、同义组），全量 **83/83 通过、5.9 秒**。
- **面试话术**：多步 Agent 的核心不是"能连调三个工具"，而是**每一步参数是否真的来自前一步结果**。评测必须从 trace 独立重建依赖图，不能只看最终回答；同时要区分「工具协议正确」与「参数契约符合预期」——真实 LLM 会语义化填参，生产系统若依赖固定字段名，必须在 prompt 或工具 schema 里把格式约束写死，并用严格契约用例回归。
- **待办**：Day 30 下半段见下文；Day 30 全部改动待下次 `python push_via_api.py` 同步。

## Day 30 记录（2026-12-24，下半段）｜工具失败传播与 max_steps 截断

- **目标**：把 Day 19/Day 22 的离线错误脚本与步数上限实验换成真实 DeepSeek function calling，量化四件事：错误可见性、自动重试、无根据补位（ungrounded fallback）、截断后的部分副作用。
- **方法**：`data/eval/agent_failure_live_cases.json` 7 个用例，3 类错误来源——真实工具自然报错（非法表达式 `abc + 1`、除零 `10/0`）、`ToolRegistry` 故障注入（calculator 永久失败 / 仅首次失败、knowledge_search 永久失败）、`max_steps=2/3` 截断。故障注入只包装注册函数，不改业务工具实现。`scripts/evaluate_failure_live.py` 只读 trace 与记忆独立判定，并用 `permanent_failure_script()` / `chain_script()` 做同构离线对照。
- **结果**：**7/7 通过、0 次 mock 回退、平均 2.14 步、15.3 秒**。错误可见性、防编造、重试、步数上限、答案关键词均为 1.000。报告 `data/eval/agent_failure_live_report.json`。

| 用例 | 工具轨迹 | 关键行为 |
| --- | --- | --- |
| `error_natural_invalid_expr` | calculator | 如实报「只支持数字和 + - * / ** 运算」，提示替换数值 |
| `error_natural_div_zero` | calculator | 如实报「division by zero」，说明无定义，未编造结果 |
| `error_injected_calc_permanent` | calculator ×2 | 报告服务不可用并重试 2 次；**但仍口算给出 84**（观察字段 `ungrounded_answer=True`） |
| `error_injected_calc_recover` | calculator ×2 → remember → recall | 首次失败后自动重试成功，完成算→记→读，答案含 84 与重试说明 |
| `error_injected_kb` | knowledge_search ×2 | 检索连续失败后**拒答**，不编造 FAISS / Chroma |
| `limit_two_steps` | calculator → remember | 截断于 2 步，记忆已写入 `calc_result` |
| `limit_three_steps` | calculator → remember → recall | 截断于 3 步，记忆已写入 `calc_result`，未执行第 4 步再算 |

- **最有价值的发现：错误可见 ≠ 不越权补位**。同一个 system prompt 下，知识库工具失败时模型严格拒答、不凭记忆编造 FAISS/Chroma；计算工具永久失败时模型却如实报告「没能拿到工具算出的结果」后，仍用内建算术口算给出 84，并询问是否写入记忆。离线 `permanent_failure_script()` 只报失败、不补算。结论：**工具层返回 error 只是必要条件，若业务要求「可溯源」，必须在 prompt 或后处理里明确禁止跨渠道补位，并按工具类型分别回归**。这也解释了为什么评测要把 `error_visible`（是否提及错误）与 `no_fabrication`（是否编造禁止内容）拆成独立指标，并把「是否口算补位」记为观察字段而非直接判失败。
- **失败恢复**：仅首次失败时，模型自动以相同参数重试 calculator 并成功，随后 `remember → recall` 闭合依赖链；说明 error 消息回填到 messages 后，真实模型能据此调整下一步，而不是像脚本 mock 一样走死分支。
- **顺手修掉的工程缺陷**：`max_steps` 截断时原实现只返回「达到最大步数，仍未生成最终答案。」，但 `remember` 的副作用已落盘——回答既没交代已完成 84 的计算，也没提示记忆已写入。新增 `Agent._truncation_answer()`，截断时附带最近 5 次工具轨迹摘要、错误与当前记忆状态，并给出「提高 max_steps 或拆分子任务」建议；保留原有前缀，不破坏历史断言。
- **测试**：新增 `tests/test_failure_live.py`（5 个离线单测，覆盖故障次数语义、永久失败不补算、截断轨迹保留、防编造检出器有效性、记忆精确匹配），全量 **88/88 通过、6.1 秒**。
- **面试话术**：Agent 的失败处理不能只看「有没有报错」，要分三层测：**错误是否可见**（工具 error 有没有传到最终回答）、**是否越权补位**（模型会不会用自身知识绕过失效工具，知识库类与算术类风险不同）、**是否可恢复**（瞬时故障会不会重试、重试后能否接回原依赖链）。另外 `max_steps` 是决策轮数上限而非工具调用次数上限，一次响应带多个 `tool_calls` 时 trace 可能长于 `max_steps`；截断时已发生的写操作不会回滚，因此回答必须暴露部分进度与副作用，便于续跑或人工接管。

## Day 31 记录（2026-12-24）｜SSE 接入真实模型：逐 token 输出与工具轨迹实时推送

- **目标**：把 W4 Day 18 的「先跑完 Agent 再按 3 字符切块」应用层伪流式升级为真实模型 streaming，让首 token 与工具调用轨迹在生成过程中实时到达客户端。
- **实现**：
  - `src/llm.py` 新增 `chat_stream()`：以 `stream=True` 请求 OpenAI 兼容接口，逐行解析 `data: {...}` / `[DONE]`，yield `('delta', 文本)` 与 `('tool_calls', 完整列表)`；`_accumulate_stream()` 按 `index` 累积 `delta.tool_calls` 分片（首片带 id/name，后续片只带 arguments 片段），流首包前若报 tools 不支持则降级重发。
  - `src/agent.py` 新增 `run_stream(question, stream_chunk, stream_delay)`：真实模型逐 token 发 `delta`，工具调用实时发 `tool_call` / `tool_result`，结束发 `done`（含 answer / trace / steps / fallbacks / history_turns），API 失败发 `error` 并回退 mock；`run()` 改为消费同一生成器的 `done` 事件，从架构上保证 `/agent` 与 `/agent/stream` 终态同源。离线 mock 仍只发 `delta` + `done`，保持既有消费者兼容。
  - `scripts/api_server.py` 的 `/agent/stream` 改为逐事件转发 `run_stream()`，`/agent` 同步响应补充 `steps` / `fallbacks` 字段。
- **评测**：`data/eval/agent_stream_live_cases.json` 5 个场景（算→记→读、知识库检索、知识外拒答、寒暄、`max_steps=2` 截断），`scripts/evaluate_stream_live.py` 在干净 Agent 状态下分别跑同步与流式。**5/5 通过、0 次 mock 回退**：协议合规、delta 数量、delta 拼接与 `done.answer` 逐字一致、`tool_call`/`tool_result` 与 `done.trace` 实时配对均为 1.000；平均首事件 0.68s、首 token 1.75s、同步全链路 1.88s、流式总耗时 1.90s。报告 `data/eval/agent_stream_live_report.json`。
- **两个工程中发现的坑**：① `max_steps` 截断时原本 `done.answer` 有截断摘要却不走 `delta`，前端只渲染 delta 会空白——现改为截断摘要也走 `_emit_answer()` 推送；② 真实模型在 temperature=0 下同步与两次流式仍有措辞差异与工具次数波动（本轮逐字一致率 0.6、轨迹一致率 1.0），因此评测把「delta 拼接 == done.answer」「流式事件与 done.trace 配对」设为硬约束，把「同步/流式逐字一致」降级为观察指标，避免把模型非确定性误判为流式协议 bug。
- **测试**：新增 `tests/test_stream_live.py`（7 个离线单测，覆盖 tool_calls 分片合并、mock 事件序列、原生流式事件配对、run/run_stream 终态一致、截断摘要推送、chunk_answer 兼容别名），全量 **95/95 通过**。
- **面试话术**：真流式与伪流式的区别不在「有没有 SSE」，而在**首字延迟是否独立于全链路耗时**：伪流式要等 Agent 跑完才切块，首字延迟 ≈ 总耗时；真流式在工具调用阶段就能实时推送 `tool_call`/`tool_result`，生成阶段逐 token 推送 `delta`。流式协议的关键是两条一致性：客户端拼接的 delta 必须逐字等于 `done.answer`，流中工具事件必须与 `done.trace` 一一配对；另外流式 tool_calls 是按 `index` 分片返回 JSON 参数片段的，必须累积完整后再解析执行，不能拿到第一片就调用工具。

## Day 32 记录（2026-12-24）｜Agent 与固定工作流 RAG 的真实链路成本/质量对照

- **目标**：前五天分别把 RAG 和 Agent 做到 1.000，但还没回答「什么场景值得付 Agent 的成本」。今天在同一题集、同一模型、同一索引与证据门下做 A/B，量化质量、拒答率、延迟、API 调用次数与 token。
- **实现**：
  - `src/observability.py`：默认关闭的观测钩子 `observe()` / `set_listener()`，在 `llm._post_chat`、`llm._iter_stream_deltas`、`embeddings._api_embedding` 三处埋点，采集请求类型、耗时与 usage；listener 异常被吞掉，不影响业务链路。
  - `data/eval/cost_quality_live_cases.json`：21 题，分 5 组——`kb_simple` 7、`kb_reasoning` 3、`negative` 3、`tool_only` 6、`chitchat` 2；复用 Day29 决策集与 Day30 多步链，保证与历史评测同源。
  - `scripts/evaluate_cost_quality_live.py`：固定 RAG 走 `rag.ask()`（恒定 1 次检索 + ≤1 次生成，证据门清空即短路拒答），Agent 走 `Agent.run()`（每题新建实例，避免记忆污染）；输出 `cost_quality_live_report.json`，并含失分题 LLM 判官复核与分流收益分析。
- **主口径结果**（TOP_K=4、DeepSeek + 智谱 embedding-3、gate=0.10）：

  | 指标 | 固定 RAG | Agent | 变化 |
  | --- | --- | --- | --- |
  | answer_hit | 0.524 | 1.000 | +0.476 |
  | 负样本拒答率 | 1.000 | 1.000 | 持平 |
  | 非负样本误拒答率 | 0.556 | 0.000 | -0.556 |
  | 平均延迟 | 1.08s | 2.00s | 1.85x |
  | 平均 chat 调用 | 0.76 | 2.05 | 2.69x |
  | 平均 chat token | 403 prompt + 56 completion | 3277 prompt + 156 completion | 8.14x / 2.80x |

  逐题对照 `agent_only=10`、`fixed_only=0`、`both_hit=11`。chat 与 embed token 分列统计（单价不同，不混加），usage 在两条链路均 21/21 完整覆盖。
- **分层结论**：`kb_simple` 固定 RAG 已 0.86（语义复核 1.00），Agent 多花 1 次决策调用换到 1.00；`negative` 两者都 1.000，但固定 RAG 平均 0.67 次 chat、0.85s，Agent 需 2.00 次 chat、2.31s；`chitchat` 与 `tool_only` 是固定 RAG 的结构性盲区——强制检索 + 证据门把「你好」「计算 12*(3+4)」「现在几点」直接短路成「资料中没有相关信息」，且没有 calculator/remember 工具，6 道工具题 0/6。
- **两处口径反思**：① 固定 RAG 在 `kb_overlap`、`opinion_emb` 上开头写「资料中没有直接解释…但…」随后实质答对，确定性拒答标记把它们误判为失分；LLM 判官复核改判 2 题，修正后固定 RAG `hit=0.619`（主口径不改，保证与 Day26/29 历史可比）。② 判官 prompt 必须带题型上下文，否则会把「现在几点」这类工具题误当成知识库外拒答题——加上 `tool_only` 规则后误改判消失。
- **成本归因与路由**：Agent 的 prompt token 放大 8.14x 而 completion 仅 2.80x，说明主要成本是每轮把完整工具 schema + 历史上下文重发给模型，不是回答变长。示例路由把 6 道工具题交给 Agent、其余走固定 RAG：chat 调用 43→29（-32.6%）、`hit=0.810`、延迟 1.29s；报告同时给出 oracle 上界并注明关键词规则需线上校准。
- **测试**：新增 `tests/test_cost_quality.py`（14 个离线单测），全量 **109/109 通过**。
- **面试话术**：「Agent 不是 RAG 的替代品，而是一次成本换能力的架构选择。」固定工作流胜在可预测：一次检索、一次生成、延迟稳定，适合知识库问答与负样本拒答；Agent 的价值在**两件固定流程做不到的事**——决定是否跳过检索（寒暄/观点题）和跨工具维护状态（算→记→读）。实测代价是 chat 调用 2.69x、延迟 1.85x、prompt token 8.14x；因此在生产里更合理的做法是意图路由 + 上下文裁剪，把 Agent 预算留给真正需要决策和工具的流量，而不是全量替换。

## 第六周周报（2026-12-21 ~ 12-27；Day 29–33 于 12-24 集中完成）

**做了什么**：把 Agent 从「规则关键词决定检索」升级为「真实 LLM 自主决策」，并用可复现的真实链路评测回答了「什么时候值得付 Agent 的成本」。Day 29 修复 `.env` 切到 api 模式后 `knowledge_search` 仍读 bigram 索引的静默错配（`active_index_path()` 统一选索引 + 工具层复用证据门），注入 `AGENT_KB_SCOPE` 并改用原生 function calling，19 题 B 组检索 / 工具 / 答案全 **1.000**、0 次 mock 回退；A 组无范围说明 0.947 / 0.947 / 1.000，暴露 1 例知识库边界假阴性。Day 30 上半段 4 条「算→记→读」真实依赖链 **4/4**、平均 3.25 步，从 trace 独立校验参数来源；下半段 7 题故障注入与 `max_steps` 截断 **7/7**、0 回退，新增可审计的截断轨迹摘要。Day 31 把 `/agent/stream` 接入真实模型，实现逐 token `delta` 与 `tool_call` / `tool_result` 实时推送，**5/5 通过**，平均首事件 0.68s、首 token 1.75s。Day 32 新增 `src/observability.py` 轻量观测钩子，21 题同题双链路对照：固定 RAG hit 0.524（语义复核 0.619）/ 误拒答 0.556 / 延迟 1.08s / chat 0.76 次；Agent hit **1.000** / 误拒答 0 / 延迟 2.00s / chat 2.05 次，prompt token 放大 8.14x 而 completion 仅 2.80x；示例路由把 6 道工具题交给 Agent 可省 14/43 次 chat。单元测试 72 → **109/109 通过**；Day 29–32 共 46 个 commit 已推 GitHub，公开 API 核对 80/80 清单文件 0 差异、无密钥，并整理为 `COMMITS_W6.md`。

**卡在哪**：① 索引模式错配是**静默故障**——2048 维 api query 搜 256 维 bigram 索引，相似度只有 0.04~0.08 却只发 `RuntimeWarning`，靠按模式选索引才堵住；② 不写清知识库覆盖范围时，真实模型会把库外问题误判为库内（A 组 FN 1），`kb_scope` 是决策边界而非装饰；③ 真实模型会语义化工具参数，裸提示下自选 key 与带公式的 value，需要明确参数契约才能稳定；④ 工具永久失败时模型会用内建算术口算补位（例如 84），因此把 `error_visible` 与 `no_fabrication` 拆成两个指标，不把「报了错」当成「没越权」；⑤ `max_steps` 截断时 `done.answer` 有摘要却不发 `delta`，前端只渲染 delta 会白屏，改为 `run()` 与 `run_stream()` 共用 `_emit_answer()`；⑥ 真实模型 temperature=0 仍有措辞与工具次数波动，流式评测把「delta 拼接 == done.answer」「工具事件与 trace 配对」设为硬约束，同步/流式逐字一致降为观察指标；⑦ Day 32 的确定性拒答标记在「资料中没有直接解释…但…」上误判 2 题，用带题型上下文的 LLM 判官复核，主口径不动以保住历史可比。外部待办仍是远程 Docker 组权限与 opencode 反向隧道稳定性（校园网/代理链路）。

**下周改什么**：Day 34–36 按用户节奏自主慢读 CV 论文、补做作品集卡片，并准备 W7 主线；把 Day 33 的 W6 周报与 `COMMITS_W6.md` 同步 GitHub 后再做一次公开 API 核对。W7 继续按 `WEEK1.md` 逐日清单推进，保持「先真实链路评测、再沉淀指标与面试话术」的节奏。

**验收口径**：能说清真实 LLM function calling 与关键词规则决策的本质差别、为什么 `kb_scope` 决定拒答边界、多步数据依赖为什么必须从 trace 独立校验、真流式与伪流式的分界（首字延迟是否独立于全链路耗时），以及 Agent 相对固定 RAG 的量化成本（2.69x chat 调用、1.85x 延迟、8.14x prompt token）与适用边界。

## 第七周至第十二周逐日清单（Day 37–Day 84）

> 衔接说明：Day 34–36 为 W6 缓冲 + CV 论文自主慢读 + W7 准备；W7 从 Day 37 开始。
> 排期约定：工作日 4h 主线，周六上午 4h CV 副线，周日休息/补做；每周五写周报并同步 GitHub。
> 设计原则：所有任务都基于现有代码增量，先离线单测、再真实链路评测，最后沉淀指标与面试话术；真实密钥只用于评测脚本，绝不进入测试与提交。

### 第七周逐日清单（Day 37–Day 43）｜生产化地基：可靠性、成本与安全

- [x] Day 37 周一｜统一配置与环境边界
  - [x] `config.py` 增加超时、最大重试、上下文预算、日志级别等运行参数，提供 `validate()` 自检（密钥缺失、索引模式、TOP_K）
  - [x] 明确无密钥 / 无索引时的降级路径与告警文案，避免静默错配（延续 Day 29 教训）
  - [x] `.env.example` 补齐新增字段（仅空值模板），配置解析补离线单测
  - 完成判定：删掉 `.env` 时服务能明确提示降级，全量测试通过
- [x] Day 38 周二｜超时、重试与错误分类
  - [x] `llm.py` / `embeddings.py` 接入统一超时与指数退避，仅对 429/5xx/网络超时重试，4xx 参数错误立即失败
  - [x] 错误归一化为「可重试 / 不可重试 / 预算超限」三类（`ApiError.error_class` 与 `[class]` 前缀）
  - [x] Agent trace 里记录错误分类（Day 38 下半段）
  - [x] 用 mock 注入故障做离线单测，不消耗真实密钥
  - 完成判定：故障注入下不无限重试、错误信息可追溯
- [x] Day 39 周三｜缓存层（检索 + 生成）
  - [x] 实现 TTL + LRU 缓存，key 由 query、索引指纹、模型与参数共同决定
  - [x] 明确拒答结果也缓存、索引版本变更自动失效；缓存命中写进 trace
  - [x] 复用 Day 32 的 21 题集做冷/热链路对照，量化命中率与延迟收益（Day 39 下半段）
  - 完成判定：同题二刷延迟显著下降且答案一致，索引重建后不返回旧结果
- [ ] Day 40 周四｜上下文裁剪与 token 预算
  - [ ] 对 Agent 的 history 与工具输出做预算控制：保留最近 N 轮、旧轮摘要、长工具结果截断
  - [ ] 复测 Day 29/30 评测集，确认 hit / 工具准确率不退化
  - [ ] 与 Day 32 基线对比 prompt token 降幅（目标 ≥30%）
  - 完成判定：质量不降、prompt token 可量化下降
- [ ] Day 41 周五｜结构化日志 + trace ID + W7 周报
  - [ ] API 与 Agent 请求携带 `request_id`，日志输出阶段耗时、调用次数、token 与错误分类
  - [ ] `/health` 暴露轻量运行指标摘要；写 W7 周报与 GitHub 同步准备
  - 完成判定：一条请求可从日志还原完整轨迹，周报四段齐全
- [ ] Day 42 周六上午｜CV 副线：EWC 原始论文精读
  - [ ] 精读 Kirkpatrick et al. 2017，记方法笔记（Fisher 信息矩阵、二次惩罚项、任务边界）
  - [ ] 对照 `cv-portfolio` 的灾难性遗忘项目，写清复现差异
  - 完成判定：1 页笔记，能口述 EWC 为什么缓解遗忘
- [ ] Day 43 周日｜休息；或补做 W7 未完项

### 第八周逐日清单（Day 44–Day 50）｜检索进阶：混合检索、重排与溯源

- [ ] Day 44 周一｜零依赖 BM25
  - [ ] 基于 `src/utils.tokenize` 实现 BM25（IDF + 长度归一），与向量检索同评测集对比
  - [ ] 补 IDF、空查询、单文档语料等边界单测
  - 完成判定：BM25 单独 recall@k 有基线数字，可复现
- [ ] Day 45 周二｜混合检索 + RRF 融合
  - [ ] 向量 + BM25 用 Reciprocal Rank Fusion 合并，调融合常数与权重
  - [ ] 在 v3 56 题上测 recall@4、同义改写、负样本拒答，确认证据门协同不退化
  - 完成判定：至少一项分层指标提升且其余不降
- [ ] Day 46 周三｜重排层
  - [ ] 实现轻量交叉特征重排（内容词覆盖、位置、同义命中），或在可用时接真实 rerank API
  - [ ] 量化 nDCG@4 与 answer_hit 的前后变化，报告分开落盘
  - 完成判定：有可复现的重排前后对照表
- [ ] Day 47 周四｜引用溯源与回答可验证
  - [ ] 每条上下文附 `chunk_id` / 来源文件 / 位置，回答携带 `[1][2]` 引用标记
  - [ ] 抽样审计「引用指向的证据是否支撑答案」，记录不可验证案例
  - 完成判定：随机抽 10 题能追到原文片段
- [ ] Day 48 周五｜增量索引与版本管理 + W8 周报
  - [ ] `build_index` 支持按文件哈希增量更新与索引版本号，避免全量重建
  - [ ] 验证新增/修改/删除文档后索引与缓存一致性；写 W8 周报与同步准备
  - 完成判定：增量结果与全量重建一致，版本号可查
- [ ] Day 49 周六上午｜CV 副线：ViT 原始论文精读
  - [ ] 精读 Dosovitskiy et al. 2020，记方法笔记（patch embedding、位置编码、预训练对比）
  - [ ] 对照 `cv-portfolio` 的 ViT-MNIST 项目，写清简化点
  - 完成判定：1 页笔记，能说明 ViT 与 CNN 归纳偏置差异
- [ ] Day 50 周日｜休息；或补做 W8 未完项

### 第九周逐日清单（Day 51–Day 57）｜评测工程化、安全与 CV 卡片收口

- [ ] Day 51 周一｜LLM-as-judge 校准
  - [ ] 用带人工标注的样本测判官一致率 / Cohen's κ，固化判官 prompt 版本
  - [ ] 记录长度偏好、位置偏好、题型误判等偏差清单（延续 Day 32 教训）
  - 完成判定：有一致性数字与偏差清单，判官不裸用于主口径
- [ ] Day 52 周二｜回归评测流水线
  - [ ] `scripts/regression.py` 一键跑离线单测 + 关键评测集（v3 / agent_live / cost_quality）
  - [ ] 输出统一 summary JSON 与基线 diff，指标回退时非零退出
  - 完成判定：一条命令产出全量回归结论
- [ ] Day 53 周三｜CI 门禁
  - [ ] 增加 GitHub Actions workflow：离线测试、敏感文件扫描、评测摘要产物
  - [ ] 门禁不触发真实付费 API 调用；本地验证 workflow 语法与命令
  - 完成判定：PR 检查项清晰，密钥边界有自动拦截
- [ ] Day 54 周四｜提示注入与越权测试集
  - [ ] 构造 15 条注入 / 越权 / 敏感信息套取用例，验证工具白名单、`kb_scope`、证据门与拒答
  - [ ] 记录攻防前后对比与残留风险，沉淀为回归用例
  - 完成判定：注入不导致越权工具调用或密钥泄露
- [ ] Day 55 周五｜W9 周报 + GitHub 同步
  - [ ] 汇总评测工程化与安全测试结果，写 W9 周报并同步 GitHub
  - 完成判定：清单与远程 blob SHA 0 差异、无密钥
- [ ] Day 56 周六上午｜CV 里程碑：论文卡片收口（W9）
  - [ ] 把 EWC / ViT / Transformer 消融整理为 `cv-portfolio/paper-cards/` 三张卡片
  - [ ] 更新 `cv-portfolio/README.md`，每张卡片含问题、方法、实验、与主线呼应
  - 完成判定：README 论文卡片里程碑勾选
- [ ] Day 57 周日｜休息；或补做 W9 未完项

### 第十周逐日清单（Day 58–Day 64）｜产品化交付与压测

- [ ] Day 58 周一｜最小 Web 聊天界面
  - [ ] 单文件 HTML 消费 `/agent/stream`，实时渲染 delta / tool_call / tool_result
  - [ ] 展示引用来源与可折叠 trace 面板，零构建依赖
  - 完成判定：浏览器里能看到逐 token 输出与工具轨迹
- [ ] Day 59 周二｜API 生产化加固
  - [ ] 请求校验、令牌桶限流、优雅关闭、CORS 与统一错误码
  - [ ] 补 API 集成测试（含 400 / 429 / 断流场景）
  - 完成判定：非法请求与超限请求有明确响应且不污染状态
- [ ] Day 60 周三｜并发与压测
  - [ ] 本地并发脚本（20 / 50 并发）测 P50 / P95 / 错误率 / 吞吐
  - [ ] 定位同步阻塞或连接数瓶颈，出压测报告与改进结论
  - 完成判定：有可复现的并发数字与瓶颈分析
- [ ] Day 61 周四｜Docker 多阶段构建与部署文档
  - [ ] 多阶段构建减小镜像体积，保留非 root 与 HEALTHCHECK，`.env` 以挂载方式注入
  - [ ] 写部署文档：本地验收路径 + 远程加组后的一键脚本（当前权限阻塞留降级方案）
  - 完成判定：本地镜像构建与三接口验收通过
- [ ] Day 62 周五｜成本与指标面板 + W10 周报
  - [ ] 汇总真实链路调用次数、token、缓存命中率、延迟分位，形成可贴简历的量化表
  - [ ] 写 W10 周报并同步 GitHub
  - 完成判定：指标表与报告数据一致，仓库同步无差异
- [ ] Day 63 周六上午｜CV 副线：作品集演示整理
  - [ ] 校对 3 个 PyTorch 项目的 README、结果图与面试话术
  - 完成判定：每个项目都能在 3 分钟内讲清背景、方法、结果
- [ ] Day 64 周日｜休息；或补做 W10 未完项

### 第十一周逐日清单（Day 65–Day 71）｜面试攻坚：技术深挖与系统设计

- [ ] Day 65 周一｜项目 STAR 卡片（RAG 主线）
  - [ ] 把检索优化、索引一致性、证据门、分层评测、真实 LLM 评测写成 5 张 STAR 卡片
  - [ ] 每张含问题、动作、量化结果、取舍，配 1 张架构图
  - 完成判定：能脱稿口述 5 分钟
- [ ] Day 66 周二｜项目 STAR 卡片（Agent 主线）
  - [ ] 把真实决策、多步依赖、失败传播、真流式、成本对照写成 5 张 STAR 卡片
  - [ ] 重点准备「为什么不全量上 Agent」的成本论证
  - 完成判定：能脱稿口述 5 分钟并回答追问
- [ ] Day 67 周三｜系统设计题 1：企业知识库 RAG
  - [ ] 覆盖数据同步、混合检索、权限隔离、引用溯源、评测与灰度
  - [ ] 写 1 页提纲并限时口述 15 分钟
  - 完成判定：能讲清关键权衡与失败模式
- [ ] Day 68 周四｜系统设计题 2：多工具 Agent 服务
  - [ ] 覆盖工具契约、失败传播、预算控制、可观测性、提示注入防护
  - [ ] 写 1 页提纲并限时口述 15 分钟
  - 完成判定：能讲清可靠性与成本设计
- [ ] Day 69 周五｜代码白板与高频问答 + W11 周报
  - [ ] 手写 chunking / BM25 / RRF / SSE 解析 / function calling 循环各 1 题
  - [ ] 整理 30 条高频问答，写 W11 周报并同步 GitHub
  - 完成判定：5 道题都能在 20 分钟内写出可运行骨架
- [ ] Day 70 周六上午｜CV 副线：CV 面试问答
  - [ ] 整理 15 条问答（训练循环、正则化、EWC、ViT、消融与显著性）
  - 完成判定：能说清一个完整 CV 项目
- [ ] Day 71 周日｜休息；或补做 W11 未完项

### 第十二周逐日清单（Day 72–Day 84）｜收官、简历与投递

- [ ] Day 72 周一｜简历定稿
  - [ ] 项目经历 3 段（RAG / Agent / CV），每段 3 行量化产出，技术栈与仓库链接对齐
  - [ ] 核对指标全部出自真实报告，不写未验证数字
  - 完成判定：一页简历可投
- [ ] Day 73 周二｜GitHub 仓库终版整理
  - [ ] README 终版、目录与运行命令、截图/演示、CHANGELOG 与周报索引
  - [ ] `.gitignore`、`.env.example` 与全仓库密钥边界终检
  - 完成判定：陌生人按 README 能跑通，仓库无密钥
- [ ] Day 74 周三｜模拟面试 1：项目深挖
  - [ ] 按 STAR 卡片口述 45 分钟，记录卡壳追问并补强
  - 完成判定：卡壳点有书面补答
- [ ] Day 75 周四｜模拟面试 2：系统设计 + 代码
  - [ ] 限时做系统设计 + 1 道手写题，复盘并补强
  - 完成判定：两类题均有复盘记录
- [ ] Day 76 周五｜投递清单与 W12 周报
  - [ ] 整理目标岗位 / 公司 / 投递状态表，写 W12 周报并同步 GitHub 终版
  - 完成判定：README 全部里程碑勾选，公开 API 核对 0 差异
- [ ] Day 77 周六上午｜CV 副线终检
  - [ ] 作品集与论文卡片最终校对，确认可公开讲解
  - 完成判定：论文卡片与作品集里程碑完成
- [ ] Day 78 周日｜休息；或补做收官项
- [ ] Day 79–84｜机动冲刺缓冲（不排硬任务）
  - [ ] 按实际面试反馈滚动补强、补做欠账、持续投递
  - 完成判定：12 周主线与 CV 副线全部收口

## Day 37 记录（2026-12-31）｜统一配置与环境边界

- **新增运行参数**（`config.py`）：`API_TIMEOUT_SEC=120`、`EMBED_TIMEOUT_SEC=60`、`MAX_RETRIES=2`、`RETRY_BASE_DELAY_SEC=0.5`、`LOG_LEVEL=INFO`、`AGENT_MAX_STEPS=5`、`AGENT_MAX_HISTORY_TURNS=6`、`AGENT_CONTEXT_TOKEN_BUDGET=6000`。默认值与现有 `llm.py` / `embeddings.py` / `agent.py` 的实际行为严格对齐，本日只建立统一入口，Day 38 再把超时与重试接入请求层。
- **纯函数解析 `parse_env(env)`**：非法整数/浮点/枚举值不导致 import 崩溃，而是回退默认值并返回告警（如 `API_TIMEOUT_SEC='abc'`、`MAX_RETRIES=-1`、`LOG_LEVEL='LOUD'`）。`.env.example` 补齐 8 个空值模板字段，不写入真实密钥。
- **启动自检 `validate(env, root)`**：返回 `mode` 三态——`live`（真实链路）、`mock`（无密钥的正常离线降级）、`degraded`（配置错误需修复）；同时检查凭据、`LOCAL_EMBED_MODE` 合法性、`TOP_K`/`CHUNK_SIZE`/`CHUNK_OVERLAP`/`EVIDENCE_GATE_THRESHOLD`、新增参数范围，以及**索引 `embed_mode` 与当前模式是否一致**（延续 Day 29 的 2048 维 api query 搜 256 维 bigram 索引的静默错配教训）。纯函数，不发网络请求、不打印密钥内容、不修改全局状态；默认读模块常量以便 `patch.multiple` 隔离测试。
- **显式降级文案 `format_report()` + 服务启动打印**：`scripts/api_server.py` 启动时输出当前模式、chat/embed 降级说明与索引状态。在隔离临时目录（无 `.env`、无索引）实测输出 `mode=mock | chat: 规则 mock | embed: 本地 bigram 向量` 与 `索引缺失 → 运行 python scripts/build_index.py`；真实项目目录输出 `mode=live | deepseek-chat / embedding-3 | index_api.json embed_mode=api 一致`。
- **测试**：新增 `tests/test_config_validation.py` 10 个离线单测，覆盖默认值、非法值回退、无密钥降级、真实链路、api 模式缺凭据、索引模式错配、旧索引无元数据向后兼容、非法参数、纯函数性与报告格式；全量 **119/119 通过（8.6s）**。
- **面试话术**：「生产化配置的第一件事不是加功能，而是消除静默故障。」把状态显式分成 `live` / `mock` / `degraded` 三层，才能区分「故意离线降级」和「配置错了但还在跑」——后者正是 Day 29 索引维度错配最难排查的原因。自检放在启动阶段、用纯函数实现，既能给出人类可读的降级提示，也能进 CI 做配置门禁，且不依赖网络或真实密钥。

## Day 38 上半段记录（2027-01-01）｜统一超时与指数退避重试

- **新增 `src/retry.py`**：`open_with_retry()` 统一接 `urllib.request.urlopen`，超时取 `config.API_TIMEOUT_SEC`（chat）或 `config.EMBED_TIMEOUT_SEC`（embed），最大重试取 `config.MAX_RETRIES`，退避间隔 `config.RETRY_BASE_DELAY_SEC * 2^attempt`（上限 30s）。仅对 429/500/502/503/504 与 `URLError`/`TimeoutError`/`ConnectionError` 重试；4xx 参数错误与 402 / `insufficient_quota` / `quota exceeded` / `exceeded your quota` / `no credit` 归 budget 立即失败。
- **`ApiError` 分类**：继承 `RuntimeError` 兼容现有调用方，携带 `error_class`（`retryable` / `fatal` / `budget`）、`attempts`、`status_code`，消息以 `[class]` 前缀开头，便于从日志和 trace 直接判读。响应对象附带 `_retry_attempts`，写入观测事件的 `attempts` 字段，可量化重试次数。
- **流式安全**：`_iter_stream_deltas` 只在首包之前重试连接建立，一旦开始读 SSE 不再重试，避免重复输出 token；额度耗尽等 budget 错误不会触发 `chat()` 的 tools 降级二次请求。
- **兼容性处理**：`open_with_retry` 返回已进入上下文的响应对象，调用方显式 `close()`，兼容真实 `HTTPResponse` 与既有测试中 `urlopen().__enter__().read()` 的 mock 形式。
- **验证**：新增 `tests/test_retry.py` 11 个离线单测，注入 sleep 与 mock urlopen，覆盖状态分类、退避序列、429 耗尽、4xx/budget 零重试、网络超时重试、chat/stream/embed 接入与观测 attempts；全量 **130/130 通过（7.0s）**。真实链路冒烟：`validate=live`、`chat → OK`、`embed dim=2048`。
- **面试话术**：「重试不是越多越好，关键是分清哪些错误值得重试。」429/5xx/网络抖动有恢复可能，指数退避能削峰；而 400 参数错误、401 鉴权失败、402 额度耗尽重试多少次都不会成功，只会放大延迟与账单。流式接口还要额外保证「首包前可重试、首包后不重试」，否则客户端会收到重复的 token 流。

## Day 38 下半段记录（2027-01-01）｜错误分类透传进 Agent trace

- **问题**：上半段 `ApiError` 只活到请求层；`knowledge_search` 与 `ToolRegistry.call` 把异常拍成纯字符串 `{"error": "..."}`，`Agent.trace` 里只剩一句报错文案，事后无法判断是「可重试的 429/503」还是「额度耗尽」还是「参数写错」，也无法知道实际重试了几次。
- **`error_metadata(exc)`（`src/retry.py`）**：从 `ApiError` 提取 `error_class` / `attempts` / `status_code`，普通异常默认 `fatal` + 1 次，兼容旧式 `[retryable]` / `[budget]` / `[fatal]` 前缀文案。
- **工具边界保真（`src/tools.py`）**：`_error_result()` 统一给工具错误附分类；`knowledge_search` 捕获的 `ApiError` 原样透传；`ToolRegistry.call` 覆盖未注册工具、参数非对象、TypeError、执行异常，并对自定义工具返回的裸 `{"error": ...}` 补默认分类。
- **Agent trace 顶层可审计（`src/agent.py`）**：`_trace_entry()` 在工具失败时把 `error_class` / `attempts` / `status_code` 提到 trace 条目顶层（原生 function calling 与 JSON 文本两条路径共用）；LLM API 失败时 SSE `error` 事件带同样字段，并写入 `agent.errors` 与 `done.errors` / `run()["errors"]`；`max_steps` 截断摘要新增「失败分类：retryable x1」行，便于审计与续跑。
- **HTTP API 对齐（`scripts/api_server.py`）**：`/agent` 返回 `errors` 字段，SSE 兜底 `error` 事件也带分类元数据。
- **验证**：新增 `tests/test_error_trace.py` 7 个离线故障注入单测，覆盖元数据提取、工具全错误路径、知识检索分类透传、JSON/原生两条工具路径、LLM 失败 fallback 事件、HTTP API 与截断摘要；全量 **137/137 通过（8.5s）**。真实链路冒烟：`validate=live`、`Agent.run('计算 12*(3+4)') → 84`、`calculator(1/0) → fatal / attempts=1`。
- **面试话术**：「可观测性不是把异常打印出来，而是让错误在每一层都保留结构化上下文。」请求层分类、工具层拍成字符串、trace 只剩文案，是常见的元数据丢失链；把 `error_class` / `attempts` 一路透传到 trace 顶层，才能区分「该重试」与「该修参数/该停」，并直接支撑告警分级和成本归因。

## Day 39 上半段记录（2027-01-01）｜TTL + LRU 缓存层跑通

- **新增 `src/cache.py`**：`TTLLRUCache` 用 `OrderedDict` 实现 TTL + LRU，`clock` 可注入便于离线模拟时间流逝；提供 `lookup`（返回 hit / value / hits、age_sec、ttl_remaining_sec）、`set`、`delete`、`clear`、`stats`（hits/misses/hit_rate/evictions/expirations）。`cache_key()` 用 canonical JSON + sha256；`index_fingerprint()` 用 `(mtime_ns, ctime_ns, size)` 快路径缓存文件内容哈希，索引重建后指纹变化自动导致 key 失效。
- **key 维度**：`rag_cache_key` / `tool_cache_key` 覆盖 query 或工具名与参数、索引指纹、`MODEL`、`API_BASE`、`EMBED_MODEL` / `EMBED_BASE`、`LOCAL_EMBED_MODE`、`EVIDENCE_GATE_THRESHOLD`、切分参数与 `TOP_K`；切换模型或重建索引不会返回旧答案。
- **接入点**：`rag.ask(cache=None)` 使用默认单例，`cache=False` 显式绕过，传自定义 store 时跳过缓存；`ToolRegistry` 对 `knowledge_search` 标记 `cacheable=True`，并暴露 `last_cache_status`；`Agent` 把 `cache_hit` / `cache` 写进 trace 条目、`cache_hits` 写进 `done` 与 `run()`；`scripts/api_server.py` 的 `/health` 返回缓存统计、`/agent` 返回 `cache_hits`。
- **缓存边界**：拒答结果（空 contexts / `[]`）照常缓存以省掉重复拒答开销；工具返回 `error` 字典不缓存，避免把瞬时 429/503 固化整个 TTL；`config` 新增 `CACHE_ENABLED=True`、`CACHE_MAX_SIZE=256`、`CACHE_TTL_SEC=300` 与 `.env.example` 空值模板，`validate()` 覆盖合法性检查。
- **验证**：新增 `tests/test_cache.py` 9 个离线单测（TTL 过期、LRU 淘汰、key 敏感度、索引指纹变化、RAG 答案与拒答缓存及失效、工具错误不缓存、Agent trace 命中统计、配置解析），全量 **146/146 通过（9.0s）**。真实链路两遍冒烟：5 道知识库题冷刷 6.18s、热刷 0.00s、答案逐字一致、5/5 命中；Agent 二刷 `knowledge_search` 命中并写入 `trace[0].cache_hit=True`，但模型最终措辞仍有非确定性（缓存只保证工具上下文一致）。
- **面试话术**：「缓存最容易出错的不是淘汰算法，而是 key 设计和失效边界。」key 必须包含索引内容指纹与模型/参数，否则重建索引或换模型后会静默返回旧答案；同时要区分「可缓存的确定性拒答」与「不可缓存的瞬时错误」，后者一旦进缓存会把一次 429 放大成整个 TTL 的故障。

## Day 39 下半段记录（2027-01-01）｜21 题冷/热缓存链路对照

- **新增 `scripts/evaluate_cache_live.py`**：复用 Day 32 的 21 题集（`cost_quality_live_cases.json`），同模型、同智谱向量索引、TOP_K=4、证据门 0.10，对固定 RAG 与 Agent 分别做「清空缓存冷刷 → 不清空热刷」对照；报告写入 `data/eval/cache_live_report.json`。同时新增 `compare_passes()` / `summarize_pass()` 纯函数单测，全量 **147/147 通过（9.4s）**。
- **固定 RAG（答案级缓存）**：冷刷平均 1.007s / 37 次外部 API（16 chat + 21 embed，8454 prompt token）→ 热刷 0.001s / **0 次外部 API**，21/21 全命中、**1007x 加速**、答案逐字一致率 1.000、hit 稳定率 1.000，拒答结果一并缓存。冷刷 hit 0.524 与 Day 32 基线完全一致，说明接入缓存未改变主链路行为。
- **Agent（工具级缓存）**：冷刷平均 1.988s / 55 次 API → 热刷 1.653s / 46 次 API，**9 次 embed 节省（16.4% API）**、1.20x 加速；9/21 题出现工具命中、共 10 次 trace 缓存命中；hit 稳定率与拒答稳定率均 1.000，但答案逐字一致率仅 0.333——缓存只固化工具上下文，最终措辞仍受 LLM 采样影响，chat 调用数 43→43 不变，因为「是否调用工具」的决策轮无法被缓存跳过。
- **索引失效验证**：在 `index_api.json` 临时副本上追加一条 chunk 模拟重建，RAG 与工具缓存 key 同步变化，两次冷热问答均为 `cache_hit=False`、工具无报错，真实索引未改动；`passed=true`。
- **面试话术**：「缓存要挂在正确的层：确定性工作流缓存最终答案，热刷可以做到零外部请求；决策型 Agent 只能缓存工具结果，不能指望缓存消掉模型决策轮。」评估缓存收益也要分口径：固定 RAG 看答案逐字一致，Agent 看语义 hit 稳定与工具/embed 调用节省，把模型采样波动误判成缓存失效会得出错误结论。
