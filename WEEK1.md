# 第一周逐日清单（80% GenAI / 20% CV）

目标：W3 结束时产出一个能跑的 API 小工具 + 一张 PyTorch 训练日志截图。

规则：每天结束前 commit；周五写三行周报；周六上午固定 CV 4 小时。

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
