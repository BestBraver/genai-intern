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
```

## 配置

复制 `.env.example` 为 `.env` 后填写：

- `API_BASE` / `API_KEY` / `MODEL`：OpenAI 兼容接口，留空则使用 mock 回答。当前用 DeepSeek `deepseek-chat`。
- `EMBED_BASE` / `EMBED_KEY` / `EMBED_MODEL`：独立的 embedding 接口，与 chat 分离。当前用智谱免费 `embedding-3`（2048 维）。
- `LOCAL_EMBED_MODE`：`char`（单字 hash，基线）/ `bigram`（2-gram + 同义词）/ `api`（真实向量）。
- `VECTOR_BACKEND`：`python`（默认，零依赖）或 `faiss`（需 `pip install faiss-cpu numpy`）。
- `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K`：切分与检索参数。

评测集切换：`python scripts/evaluate.py data/eval/questions_v2.json`（33 条，7 类难度）。

## 目录结构

```
genai-intern/
├── WEEK1.md              第一周逐日清单 + Day 6-10 记录
├── config.py             配置读取
├── src/
│   ├── loaders.py        文档加载
│   ├── chunking.py       文档切分
│   ├── embeddings.py     单字 hash / bigram / 真实 API 三种模式
│   ├── vectorstore.py    python / faiss 两种后端
│   ├── llm.py            OpenAI 兼容 Chat 接口 + mock
│   ├── rag.py            建索引 + 问答管线
│   └── evaluate.py       两层评测（含负样本拒答判定）
├── scripts/              命令行入口
├── comparison/           LangChain 对照实现 + 七环节对照表
├── data/raw/             3 篇知识库文档（md/txt）
├── data/eval/            评测问题（questions.json 20 条 / questions_v2.json 33 条）
└── tests/                冒烟测试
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
| 冒烟测试 | 3 个全过 | `python -m unittest discover -s tests` |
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

## 当前里程碑

- [x] 骨架可运行（W1 Day 1）
- [x] RAG demo v1 + 评测表（W1 Day 4）
- [x] 真实 API + 检索优化 + 33 条分级评测（W2 Day 10）
- [ ] Agent 版 RAG + 论文卡片（W9）
- [ ] 完整仓库 + 简历 + 投递（W12）

## 下一步

按 `WEEK1.md` 逐天推进。W3 进入 Agent：工具调用 / 多轮对话 / 简单记忆。每天结束前 commit，周五写三行周报。
