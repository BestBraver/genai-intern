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

- `API_BASE` / `API_KEY` / `MODEL`：OpenAI 兼容接口，留空则使用 mock 回答。
- `EMBED_MODEL`：留空使用本地 hash embedding；填写后调用真实向量接口。
- `VECTOR_BACKEND`：`python`（默认，零依赖）或 `faiss`（需 `pip install faiss-cpu numpy`）。
- `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K`：切分与检索参数。

## 目录结构

```
genai-intern/
├── WEEK1.md              第一周逐日清单
├── config.py             配置读取
├── src/
│   ├── loaders.py        文档加载
│   ├── chunking.py       文档切分
│   ├── embeddings.py     本地 hash / 真实 API embedding
│   ├── vectorstore.py    python / faiss 两种后端
│   ├── llm.py            OpenAI 兼容 Chat 接口 + mock
│   ├── rag.py            建索引 + 问答管线
│   └── evaluate.py       召回率与答案命中评测
├── scripts/              命令行入口
├── data/raw/             放你自己的文档（md/txt）
├── data/eval/            评测问题
└── tests/                冒烟测试
```

## 远程 Linux（SSH）环境

远程命令用 `python3`，中文问题要加引号：

```bash
cd ~/genai-intern
python3 scripts/ask.py "RAG 是什么"
```

## 当前指标（W1 Day 4，mock 模式）

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 冒烟测试 | 3 个全过 | `python -m unittest discover -s tests` |
| 评测集 | 20 条 | 定义 / 细节 / 同义改写 / 负样本四类 |
| recall@3 | 0.9 | 检索层：相关片段是否被检索到 |
| answer_hit | 0.9 | 生成层：答案是否包含关键信息 |
| chunk 数 | 5 | `CHUNK_SIZE=150 / OVERLAP=80` |

**调试经验**（面试可讲）：用 recall 先定位问题在哪一层。recall=0 是检索层失败，改生成层无效；recall=1 但 hit=0 才是生成层问题。`TOP_K` 从 3 增到 5 能提升 recall，但片段排序靠后时生成层仍可能用不上。

## 当前里程碑

- [x] 骨架可运行（W1 Day 1）
- [x] RAG demo v1 + 20 条评测表（W1 Day 4）
- [ ] Agent 版 RAG + 论文卡片（W9）
- [ ] 完整仓库 + 简历 + 投递（W12）

## 下一步

按 `WEEK1.md` 逐天推进。每天结束前 commit，周五写三行周报。
