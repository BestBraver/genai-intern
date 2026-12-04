# 手写 RAG vs LangChain 对照

同一个 RAG 流程，两种实现。目的不是"用框架代替手写"，而是**理解框架封装了什么**——这样面试问"为什么用 LangChain"时，你能答出它具体省了哪些事、代价是什么。

手写版：`src/rag.py`（30 行）+ `src/` 下各模块
框架版：`langchain_rag.py`（需装依赖才能跑）

## 逐步对照

| 环节 | 手写版 | LangChain | 框架帮你做了什么 | 代价 |
| --- | --- | --- | --- | --- |
| ① 文档加载 | `loaders.py` 自己写 md/txt 读取 | `DirectoryLoader` + `TextLoader` | 支持几十种格式（PDF/DOCX/HTML…），自动递归目录 | 行为不透明，编码错误难排查 |
| ② 文档切分 | `chunking.py` 手写滑动窗口 | `RecursiveCharacterTextSplitter` | 按分隔符层级递归切分，自动保留 overlap | 分隔符优先级要自己调，中文需自定义 |
| ③ Embedding | `embeddings.py` 手写 hash / API 调用 | `OpenAIEmbeddings` | 统一的接口，切换模型只改一行 | 锁定 provider 的调用格式 |
| ④ 向量库 | `vectorstore.py` 手写余弦相似度 + JSON 存储 | `FAISS.from_documents()` | 一行完成编码、建索引、存储；支持大规模 | 多一层抽象，调试要懂 FAISS |
| ⑤ 检索 | `store.search(vec, top_k)` | `as_retriever(k=3)` | 统一的 retriever 接口，可换检索策略 | 接口泛化，特殊逻辑要自己写 |
| ⑥ Prompt | `llm.py` 里 f-string 拼接 | `ChatPromptTemplate` | 模板变量自动填充，支持多消息角色 | 语法要学（大括号转义坑） |
| ⑦ 编排 | `rag.py` 里手写函数调用顺序 | LCEL 管道 `\|` 串联 | 声明式组合，天然支持流式、并行、重试 | 调试链路长，报错StackTrace深 |

## 什么时候用手写，什么时候用框架

**用手写**（你已经做的）：
- 学习阶段——必须搞懂每一步在干什么
- 流程简单、需要完全掌控细节
- 面试要证明"我不是只会调包"

**用框架**：
- 快速原型——几十种文档格式、多种向量库随时切换
- 生产环境——需要流式输出、异步、重试、可观测性
- 团队协作——统一的抽象层降低沟通成本

**最佳策略**（也是你简历上能讲的）：先用手写版吃透原理，再用框架版验证"我知道框架在封装什么"。面试时说："我两种都实现过，知道 LangChain 的每一步对应底层什么操作，所以能判断什么时候该用、什么时候不该用。"

## 怎么运行框架版（可选）

```bash
pip install langchain langchain-openai langchain-community faiss-cpu
export OPENAI_API_KEY=你的key
export API_BASE=你的接口地址   # 可选，用兼容接口时填
cd comparison
python langchain_rag.py
```

装不上或网络不通都没关系——**对照表和代码本身就是今天的学习成果**，理解了封装关系就达到了 Day 8 的目标。

## 关键认知

框架的核心价值是**统一抽象**：把"文档加载、切分、向量化、检索、生成"抽象成可组合的接口，换任何一个组件不用改其他代码。但这个抽象不是免费的——它带来调试复杂度、版本兼容问题、以及"不知道底层在干什么"的风险。

你现在两种都写过，这个认知是实打实的。
