# Day23–Day25 Commit 记录（W5 第一周）

> 仓库：https://github.com/BestBraver/genai-intern
> 核对方式：GitHub 公开 API（2026-12-15 17:17 UTC+8）
> 时间标注：**UTC**（北京时间 = UTC + 8）
> 范围：Day23 评测扩容 → Day24 检索优化 + 一致性补丁 → Day25 负样本拒答，共 **26 个 commit**
> 说明：`push_via_api.py` 按文件逐个提交，每条 commit 对应一个文件；commit message 即该文件本次变更摘要。

## 总览

| 分组 | commit 数 | 日期（UTC） | 主题 | 核心变化 |
| --- | ---: | --- | --- | --- |
| Day 23 | 8 | 12-14 11:09 | RAG 评测集扩容 + 分层指标 | 33 → 56 题，正负样本拆开算 |
| Day 24 主体 | 6 | 12-14 11:34 | 零依赖检索优化 | char → bigram，synonym recall 0.2 → 0.8 |
| Day 24 补丁 | 4 | 12-14 13:37 | 索引模式一致性校验 | 索引自带 embed_mode，堵住测试污染 |
| Day 25 | 8 | 12-15 08:27 | 负样本拒答证据门 | rejection 0 → 0.556，零误杀 |

---

## Day 23 — RAG 评测集扩容 + 分层指标

**日期**：2026-12-14 11:09:26–11:10:05 UTC（北京 19:09–19:10）

**做了什么**：新建 56 题评测集（9 负样本 / 7 陷阱题 / 5 同义改写 / 7 推理题），每题带 `type` 与 `difficulty`。评测模块新增正负样本分层——正样本看 recall/hit，负样本单独看 rejection，legacy 全样本口径保留以复现 W2 历史数字。

| # | SHA | Commit message | 对应文件 | 时间（UTC） |
| ---: | --- | --- | --- | --- |
| 1 | [`364ebd5`](https://github.com/BestBraver/genai-intern/commit/364ebd5) | Day 23: expand RAG eval set and add layered metrics with W5 plan | `WEEK1.md` | 11:09:26 |
| 2 | [`c24f376`](https://github.com/BestBraver/genai-intern/commit/c24f376) | Day 23: document layered evaluation metrics and negative-sample scoring | `README.md` | 11:09:30 |
| 3 | [`b9bfe71`](https://github.com/BestBraver/genai-intern/commit/b9bfe71) | Day 23: add layered evaluation changelog entry | `CHANGELOG.md` | 11:09:33 |
| 4 | [`89c286a`](https://github.com/BestBraver/genai-intern/commit/89c286a) | Day 23: add layered metrics separating positive recall from negative rejection | `src/evaluate.py` | 11:09:43 |
| 5 | [`fc7f9a3`](https://github.com/BestBraver/genai-intern/commit/fc7f9a3) | Day 23: print layered metrics and save per-dataset report files | `scripts/evaluate.py` | 11:09:51 |
| 6 | [`022c261`](https://github.com/BestBraver/genai-intern/commit/022c261) | Day 23: expand RAG evaluation set to 56 cases with type and difficulty labels | `data/eval/questions_v3.json` | 11:09:56 |
| 7 | [`0da4bb5`](https://github.com/BestBraver/genai-intern/commit/0da4bb5) | Day 23: record layered evaluation results on 56-case set | `data/eval/questions_v3_report.json` | 11:09:59 |
| 8 | [`da82737`](https://github.com/BestBraver/genai-intern/commit/da82737) | Day 23: add tests for layered evaluation and legacy metric compatibility | `tests/test_eval_layered.py` | 11:10:05 |

**关键结果**：char 基线正样本 recall 0.83 / hit 0.723，synonym recall 仅 0.2，rejection 0.0。同义改写弱点和负样本不拒答两个问题被量化出来，直接引出 Day24/Day25。

---

## Day 24 主体 — 零依赖检索优化（char → bigram）

**日期**：2026-12-14 11:34:03–11:34:50 UTC（北京 19:34）

**做了什么**：对比 char/bigram × TOP_K 3/5/8 四种组合，选 `bigram + TOP_K=3`——2-gram 加同义词归一，零依赖、不扩大召回窗口、不增加 token 成本。默认模式改 bigram，char/api 保留可切换。

| # | SHA | Commit message | 对应文件 | 时间（UTC） |
| ---: | --- | --- | --- | --- |
| 1 | [`17ca1c0`](https://github.com/BestBraver/genai-intern/commit/17ca1c0) | Day 24: record zero-dependency bigram retrieval optimization | `WEEK1.md` | 11:34:03 |
| 2 | [`6e982f8`](https://github.com/BestBraver/genai-intern/commit/6e982f8) | Day 24: document char-to-bigram optimization and layered metrics | `README.md` | 11:34:06 |
| 3 | [`a683fc0`](https://github.com/BestBraver/genai-intern/commit/a683fc0) | Day 24: add bigram optimization changelog entry | `CHANGELOG.md` | 11:34:15 |
| 4 | [`088e7f6`](https://github.com/BestBraver/genai-intern/commit/088e7f6) | Day 24: default LOCAL_EMBED_MODE to bigram for zero-dependency retrieval | `config.py` | 11:34:18 |
| 5 | [`fd32ba8`](https://github.com/BestBraver/genai-intern/commit/fd32ba8) | Day 24: update layered evaluation results after bigram optimization | `data/eval/questions_v3_report.json` | 11:34:46 |
| 6 | [`25320f1`](https://github.com/BestBraver/genai-intern/commit/25320f1) | Day 24: add per-mode baseline tests for char and bigram retrieval | `tests/test_eval_layered.py` | 11:34:50 |

**关键结果**：正样本 recall 0.83 → 0.894，synonym recall 0.2 → 0.8，v2 基线 0.788/0.697 → 0.848/0.788。测试用 `unittest.mock.patch` 分模式锁死两组基线，切回 char 可复现 W2 数字。

---

## Day 24 补丁 — 索引模式一致性校验

**日期**：2026-12-14 13:37:52–13:38:24 UTC（北京 21:37–21:38）

**做了什么**：复盘 TOP_K 时发现落盘索引是 char 建的向量、config 已默认 bigram（相似度仅 0.26），导致评测数字与文档对不上。三层防护：save 写 `embed_mode` 元数据 / `check_embed_mode()` 三态判定 / load 在错配时告警。同时修掉一个潜伏副作用——`test_smoke.py` 跑测试会把真实索引覆盖成 char，改为写临时文件。

| # | SHA | Commit message | 对应文件 | 时间（UTC） |
| ---: | --- | --- | --- | --- |
| 1 | [`e9c45d0`](https://github.com/BestBraver/genai-intern/commit/e9c45d0) | Day 24: persist embed_mode metadata and warn on index/config mismatch | `src/vectorstore.py` | 13:37:52 |
| 2 | [`e78fe51`](https://github.com/BestBraver/genai-intern/commit/e78fe51) | Day 24: allow build_index to save to a custom path for isolated tests | `src/rag.py` | 13:37:55 |
| 3 | [`109e1da`](https://github.com/BestBraver/genai-intern/commit/109e1da) | Day 24: add index/config embedding mode consistency regression tests | `tests/test_index_consistency.py` | 13:38:18 |
| 4 | [`25639c1`](https://github.com/BestBraver/genai-intern/commit/25639c1) | Day 24: write temp index in pipeline test to avoid polluting real index | `tests/test_smoke.py` | 13:38:24 |

**关键结果**：向量指纹相似度恢复到 1.0，评测报告回到 0.75/0.894；全量测试 50 → 58，连跑两次索引不再被污染。

---

## Day 25 — 负样本拒答（证据门）

**日期**：2026-12-15 08:27:23–08:28:06 UTC（北京 16:27–16:28）

**做了什么**：先用阈值曲线定方案（0.10 是零误杀帕累托点），再落地检索层证据门——query 内容词覆盖率低于阈值时清空 contexts，生成层收到空 contexts 统一短路拒答（mock 与真实 API 一致）。

| # | SHA | Commit message | 对应文件 | 时间（UTC） |
| ---: | --- | --- | --- | --- |
| 1 | [`bbe9993`](https://github.com/BestBraver/genai-intern/commit/bbe9993) | Day 25: add negative-sample refusal record and threshold tradeoff analysis | `WEEK1.md` | 08:27:23 |
| 2 | [`f59498a`](https://github.com/BestBraver/genai-intern/commit/f59498a) | Day 25: document evidence gate refusal and rejection threshold tradeoff | `README.md` | 08:27:26 |
| 3 | [`00935cf`](https://github.com/BestBraver/genai-intern/commit/00935cf) | Day 25: add evidence gate refusal changelog entry | `CHANGELOG.md` | 08:27:28 |
| 4 | [`4d3b0d3`](https://github.com/BestBraver/genai-intern/commit/4d3b0d3) | Day 24: default LOCAL_EMBED_MODE to bigram; Day 25: add evidence gate threshold | `config.py` | 08:27:30 |
| 5 | [`ad7ef3a`](https://github.com/BestBraver/genai-intern/commit/ad7ef3a) | Day 25: short-circuit refusal on empty contexts for mock and real API | `src/llm.py` | 08:27:35 |
| 6 | [`a7a9590`](https://github.com/BestBraver/genai-intern/commit/a7a9590) | Day 25: add evidence_gate using query content-token coverage for refusal | `src/rag.py` | 08:27:43 |
| 7 | [`8dd5084`](https://github.com/BestBraver/genai-intern/commit/8dd5084) | Day 25: record rejection 0.556 after evidence gate, positives unchanged | `data/eval/questions_v3_report.json` | 08:27:59 |
| 8 | [`48d901b`](https://github.com/BestBraver/genai-intern/commit/48d901b) | Day 25: add evidence gate and negative refusal regression tests | `tests/test_evidence_gate.py` | 08:28:06 |

> 注：第 4 条 `4d3b0d3` 的 message 同时提到 Day24 与 Day25——`config.py` 这次既保留 Day24 的 bigram 默认值，又新增 Day25 的 `EVIDENCE_GATE_THRESHOLD`。

**关键结果**：rejection 0 → 0.556（5/9，零误杀），正样本 recall 0.894 / hit 0.809 完全不变。全量测试 58 → 72。

---

## 三天指标演进

| 指标 | Day23 基线（char） | Day24 优化后（bigram） | Day25 拒答上线 |
| --- | ---: | ---: | ---: |
| 正样本 recall@3 | 0.83 | 0.894 | 0.894 |
| 正样本 answer_hit | 0.723 | 0.809 | 0.809 |
| synonym recall | 0.2 | 0.8 | 0.8 |
| 负样本 rejection | 0.0 | 0.0 | **0.556** |
| legacy answer_hit | 0.607 | 0.679 | 0.768 |

两周测试数变化：Day23 46 → Day24 50（+4）→ 补丁 58（+8）→ Day25 72（+14）。

## 面试可讲的三个点

1. **评测口径决定数字**：负样本本就不该被检索到，用 recall 算恒为 0 是常见错误；拆成正样本 recall/hit 与负样本 rejection 后，指标才反映真实能力。
2. **零依赖不等于效果差**：bigram + 手工同义词表把同义改写召回翻 4 倍，TOP_K 保持 3 不增 token 成本；真正的语义向量是 api 模式，可随时切。
3. **拒答先过检索层**：hash embedding 下正负样本相似度完全重叠，光靠提示词没用；内容词覆盖率是零依赖近似判据，阈值选 0.10 讲帕累托——宁可漏拒不可误拒。
