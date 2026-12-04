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
- 
## 第一周周报（2026-11-30 ~ 12-05）

**做了什么**：Day 1–5 跑通 RAG 全链路（加载→切分→Embedding→向量库→检索→生成→评测），建公开仓库并积累 8+ commit；评测集从 5 条扩到 20 条，做了 chunk 参数、context 数量、TOP_K 三组对比实验。

**卡在哪**：真实 API 中转站先限流后封禁上游通道，全程用 mock 模式完成；远程服务器被校园网网关拦截，无法直连 GitHub，最终用网页版提交解决。

**下周改什么**：找到可用的 API 或本地模型接入真实生成，把 recall/hit 拆开对比；扩充知识库文档让评测更有区分度；启动 CV 副线跑通 PyTorch 训练循环。



