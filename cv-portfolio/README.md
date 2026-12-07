# CV 作品集（20% 副线）

> 主线是 GenAI 应用（`genai-intern` 的 RAG / Agent / 评测）。这里收录此前在 PyCharm 完成的 PyTorch 项目，作为 CV 副线的可展示成果。
> 目标不是刷满 CV 三大任务，而是**能讲清一个 PyTorch 项目、读懂 2 篇 CV 论文**。

## 项目清单

| 项目 | 目录 | 核心内容 | 适合讲什么 |
| --- | --- | --- | --- |
| 灾难性遗忘 / 持续学习 | `continual-learning/` | ResNet-18 + CIFAR-10 复现遗忘；EWC / 重放 / 参数隔离三种抗遗忘方法；MNIST 双任务 + 特征图可视化 | **主推**：训练循环五步 + 对比实验设计 + 一个完整的 CV 问题从复现到缓解 |
| ViT from Scratch | `vit-mnist/` | 用 `torch.nn` 从零搭 Vision Transformer 跑 MNIST；patch embedding / CLS / 位置编码 / encoder / MLP head | Transformer 结构理解；和 LLM 的 attention 机制形成呼应 |
| Transformer 消融实验 | `continual-learning/ablation_summary.md` | 1500 步 × 3 种子，8 组消融，p 值显著性 | 实验严谨性：为什么 no_pe / no_residual 显著掉点，post_ln_warmup 不显著 |

## 主推项目：灾难性遗忘

**一句话**：在 CIFAR-10 上把 10 类拆成任务 A（0-4）和任务 B（5-9），先训 A 再训 B，观察 A 的准确率是否崩塌，并用三种经典方法缓解。

**实验设计**：

- 基线：ResNet-18 从头训练任务 A，5 epoch 后任务 A 测试准确率约 **79.92%**（脚本注释中记录的基线）；
- 复现遗忘：`train_forgetting.py` 在 A 权重上继续训 B，再用 A 的测试集回测，`Forgetting = 79.92 - Acc_A_after`；
- 三种缓解方法：
  - EWC（`train_forgetting_ewc.py`）：用 Fisher 信息矩阵约束重要参数；
  - 重放（`train_forgetting_replay.py`）：混一部分旧任务数据；
  - 参数隔离（`train_forgetting_isolation.py`）：冻结重要参数，只留部分给新任务。
- MNIST 版本（`mnist_continual.py`）把数字拆成 0-4 / 5-9，配特征图可视化。

**结果图**：见 `continual-learning/results/`。其中 `fig_final.png` / `fig_delta.png` 是 Transformer 消融实验（1500 步 × 3 种子，带误差棒），`mnist_*_result.png` 是 MNIST 特征图对比。

> 注：各抗遗忘方法的最终准确率没有持久化为文本文件，运行脚本会在终端打印 `Acc_A_after` 和 `Forgetting`。如需精确数字，重跑对应脚本即可（权重文件未随仓库提交，需重新训练）。

## 面试话术（30 秒版）

> "我做过一个灾难性遗忘的复现实验。把 CIFAR-10 拆成两个 5 类任务，ResNet-18 先训任务 A 到约 80%，再接着训任务 B，A 的准确率会明显下降——这就是 catastrophic forgetting。我实现了三种缓解方法：EWC 用 Fisher 信息衡量参数重要性并加约束，replay 混旧数据，参数隔离直接冻结重要参数，然后对比它们的遗忘程度。这个实验让我理解了训练循环的每个环节：取数据、前向、算 loss、反向、更新，也让我做了多组对照实验和显著性检验。"

## 和主线的呼应

- **评测思路一致**：主线 RAG 用 recall / answer_hit 两层拆问题；这里用 `Acc_A_before` vs `Acc_A_after` 拆"学会新任务"和"忘掉旧任务"。
- **对照实验习惯一致**：主线做三轮 embedding 对比；这里做四种抗遗忘方法 + 8 组 transformer 消融。
- **可复现性**：主线 `temperature=0` 保证问答稳定；这里 3 个随机种子 + 误差棒 + p 值。

## 运行方式

需要 PyTorch 环境（远程 `~/venvs/dl` 已装 torch 2.6.0+cu124 / torchvision 0.21.0）：

```bash
cd cv-portfolio/continual-learning
python train_forgetting.py          # 复现遗忘
python train_forgetting_ewc.py      # EWC
python train_forgetting_replay.py   # 重放
python train_forgetting_isolation.py # 参数隔离
```

MNIST 视觉化脚本依赖 `mnist_task_A.pth` / `mnist_task_B_no_protect.pth`（小权重，未随仓库提交）。

ViT 项目见 `vit-mnist/README.md`，含完整 notebook。
