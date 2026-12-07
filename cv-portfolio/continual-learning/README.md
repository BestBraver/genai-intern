# 灾难性遗忘 / 持续学习实验

## 问题

神经网络顺序学习多个任务时，学完新任务会大幅遗忘旧任务。本实验复现这一现象，并对比三种经典缓解方法。

## 实验设置

- 数据集：CIFAR-10，拆成任务 A（类别 0-4）和任务 B（类别 5-9，标签重映射到 0-4）
- 模型：ResNet-18 从头训练（`weights=None`），改首层卷积适配 32×32，去掉 maxpool，fc 输出 5 类
- 优化器：SGD + momentum 0.9 + weight_decay 5e-4，lr=0.01，5 epoch
- 设备：自动选择 cuda / cpu
- 基线：任务 A 训练后测试准确率约 **79.92%**（`train_forgetting.py` 注释记录）

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `train_forgetting.py` | 复现遗忘：训 A → 存权重 → 载入 A 权重训 B → 回测 A，打印 `Forgetting = 79.92 - Acc_A_after` |
| `train_forgetting_ewc.py` | EWC：用 Fisher 信息矩阵估计参数重要性，在 B 阶段加二次惩罚约束重要参数 |
| `train_forgetting_replay.py` | 经验重放：训练 B 时混入旧任务样本 |
| `train_forgetting_isolation.py` | 参数隔离：按重要性冻结最重要的一部分参数，只让其余参数适配 B |
| `mnist_continual.py` | MNIST 版：数字 0-4 / 5-9 双任务，带特征图与简化 Grad-CAM 可视化 |
| `mnist_compare.py` | 对比任务 A 模型与无保护模型的卷积特征图 |
| `ablation_summary.md` | Transformer 消融实验汇总（1500 步 × 3 种子，8 组，含 p 值） |
| `results/` | 实验图：`fig_final.png` / `fig_delta.png`（消融结果）、`mnist_*_result.png`（特征图） |

## 训练循环五步

所有训练脚本都遵循同一结构，面试时可直接讲：

1. **取数据**：`Dataset` + `DataLoader`，任务拆分用 `Subset` + 自定义 `TargetShiftDataset` 做标签重映射；
2. **前向**：`outputs = model(inputs)`；
3. **算 loss**：`nn.CrossEntropyLoss()`；
4. **反向**：`loss.backward()`；
5. **更新**：`optimizer.step()`，每步前 `optimizer.zero_grad()`。

评估阶段用 `model.eval()` + `torch.no_grad()`，`model.train()` 切回训练。

## 复现命令

```bash
python train_forgetting.py           # 输出 Acc_A_after 和 Forgetting
python train_forgetting_ewc.py
python train_forgetting_replay.py
python train_forgetting_isolation.py
```

> `.pth` 权重文件未随仓库提交（43M/个，且需配套数据）。脚本会重新训练并生成权重。MNIST 可视化脚本依赖 `mnist_task_A.pth` / `mnist_task_B_no_protect.pth`（小权重），需先运行 `mnist_continual.py` 生成。
