import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import copy  # 用于深拷贝模型参数
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm  # 用于显示进度条

# 1. 设置设备（如果有显卡就用GPU，否则用CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. 超参数设置（对应你需要理解的“学习率、优化器”）
BATCH_SIZE = 128
LEARNING_RATE = 0.01
EPOCHS = 5

# 3. 数据预处理与加载（对应 Dataset/DataLoader）
# CIFAR-10 是 32x32 的彩色图像，所以我们要做标准化
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),  # 数据增强：随机裁剪
    transforms.RandomHorizontalFlip(),  # 数据增强：随机翻转
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

# 下载并加载 CIFAR-10 数据集
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
# ================= 修改一：数据拆分与标签映射 =================
# 1. 筛选索引
idx_A = [i for i, (_, label) in enumerate(trainset) if label < 5]
idx_B = [i for i, (_, label) in enumerate(trainset) if label >= 5]

trainset_A = Subset(trainset, idx_A)
trainset_B_raw = Subset(trainset, idx_B)

# 2. 包装任务B（标签 5-9 映射到 0-4）
class TargetShiftDataset(torch.utils.data.Dataset):
    def __init__(self, subset, shift):
        self.subset = subset
        self.shift = shift
    def __getitem__(self, index):
        img, label = self.subset[index]
        return img, label - self.shift
    def __len__(self):
        return len(self.subset)

trainset_B = TargetShiftDataset(trainset_B_raw, shift=5)

# 3. 生成新的 DataLoader
trainloader_A = DataLoader(trainset_A, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
trainloader_B = DataLoader(trainset_B, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

# 测试集A (用于评估遗忘)
testset_A = Subset(testset, [i for i, (_, label) in enumerate(testset) if label < 5])
testloader_A = DataLoader(testset_A, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 4. 定义模型（ResNet-18）
# 注意：原版 ResNet-18 是为 224x224 图像设计的。对于 CIFAR-10 的 32x32 图像，
# 我们需要修改第一层卷积（去掉 maxpool，改小卷积核）和全连接层。
from torchvision.models import resnet18

model = resnet18(weights=None)  # 从头训练，不使用预训练权重
# 修改第一层，适应 32x32 输入
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()  # 去掉最大池化层
# 修改全连接层，输出 10 个类别
model.fc = nn.Linear(model.fc.in_features, 5)
model = model.to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"ResNet-18 总参数量: {total_params / 1e6:.2f} M")

# 5. 定义损失函数和优化器（对应“损失、优化器”）
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

# 6. 训练与测试循环
for epoch in range(EPOCHS):
    model.train()  # 切换到训练模式
    running_loss = 0.0
    correct = 0
    total = 0

    # 使用 tqdm 显示进度条
    train_bar = tqdm(trainloader_A, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")
    for inputs, labels in train_bar:
        inputs, labels = inputs.to(device), labels.to(device)

        # 核心四步：梯度清零 -> 前向传播 -> 反向传播 -> 更新参数
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        train_bar.set_postfix(loss=running_loss / len(train_bar), acc=100. * correct / total)

    # 测试阶段（评估模型性能）
    model.eval()
    test_correct = 0
    test_total = 0
    test_loss = 0.0  # 新增：记录测试集loss
    with torch.no_grad():
        for inputs, labels in testloader_A:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)  # 新增：计算loss
            test_loss += loss.item()  # 新增：累加loss

            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()

    # 打印时加上测试集Loss
    avg_test_loss = test_loss / len(testloader_A)
    print(f"Epoch {epoch + 1} Test Loss: {avg_test_loss:.4f}, Task A Test Accuracy: {100. * test_correct / test_total:.2f}%\n")

# 保存任务A的模型权重
print("训练完成！")
torch.save(model.state_dict(), 'model_task_A.pth')
print("任务A模型已保存！")
# 记得记录：Acc_A_before = 79.92%

# ================= 计算任务A的Fisher信息矩阵 =================
print("\n正在计算任务A的Fisher信息矩阵...")

# 保存任务A的最终参数（用于计算Fisher和后续的EWC损失）
model_task_A_params = {n: p.clone().detach() for n, p in model.named_parameters()}

# 初始化Fisher信息矩阵（与参数同形状的全零张量）
fisher_matrix = {n: torch.zeros_like(p) for n, p in model.named_parameters()}

model.eval()  # 切换到评估模式
for inputs, labels in tqdm(trainloader_A, desc="计算Fisher"):
    inputs, labels = inputs.to(device), labels.to(device)
    model.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()

    # 累加梯度的平方
    for n, p in model.named_parameters():
        if p.grad is not None:
            fisher_matrix[n] += p.grad.data ** 2

# 取平均值（可选，但通常推荐）
for n in fisher_matrix:
    fisher_matrix[n] /= len(trainloader_A)
    # ---- 新增：缩放，防止数值爆炸 ----
    fisher_matrix[n] = fisher_matrix[n] / (fisher_matrix[n].max() + 1e-8)
print("Fisher信息矩阵计算完成！")
# ================= 阶段 2：训练任务 B (带EWC正则化) =================
print("\n开始微调训练任务 B (5-9类) 带EWC...")

model.load_state_dict(torch.load('model_task_A.pth'))
model.to(device)
# 重新定义优化器
optimizer_B = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

# 定义EWC超参数
lambda_ewc = 450 # 这个值需要你后续实验调整，通常从1000开始尝试

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    train_bar_B = tqdm(trainloader_B, desc=f"Epoch {epoch + 1}/{EPOCHS} [Task B Train]")
    for inputs, labels in train_bar_B:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer_B.zero_grad()
        outputs = model(inputs)

        # ----- 修改核心：计算复合损失 -----
        loss_new = criterion(outputs, labels)  # 新任务的损失

        # EWC正则化项
        loss_ewc = 0
        for n, p in model.named_parameters():
            # 计算 (θ - θ_old)^2，并乘以Fisher信息（重要性）
            loss_ewc += torch.sum(fisher_matrix[n] * (p - model_task_A_params[n]) ** 2)

        # 总损失
        loss = loss_new + (lambda_ewc / 2) * loss_ewc
        if torch.isnan(loss) or torch.isinf(loss):
            print("警告：Loss 出现 nan/inf，跳过本批次更新！")
            optimizer_B.zero_grad()
            continue
        # ---- 新增：打印两项损失的大小 ----
        if total % 500 == 0:  # 每跑几百张图打印一次，避免刷屏
            print(f"Loss_New: {loss_new.item():.4f}, Loss_EWC: {(lambda_ewc / 2) * loss_ewc.item():.4f}")
        # ---------------------------------

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer_B.step()

        running_loss += loss.item()  # 注意这里累加的是复合损失
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        train_bar_B.set_postfix(loss=running_loss / len(train_bar_B), acc=100. * correct / total)

# 训练完任务B，保存模型
torch.save(model.state_dict(), 'model_task_B_ewc.pth')
print("任务B（带EWC）训练完毕！模型已保存！")
# ================= 阶段 3：测量灾难性遗忘 =================
print("\n测试灾难性遗忘...")
model.eval()
test_correct = 0
test_total = 0
test_loss = 0.0

with torch.no_grad():
    # ⚠️ 核心动作 3：用任务A的测试集重新测试（看它忘了没）
    for inputs, labels in testloader_A:  # <--- 这里用的是 testloader_A
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

avg_test_loss = test_loss / len(testloader_A)
acc_a_after = 100. * test_correct / test_total

print(f"任务A遗忘后准确率 (Acc_A_after): {acc_a_after:.2f}%")
print(f"灾难性遗忘程度 (Forgetting): {79.92 - acc_a_after:.2f}%")
print("恭喜你，成功复现了灾难性遗忘！")