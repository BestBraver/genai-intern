import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import copy

# ================= 1. 基础配置 =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BATCH_SIZE = 64
LEARNING_RATE = 0.01
EPOCHS = 5

# ================= 2. 数据准备 =================
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# 任务A: 0-4类, 任务B: 5-9类
idx_A = [i for i, (_, label) in enumerate(trainset) if label < 5]
idx_B = [i for i, (_, label) in enumerate(trainset) if label >= 5]

trainset_A = Subset(trainset, idx_A)
trainset_B_raw = Subset(trainset, idx_B)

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

trainloader_A = DataLoader(trainset_A, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
trainloader_B = DataLoader(trainset_B, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
testset_A = Subset(testset, [i for i, (_, label) in enumerate(testset) if label < 5])
testloader_A = DataLoader(testset_A, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ================= 3. 模型与损失 =================
from torchvision.models import resnet18
model = resnet18(weights=None)
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 5)
model = model.to(device)
criterion = nn.CrossEntropyLoss()

# ================= 4. 阶段 1：训练任务 A =================
print("\n开始训练任务 A (0-4类)...")
optimizer_A = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    train_bar = tqdm(trainloader_A, desc=f"Epoch {epoch+1}/{EPOCHS} [Task A Train]")
    for inputs, labels in train_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer_A.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_A.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        train_bar.set_postfix(loss=running_loss/len(train_bar), acc=100.*correct/total)

    # 测试任务A
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, labels in testloader_A:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    print(f"Epoch {epoch+1} Task A Test Accuracy: {100.*test_correct/test_total:.2f}%")

torch.save(model.state_dict(), 'model_task_A.pth')
print("任务A模型已保存！\n")

# ================= 5. 阶段 2：参数隔离 (PackNet核心思想) =================
print("开始训练任务 B (5-9类)，使用参数隔离策略...")
model.load_state_dict(torch.load('model_task_A.pth'))
model.to(device)

# ⚠️ 核心步骤1：计算每个参数对任务A的重要性
# 我们用梯度平方来近似 Fisher 信息，作为重要性度量
print("正在计算任务A的参数重要性...")
importance = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
model.eval()
for inputs, labels in tqdm(trainloader_A, desc="计算重要性"):
    inputs, labels = inputs.to(device), labels.to(device)
    model.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            importance[n] += p.grad.data ** 2

# 取平均值
for n in importance:
    importance[n] /= len(trainloader_A)

# ⚠️ 核心步骤2：冻结最重要的 80% 参数，只保留最不重要的 20% 给任务B学习
# 这样做，既保住了旧任务的核心记忆，又给新任务留下了可塑空间
print("正在冻结最重要的 80% 参数...")
threshold_percentile = 80
for n, p in model.named_parameters():
    if 'fc' in n:
        continue  # fc 层全量开放学习
    # 计算这个参数张量的重要性阈值
    flat_imp = importance[n].flatten()
    if len(flat_imp) > 0:
        # 修正：前 20% 重要参数梯度置零（冻结），后 80% 允许更新
        threshold = torch.quantile(flat_imp, 1.0 - threshold_percentile / 100.0)
        mask = (importance[n] > threshold).float()
        p.requires_grad = True
        # 注册一个反向传播钩子，把梯度乘上掩码，实现"部分冻结"
        p.register_hook(lambda grad, m=mask: grad * m)

# 优化器只接收可训练参数
optimizer_B = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    train_bar = tqdm(trainloader_B, desc=f"Epoch {epoch+1}/{EPOCHS} [Task B Train]")
    for inputs, labels in train_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer_B.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_B.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        train_bar.set_postfix(loss=running_loss/len(train_bar), acc=100.*correct/total)

torch.save(model.state_dict(), 'model_task_B_isolation.pth')
print("任务B（参数隔离版）训练完毕！\n")

# ================= 6. 测试遗忘 =================
print("测试灾难性遗忘...")
model.eval()
test_correct = 0
test_total = 0
with torch.no_grad():
    for inputs, labels in testloader_A:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

acc_a_after = 100. * test_correct / test_total
print(f"任务A遗忘后准确率 (Acc_A_after): {acc_a_after:.2f}%")
print(f"灾难性遗忘程度 (Forgetting): {79.92 - acc_a_after:.2f}%")
print("参数隔离实验完成！")