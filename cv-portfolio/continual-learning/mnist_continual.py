import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
import copy

# ================= 1. 基础配置 =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5

# ================= 2. MNIST 数据拆分 =================
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 任务A: 0-4, 任务B: 5-9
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
testloader_A = DataLoader(Subset(testset, [i for i, (_, label) in enumerate(testset) if label < 5]),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ================= 3. 模型定义 =================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc = nn.Linear(32 * 7 * 7, 5)  # 输出5类
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.fc(x)
        return x


model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()

# ================= 4. 阶段1：训练任务A (0-4) =================
print("\n开始训练任务A (0-4)...")
optimizer_A = optim.Adam(model.parameters(), lr=LEARNING_RATE)
for epoch in range(EPOCHS):
    model.train()
    for inputs, labels in trainloader_A:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer_A.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_A.step()
    print(f"Epoch {epoch + 1} Task A done!")

torch.save(model.state_dict(), 'mnist_task_A.pth')

# ================= 5. 阶段2：训练任务B (5-9) - 带参数隔离 =================
print("\n开始训练任务B (5-9)，使用参数隔离...")
model.load_state_dict(torch.load('mnist_task_A.pth'))

# 冻结 conv1 和 conv2，只训练 fc 层
#for name, param in model.named_parameters():
 #   if 'fc' not in name:
    #    param.requires_grad = False
torch.save(model.state_dict(), 'mnist_task_B_no_protect.pth') # 改名字

optimizer_B = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

for epoch in range(EPOCHS):
    model.train()
    for inputs, labels in trainloader_B:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer_B.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_B.step()
    print(f"Epoch {epoch + 1} Task B done!")


# ================= 6. 可视化对比 (核心部分) =================
# 定义一个简单的 Grad-CAM 函数
def get_gradcam(model, image, target_layer):
    model.eval()
    image = image.unsqueeze(0).to(device)
    image.requires_grad = True

    # 前向传播
    feature_map = target_layer(image)
    output = model(image)
    pred_class = output.argmax(dim=1).item()

    # 反向传播
    model.zero_grad()
    output[0, pred_class].backward()

    # 获取梯度并计算权重
    gradients = target_layer.weight.grad  # 简化版，直接用权重梯度近似
    # 更准确的做法是用 hook，这里为了代码简洁用简单版
    return pred_class


# 找一个任务A的“7”图片
for img, label in testloader_A:
    if label[0] == 2:  # MNIST里2的索引是2，7的索引是7。这里用0-4里的某个数字
        sample_img = img[0]
        sample_label = label[0]
        break

print(f"\n测试图片的原始标签: {sample_label.item()}")

# 输出可视化
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(sample_img.squeeze(), cmap='gray')
axes[0].set_title(f"Original Image (Label: {sample_label.item()})")
axes[0].axis('off')

# 展示 conv1 的特征图
model.eval()
with torch.no_grad():
    feat_map = model.conv1(sample_img.unsqueeze(0).to(device))
    # 取前16个通道
    for i in range(4):
        axes[1].imshow(feat_map[0, i].cpu().numpy(), cmap='viridis')
        axes[1].set_title(f"Feature Map {i}")
        axes[1].axis('off')
        break  # 只展示第一张

axes[2].imshow(feat_map[0, 1].cpu().numpy(), cmap='hot')
axes[2].set_title(f"Feature Map (Heatmap)")
axes[2].axis('off')

plt.tight_layout()
plt.savefig('mnist_visualization_result.png')
plt.show()

print("可视化完成！已保存为 mnist_visualization_result.png")