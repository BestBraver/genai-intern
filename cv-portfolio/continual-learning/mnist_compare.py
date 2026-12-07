import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# 1. 基础配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 定义与之前完全一样的 CNN 结构
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc = nn.Linear(32 * 7 * 7, 5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.fc(x)
        return x

# 3. 准备一张任务A的图片（数字2）
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
sample_img = None
for img, label in testset:
    if label == 2:
        sample_img = img.unsqueeze(0).to(device)
        break

# 4. 定义提取特征图的函数
def get_feature_map(model, image):
    model.eval()
    with torch.no_grad():
        feat = model.conv1(image)
    return feat

# 5. 加载模型并提取特征图
model_A = SimpleCNN().to(device)
model_A.load_state_dict(torch.load('mnist_task_A.pth'))
feat_A = get_feature_map(model_A, sample_img)

model_B = SimpleCNN().to(device)
model_B.load_state_dict(torch.load('mnist_task_B_no_protect.pth'))
feat_B = get_feature_map(model_B, sample_img)

# 6. 可视化对比
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(sample_img.squeeze().cpu().numpy(), cmap='gray')
axes[0].set_title("Original Image (Digit 2)")
axes[0].axis('off')

# 展示第一个通道的特征图对比
axes[1].imshow(feat_A[0, 0].cpu().numpy(), cmap='viridis')
axes[1].set_title("Feature Map: Task A Model (Before)")
axes[1].axis('off')

axes[2].imshow(feat_B[0, 0].cpu().numpy(), cmap='viridis')
axes[2].set_title("Feature Map: No-Protect Model (After)")
axes[2].axis('off')

# 展示对比热力图
# 归一化以便对比
feat_A_norm = (feat_A[0, 0] - feat_A[0, 0].min()) / (feat_A[0, 0].max() - feat_A[0, 0].min())
feat_B_norm = (feat_B[0, 0] - feat_B[0, 0].min()) / (feat_B[0, 0].max() - feat_B[0, 0].min())
axes[3].imshow(feat_B_norm.cpu().numpy(), cmap='hot')
axes[3].set_title("Feature Map: No-Protect (Heatmap)")
axes[3].axis('off')

plt.tight_layout()
plt.savefig('mnist_compare_result.png')
plt.show()
print("对比可视化完成！已保存为 mnist_compare_result.png")