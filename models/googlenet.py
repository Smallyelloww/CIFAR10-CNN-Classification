import torch
from torch import nn


class Inception(nn.Module):
    """四条分支保持相同的高和宽，最后沿通道维拼接。"""

    def __init__(self, in_channels, c1, c3_reduce, c3, c5_reduce, c5, pool_proj):
        super().__init__()

        # 分支一：1×1 卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=1),
            nn.ReLU()
        )

        # 分支二：先用 1×1 卷积降维，再做 3×3 卷积
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, c3_reduce, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(c3_reduce, c3, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # 分支三：1×1 降维 + 5×5 卷积
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c5_reduce, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(c5_reduce, c5, kernel_size=5, padding=2),
            nn.ReLU()
        )

        # 分支四：最大池化 + 1×1 卷积
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU()
        )

    def forward(self, x):
        y1 = self.branch1(x)
        y2 = self.branch2(x)
        y3 = self.branch3(x)
        y4 = self.branch4(x)
        # 输出通道数 = c1 + c3 + c5 + pool_proj
        return torch.cat([y1, y2, y3, y4], dim=1)


class GoogLeNet(nn.Module):
    """适配 CIFAR-10 的 Inception v1 主干，只保留主分类器。"""

    def __init__(self, num_classes=10):
        super().__init__()

        # 32×32 输入：第一层使用小卷积核，减少前期下采样。
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # 3a、3b：192×16×16 -> 480×8×8
        self.stage3 = nn.Sequential(
            Inception(192, 64, 96, 128, 16, 32, 32),
            Inception(256, 128, 128, 192, 32, 96, 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # 4a ~ 4e：480×8×8 -> 832×4×4
        self.stage4 = nn.Sequential(
            Inception(480, 192, 96, 208, 16, 48, 64),
            Inception(512, 160, 112, 224, 24, 64, 64),
            Inception(512, 128, 128, 256, 24, 64, 64),
            Inception(512, 112, 144, 288, 32, 64, 64),
            Inception(528, 256, 160, 320, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # 5a、5b：832×4×4 -> 1024×4×4
        self.stage5 = nn.Sequential(
            Inception(832, 256, 160, 320, 32, 128, 128),
            Inception(832, 384, 192, 384, 48, 128, 128)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = GoogLeNet().eval()
    with torch.no_grad():
        print(model(torch.randn(4, 3, 32, 32)).shape)
