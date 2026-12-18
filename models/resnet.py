import torch
from torch import nn


class BasicBlock(nn.Module):
    """ResNet 的基本残差块，主分支包含两个 3×3 卷积。"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # 当空间尺寸或通道数发生变化时，用 1×1 卷积对齐两个分支。
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.main(x)
        identity = self.shortcut(x)
        return self.relu(out + identity)


class ResNet18(nn.Module):
    """适配 CIFAR-10 的 ResNet-18，每个阶段包含两个残差块。"""

    def __init__(self, num_classes=10):
        super().__init__()

        # 32×32 输入：首层不下采样，省去初始最大池化。
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.layer1 = nn.Sequential(
            BasicBlock(64, 64),
            BasicBlock(64, 64)
        )

        self.layer2 = nn.Sequential(
            BasicBlock(64, 128, stride=2),
            BasicBlock(128, 128)
        )

        self.layer3 = nn.Sequential(
            BasicBlock(128, 256, stride=2),
            BasicBlock(256, 256)
        )

        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, stride=2),
            BasicBlock(512, 512)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)  # 64×32×32
        x = self.layer2(x)  # 128×16×16
        x = self.layer3(x)  # 256×8×8
        x = self.layer4(x)  # 512×4×4
        return self.classifier(x)


if __name__ == "__main__":
    model = ResNet18().eval()
    with torch.no_grad():
        print(model(torch.randn(4, 3, 32, 32)).shape)
