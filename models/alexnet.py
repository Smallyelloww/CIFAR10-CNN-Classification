import torch
from torch import nn


class AlexNet(nn.Module):
    """CIFAR-10 版 AlexNet：5 个卷积层和 3 个全连接层。"""

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # 小图像首层使用 3×3 卷积，池化后为 96×16×16。
            nn.Conv2d(3, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 96×16×16 -> 256×8×8
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 连续三个卷积层，最后池化到 256×4×4。
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = AlexNet().eval()
    with torch.no_grad():
        print(model(torch.randn(4, 3, 32, 32)).shape)
