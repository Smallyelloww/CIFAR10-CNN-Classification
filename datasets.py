
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from pathlib import Path


def get_dataloader(batch_size=64):

    # 数据集路径
    data_dir = Path(__file__).resolve().parent / "data"

    # 训练集预处理（数据增强）
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

    # 验证集和测试集预处理
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

    # 加载训练数据
    train_full = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        transform=train_transform,
        download=False
    )

    # 加载验证数据
    val_full = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        transform=eval_transform,
        download=False
    )

    # 固定随机种子，生成随机索引
    indices = torch.randperm(
        50000,
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    # 划分训练集和验证集
    train_dataset = Subset(train_full, indices[:45000])
    val_dataset = Subset(val_full, indices[45000:])

    # 加载测试集
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        transform=eval_transform,
        download=False
    )

    # 创建训练集DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )

    # 创建验证集DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # 创建测试集DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = get_dataloader()

    images, labels = next(iter(train_loader))

    print("图片维度:", images.shape)
    print("标签维度:", labels.shape)
    print("训练集数量:", len(train_loader.dataset))
    print("验证集数量:", len(val_loader.dataset))
    print("测试集数量:", len(test_loader.dataset))
