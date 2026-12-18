import argparse
import torch
from torch import nn
import matplotlib.pyplot as plt
import os
import json
import time

from datasets import get_dataloader
from models import DEFAULT_MODEL, MODELS, create_model

def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy

def train(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs,
        model_name
):

    os.makedirs("./checkpoints", exist_ok=True)

    best_acc = -1.0

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    start_time = time.time()

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        # -------- 训练阶段 --------

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # 清空梯度
            optimizer.zero_grad()

            # 前向传播
            outputs = model(images)

            # 计算损失
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()

            # 更新参数
            optimizer.step()

            # 统计训练损失
            total_loss += loss.item() * images.size(0)

            # 统计正确预测数量
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

        # 计算当前Epoch训练指标
        train_loss = total_loss / total
        train_acc = correct / total

        # -------- 验证阶段 --------

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        # -------- 记录实验数据 --------

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # -------- 输出训练信息 --------

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.2%} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.2%}"
        )

        # -------- 保存最佳模型 --------

        if val_acc > best_acc:

            best_acc = val_acc

            torch.save(
                model.state_dict(),
                f"./checkpoints/{model_name}_best.pth"
            )

            print("最佳模型已保存")

    # 统计训练时间
    training_time = time.time() - start_time

    history["training_time"] = training_time
    history["best_val_acc"] = best_acc

    print(f"最佳验证准确率: {best_acc:.2%}")
    print(f"总训练时间: {training_time:.2f} 秒")

    return history


# =====================================
# 3. 绘制实验曲线
# =====================================

def plot_history(history, model_name):

    os.makedirs("./results", exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    # 创建画布和两个子图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # -------- Loss曲线 --------

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Train Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Val Loss"
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # -------- Accuracy曲线 --------

    axes[1].plot(
        epochs,
        history["train_acc"],
        label="Train Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_acc"],
        label="Val Accuracy"
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    # 保存图片
    plt.savefig(
        f"./results/{model_name}_curves.png",
        dpi=300
    )

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str.lower, choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    # 固定随机种子
    torch.manual_seed(42)

    # 设置设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("训练设备:", device)

    # 超参数设置
    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.lr

    # 加载数据集
    train_loader, val_loader, _ = get_dataloader(
        batch_size=batch_size
    )

    # 创建模型
    model_name, model = create_model(args.model)
    print("Model:", model_name)
    model = model.to(device)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # 开始训练
    history = train(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs,
        model_name
    )

    # 保存实验数据
    os.makedirs("./results", exist_ok=True)

    with open(
        f"./results/{model_name}_history.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(history, f, indent=4)

    # 绘制实验曲线
    plot_history(history, model_name)
