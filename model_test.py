import argparse

import torch
from torch import nn
import matplotlib.pyplot as plt
import os
import json

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

from datasets import get_dataloader
from models import DEFAULT_MODEL, MODELS, create_model


# =====================================
# 1. 模型测试函数
# =====================================

def test(model, test_loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)

            # 计算损失
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            # 获取预测类别
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

            # 保存所有预测标签和真实标签
            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    test_loss = total_loss / total
    test_acc = correct / total

    return test_loss, test_acc, all_predictions, all_labels


# =====================================
# 2. 程序入口
# =====================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str.lower, choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    os.makedirs("./results", exist_ok=True)

    # 设置设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 加载测试集
    _, _, test_loader = get_dataloader(batch_size=args.batch_size)

    # 创建模型
    model_name, model = create_model(args.model)
    print("Model:", model_name)
    model = model.to(device)

    # 加载最佳模型参数
    model.load_state_dict(
        torch.load(
            f"./checkpoints/{model_name}_best.pth",
            map_location=device,
            weights_only=True
        )
    )

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 开始测试
    test_loss, test_acc, predictions, labels = test(
        model,
        test_loader,
        criterion,
        device
    )

    # -------- 计算评价指标 --------

    precision = precision_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    # -------- 输出结果 --------

    print(f"Model: {model_name}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Parameters: {total_params}")

    # -------- CIFAR-10类别 --------

    classes = [
        "airplane", "automobile", "bird",
        "cat", "deer", "dog",
        "frog", "horse", "ship", "truck"
    ]

    # 输出详细分类报告
    print(classification_report(
        labels,
        predictions,
        labels=list(range(10)),
        target_names=classes,
        zero_division=0
    ))

    # -------- 绘制混淆矩阵 --------

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(10))
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"./results/{model_name}_confusion_matrix.png",
        dpi=300
    )

    # -------- 保存测试结果 --------

    results = {
        "model": model_name,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "parameters": total_params
    }

    with open(
        f"./results/{model_name}_test.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(results, f, indent=4)

    plt.show()
    plt.close(fig)
