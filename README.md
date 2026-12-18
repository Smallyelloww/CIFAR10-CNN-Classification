# CIFAR-10 图像分类实验

用 PyTorch 手写 LeNet、AlexNet、GoogLeNet 和 ResNet-18，比较四种卷积神经网络在 CIFAR-10 上的分类表现。模型均接受 32×32 的 RGB 图片，输出 10 个类别的分数。训练从随机初始化开始，使用 torchvision 加载和预处理数据。

## 实验结果

四个模型各训练 50 轮，选取验证准确率最高的权重，在同一份 10,000 张图片的测试集上评估。**ResNet-18 正确分类了 9,136 张图片**。GoogLeNet 的参数量比 AlexNet 少约三分之一，测试准确率高出 5.95 个百分点。

| 模型实现 | 参数量 | 最佳验证准确率 | 测试准确率 | 宏平均 F1 | 训练时间（分钟） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [LeNet](models/Lenet.py) | 62,028 | 71.14% | 71.05% | 70.75% | 19.82 |
| [AlexNet](models/alexnet.py) | 8,970,122 | 78.84% | 78.26% | 78.25% | 40.97 |
| [GoogLeNet](models/googlenet.py) | 5,976,122 | 85.18% | 84.21% | 84.12% | 76.64 |
| [ResNet-18](models/resnet.py) | 11,173,962 | 92.32% | **91.36%** | **91.34%** | 60.54 |

[完整指标与各模型分类报告](results/CIFAR10_comparison.md) · [下载 CSV 实验表](results/CIFAR10_comparison.csv)

![ResNet-18 在 50 轮训练中的损失和准确率曲线](results/resnet18_curves.png)

历史记录未保存每次运行的全部超参数和硬件负载。表中数据来自各模型的单次实验，训练时间仅供参考。

## 快速开始

在项目根目录运行以下命令。脚本使用当前工作目录下的 `checkpoints/` 和 `results/`，重复运行同一模型会覆盖同名输出。需要保留原实验时，请先备份这两个目录。

### 1. 安装依赖

本地实验环境使用 Python 3.11.16、PyTorch 2.14.0 和 torchvision 0.29.0，后两者为 CUDA 12.6 构建。[依赖清单](requirements.txt) 固定了版本号，未限定 CUDA 构建。脚本在 CUDA 可用时使用 GPU，否则使用 CPU。

```bash
python -m pip install -r requirements.txt
```

### 2. 准备数据

项目不包含数据集和训练权重。[datasets.py](datasets.py) 默认关闭下载。首次使用时运行以下命令下载并解压 CIFAR-10，已有 `data/cifar-10-batches-py/` 的用户可以跳过第一条命令。

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
python datasets.py
```

第二条命令检查图片维度和数据划分。默认批大小为 64，图片形状应为 `[64, 3, 32, 32]`。

### 3. 训练与测试

在编辑器里直接运行 [model_train.py](model_train.py)，训练完成后运行 [model_test.py](model_test.py)。两个脚本共用 [models/__init__.py](models/__init__.py) 中的 `DEFAULT_MODEL`，默认为 `resnet18`。

也可以通过命令行选择模型，`--model` 优先于默认值。可选值为 `lenet`、`alexnet`、`googlenet`、`resnet18`。

```bash
python model_train.py --model resnet18 --epochs 50 --batch-size 64 --lr 0.001
python model_test.py --model resnet18 --batch-size 64
```

测试前需要对应的最佳权重。例如，ResNet-18 使用 `checkpoints/resnet18_best.pth`，LeNet 使用 `checkpoints/Lenet_best.pth`。

| 脚本 | 自动保存的文件 |
| --- | --- |
| `model_train.py` | 最佳权重、每轮指标 `*_history.json`、训练曲线 `*_curves.png` |
| `model_test.py` | 测试指标 `*_test.json`、混淆矩阵 `*_confusion_matrix.png` |

分类报告打印到终端。`results/` 中的报告文本和实验对比表为已整理的实验记录，重新运行脚本后需另行更新。

## 数据划分与训练设置

当前代码使用随机种子 42 打乱原训练集的 50,000 个索引，取前 45,000 张训练，剩余 5,000 张验证。官方测试集仅用于最终评估。

- **训练增强**：四周各填充 4 像素，随机裁剪到 32×32，再以 50% 的概率水平翻转。验证和测试跳过这两步。
- **公共预处理**：转换为张量，按 RGB 通道标准化。均值为 `(0.4914, 0.4822, 0.4465)`，标准差为 `(0.2470, 0.2435, 0.2616)`。
- **默认训练参数**：Adam 优化器，学习率 0.001，交叉熵损失，批大小 64，训练 50 轮。仅当验证准确率超过此前最佳值时更新权重。
- **评价指标**：精确率、召回率和 F1 均先按类别计算，再对 10 个类别等权平均。

## 模型如何适配 32×32 图片

| 模型 | 结构要点 |
| --- | --- |
| LeNet | 两层卷积均使用 BatchNorm 和 ReLU，输入为三通道彩色图片。 |
| AlexNet | 保留 5 层卷积和 3 层全连接，首层使用步长为 1 的 3×3 卷积，两个隐藏层各有 1,024 个单元。 |
| GoogLeNet | 使用 9 个 Inception 模块，拼接四个分支的特征。减少早期下采样，仅保留主分类器。 |
| ResNet-18 | 首层使用步长为 1 的 3×3 卷积，省去初始最大池化。四个阶段各含两个残差块。 |
