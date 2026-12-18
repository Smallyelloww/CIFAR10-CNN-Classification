# CIFAR-10 四模型对比实验

四个模型均训练 50 轮，选取验证准确率首次达到最高值时的权重，在同一 CIFAR-10 测试集（10,000 张）上评估。测试批大小为 64，只进行张量转换和标准化。

| 模型 | 最佳轮次 | 验证准确率 | 测试准确率 | 测试损失 | 宏精确率 | 宏召回率 | 宏 F1 | 参数量 | 训练时间（分钟） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LeNet | 49 | 71.14% | 71.05% | 0.8343 | 70.96% | 71.05% | 70.75% | 62028 | 19.82 |
| AlexNet | 50 | 78.84% | 78.26% | 0.6729 | 78.55% | 78.26% | 78.25% | 8970122 | 40.97 |
| GoogLeNet | 45 | 85.18% | 84.21% | 0.5078 | 84.27% | 84.21% | 84.12% | 5976122 | 76.64 |
| ResNet-18 | 48 | 92.32% | 91.36% | 0.3987 | 91.40% | 91.36% | 91.34% | 11173962 | 60.54 |

ResNet-18 正确分类 9,136 张，测试准确率比第二名 GoogLeNet 高 7.15 个百分点。

精确率、召回率和 F1 均按 10 个类别等权平均。训练耗时取自各次训练记录，未核实各次运行的硬件负载及全部超参数。

## 分模型结果

- LeNet　[训练曲线](Lenet_curves.png) · [混淆矩阵](Lenet_confusion_matrix.png) · [分类报告](lenet_report.txt)
- AlexNet　[训练曲线](alexnet_curves.png) · [混淆矩阵](alexnet_confusion_matrix.png) · [分类报告](alexnet_report.txt)
- GoogLeNet　[训练曲线](googlenet_curves.png) · [混淆矩阵](googlenet_confusion_matrix.png) · [分类报告](googlenet_report.txt)
- ResNet-18　[训练曲线](resnet18_curves.png) · [混淆矩阵](resnet18_confusion_matrix.png) · [分类报告](resnet18_report.txt)
