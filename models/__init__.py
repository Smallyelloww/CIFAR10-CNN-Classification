from .Lenet import Lenet
from .alexnet import AlexNet
from .googlenet import GoogLeNet
from .resnet import ResNet18


# 直接运行训练或测试脚本时，只需修改这里。命令行 --model 优先。
DEFAULT_MODEL = "resnet18"

MODELS = {
    "lenet": Lenet,
    "alexnet": AlexNet,
    "googlenet": GoogLeNet,
    "resnet18": ResNet18,
}


def create_model(name):
    # 兼容已有的 Lenet_best.pth 文件名。
    model_name = "Lenet" if name == "lenet" else name
    return model_name, MODELS[name]()

