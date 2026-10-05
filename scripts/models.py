import torch.nn as nn
from torchvision import models


def build_backbone(arch: str, num_classes: int, pretrained: bool = True):
    """Backbone with the classifier replaced by a fresh Linear -> num_classes.

    arch:
      'resnet18' -> fc             : Linear(512,  num_classes)
      'vgg11_bn' -> classifier[-1] : Linear(4096, num_classes)   (VGG11 with batch norm)

    pretrained=True loads the torchvision ImageNet weights (IMAGENET1K_V1).
    num_classes comes from the main script.
    """
    arch = arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)                    # 512
    elif arch == "vgg11_bn":
        weights = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vgg11_bn(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)  # 4096
    else:
        raise ValueError(f"unknown arch '{arch}' (expected resnet18 | vgg11_bn)")
    return model
