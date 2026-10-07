import torch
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


# ---------------- FairAdaBN (Xu et al., MICCAI 2023) ----------------
# Paper: https://arxiv.org/abs/2303.08325. Released code: github.com/XuZikang/FairAdaBN.
# Each BN on the main path of a residual block has one BatchNorm2d per group; the
# shortcut BN and the stem BN are shared ("the normalization layer in the residual
# branch is not changed for faster convergence"). Module names follow torchvision,
# so conv / shortcut / stem / fc weights load by key; a per-group BN adds one index
# level: layer1.0.bn1.weight -> layer1.0.bn1.<group>.weight.

def _group_bn(num_features, num_groups):
    return nn.ModuleList([nn.BatchNorm2d(num_features) for _ in range(num_groups)])


class FairAdaBNBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, num_groups=2):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = _group_bn(planes, num_groups)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = _group_bn(planes, num_groups)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(                       # shared BN
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x, group):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1[group](self.conv1(x)))
        out = self.bn2[group](self.conv2(out))
        return self.relu(out + identity)


class ResNet18FairAdaBN(nn.Module):
    """ResNet18 with per-group BN. forward(x, group) -> logits.

    `group` is one int for the whole batch: in train mode each group's BN must see
    only that group's images, so the caller splits a mixed batch by group.
    """

    def __init__(self, num_classes, num_groups=2, layers=(2, 2, 2, 2)):
        super().__init__()
        self.num_groups = num_groups
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)                              # shared stem BN
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        inplanes = 64
        for i, (planes, n) in enumerate(zip((64, 128, 256, 512), layers)):
            blocks = []
            for s in [1 if i == 0 else 2] + [1] * (n - 1):
                blocks.append(FairAdaBNBasicBlock(inplanes, planes, s, num_groups))
                inplanes = planes
            setattr(self, f"layer{i + 1}", nn.ModuleList(blocks))  # keys layerN.M.*
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x, group):
        if not 0 <= int(group) < self.num_groups:
            raise ValueError(f"group must be in [0, {self.num_groups}), got {group}")
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in stage:
                x = blk(x, group)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def _is_bn_key(k):
    """torchvision resnet BN keys: bn1 (stem), layerN.M.bn1/bn2, layerN.M.downsample.1."""
    return k.split(".")[-2].startswith("bn") or ".downsample.1." in k


def load_fairadabn_weights(net, src, copy_bn=False):
    """Copy a torchvision resnet18 state dict `src` into a ResNet18FairAdaBN (fc is kept).

    copy_bn=False : conv weights only; every BN stays at PyTorch default init
                    (weight 1, bias 0, running mean 0, var 1). This is what the
                    released FairAdaBN loader (utils.load_weights) does.
    copy_bn=True  : also copy each BN; a per-group BN gets one copy per group.
    """
    tgt = net.state_dict()
    new = {}
    for k, v in src.items():
        if k.startswith("fc.") or (not copy_bn and _is_bn_key(k)):
            continue
        if k in tgt:                                               # conv, shortcut, stem
            keys = [k]
        else:                                                      # per-group BN
            head, leaf = k.rsplit(".", 1)
            keys = [f"{head}.{g}.{leaf}" for g in range(net.num_groups)]
        for t in keys:
            if t not in tgt or tgt[t].shape != v.shape:
                raise KeyError(f"cannot map source key '{k}' to '{t}'")
            new[t] = v.clone()
    missing, unexpected = net.load_state_dict(new, strict=False)
    assert not unexpected, unexpected
    return net


def build_fairadabn(arch: str, num_classes: int, num_groups: int = 2,
                    pretrained: bool = True, copy_bn: bool = False):
    """FairAdaBN model. arch: 'resnet18' only (for now).
    pretrained=True loads the torchvision ImageNet weights (IMAGENET1K_V1) with
    load_fairadabn_weights(copy_bn=copy_bn); fc is a fresh Linear(512, num_classes)."""
    if arch.lower() != "resnet18":
        raise ValueError(f"FairAdaBN: unknown arch '{arch}' (expected resnet18)")
    net = ResNet18FairAdaBN(num_classes, num_groups)
    if pretrained:
        src = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).state_dict()
        load_fairadabn_weights(net, src, copy_bn=copy_bn)
    return net
