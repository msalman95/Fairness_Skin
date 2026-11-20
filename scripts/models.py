import math

import torch
import torch.nn as nn
import torch.nn.functional as F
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


# ---------------- ArcFace (Deng et al., CVPR 2019) ----------------
# Paper: https://arxiv.org/abs/1801.07698. The backbone classifier is replaced by an
# embedding head; an ArcFace kernel gives the logits. Module names (backbone.*,
# arcface.kernel) are the same as in our old ArcFaceModel, so its weights still load.

class ArcHead(nn.Module):
    """Embedding head: Dropout -> Linear(in_features, embedding_dim) -> BN -> L2-norm."""

    def __init__(self, in_features, embedding_dim=128, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim, affine=False),   # needs > 1 sample per batch in train mode
        )

    def forward(self, x):
        return F.normalize(self.layers(x), p=2, dim=1)


class ArcFace(nn.Module):
    """Additive angular margin. kernel: (embedding_dim, num_classes), one column per class.

    forward(emb, labels) -> s * cos(theta + m) for the true class, s * cos(theta) for the others.
    forward(emb)         -> s * cos(theta) for all classes (no margin: eval).
    emb must be L2-normalized.
    """

    def __init__(self, embedding_dim=128, num_classes=8, s=4.0, m=0.1):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(embedding_dim, num_classes))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.s, self.m, self.eps = s, m, 1e-4

    def cosine(self, emb):
        return (emb @ F.normalize(self.kernel, p=2, dim=0)).clamp(-1 + self.eps, 1 - self.eps)

    def forward(self, emb, labels=None):
        cos = self.cosine(emb)
        if labels is None:
            return cos * self.s
        margin = torch.zeros_like(cos).scatter_(1, labels.reshape(-1, 1), self.m)
        theta = (cos.acos() + margin).clamp(self.eps, math.pi - self.eps)
        return theta.cos() * self.s


class ArcFaceModel(nn.Module):
    """Backbone -> ArcHead -> ArcFace. forward(x, labels=None) -> logits.

    With labels: margin logits (train loss). Without labels: s * cos logits (eval,
    and argmax = nearest class center). The margin depends on the labels being
    given, not on train / eval mode.
    """

    def __init__(self, backbone, num_classes, embedding_dim=128, s=4.0, m=0.1):
        super().__init__()
        self.backbone = backbone
        self.arcface = ArcFace(embedding_dim, num_classes, s=s, m=m)

    def embed(self, x):
        """L2-normalized embeddings."""
        return self.backbone(x)

    def forward(self, x, labels=None):
        return self.arcface(self.embed(x), labels)


def build_arcface(arch: str, num_classes: int, embedding_dim: int = 128, s: float = 4.0,
                  m: float = 0.1, dropout: float = 0.2, pretrained: bool = True):
    """ArcFace model on build_backbone(arch): the last Linear is replaced by an ArcHead
    (512 -> embedding_dim for resnet18, 4096 -> embedding_dim for vgg11_bn)."""
    bb = build_backbone(arch, num_classes, pretrained=pretrained)
    if arch.lower() == "resnet18":
        bb.fc = ArcHead(bb.fc.in_features, embedding_dim, dropout)
    else:                                                          # vgg11_bn
        bb.classifier[-1] = ArcHead(bb.classifier[-1].in_features, embedding_dim, dropout)
    return ArcFaceModel(bb, num_classes, embedding_dim, s=s, m=m)


# ---------------- DAL: batch-adaptive angular margin (BAAM) ----------------
# Paper: Mohammad, Kasim, Guenther, "DAL: Dynamic Angular Loss for Imbalanced Medical Image
# Classification", BMVC 2026 (arXiv 2611.24597). Code: github.com/msalman95/DAL (scripts/models.py,
# BAAM._per_sample_margins). The DAL model is ArcFaceModel; only the train margin changes.

@torch.no_grad()
def baam_margins(labels, num_classes, m_min=0.0, m_max=0.2):
    """Margin of each image from the class counts of this batch (classes in the batch only):
        w_c = log(1 + 1/n_c),  t_c = (w_c - min w) / (max w - min w),  m_c = m_min + t_c * (m_max - m_min)
    The rarest class of the batch gets m_max, the most frequent m_min. All counts equal -> m_min.
    -> (B,) float margins, m_{y_i} for each image."""
    uniq, cnt = torch.unique(labels, return_counts=True)
    w = torch.log1p(1.0 / (cnt.float() + 1e-12))
    denom = w.max() - w.min()
    if denom < 1e-12:
        m = torch.full_like(w, m_min)
    else:
        m = m_min + (w - w.min()) / (denom + 1e-12) * (m_max - m_min)
    m_class = torch.full((num_classes,), m_min, device=labels.device, dtype=torch.float32)
    m_class[uniq] = m
    return m_class[labels]


# ---------------- GIM: group channel masks ----------------
# Paper: "Group-Conditioned Representation Modulation for Fair Skin Disease Diagnosis".
# Reference code: github.com/Gracellgg/Group-Interference-Marking (ResNetMask in
# train_mask_resnet.py). The GIM method in scripts/methods.py finds the masks from the
# channel scores of a trained (stage 1) model.

class MaskedResNet18(nn.Module):
    """torchvision ResNet18 whose layer4 output is multiplied by the channel mask of the
    group of each image. forward(x, group) -> logits; group: (B,) ints.

    masks: (num_groups, 512) buffer, 1 = keep, 0 = masked. It starts as all ones and is
    saved in the state dict, so a checkpoint holds its masks. The stage 1 weights load
    into `.net` (the keys of a plain build_backbone resnet18).
    """

    def __init__(self, net, num_groups):
        super().__init__()
        self.net = net
        self.register_buffer("masks", torch.ones(num_groups, net.fc.in_features))

    def layer4(self, x):
        """layer4 output (B, 512, H, W), with no mask."""
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x))))

    def forward(self, x, group):
        x = self.layer4(x) * self.masks[group].view(-1, self.masks.size(1), 1, 1)
        return self.net.fc(torch.flatten(self.net.avgpool(x), 1))


def build_gim(arch: str, num_classes: int, num_groups: int = 2):
    """GIM model. arch: 'resnet18' only (for now). No ImageNet weights: GIM starts
    from a stage 1 checkpoint (methods.GIM.prepare)."""
    if arch.lower() != "resnet18":
        raise ValueError(f"GIM: unknown arch '{arch}' (expected resnet18)")
    return MaskedResNet18(build_backbone(arch, num_classes, pretrained=False), num_groups)


# ---------------- FairMoE (Xu et al., MICCAI 2025) ----------------
# Paper: https://arxiv.org/abs/2506.17787. Official code: github.com/Gracellgg/FairMoE
# (model.py MoEConv / MoEResidualBlock / MoEResNet18, utils.py
# initialize_moe_resnet18_from_resnet18). Same as the official code, except: we route
# with the train router (group label as input) also at test time, as the authors said
# (the official test router is never trained), and at test time nothing is updated
# (alpha_k keeps its value from the last train batch). Module names follow torchvision.
# Variant use_group=False (fairmoe.router_input: image): the router sees only the image
# features (paper Eq. 2 writes the score as s_k(x)); the group label is used only in
# training, for alpha_k and the MI loss, so no label is needed at test time.

class MoEConv(nn.Module):
    """n_experts copies of `conv`, mixed per image by a router.

    Router (official router_train): global mean of the input (C values) + the group
    label as one more input -> Linear(C+1, 128) -> ReLU -> Linear(128, n) -> softmax.
    use_group=False: the router input is the global mean only (Linear(C, 128)); the group
    is still used in train mode for alpha_k and the MI loss, and is not used in eval mode.
    The router scores are multiplied by alpha_k = 1 / (images of group k in the batch)
    and normalized to sum 1: the expert weights. Output = sum_k weight_k * expert_k(x).
    In train mode, alpha_k is computed again from each batch (official code) and the MI
    loss of the layer is kept in .mi; in eval mode nothing is updated and .mi is 0.

    Each expert has bias=True with the default random init; only the weight is copied
    from `conv` (official: the experts differ at step 0). Expert k is the expert of group k.
    """

    def __init__(self, conv, n_experts=2, router_hidden=128, use_group=True):
        super().__init__()
        self.n_experts = n_experts
        self.use_group = use_group
        self.experts = nn.ModuleList()
        for _ in range(n_experts):
            e = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                          stride=conv.stride, padding=conv.padding, bias=True)
            e.weight.data.copy_(conv.weight.data)
            self.experts.append(e)
        self.router = nn.Sequential(
            nn.Linear(conv.in_channels + int(use_group), router_hidden), nn.ReLU(),
            nn.Linear(router_hidden, n_experts), nn.Softmax(dim=1))
        self.register_buffer("alpha_k", torch.ones(n_experts))
        self.register_buffer("group_counts", torch.zeros(n_experts))
        self.mi = None
        self.weights = None                                        # (B, n) of the last forward

    def forward(self, x, group):
        feat = x.mean(dim=(2, 3))
        if self.use_group:
            feat = torch.cat([feat, group.view(-1, 1).to(x.dtype)], dim=1)
        scores = self.router(feat)
        if self.training:
            for k in range(self.n_experts):
                self.group_counts[k] = (group == k).sum()
            self.alpha_k = 1.0 / (self.group_counts + 1e-6)
        w = scores * self.alpha_k.view(1, -1)
        w = w / (w.sum(dim=1, keepdim=True) + 1e-6)
        self.mi = moe_mi_loss(w, group, self.n_experts) if self.training else x.new_zeros(())
        self.weights = w.detach()
        out = torch.stack([e(x) for e in self.experts], dim=1)    # (B, n, C, H, W)
        return (out * w.view(*w.shape, 1, 1, 1)).sum(dim=1)


def moe_mi_loss(w, group, n_experts):
    """-I(C; E) of one MoE layer (official calculate_mi_loss).
    P(group i, expert j) = sum of w[:, j] over the rows of group i / batch size."""
    joint = F.one_hot(group.long(), n_experts).to(w.dtype).t() @ w / w.size(0)
    p_c, p_e = joint.sum(dim=1, keepdim=True), joint.sum(dim=0, keepdim=True)
    eps = 1e-10
    return -(joint * torch.log((joint + eps) / (p_c * p_e + eps))).sum()


class MoEBasicBlock(nn.Module):
    """torchvision BasicBlock with conv1 and conv2 as MoEConv layers (official
    MoEResidualBlock). BNs and the downsample (1x1 conv + BN) are shared."""

    def __init__(self, block, n_experts=2, use_group=True):
        super().__init__()
        self.conv1 = MoEConv(block.conv1, n_experts, use_group=use_group)
        self.bn1 = block.bn1
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = MoEConv(block.conv2, n_experts, use_group=use_group)
        self.bn2 = block.bn2
        self.downsample = block.downsample

    def forward(self, x, group):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x, group)))
        out = self.bn2(self.conv2(out, group))
        return self.relu(out + identity)


class MoEResNet18(nn.Module):
    """ResNet18 whose 16 block convs are MoEConv layers (official MoEResNet18). The stem,
    the downsample convs and fc are as in ResNet18. forward(x, group) -> logits;
    group: (B,) ints in [0, n_experts). After a train forward, mi_loss() is the sum of
    the MI losses of all MoE layers. use_group=False: image-only routers (see MoEConv)."""

    def __init__(self, net, n_experts=2, use_group=True):
        super().__init__()
        self.n_experts = n_experts
        self.use_group = use_group
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        for i in range(1, 5):                                      # keys layerN.M.*
            setattr(self, f"layer{i}", nn.ModuleList(MoEBasicBlock(b, n_experts, use_group) for b in getattr(net, f"layer{i}")))
        self.avgpool, self.fc = net.avgpool, net.fc
        self.moe_convs = [m for m in self.modules() if isinstance(m, MoEConv)]

    def forward(self, x, group):
        if group.numel() and not (0 <= int(group.min()) and int(group.max()) < self.n_experts):
            raise ValueError(f"group must be in [0, {self.n_experts}), got {group.unique().tolist()}")
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in stage:
                x = blk(x, group)
        return self.fc(torch.flatten(self.avgpool(x), 1))

    def mi_loss(self):
        return sum(m.mi for m in self.moe_convs)


def build_fairmoe(arch: str, num_classes: int, n_experts: int = 2, pretrained: bool = True,
                  use_group: bool = True):
    """FairMoE model. arch: 'resnet18' only (the official code has no MoE VGG).
    pretrained=True: each expert gets the ImageNet conv weight; stem, BNs, downsample from
    ImageNet; fc is a fresh Linear(512, num_classes). Routers start at default init.
    use_group: True -> the routers take the group label (official router_train);
    False -> image-only routers (fairmoe.router_input: image)."""
    if arch.lower() != "resnet18":
        raise ValueError(f"FairMoE: unknown arch '{arch}' (expected resnet18)")
    return MoEResNet18(build_backbone(arch, num_classes, pretrained=pretrained), n_experts, use_group)
