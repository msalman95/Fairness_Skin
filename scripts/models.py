import torch.nn as nn
from torchvision import models

def build_backbone(arch: str, num_classes: int, pretrained: bool = True):
    """ImageNet-pretrained backbone with the classifier replaced by a fresh Linear -> num_classes.

    arch:
      'resnet18'  -> fc             : Linear(512,  num_classes)
      'vgg11'     -> classifier[-1] : Linear(4096, num_classes)
      'vgg11_bn'  -> classifier[-1] : Linear(4096, num_classes)

    Backbones are resolution-agnostic (adaptive pooling), so the FairMoE
    128 -> center-crop 112 input works without modifying the pooling layers.
    """
    arch = arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features                  # 512
        model.fc = nn.Linear(in_features, num_classes)

    elif arch in ("vgg11", "vgg11_bn"):
        if arch == "vgg11":
            weights = models.VGG11_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.vgg11(weights=weights)
        else:
            weights = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.vgg11_bn(weights=weights)
        in_features = model.classifier[-1].in_features      # 4096
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"unknown arch '{arch}' (expected resnet18 | vgg11 | vgg11_bn)")

    return model


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ArcHead(nn.Module):
    """Embedding head: in_features -> embedding_dim -> BN -> L2-normalize."""
    def __init__(self, in_features, embedding_dim=128, dropout=0.4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim, affine=False),
        )
    def forward(self, x):
        return F.normalize(self.layers(x), p=2, dim=1)

def l2_norm(x, axis=1):
    return torch.div(x, torch.norm(x, 2, axis, True))

class ArcFace(nn.Module):
    def __init__(self, embedding_size=128, classnum=9, s=4.0, m=0.1):
        super().__init__()
        self.classnum = classnum
        self.kernel = nn.Parameter(torch.Tensor(embedding_size, classnum))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.m, self.s, self.eps = m, s, 1e-4
    def forward(self, embeddings, label):
        kernel_norm = l2_norm(self.kernel, axis=0)
        cosine = torch.mm(embeddings, kernel_norm).clamp(-1 + self.eps, 1 - self.eps)
        m_hot = torch.zeros(label.size(0), cosine.size(1), device=cosine.device)
        m_hot.scatter_(1, label.reshape(-1, 1), self.m)
        theta_m = torch.clip(cosine.acos() + m_hot, min=self.eps, max=math.pi - self.eps)
        return theta_m.cos() * self.s


class ArcFaceModel(nn.Module):
    def __init__(self, model_name, classnum, embedding_dim=128, dropout=0.4, s=4.0, m=0.1, pretrained=True):
        super().__init__()
        name = model_name.lower()
        if name == "resnet18":
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet18(weights=w)
            bb.fc = ArcHead(bb.fc.in_features, embedding_dim, dropout)          # 512 -> 128
        elif name in ("vgg11", "vgg11_bn"):
            if name == "vgg11":
                w = models.VGG11_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11(weights=w)
            else:
                w = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11_bn(weights=w)
            bb.classifier[-1] = ArcHead(bb.classifier[-1].in_features, embedding_dim, dropout)  # 4096 -> 128
        else:
            raise ValueError(f"unknown model '{model_name}' (resnet18 | vgg11 | vgg11_bn)")
        self.backbone = bb
        self.arcface = ArcFace(embedding_size=embedding_dim, classnum=classnum, s=s, m=m)

    def forward(self, x, labels=None, return_embeddings=False):
        emb = self.backbone(x)                       # L2-normalized embeddings
        if self.training:
            return self.arcface(emb, labels), emb    # margin logits + embeddings
        if return_embeddings:
            return emb
        return torch.mm(emb, l2_norm(self.arcface.kernel, axis=0)) * self.arcface.s   # no margin at eval

class FairArcface(nn.Module):
    """ArcFace with a per-cell (class x group) margin coefficient d[c, g]."""
    def __init__(self, embedding_size=128, classnum=9, n_groups=2, s=8.0, m=0.3):
        super().__init__()
        self.classnum, self.n_groups = classnum, n_groups
        self.kernel = nn.Parameter(torch.Tensor(embedding_size, classnum))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.m, self.s, self.eps = m, s, 1e-4
        # d[c, g] scales the margin for cell (class c, group g). 1.0 == plain ArcFace.
        self.register_buffer("d", torch.ones(classnum, n_groups))

    @torch.no_grad()
    def set_margin_coeffs(self, d):
        self.d.copy_(torch.as_tensor(d, dtype=self.d.dtype, device=self.d.device))

    def forward(self, embeddings, label, group=None):
        if group is None:
            group = torch.zeros_like(label)
        kernel_norm = l2_norm(self.kernel, axis=0)
        cosine = torch.mm(embeddings, kernel_norm).clamp(-1 + self.eps, 1 - self.eps)
        m_i = self.d[label, group] * self.m                       # (B,) per-sample margin
        m_hot = torch.zeros(label.size(0), cosine.size(1), device=cosine.device)
        m_hot.scatter_(1, label.reshape(-1, 1), m_i.unsqueeze(1))
        theta_m = torch.clip(cosine.acos() + m_hot, min=self.eps, max=math.pi - self.eps)
        return theta_m.cos() * self.s


class FairArcfaceModel(nn.Module):
    def __init__(self, model_name, classnum, n_groups=2, embedding_dim=128, dropout=0.4,
                 s=8.0, m=0.3, pretrained=True):
        super().__init__()
        name = model_name.lower()
        if name == "resnet18":
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet18(weights=w)
            bb.fc = ArcHead(bb.fc.in_features, embedding_dim, dropout)          # 512 -> 128
        elif name in ("vgg11", "vgg11_bn"):
            if name == "vgg11":
                w = models.VGG11_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11(weights=w)
            else:
                w = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11_bn(weights=w)
            bb.classifier[-1] = ArcHead(bb.classifier[-1].in_features, embedding_dim, dropout)
        else:
            raise ValueError(f"unknown model '{model_name}' (resnet18 | vgg11 | vgg11_bn)")
        self.backbone = bb
        self.arcface = FairArcface(embedding_size=embedding_dim, classnum=classnum,
                                   n_groups=n_groups, s=s, m=m)

    def forward(self, x, labels=None, groups=None, return_embeddings=False):
        emb = self.backbone(x)                              # L2-normalized embeddings
        if self.training:
            return self.arcface(emb, labels, groups), emb   # margin logits + embeddings
        if return_embeddings:
            return emb
        return torch.mm(emb, l2_norm(self.arcface.kernel, axis=0)) * self.arcface.s


def _std(t):
    return t.std() if t.numel() > 1 else torch.zeros((), dtype=torch.float64)


class FavoritismEstimator:
    """Per-cell (class x group) margin coefficients from validation cosine scores.

    Mean-only version: f is built from cell means, with no sd_class / sd_group
    standardisation. alpha and beta therefore act on the raw scales, so the class
    term dominates until the standardisation is switched on.
    """

    def __init__(self, classnum, n_groups=2, alpha=1.0, beta=1.0, gamma=1.0, h=1.0,
                 k=10.0, ema=0.5, warmup_epochs=5, d_min=0.2, d_max=1.8):
        self.C, self.G = classnum, n_groups
        self.alpha, self.beta, self.gamma, self.h = alpha, beta, gamma, h
        self.k, self.ema, self.warmup_epochs = k, ema, warmup_epochs
        self.d_min, self.d_max = d_min, d_max
        self.F = torch.zeros(classnum, n_groups, dtype=torch.float64)
        self.epoch = 0
        self.last = {}

    @torch.no_grad()
    def _cell_means(self, score, label, group):
        idx = label.long() * self.G + group.long()
        n = torch.zeros(self.C * self.G, dtype=torch.float64)
        s = torch.zeros(self.C * self.G, dtype=torch.float64)
        n.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
        s.index_add_(0, idx, score.double())
        n, s = n.view(self.C, self.G), s.view(self.C, self.G)
        return n, s / n.clamp(min=1.0), n > 0

    @torch.no_grad()
    def update(self, score, label, group):
        """score = cos(theta_y) over the val set. Returns d of shape (C, G)."""
        score = torch.as_tensor(score).flatten().cpu()
        label = torch.as_tensor(label).flatten().cpu()
        group = torch.as_tensor(group).flatten().cpu()

        n, P, present = self._cell_means(score, label, group)
        pres = present.double()
        cls_present = present.any(dim=1)

        # class mean: unweighted over the groups present, so the majority group
        # does not define the class average
        P_c = (P * pres).sum(dim=1) / pres.sum(dim=1).clamp(min=1.0)
        P_bar = P_c[cls_present].mean() if cls_present.any() \
            else torch.zeros((), dtype=torch.float64)

        f_class = torch.where(cls_present, P_c - P_bar, torch.zeros_like(P_c))
        f_group = torch.where(present, P - P_c.unsqueeze(1), torch.zeros_like(P))
        w = n / (n + self.k)                       # damps cells with few val samples

        # <- sd_class / sd_group standardisation goes here later
        term_class = self.alpha * f_class.unsqueeze(1).expand_as(P)
        term_group = self.beta * w * f_group
        f = term_class + term_group

        self.epoch += 1
        self.last = dict(n=n, P=P, P_c=P_c, P_bar=P_bar,
                         f_class=f_class, f_group=f_group, f=f,
                         sd_class=_std(term_class[present]),
                         sd_group=_std(term_group[present]),
                         sd_f=_std(f[present]))

        if self.epoch <= self.warmup_epochs:
            return torch.ones(self.C, self.G)

        self.F = self.ema * self.F + (1.0 - self.ema) * f
        eff = self.gamma * torch.where(self.F < 0, self.F, self.h * self.F)
        return (2.0 / (1.0 + torch.exp(eff))).clamp(self.d_min, self.d_max).float()

    def state_dict(self):
        return {"F": self.F, "epoch": self.epoch}

    def load_state_dict(self, sd):
        self.F, self.epoch = sd["F"], sd["epoch"]

'''
    ResNet-18 with FairAdaBN, using torchvision's ResNet key names.

    Paper + Fig.1: every BN on the MAIN path is subgroup-adaptive; the BN on the
    residual/shortcut branch stays SHARED ("not changed for faster convergence").
    ResNet-18 uses BasicBlock (two 3x3 convs, expansion=1) -> bn1, bn2 adaptive.

    Naming matches torchvision exactly for conv1 / bn1 / layerN.M.convK /
    downsample / fc, so those load by exact key. An adaptive BN needs one module
    per subgroup, so it gains one index level: bn1.weight -> bn1.<task>.weight.

    NOTE: task_idx is a scalar -> the whole batch uses one subgroup's BN.
    Batches must be subgroup-homogeneous.
'''
import torch
import torch.nn as nn


def _adabn(num_features, task_num):
    return nn.ModuleList([nn.BatchNorm2d(num_features, track_running_stats=True, affine=True)
                          for _ in range(task_num)])


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, task_num=2):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = _adabn(planes, task_num)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = _adabn(planes, task_num)
        self.relu  = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or inplanes != planes * self.expansion:
            self.downsample = nn.Sequential(                    # shared BN, per the paper
                nn.Conv2d(inplanes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion, track_running_stats=True, affine=True))

    def forward(self, x, task_idx=0):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1[task_idx](self.conv1(x)))
        out = self.bn2[task_idx](self.conv2(out))
        return self.relu(out + identity)


class ResNet_FairAdaBN(nn.Module):
    def __init__(self, layers=(2, 2, 2, 2), num_classes=8, task_num=2, adapt_stem=False):
        super().__init__()
        self.adapt_stem = adapt_stem
        self.task_num = task_num

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = (_adabn(64, task_num) if adapt_stem
                    else nn.BatchNorm2d(64, track_running_stats=True, affine=True))
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.inplanes = 64
        self.layer1 = self._make_layer(64,  layers[0], 1, task_num)
        self.layer2 = self._make_layer(128, layers[1], 2, task_num)
        self.layer3 = self._make_layer(256, layers[2], 2, task_num)
        self.layer4 = self._make_layer(512, layers[3], 2, task_num)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes, blocks, stride, task_num):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.inplanes, planes, stride=s, task_num=task_num))
            self.inplanes = planes * BasicBlock.expansion
        return nn.ModuleList(layers)          # ModuleList -> keys are layerN.M.*

    def forward(self, x, task_idx=0):
        x = self.conv1(x)
        x = self.bn1[task_idx](x) if self.adapt_stem else self.bn1(x)
        x = self.maxpool(self.relu(x))

        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in stage:
                x = blk(x, task_idx)

        feature = torch.flatten(self.avgpool(x), 1)
        return self.fc(feature), feature


def resnet18_fairadabn(num_classes=8, task_num=2, adapt_stem=False):
    return ResNet_FairAdaBN((2, 2, 2, 2), num_classes, task_num, adapt_stem)


BN_MARKERS = ("bn1", "bn2", "bn3", "downsample.1")

def load_imagenet_weights(net, arch="resnet18", copy_bn=False, verbose=True):
    """Copy torchvision ImageNet weights in. Exact-key for conv/downsample/stem;
    each shared pretrained BN is fanned out to every subgroup's BN.
    copy_bn=False matches the released FairAdaBN loader: conv weights only, every
    BN left at PyTorch default init."""
    import torchvision
    try:
        src = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1").state_dict()
    except TypeError:
        src = getattr(torchvision.models, arch)(pretrained=True).state_dict()

    tgt, new_sd, exact, fanned, skipped = net.state_dict(), {}, 0, 0, 0
    for k, v in src.items():
        if k.startswith("fc."):
            continue                                    # different num_classes
        if not copy_bn and any(m in k for m in BN_MARKERS):
            skipped += 1; continue
        if k in tgt:                                    # conv / downsample / shared bn1
            assert tgt[k].shape == v.shape, f"shape mismatch at {k}"
            new_sd[k] = v.clone(); exact += 1
        else:                                           # adaptive bn -> one copy per subgroup
            head, suf = k.rsplit(".", 1)
            for t in range(net.task_num):
                dk = f"{head}.{t}.{suf}"
                assert dk in tgt, f"unmapped source key: {k}"
                assert tgt[dk].shape == v.shape, f"shape mismatch at {dk}"
                new_sd[dk] = v.clone(); fanned += 1

    missing, unexpected = net.load_state_dict(new_sd, strict=False)
    assert not unexpected, unexpected
    if verbose:
        print(f"exact-key copies: {exact}   fanned: {fanned}   bn skipped: {skipped}")
        print(f"left at init ({len(missing)}): {missing}")
    return net, missing

"""FairMoE (Xu et al., MICCAI 2025) - paper-faithful single-router implementation.

Matches the released code (Gracellgg/FairMoE) on:
  * per-expert independent conv bias (experts are NOT identical at init, which is
    what gives the router a CE gradient from step one)
  * alpha_k derived from per-batch group counts, applied at train only
  * default init throughout the router

Differs from the released code on:
  * one group-agnostic router used identically at train and test; the sensitive
    attribute enters only through the MI loss, never through the forward pass.
    The released code routes through a group-aware router at train and an
    untrained one at test.
  * built by converting torchvision ResNet, so ImageNet weights load exactly
  * AdaptiveAvgPool2d, so any input resolution works
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MoEConv(nn.Module):
    """Drop-in replacement for an nn.Conv2d, mixing n_experts copies of it."""

    def __init__(self, conv: nn.Conv2d, n_experts: int, n_groups: int,
                 router_hidden: int = 128) -> None:
        super().__init__()
        if n_experts != n_groups:
            raise ValueError("alpha_k is indexed by expert but counted by group; "
                             "requires n_experts == n_groups")
        self.n_experts = n_experts
        self.n_groups = n_groups

        # bias=True, and only the weight is copied -- so each expert keeps its own
        # randomly initialised bias. Experts therefore differ at init, matching the
        # reference; identical experts would make the mixture invariant to w and
        # leave the router with no CE gradient at all.
        self.expert_convs = nn.ModuleList([
            nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                      stride=conv.stride, padding=conv.padding,
                      dilation=conv.dilation, groups=conv.groups, bias=True)
            for _ in range(n_experts)
        ])
        for e in self.expert_convs:
            e.weight.data.copy_(conv.weight.data)

        self.router = nn.Sequential(
            nn.Linear(conv.in_channels, router_hidden),
            nn.ReLU(),
            nn.Linear(router_hidden, n_experts),
        )

        # populated per forward, read by FairMoEResNet
        self.mi: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None
        self.sensitive_attribute: Optional[torch.Tensor] = None

    def mutual_information(self, w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        valid = c >= 0                      # drop unknown-group samples
        if valid.sum() < 2:
            return w.new_zeros(())
        w, c = w[valid], c[valid]
        onehot = F.one_hot(c.long(), self.n_groups).to(w.dtype)
        joint = onehot.t() @ w / w.shape[0]                  # [n_groups, n_experts]
        p_c = joint.sum(dim=1, keepdim=True)
        p_e = joint.sum(dim=0, keepdim=True)
        eps = 1e-10
        return (joint * ((joint + eps).log() - (p_c * p_e + eps).log())).sum()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x.mean(dim=(2, 3)))
        c = self.sensitive_attribute

        if self.training and c is not None:
            # reference: w = normalize(softmax(logits) * 1/n_k), i.e. additive in
            # logit space. Counts come from the current batch, groups only.
            counts = torch.bincount(c[c >= 0].long(), minlength=self.n_groups).to(logits.dtype)
            w = F.softmax(logits - (counts + 1e-6).log(), dim=1)
            self.mi = self.mutual_information(w, c)
        else:
            w = F.softmax(logits, dim=1)            # reference applies no alpha at test
            self.mi = None

        self.weights = w
        stacked = torch.stack([e(x) for e in self.expert_convs], dim=1)
        return (stacked * w.view(-1, self.n_experts, 1, 1, 1)).sum(dim=1)


class FairMoEResNet(nn.Module):
    """ResNet backbone whose deepest conv layers are MoE layers."""

    def __init__(self, backbone: nn.Module, n_experts: int, n_groups: int,
                 n_moe_convs: int, router_hidden: int = 128) -> None:
        super().__init__()
        self.backbone = backbone
        self.n_experts = n_experts

        convs = [(name, m) for name, m in backbone.named_modules()
                 if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)]
        if not 0 <= n_moe_convs <= len(convs):
            raise ValueError(f"n_moe_convs must be in [0, {len(convs)}]")

        for name, conv in convs[len(convs) - n_moe_convs:]:      # deepest first
            parent = backbone.get_submodule(name.rsplit(".", 1)[0]) if "." in name else backbone
            setattr(parent, name.rsplit(".", 1)[-1],
                    MoEConv(conv, n_experts, n_groups, router_hidden))

        self.moe_convs = [m for m in self.backbone.modules() if isinstance(m, MoEConv)]

    def forward(self, x: torch.Tensor, sensitive_attribute: Optional[torch.Tensor] = None):
        for m in self.moe_convs:
            m.sensitive_attribute = sensitive_attribute

        logits = self.backbone(x)

        mi_loss = x.new_zeros(())
        for m in self.moe_convs:
            if m.mi is not None:
                mi_loss = mi_loss + m.mi
        weights = (torch.stack([m.weights for m in self.moe_convs], dim=1)
                   if self.moe_convs else None)

        for m in self.moe_convs:                                # release graph refs
            m.mi = m.weights = m.sensitive_attribute = None
        return logits, -mi_loss, weights                        # loss adds w_MI * (-I)


def analyze_router_score(weights: torch.Tensor, sensitive: torch.Tensor) -> dict:
    """Mean routing weight per group. weights: [N, n_moe_convs, n_experts].
    Returns {group: (mean_weights [n_moe_convs, n_experts], count)} -- the data
    behind the reference's per-layer router-score figure."""
    out = {}
    for a in torch.unique(sensitive[sensitive >= 0]):
        m = sensitive == a
        out[int(a)] = (weights[m].mean(0), int(m.sum()))
    return out


def fairmoe_resnet18(num_classes: int, n_experts: int = 2, n_groups: int = 2,
                     n_moe_convs: int = 16, pretrained: bool = True,
                     state_dict: Optional[dict] = None) -> FairMoEResNet:
    """state_dict: optional in-domain fine-tuned resnet18 weights, loaded before conversion."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    if state_dict is not None:
        backbone.load_state_dict(state_dict)
    return FairMoEResNet(backbone, n_experts, n_groups, n_moe_convs)


class ArcHead(nn.Module):
    """Embedding head for ArcFace-family heads. Exposes .out_dim (the dim the kernel must match).
      embedding_dim=None -> use the backbone feature directly (BN + L2-norm, no projection)
      embedding_dim=int  -> project to that dim (Linear + BN + L2-norm)
    """
    def __init__(self, in_features, embedding_dim=None, dropout=0.0):
        super().__init__()
        layers = []
        if dropout and dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        if embedding_dim is not None and embedding_dim != in_features:
            layers.append(nn.Linear(in_features, embedding_dim))
            out_dim = embedding_dim
        else:
            out_dim = in_features
        layers.append(nn.BatchNorm1d(out_dim, affine=False))
        self.layers = nn.Sequential(*layers)
        self.out_dim = out_dim
    def forward(self, x):
        return F.normalize(self.layers(x), p=2, dim=1)

# ---------------- FairDisCo (Du et al., ECCV ISIC Workshop 2022) ----------------
class FairDisCoModel(nn.Module):
    """Disentanglement + supervised contrastive learning.

    Backbone classifier replaced by Linear -> bottleneck, then three heads:
      branch_1      target class      -> L_c            (CrossEntropy)
      branch_2      sensitive attr    -> L_conf on live z, L_s on detached z
      project_head  128-d projection  -> L_contr        (SupCon on target labels)

    The two branch_2 outputs are the adversarial pair. L_conf pushes the extractor
    AND the group head toward uniform output; L_s trains the group head alone on a
    detached feature, so it cannot minimise L_conf by collapsing its own weights.

    train : forward(x) -> (out_cls, out_grp, out_grp_detached, out_proj)
    eval  : forward(x) -> target logits
    """
    def __init__(self, model_name, classnum, n_groups=2, bottleneck=256, pretrained=True):
        super().__init__()
        name = model_name.lower()
        if name == "resnet18":
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet18(weights=w)
            bb.fc = nn.Linear(bb.fc.in_features, bottleneck)
        elif name in ("vgg11", "vgg11_bn"):
            if name == "vgg11":
                w = models.VGG11_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11(weights=w)
            else:
                w = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11_bn(weights=w)
            bb.classifier[-1] = nn.Linear(bb.classifier[-1].in_features, bottleneck)
        else:
            raise ValueError(f"unknown model '{model_name}' (resnet18 | vgg11 | vgg11_bn)")
        self.backbone = bb

        self.project_head = nn.Sequential(
            nn.Linear(bottleneck, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
        )
        self.branch_1 = nn.Linear(bottleneck, classnum)     # target branch
        self.branch_2 = nn.Linear(bottleneck, n_groups)     # sensitive-attribute branch

    def forward(self, x, return_embeddings=False):
        z = self.backbone(x)                                # (B, bottleneck)
        if return_embeddings:
            return z
        if not self.training:
            return self.branch_1(z)
        return (self.branch_1(z),
                self.branch_2(z),                           # -> L_conf
                self.branch_2(z.detach()),                  # -> L_s, group head only
                self.project_head(z))                       # -> L_contr

class OrthoArcfaceModel(nn.Module):
    """ArcFace target branch + sensitive-attribute branch, tied by an orthogonality
    constraint between the two embeddings (Sarhan et al., ECCV 2020, with ArcFace).

    backbone -> shared feature h
      task_head   h -> z_t (L2-normalized)  -> ArcFace margin logits
      group_head  h -> z_s (L2-normalized)  -> Linear -> group logits

    Orthogonality between z_t and z_s stands in for independence: both branches are
    trained to be predictive of their own target, and the penalty stops the task
    embedding from spanning the same directions as the group embedding. No
    contrastive branch -- the angular margin already supplies intra-class
    compactness, which is what FairDisCo used the contrastive loss to protect.

    train : forward(x, labels) -> (logits, group_logits, z_t, z_s)
    eval  : forward(x)         -> scaled cosine on z_t, no margin
    """
    def __init__(self, model_name, classnum, n_groups=2, embedding_dim=128, dropout=0.4,
                 s=8.0, m=0.3, pretrained=True, detach_group=False):
        super().__init__()
        name = model_name.lower()
        if name == "resnet18":
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet18(weights=w)
            in_features = bb.fc.in_features
            bb.fc = nn.Identity()
        elif name in ("vgg11", "vgg11_bn"):
            if name == "vgg11":
                w = models.VGG11_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11(weights=w)
            else:
                w = models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None
                bb = models.vgg11_bn(weights=w)
            in_features = bb.classifier[-1].in_features
            bb.classifier[-1] = nn.Identity()
        else:
            raise ValueError(f"unknown model '{model_name}' (resnet18 | vgg11 | vgg11_bn)")
        self.backbone = bb
        self.detach_group = detach_group

        self.task_head  = ArcHead(in_features, embedding_dim, dropout)   # -> z_t
        self.group_head = ArcHead(in_features, embedding_dim, dropout)   # -> z_s
        self.group_fc   = nn.Linear(embedding_dim, n_groups)
        self.arcface    = ArcFace(embedding_size=embedding_dim, classnum=classnum, s=s, m=m)

    def forward(self, x, labels=None, return_embeddings=False):
        h = self.backbone(x)
        z_t = self.task_head(h)
        if return_embeddings:
            return z_t
        if not self.training:
            return torch.mm(z_t, l2_norm(self.arcface.kernel, axis=0)) * self.arcface.s
        z_s = self.group_head(h.detach() if self.detach_group else h)
        return self.arcface(z_t, labels), self.group_fc(z_s), z_t, z_s
