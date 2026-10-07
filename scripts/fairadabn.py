"""FairAdaBN (Xu et al., MICCAI 2023): group routing and loss, shared by
train_fairadabn.py and test_fairadabn.py.

Paper: https://arxiv.org/abs/2303.08325. Released code: github.com/XuZikang/FairAdaBN.
The model (scripts/models.py) takes one group index per forward call, so a mixed
batch is split by group, each part goes through its own BN, and the logits are put
back in batch row order.
"""
import torch
import torch.nn.functional as F

from scripts.metrics import DEMO_PRESETS, demos_for_dataset


def group_col(cfg):
    """CSV column / batch key of the routing axis, e.g. sex -> sex_binary."""
    return demos_for_dataset(cfg["data"]["dataset"])[cfg["fairadabn"]["attr"]]


def num_groups(cfg):
    return len(DEMO_PRESETS[cfg["fairadabn"]["attr"]])


def group_forward(net, images, groups, n_groups):
    """Logits in row order; the rows of group g go through BN set g."""
    logits = None
    for g in range(n_groups):
        m = groups == g
        if not m.any():
            continue                                  # group absent from this batch
        out = net(images[m], g)
        if logits is None:
            logits = out.new_empty(images.size(0), out.size(1))
        logits[m] = out
    return logits


def make_predict(cfg, device):
    """predict(net, batch) for engine.evaluate: routes each row by its group."""
    col, n = group_col(cfg), num_groups(cfg)
    return lambda net, batch: group_forward(net, batch["image"].to(device),
                                            batch[col].to(device), n)


def spd_loss(logits, groups, num_classes, mode="hard"):
    """Statistical disparity loss (paper Eq. 4) for two groups:
    sum over classes of (rate of class c in group 0 - rate in group 1)^2.

    hard : rates of argmax predictions, as the paper and the released code
           (SPD_Loss in main.py). argmax has no gradient, so this term does not
           change training; it is only logged.
    soft : rates of softmax probabilities (mean probability per class). This is
           differentiable. It is our variant, not in the paper.
    off  : 0.
    Returns 0 when a group is absent from the batch.
    """
    zero = logits.new_zeros(())
    if mode == "off":
        return zero
    m0, m1 = groups == 0, groups == 1
    if not (m0.any() and m1.any()):
        return zero
    if mode == "hard":
        p = F.one_hot(logits.argmax(1), num_classes).float()
    elif mode == "soft":
        p = logits.softmax(1)
    else:
        raise ValueError(f"spd mode must be hard | soft | off, got {mode!r}")
    return ((p[m0].mean(0) - p[m1].mean(0)) ** 2).sum()


def fairadabn_loss(logits, labels, groups, num_classes, n_groups, spd="hard", lambda_spd=1.0):
    """CE of each group (mean over its rows), summed over the groups present, plus
    lambda_spd * SPD. The released code uses loss_0 + loss_1 + spd.
    Returns (loss, ce, spd)."""
    ce = logits.new_zeros(())
    for g in range(n_groups):
        m = groups == g
        if m.any():
            ce = ce + F.cross_entropy(logits[m], labels[m])
    s = spd_loss(logits, groups, num_classes, spd)
    return ce + lambda_spd * s, ce, s
