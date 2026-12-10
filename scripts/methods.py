"""Method hooks for train.py and test.py: the parts of a training step and of a
prediction that change from one method to the next.

The base class Method is the plain model (method: Vanilla). A method that needs
more than images and labels (the labels in the forward pass, the sensitive
attribute at train or test time) is a subclass that changes only its own hooks.
Every batch has the sensitive attributes of each image (e.g. sex_binary,
age_binary), so a hook takes the column it needs from the batch. The attribute a
method uses is in that method's own config section (e.g. fairadabn.attr).

Add a method: write a subclass, add it to METHODS, give its config section in
scripts/config.py METHOD_SCHEMA, and give its model in engine.build_model.
A method that starts from a trained model or must see the data before training
(GIM) does that in prepare(), which train.py calls once before the first epoch.
A method that changes the model during training (SCP prunes channels every few
epochs) does that in start_epoch(), which train.py calls before each epoch; when it
returns True, train.py makes a new optimizer (and scheduler). OT-CFA also uses
start_epoch, to compute its maps (the model does not change: it returns False).
FairMoE routes each image by its group label in training and at test time (router_input:
image+group), or by the image only (router_input: image; the label is then used only in training).
ACT (adversarial cell transport) adds a robust loss on whole (class, group) cells moved by their
worst-case shift; it needs no extra data pass (its cell statistics come from the train batches).
CellMargin (baseline for ACT) gives each (class, group) cell its own ArcFace margin.
DAL (class imbalance, no group label) gives each class an ArcFace margin from the class counts of the
batch (BAAM); its configs use loss.name: dwce.
"""
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts import config as C
from scripts import fairadabn as FA
from scripts.loss import ClassBalancedCELoss, DynamicWeightedCrossEntropy
from scripts.metrics import DEMO_PRESETS, demos_for_dataset
from scripts.models import ArcHead, baam_margins


def build_criterion(cfg, train_df):
    """ce -> plain cross-entropy; cb -> class-balanced CE with the class counts of the train split;
    dwce -> DAL's dynamically weighted CE (class weights from the counts of each batch)."""
    loss = cfg["loss"]
    if loss["name"] == "ce":
        return nn.CrossEntropyLoss()
    if loss["name"] == "dwce":
        return DynamicWeightedCrossEntropy(cfg["data"]["num_classes"])
    counts = train_df.class_id.value_counts().reindex(range(cfg["data"]["num_classes"]), fill_value=0)
    criterion = ClassBalancedCELoss(counts.tolist(), beta=loss["beta"])
    print(f"class-balanced CE (beta {loss['beta']}): train images per class {counts.tolist()}, "
          f"weights {[round(w, 4) for w in criterion.class_weights.tolist()]}")
    return criterion


class Method:
    """Vanilla: logits = net(images) in training and at test time; loss = criterion(logits, labels).

    train_df: the train split (training only); it gives the class counts of loss: cb.
    Without it (test.py) no criterion is made.
    """

    needs_train_eval = False   # True: build_loaders also gives "train_eval" (train split, eval transform)

    def __init__(self, cfg, device, train_df=None):
        self.cfg, self.device = cfg, device
        self.criterion = build_criterion(cfg, train_df).to(device) if train_df is not None else None

    def prepare(self, net, loaders, out):
        """Called once by train.py before the first epoch. out: the run folder."""

    def start_epoch(self, net, loaders, out, epoch):
        """Called by train.py before each epoch (0-based). True: the model changed, so
        train.py makes a new optimizer and scheduler."""
        return False

    has_avg = False            # True: the method also has a second (averaged) predictor, predict_avg

    def end_epoch(self, net, loaders, out, epoch):
        """Called by train.py after the training steps of each epoch, before its evaluation."""

    def ckpt_extra(self):
        """Extra entries saved in every checkpoint (state the predictor needs at test time)."""
        return {}

    def load_ckpt(self, ck):
        """Called by test.py after each checkpoint is loaded (ck: the saved dict)."""

    def check(self, loaders):
        """Stop before training if the data cannot work with this method."""

    def describe(self):
        """Extra text for the start-up line of train.py."""
        return ""

    def train_logits(self, net, batch):
        return net(batch["image"].to(self.device))

    def loss(self, logits, batch):
        """-> (loss to backpropagate, {name: value} logged as train/<name> next to train/loss)."""
        return self.criterion(logits, batch["class_id"].to(self.device)), {}

    def predict(self, net, batch):
        """Eval logits in batch row order (engine.evaluate)."""
        return net(batch["image"].to(self.device))


class ArcFace(Method):
    """The train forward pass takes the labels (additive angular margin on the true class).
    At test time there is no margin: net(images)."""

    def check(self, loaders):
        if len(loaders["train"].sampler) % self.cfg["train"]["batch_size"] == 1:
            raise SystemExit("the last train batch has 1 image: the BatchNorm1d of the ArcFace head "
                             "cannot train on it. Change train.batch_size.")

    def train_logits(self, net, batch):
        return net(batch["image"].to(self.device), batch["class_id"].to(self.device))


class FairAdaBN(Method):
    """FairAdaBN (Xu et al., MICCAI 2023): each image goes through the BN of its group on
    fairadabn.attr, in training and at test time. Loss: CE of each group (mean over its
    rows), summed, plus lambda_spd * SPD (scripts/fairadabn.py). With spd: hard the SPD
    term has no gradient: it is logged, but does not change training."""

    def __init__(self, cfg, device, train_df=None):
        self.cfg, self.device = cfg, device
        self.criterion = None                     # own CE + SPD loss (config.py allows only loss.name: ce)
        self.col, self.n_groups = FA.group_col(cfg), FA.num_groups(cfg)

    def describe(self):
        f = self.cfg["fairadabn"]
        return f" | routing by {f['attr']}, spd={f['spd']}"

    def train_logits(self, net, batch):
        return self.predict(net, batch)

    def loss(self, logits, batch):
        f = self.cfg["fairadabn"]
        loss, ce, spd = FA.fairadabn_loss(logits, batch["class_id"].to(self.device),
                                          batch[self.col].to(self.device),
                                          self.cfg["data"]["num_classes"], self.n_groups,
                                          spd=f["spd"], lambda_spd=f["lambda_spd"])
        return loss, {"ce": ce, "spd": spd}

    def predict(self, net, batch):
        return FA.group_forward(net, batch["image"].to(self.device),
                                batch[self.col].to(self.device), self.n_groups)


# ---------------- GIM ----------------
# Paper: "Group-Conditioned Representation Modulation for Fair Skin Disease Diagnosis".
# We use the channel score of the paper (Eq. 1 and 2), not the score in the reference
# code (github.com/Gracellgg/Group-Interference-Marking), which is a different function
# and masks the highest scores.

@torch.no_grad()
def layer4_features(net, loader, col, device):
    """Unmasked layer4 maps of a MaskedResNet18 in eval mode.
    -> (N, C, H*W) on the cpu, and the group of each image (N,) from batch[col]."""
    net.eval()
    feats, groups = [], []
    for batch in loader:
        feats.append(net.layer4(batch["image"].to(device)).flatten(2).cpu())
        groups.append(batch[col])
    return torch.cat(feats), torch.cat(groups)


def get_sensitive_channel(f_own, f_other):
    """Paper, Eq. 1 and 2. f_*: (N, C, H*W) maps of the own group and of the other images.
    Each spatial vector is L2-normalized; the prototype of a group is the normalized mean
    of its vectors. Per image and channel: log softmax of [cos(own prototype),
    cos(other prototype)], own entry. Returns S (C,): the mean over the own group."""
    a = F.normalize(f_own, dim=-1)
    mu_own = F.normalize(a.mean(0), dim=-1)
    mu_other = F.normalize(F.normalize(f_other, dim=-1).mean(0), dim=-1)
    cos_own = torch.einsum("ncd,cd->nc", a, mu_own)
    cos_other = torch.einsum("ncd,cd->nc", a, mu_other)
    return (cos_own - torch.logsumexp(torch.stack([cos_own, cos_other]), dim=0)).mean(0)


def gim_masks(scores, ratio):
    """scores: (G, C). Mask (0) the K = int(ratio * C) lowest-score channels of each group."""
    k = int(ratio * scores.size(1))
    masks = torch.ones_like(scores)
    for g in range(scores.size(0)):
        masks[g, torch.argsort(scores[g])[:k]] = 0
    return masks


def stage1_path(cfg):
    """<output_root>/<dataset>/<split>/<stage1>/<stage1_ckpt>_seed<seed>.pth, from the
    method's own section (gim or scp)."""
    g = cfg[C.STAGE1_SECTION[cfg["method"]]]
    d = cfg["data"]
    return os.path.join(cfg["output_root"], d["dataset"], d["split"], g["stage1"],
                        f"{g['stage1_ckpt']}_seed{cfg['seed']}.pth")


def check_stage1(cfg, s1):
    """Stop if the stage 1 run cannot be the start of this run."""
    if s1["method"] != "Vanilla":
        raise SystemExit(f"{cfg['method']}: stage 1 must be a Vanilla run, got method {s1['method']}")
    for keys in (("model", "arch"), ("data", "dataset"), ("data", "split"), ("data", "num_classes"),
                 ("data", "image_size"), ("data", "crop_size")):
        a, b = cfg[keys[0]][keys[1]], s1[keys[0]][keys[1]]
        if a != b:
            raise SystemExit(f"{cfg['method']}: {'.'.join(keys)} is {a!r}, but stage 1 has {b!r}")


def load_stage1(cfg, net, device):
    """Check the stage 1 run and load its weights into net.net (a MaskedResNet18).
    -> (path, checkpoint)."""
    path = stage1_path(cfg)
    if not os.path.exists(path):
        raise SystemExit(f"{cfg['method']}: stage 1 checkpoint not found: {path}")
    ck = torch.load(path, map_location=device)
    check_stage1(cfg, ck["config"])
    net.net.load_state_dict(ck["model"])
    return path, ck


class GIM(Method):
    """GIM: start from a stage 1 checkpoint (gim.stage1, gim.stage1_ckpt, same seed);
    score each layer4 channel for each group of gim.attr on the train split (eval
    transform), with get_sensitive_channel; mask the gim.ratio lowest-score channels of each group;
    then fine-tune the whole network with the mask of each image's group, in training and
    at test time. Loss: loss.name, as for Vanilla."""

    needs_train_eval = True

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        self.col = demos_for_dataset(cfg["data"]["dataset"])[cfg["gim"]["attr"]]
        self.groups = DEMO_PRESETS[cfg["gim"]["attr"]]          # {0: "Female", 1: "Male"}

    def describe(self):
        g = self.cfg["gim"]
        return f" | masks by {g['attr']}, ratio {g['ratio']}, stage 1 {g['stage1']}/{g['stage1_ckpt']}"

    def prepare(self, net, loaders, out):
        path, ck = load_stage1(self.cfg, net, self.device)
        feats, groups = layer4_features(net, loaders["train_eval"], self.col, self.device)
        scores = torch.stack([get_sensitive_channel(feats[groups == g], feats[groups != g]) for g in self.groups])
        masks = gim_masks(scores, self.cfg["gim"]["ratio"])
        net.masks.copy_(masks.to(net.masks.device))
        masked = {name: torch.where(masks[g] == 0)[0].tolist() for g, name in self.groups.items()}
        print(f"stage 1 (epoch {ck['epoch']}): {path}")
        print(f"layer4 features {tuple(feats.shape)}; masked channels: "
              + " | ".join(f"{n} {c}" for n, c in masked.items())
              + f" | shared {len(set.intersection(*map(set, masked.values())))}")
        torch.save({"scores": scores, "masks": masks, "groups": self.groups, "stage1": path,
                    "stage1_epoch": ck["epoch"]},
                   os.path.join(out, f"gim_scores_seed{self.cfg['seed']}.pt"))

    def train_logits(self, net, batch):
        return self.predict(net, batch)

    def predict(self, net, batch):
        return net(batch["image"].to(self.device), batch[self.col].to(self.device))


# ---------------- SCP ----------------
# Paper: Kong et al., "Achieving Fairness Through Channel Pruning for Dermatological
# Disease Diagnosis", MICCAI 2024 (arXiv 2405.08681). Official code:
# github.com/Kqp1227/Sensitive-Channel-Pruning. We use the paper's SNNL-Fair score
# (squared Euclidean distance, j != i), not the code's (cosine distance, and the image
# itself counted in the same-group sum).

def snnl_fair_scores(feats, groups, temperature, batch_size, generator=None):
    """SNNL-Fair score of each channel (paper Eq. 1; S^k = mean over the batches).

    feats: (N, C, D) flattened maps; groups: (N,) sensitive label of each image.
    The rows are shuffled (generator) and cut into batches of batch_size; the last
    partial batch is dropped, as in the official code. Per batch and channel, for each
    image i: -log( sum_{j != i, same group} exp(-|m_i - m_j|^2 / T)
                   / sum_{p != i} exp(-|m_i - m_p|^2 / T) ), in log space (logsumexp),
    so large distances do not give 0 / 0. Images with no other image of their group in
    the batch are left out of the batch mean (a batch with no such pair is skipped).
    Low score: the channel separates the
    groups. Returns (C,)."""
    n = feats.size(0)
    if n < batch_size:
        raise ValueError(f"SCP: {n} images, fewer than one score batch ({batch_size})")
    perm = torch.randperm(n, generator=generator)
    eye = torch.eye(batch_size, dtype=torch.bool, device=feats.device)
    total = torch.zeros(feats.size(1), dtype=torch.float64, device=feats.device)
    nb = 0
    for t in range(n // batch_size):
        idx = perm[t * batch_size:(t + 1) * batch_size]
        x = feats[idx].transpose(0, 1).float()                        # (C, b, D)
        logits = -torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist") ** 2 / temperature
        g = groups[idx].to(feats.device)
        same = (g[:, None] == g[None, :]) & ~eye                       # (b, b)
        num = torch.logsumexp(logits.masked_fill(~same, float("-inf")), dim=-1)
        den = torch.logsumexp(logits.masked_fill(eye, float("-inf")), dim=-1)
        keep = same.any(1)
        if keep.any():                                                 # else: one group only
            total += (den - num)[:, keep].mean(1).double()
            nb += 1
    if nb == 0:
        raise ValueError("SCP: no score batch has two images of the same group")
    return (total / nb).float()


def scp_prune(scores, ratio, mask):
    """Prune (0) the K = int(ratio * C) lowest-score channels that are not pruned yet.
    scores, mask: (C,). -> (new mask, the K new channel indices)."""
    k = int(ratio * scores.numel())
    s = scores.masked_fill(mask == 0, float("inf"))
    new = torch.argsort(s)[:k]
    out = mask.clone()
    out[new] = 0
    return out, new


class SCP(Method):
    """SCP: start from a stage 1 checkpoint (scp.stage1, scp.stage1_ckpt, same seed) and
    train for train.epochs, in scp.rounds rounds of equal length. Before each round,
    score each layer4 channel of the current model on the train split (eval transform)
    with snnl_fair_scores (label: scp.attr), and prune the scp.ratio lowest-score
    channels not pruned yet: one mask for all images, so no attribute is needed at test
    time. The pruned channels stay pruned. train.py makes a new optimizer at each round.
    Loss: loss.name, as for Vanilla."""

    needs_train_eval = True

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        self.col = demos_for_dataset(cfg["data"]["dataset"])[cfg["scp"]["attr"]]
        self.per_round = cfg["train"]["epochs"] // cfg["scp"]["rounds"]
        self.rounds = []

    def describe(self):
        p = self.cfg["scp"]
        return (f" | prune by {p['attr']}, {p['rounds']} rounds x {self.per_round} epochs, ratio "
                f"{p['ratio']}, T {p['temperature']}, stage 1 {p['stage1']}/{p['stage1_ckpt']}")

    def prepare(self, net, loaders, out):
        path, ck = load_stage1(self.cfg, net, self.device)
        self.stage1 = (path, ck["epoch"])
        print(f"stage 1 (epoch {ck['epoch']}): {path}")

    def start_epoch(self, net, loaders, out, epoch):
        if epoch % self.per_round:
            return False
        p, rnd = self.cfg["scp"], epoch // self.per_round + 1
        feats, groups = layer4_features(net, loaders["train_eval"], self.col, self.device)
        gen = torch.Generator().manual_seed(self.cfg["seed"] * 100 + rnd)
        scores = snnl_fair_scores(feats.to(self.device), groups, p["temperature"], p["score_batch"], gen).cpu()
        mask, new = scp_prune(scores, p["ratio"], net.masks[0].cpu())
        net.masks[0].copy_(mask.to(net.masks.device))
        pruned = torch.where(mask == 0)[0].tolist()
        self.rounds.append({"round": rnd, "epoch": epoch, "scores": scores, "new": new.tolist(),
                            "pruned": pruned, "mask": mask})
        print(f"round {rnd} (epoch {epoch}): layer4 features {tuple(feats.shape)}; pruned "
              f"{sorted(new.tolist())}; {len(pruned)} pruned in total")
        torch.save({"rounds": self.rounds, "stage1": self.stage1[0], "stage1_epoch": self.stage1[1]},
                   os.path.join(out, f"scp_scores_seed{self.cfg['seed']}.pt"))
        return True

    def train_logits(self, net, batch):
        return self.predict(net, batch)

    def predict(self, net, batch):
        images = batch["image"].to(self.device)
        return net(images, torch.zeros(images.size(0), dtype=torch.long, device=self.device))


# ---------------- OT-CFA ----------------
# Class-conditional Gaussian optimal-transport counterfactual features.
# For each class y and each pair of groups (a, b), the Gaussian W2-optimal map
#     T_{y,a->b}(h) = mu_yb + A_yab (h - mu_ya),
#     A_yab = S_a^(-1/2) (S_a^(1/2) S_b S_a^(1/2))^(1/2) S_a^(-1/2)      (S_g = Sigma_yg)
# moves the feature cloud of (y, a) onto the cloud of (y, b) with the least mean squared
# movement (Dowson & Landau 1982, Olkin & Pukelsheim 1982, Knott & Smith 1984).
# A is symmetric positive definite, and A S_a A = S_b.
# h is the ArcHead output before the L2 normalization (after BatchNorm1d), so the maps work
# in R^embedding_dim and the ArcFace loss sees normalize(T(h)).
# Cell statistics are shrunk to a class prior (prior strength kappa, in images):
#     w         = n_yg / (n_yg + kappa)                        (0 for an empty cell)
#     mu~_yg    = w mu^_yg + (1 - w) (alpha_y + beta_g)
#     Sigma~_yg = w Sigma^_yg + (1 - w) Sigma_y^within + eps I
# alpha_y + beta_g: additive (class + group) weighted least-squares fit of the cell means
# (weights n_yg), so beta_g is not biased when the classes have different group mixes.
# Sigma_y^within: pooled within-cell covariance of the class.

def group_ids(batch, cols, sizes):
    """Joint group of each row from several attributes: g = ((v_1) * s_2 + v_2) * s_3 + ...
    e.g. sex (2) x age (2) -> 0..3. A row with a value < 0 or >= its size (unknown) -> -1."""
    g = torch.zeros_like(torch.as_tensor(batch[cols[0]]), dtype=torch.long)
    bad = torch.zeros_like(g, dtype=torch.bool)
    for col, size in zip(cols, sizes):
        v = torch.as_tensor(batch[col]).long()
        bad |= (v < 0) | (v >= size)
        g = g * size + v.clamp(0, size - 1)
    return g.masked_fill(bad, -1)


def permute_groups(y, g, generator):
    """Null control: the groups of the known rows shuffled inside each class. The cell sizes stay
    the same, and a cell is a random subset of its class (no true group difference)."""
    g = g.clone()
    for c in torch.unique(y).tolist():
        idx = torch.nonzero((y == c) & (g >= 0)).squeeze(1)
        g[idx] = g[idx[torch.randperm(idx.numel(), generator=generator).to(idx.device)]]
    return g


def cell_stats(h, y, g, num_classes, num_groups, kappa, eps):
    """Shrunk mean and covariance of each (class, group) cell, in float64.
    h: (N, d); y, g: (N,); rows with g < 0 are not used.
    -> dict n (C, G), mu (C, G, d), Sigma (C, G, d, d), alpha (C, d), beta (G, d), group_n (G,)."""
    keep = g >= 0
    h, y, g = h[keep].double(), y[keep].long(), g[keep].long()
    C, G, d = num_classes, num_groups, h.size(1)
    n = torch.zeros(C, G, dtype=torch.float64, device=h.device)
    n.index_put_((y, g), torch.ones_like(y, dtype=torch.float64), accumulate=True)
    if (n.sum(1) == 0).any():
        raise ValueError(f"OT-CFA: classes {torch.where(n.sum(1) == 0)[0].tolist()} have no image with a known group")
    sums = torch.zeros(C, G, d, dtype=torch.float64, device=h.device)
    sums.index_put_((y, g), h, accumulate=True)
    mu_hat = sums / n.clamp(min=1)[..., None]
    scatter = torch.zeros(C, G, d, d, dtype=torch.float64, device=h.device)
    for c, k in torch.nonzero(n).tolist():
        r = h[(y == c) & (g == k)] - mu_hat[c, k]
        scatter[c, k] = r.T @ r
    sigma_hat = scatter / n.clamp(min=1)[..., None, None]
    sigma_within = scatter.sum(1) / n.sum(1)[:, None, None]
    alpha, beta = additive_fit(mu_hat, n)
    group_n = n.sum(0)
    w = n / (n + kappa) if kappa > 0 else (n > 0).double()
    mu = w[..., None] * mu_hat + (1 - w)[..., None] * (alpha[:, None] + beta[None])
    eye = torch.eye(d, dtype=torch.float64, device=h.device)
    sigma = w[..., None, None] * sigma_hat + (1 - w)[..., None, None] * sigma_within[:, None] + eps * eye
    return {"n": n, "mu": mu, "Sigma": sigma, "alpha": alpha, "beta": beta, "group_n": group_n}


def additive_fit(mu_hat, n):
    """Weighted least squares fit mu^_yg ~ alpha_y + beta_g (weights n_yg), solved directly
    (pseudo-inverse of the C + G unknowns). mu_hat: (C, G, d); n: (C, G).
    sum_g n_g beta_g = 0; beta of a group with no image: 0. -> alpha (C, d), beta (G, d)."""
    C, G = n.shape
    cells = torch.nonzero(n > 0)                                        # (K, 2): class, group
    X = torch.zeros(len(cells), C + G, dtype=mu_hat.dtype, device=mu_hat.device)
    X[torch.arange(len(cells)), cells[:, 0]] = 1
    X[torch.arange(len(cells)), C + cells[:, 1]] = 1
    sw = n[cells[:, 0], cells[:, 1]].sqrt()[:, None]
    coef = torch.linalg.pinv(sw * X) @ (sw * mu_hat[cells[:, 0], cells[:, 1]])
    alpha, beta = coef[:C], coef[C:]
    n_g = n.sum(0)
    shift = (n_g[:, None] * beta).sum(0) / n_g.sum()
    beta, alpha = (beta - shift) * (n_g > 0)[:, None], alpha + shift
    return alpha, beta


def _sym_pow(S, p):
    """S^p for symmetric positive definite S (batched), by eigh."""
    lam, U = torch.linalg.eigh(S)
    lam = lam.clamp(min=torch.finfo(S.dtype).tiny)
    return (U * lam.pow(p)[..., None, :]) @ U.transpose(-1, -2)


def gaussian_ot_maps(sigma, cov="full"):
    """Linear part of T_{y,a->b} for every class and ordered group pair.
    sigma: (C, G, d, d). full -> (C, G, G, d, d); diag -> (C, G, G, d) (per-dimension
    ratio of standard deviations, the W2 map between diagonal Gaussians); mean -> None
    (A = I: mean shift only). Index [y, a, b]."""
    if cov == "mean":
        return None
    if cov == "diag":
        sd = torch.diagonal(sigma, dim1=-2, dim2=-1).sqrt()               # (C, G, d)
        return sd[:, None, :, :] / sd[:, :, None, :]
    if cov != "full":
        raise ValueError(f"cov must be one of {C.OTCFA_COV}, got {cov!r}")
    half, ihalf = _sym_pow(sigma, 0.5), _sym_pow(sigma, -0.5)           # (C, G, d, d)
    ha, iha = half[:, :, None], ihalf[:, :, None]                       # source a
    mid = _sym_pow(ha @ sigma[:, None] @ ha, 0.5)                       # (C, G, G, d, d)
    A = iha @ mid @ iha
    return (A + A.transpose(-1, -2)) / 2


def transport(h, y, ga, gb, mu, A):
    """T_{y,ga->gb}(h) row by row. h: (R, d); y, ga, gb: (R,); mu: (C, G, d);
    A: from gaussian_ot_maps (or None)."""
    r = h - mu[y, ga]
    if A is None:
        out = r
    elif A.dim() == 4:                                                  # diag
        out = A[y, ga, gb] * r
    else:
        out = torch.einsum("rij,rj->ri", A[y, ga, gb], r)
    return mu[y, gb] + out


def cf_pairs(y, g, num_groups, cell_ok=None):
    """Counterfactual rows: each row i with a known group, once for every other group b.
    cell_ok: (C, G) bool, cells that may be a source or a target (e.g. enough train images).
    -> (rows, source groups, target groups), each (R,)."""
    src = torch.nonzero(g >= 0).squeeze(1)
    rows = src.repeat_interleave(num_groups - 1)
    ga = g[rows]
    gb = (ga + torch.arange(1, num_groups, device=g.device).repeat(src.numel())) % num_groups
    if cell_ok is not None:
        keep = cell_ok[y[rows], ga] & cell_ok[y[rows], gb]
        rows, ga, gb = rows[keep], ga[keep], gb[keep]
    return rows, ga, gb


def arc_head(net):
    """The ArcHead of an ArcFaceModel (resnet18: backbone.fc; vgg11_bn: backbone.classifier[-1])."""
    heads = [m for m in net.modules() if isinstance(m, ArcHead)]
    if len(heads) != 1:
        raise ValueError(f"OT-CFA needs one ArcHead in the model, found {len(heads)}")
    return heads[0]


class PreNorm:
    """with PreNorm(net) as store: net(...) -> store["h"]: ArcHead output before the L2 norm
    (in the graph, so gradients flow through it). No change to the model."""

    def __init__(self, net):
        self.layers, self.store = arc_head(net).layers, {}

    def __enter__(self):
        self.handle = self.layers.register_forward_hook(lambda m, i, o: self.store.update(h=o))
        return self.store

    def __exit__(self, *exc):
        self.handle.remove()


@torch.no_grad()
def pre_norm_features(net, loader, cols, sizes, device):
    """h (before the L2 norm), class and joint group of every image, in eval mode.
    The train/eval state of net is restored. -> (h (N, d), y (N,), g (N,)) on device."""
    was = net.training
    net.eval()
    H, Y, Gs = [], [], []
    try:
        with PreNorm(net) as store:
            for batch in loader:
                net.embed(batch["image"].to(device))
                H.append(store["h"].float()); Y.append(batch["class_id"].to(device))
                Gs.append(group_ids(batch, cols, sizes).to(device))
    finally:
        net.train(was)
    return torch.cat(H), torch.cat(Y), torch.cat(Gs)


def cf_logits(net, h, y, g, mu, A, num_groups, cell_ok=None):
    """ArcFace margin logits of the counterfactual features of a batch, and their labels.
    -> (logits (R, C), labels (R,)), or None if there is no counterfactual row."""
    rows, ga, gb = cf_pairs(y, g, num_groups, cell_ok)
    if rows.numel() == 0:
        return None
    hc = transport(h[rows], y[rows], ga, gb, mu.to(h.dtype), None if A is None else A.to(h.dtype))
    return net.arcface(F.normalize(hc, p=2, dim=1), y[rows]), y[rows]


# ---- Shared / pooled maps (otcfa.cov: shared, pooled_mean, pooled_full, random_shift) ----
# Statistics from one train pass (eval transform) at the END of each epoch, from epoch warmup - 1 on;
# they are used by that epoch's evaluation and by the next epoch's training. All cells are used.
#   w_c[a,b] = n_ca n_cb / (n_ca + n_cb)                       (inverse variance of a mean difference)
#   t[a->b]  = sum_c w_c (mu_cb - mu_ca) / sum_c w_c           (2 groups; t[b->a] = -t[a->b])
#            = beta_b - beta_a                                 (3 or more groups: additive fit, transitive)
#   d_c[a->b] = s_c (mu_cb - mu_ca) + (1 - s_c) t[a->b],  s_c = 2 w_c / (2 w_c + shift_kappa)
#   Sigma_a[a,b] = sum_c w_c Cov(h | c, a) / sum_c w_c + eps I   (the same class weights for both groups)
#   A[a->b] = Gaussian OT map Sigma_a[a,b] -> Sigma_b[a,b];  A[b->a] = A[a->b]^-1
# Shifted feature (training; c = the true class, a = the image's group, b = each other group):
#   shared: h + t;  pooled_mean: h + d_c;  pooled_full: mu_ca + d_c + A (h - mu_ca);
#   random_shift (control): h + |t| r, r a random unit vector per pair (r[b,a] = -r[a,b]), drawn once per run.
# Averaged predictor (evaluation only; needs the group): the mean over b of cos(norm(h + s[a->b]), W),
# with s = t (shared), |t| r (random_shift), or d_c for each candidate class c (pooled_mean and
# pooled_full: means only, no covariance map at test time). b = a gives the plain score.


def gaussian_ot_map(Sa, Sb):
    """W2-optimal linear map between N(0, Sa) and N(0, Sb) (batched, symmetric)."""
    ha, iha = _sym_pow(Sa, 0.5), _sym_pow(Sa, -0.5)
    A = iha @ _sym_pow(ha @ Sb @ ha, 0.5) @ iha
    return (A + A.transpose(-1, -2)) / 2


def shift_stats(h, y, g, num_classes, num_groups, cov, shift_kappa=None, eps=None):
    """Statistics of the shared / pooled maps, in float64. Rows with g < 0 are not used. pooled
    options: every (class, group) cell must have an image (2 for pooled_full). shared / random_shift:
    a cell may be empty (e.g. Fitzpatrick17k-C 114 classes: 2 classes have no dark train image);
    its weight w is 0, so its class is left out of t for the pairs with that group (its mu is 0, not used).
    -> dict n (C, G), mu (C, G, d), w (C, G, G), t (G, G, d); d (C, G, G, d) for the pooled options;
    A (G, G, d, d) for pooled_full. Index [.., a, b] = from group a to group b."""
    keep = g >= 0
    h, y, g = h[keep].double(), y[keep].long(), g[keep].long()
    C, G, dim = num_classes, num_groups, h.size(1)
    n = torch.zeros(C, G, dtype=torch.float64, device=h.device)
    n.index_put_((y, g), torch.ones_like(y, dtype=torch.float64), accumulate=True)
    need = {"pooled_full": 2, "pooled_mean": 1}.get(cov, 0)
    if (n < need).any():
        bad = [tuple(v) for v in torch.nonzero(n < need).tolist()]
        raise ValueError(f"OT-CFA {cov}: (class, group) cells {bad} have fewer than {need} train images")
    sums = torch.zeros(C, G, dim, dtype=torch.float64, device=h.device)
    sums.index_put_((y, g), h, accumulate=True)
    mu = sums / n.clamp(min=1)[..., None]                                      # empty cell: 0 (weight 0)
    w = n[:, :, None] * n[:, None, :] / (n[:, :, None] + n[:, None, :]).clamp(min=1)   # (C, a, b); 0 if a cell is empty
    off = ~torch.eye(G, dtype=torch.bool, device=h.device)
    if (w.sum(0)[off] == 0).any():
        raise ValueError(f"OT-CFA {cov}: a pair of groups has no class with images in both groups")
    diff = mu[:, None, :, :] - mu[:, :, None, :]                               # [c, a, b] = mu_cb - mu_ca
    if G == 2:
        t = (w[..., None] * diff).sum(0) / w.sum(0)[..., None]
    else:
        beta = additive_fit(mu, n)[1]
        t = beta[None, :, :] - beta[:, None, :]
    out = {"n": n, "mu": mu, "w": w, "t": t}
    if cov in ("pooled_mean", "pooled_full"):
        s = 2 * w / (2 * w + shift_kappa) if shift_kappa > 0 else torch.ones_like(w)
        d = s[..., None] * diff + (1 - s[..., None]) * t[None]
        idx = torch.arange(G, device=h.device)
        d[:, idx, idx] = 0
        out["d"] = d
    if cov == "pooled_full":
        r = h - mu[y, g]
        cell_cov = torch.zeros(C, G, dim, dim, dtype=torch.float64, device=h.device)
        for c, k in torch.nonzero(n).tolist():
            rk = r[(y == c) & (g == k)]
            cell_cov[c, k] = rk.T @ rk / len(rk)
        wsum = w.sum(0)[..., None, None]
        eye = eps * torch.eye(dim, dtype=torch.float64, device=h.device)
        S_src = torch.einsum("cab,cajk->abjk", w, cell_cov) / wsum + eye
        S_tgt = torch.einsum("cab,cbjk->abjk", w, cell_cov) / wsum + eye
        out["A"] = gaussian_ot_map(S_src, S_tgt)
    return out


def random_directions(num_groups, dim, generator):
    """Random unit vector r[a, b] for each ordered pair, r[b, a] = -r[a, b], r[a, a] = 0."""
    r = torch.randn(num_groups, num_groups, dim, generator=generator, dtype=torch.float64)
    r = torch.triu(torch.ones(num_groups, num_groups, dtype=torch.float64), 1)[..., None] * r
    r = r - r.transpose(0, 1)
    return F.normalize(r, dim=-1)


def shift_transport(h, y, ga, gb, st, cov):
    """Training shifted feature of each row (class y, from group ga to gb). st: shift_stats (+ r)."""
    if cov == "shared":
        return h + st["t"][ga, gb]
    if cov == "random_shift":
        return h + st["t"][ga, gb].norm(dim=1, keepdim=True) * st["r"][ga, gb]
    if cov == "pooled_mean":
        return h + st["d"][y, ga, gb]
    m = st["mu"][y, ga]
    return m + st["d"][y, ga, gb] + torch.einsum("rij,rj->ri", st["A"][ga, gb], h - m)


def averaged_cosine(h, g, W, st, cov, num_groups):
    """Averaged score (cosines) of each row: mean over the groups b of cos(norm(h + s[g->b]), W).
    W: (d, C) column-normalized kernel. Rows with g < 0 get the plain cosine."""
    plain = F.normalize(h, dim=1) @ W
    known = torch.nonzero(g >= 0).squeeze(1)
    if known.numel() == 0:
        return plain
    hk, a = h[known], g[known]
    total = torch.zeros_like(plain[known])
    for b in range(num_groups):
        bb = torch.full_like(a, b)
        if cov in ("pooled_mean", "pooled_full"):
            s = st["d"][:, a, bb].transpose(0, 1)                               # (R, C, d): one shift per class
            hs = F.normalize(hk[:, None, :] + s, dim=2)
            total += torch.einsum("rcd,dc->rc", hs, W)
        else:
            s = st["t"][a, bb]
            if cov == "random_shift":
                s = s.norm(dim=1, keepdim=True) * st["r"][a, bb]
            total += F.normalize(hk + s, dim=1) @ W
    out = plain.clone()
    out[known] = total / num_groups
    return out


# ---- StyleMix: within-class style mixing between the groups of otcfa.attrs (training only) ----
# Option of OT-CFA shared / pooled (config section stylemix; absent = off). At each layer in
# stylemix.layers (resnet18 backbone.layer1..layer4), for a selected train image i:
#   mu_i, sd_i = per-channel spatial mean and std of the layer output (gradients blocked)
#   r          = a train image of the same class and the same data source, from the other group
#                (stylemix.partner: cross) or the same group (same: control); never the same lesion
#   lam ~ Beta(alpha, alpha);  mu_mix = lam mu_i + (1 - lam) mu_r;  sd_mix = lam sd_i + (1 - lam) sd_r
#   out_i' = sd_mix (out_i - mu_i) / sd_i + mu_mix
# mu_r, sd_r come from the bank: [mean, log std] of every train image, collected in the end-of-epoch
# statistics pass of OT-CFA (eval mode, eval transform). Selection: Bernoulli(p), and only if the image
# has a known source and a partner pool. The same r and lam are used at every mixing layer of a forward.
# Source = the lesion_id text before the first "_" (e.g. HAM, BCN); no lesion_id -> unknown source:
# never mixed and never a partner. A dataset with no lesion_id (Fitzpatrick17k-C) gives a "source"
# column (the source website); each image is then its own lesion (no partner is the image itself). The mixer has its own numpy RNG (never the torch RNG). Not used at
# test time (eval mode or no draws: no change), and nothing is saved in the checkpoint.
# Reference: MixStyle (Zhou et al., ICLR 2021) mixes mu and sigma the same way; its p is per batch,
# here per image.

STYLE_EPS = 1e-5
STYLE_LAYERS = ("layer1", "layer2", "layer3", "layer4")


def layer_stats(out):
    """Per-channel [mean, log std] of a (B, C, H, W) layer output -> (B, 2C)."""
    return torch.cat([out.mean((2, 3)), 0.5 * torch.log(out.var((2, 3)) + STYLE_EPS)], 1)


def data_sources(lesion_ids):
    """Source of each row: the lesion_id text before the first "_"; "" for a missing lesion_id."""
    lid = pd.Series(list(lesion_ids), dtype="string").str.strip()
    return lid.str.split("_", n=1).str[0].fillna("").tolist()


def style_sources(train_df):
    """(source of each row, lesion key of each row) for StyleMix. With lesion_id (ISIC 2019): source =
    data_sources(lesion_id), lesion = lesion_id. Else (Fitzpatrick17k-C): the "source" column, and the
    image id as the lesion. "" = unknown source."""
    if "lesion_id" in train_df.columns:
        return data_sources(train_df["lesion_id"]), train_df["lesion_id"].astype("string").fillna("")
    if "source" in train_df.columns:
        return train_df["source"].astype("string").fillna("").str.strip().tolist(), train_df["image"].astype(str)
    raise ValueError("stylemix needs a 'lesion_id' or a 'source' column in the train split")


class StyleMixer:
    """Bank, partner draws and forward hooks of StyleMix (section above).
    train_df: the train split (image, class_id, lesion_id or source), in the row order of the train_eval loader."""

    def __init__(self, layers, train_df, p=0.5, alpha=0.1, partner="cross", seed=0):
        self.layers, self.p, self.alpha, self.partner = tuple(layers), p, alpha, partner
        self.rng = np.random.default_rng(seed)
        if "image" not in train_df.columns:
            raise ValueError("stylemix needs the column 'image' in the train split")
        self.row = {str(im): i for i, im in enumerate(train_df["image"])}
        src, lesion = style_sources(train_df)
        names = sorted({s for s in src if s})
        self.source_names = names
        self.source = np.array([names.index(s) if s else -1 for s in src])
        self.lesion = pd.factorize(lesion)[0]
        self.y = train_df["class_id"].to_numpy()
        self.bank = self.pools = self.draws = None
        self.gap_info = None                       # bank diagnostics (build_bank)
        self._gap = {L: [0.0, 0] for L in self.layers}

    @property
    def ready(self):
        return self.bank is not None

    def build_bank(self, stats, y, g):
        """stats: {layer: (N, 2C)}; y, g: (N,) class and group of the train rows (train_df order)."""
        y, g = np.asarray(y), np.asarray(g)
        if len(y) != len(self.source) or not (y == self.y).all():
            raise RuntimeError("stylemix: the statistics pass is not in the train_df row order")
        self.bank = {L: s.float() for L, s in stats.items()}
        self.g = g
        keys = {}
        for i, k in enumerate(zip(y.tolist(), g.tolist(), self.source.tolist())):
            if k[1] >= 0 and k[2] >= 0:
                keys.setdefault(k, []).append(i)
        self.pools = {k: np.asarray(v) for k, v in keys.items()}
        self.gap_info = {L: self._bank_spread(self.bank[L], y, g) for L in self.layers}

    def _bank_spread(self, s, y, g):
        """Mean over channels of: the std of mu over the images (spread), and the harmonic-weighted
        mean over (class, source) cells of |mu_group0 - mu_group1| (group difference)."""
        mu = s[:, : s.shape[1] // 2].double()
        num, den = torch.zeros(mu.shape[1], dtype=torch.float64), 0.0
        for c in np.unique(y):
            for src in np.unique(self.source[self.source >= 0]):
                cell = (y == c) & (self.source == src)
                a, b = cell & (g == 0), cell & (g == 1)
                na, nb = int(a.sum()), int(b.sum())
                if na and nb:
                    w = na * nb / (na + nb)
                    num += w * (mu[torch.as_tensor(a)].mean(0) - mu[torch.as_tensor(b)].mean(0)).abs()
                    den += w
        return {"spread": round(mu.std(0).mean().item(), 5),
                "group_diff": round((num / den).mean().item(), 5) if den else None}

    def candidates(self, i, y, g):
        """Bank rows that can be the partner of train row i (class y, group g); None if no pool."""
        if g < 0 or self.source[i] < 0:
            return None
        pool = self.pools.get((int(y), int(1 - g if self.partner == "cross" else g), int(self.source[i])))
        if pool is None:
            return None
        pool = pool[self.lesion[pool] != self.lesion[i]]          # never the same lesion (or image)
        return pool if len(pool) else None

    def draw(self, image_ids, y, g):
        """Choose who is mixed in this batch, with which bank row, and lam."""
        y, g = (np.asarray(v.cpu() if torch.is_tensor(v) else v) for v in (y, g))
        rows = np.array([self.row[str(im)] for im in image_ids])
        B = len(y)
        idx = np.full(B, -1)
        for k in range(B):
            pool = self.candidates(rows[k], y[k], g[k])
            if pool is not None:
                idx[k] = pool[self.rng.integers(len(pool))]
        use = (self.rng.random(B) < self.p) & (idx >= 0)
        lam = np.where(use, self.rng.beta(self.alpha, self.alpha, B), 1.0)
        self.draws = (torch.as_tensor(use), torch.as_tensor(np.maximum(idx, 0)),
                      torch.as_tensor(lam, dtype=torch.float32), torch.as_tensor(rows))
        return use, idx >= 0

    def clear(self):
        self.draws = None

    def pop_gap(self):
        """Mean over channels and images of |mu_bank - mu_batch| (own image, unmixed, train mode) per
        layer since the last call."""
        out = {L: (round(s / n, 5) if n else None) for L, (s, n) in self._gap.items()}
        self._gap = {L: [0.0, 0] for L in self.layers}
        return out

    def hook(self, layer):
        def fn(module, inp, out):
            if not module.training or self.draws is None:
                return None
            use, idx, lam, rows = (d.to(out.device) for d in self.draws)
            mu = out.mean((2, 3), keepdim=True).detach()
            bank = self.bank[layer].to(out.device)
            nch = bank.shape[1] // 2
            gap = (mu[:, :, 0, 0].float() - bank[rows, :nch]).abs().mean()
            self._gap[layer][0] += gap.item() * len(rows); self._gap[layer][1] += len(rows)
            if not bool(use.any()):
                return None
            sd = (out.var((2, 3), keepdim=True) + STYLE_EPS).sqrt().detach()
            ref = bank[idx]
            mu_r, sd_r = ref[:, :nch, None, None].to(out.dtype), ref[:, nch:, None, None].exp().to(out.dtype)
            l = lam[:, None, None, None].to(out.dtype)
            mixed = (l * sd + (1 - l) * sd_r) * (out - mu) / sd + (l * mu + (1 - l) * mu_r)
            return torch.where(use[:, None, None, None], mixed, out)
        return fn


def backbone_layer(net, name):
    """net.backbone.<name> (resnet18 stage)."""
    m = getattr(net.backbone, name, None)
    if m is None:
        raise ValueError(f"stylemix: the model has no backbone.{name} (stylemix needs resnet18)")
    return m


class OTCFA(ArcFace):
    """ArcFace + loss.name, plus lam * the same loss on counterfactual features: the
    pre-norm feature h of each image of class y and group a, moved to every other group b of
    otcfa.attrs (joint groups for several attributes).
    cov mean / diag / full: the Gaussian OT map T_{y,a->b} of each (class, group) cell. The maps come
    from the train split (eval transform), at the start of each epoch from epoch otcfa.warmup on,
    with the current model. Only cells with >= otcfa.min_cell train images are sources or targets.
    otcfa.null_map: the groups are shuffled inside each class before the statistics (null-map control).
    No group at test time: predict is ArcFace's.
    cov shared / pooled_mean / pooled_full / random_shift: one shift shared by the classes, or per-class
    shifts shrunk toward it (+ one OT map between pooled covariances), fit at the END of each epoch
    from epoch warmup - 1 on (see the section above). predict is ArcFace's (no group); predict_avg is
    the averaged predictor (needs the group), from epoch warmup on. The statistics are saved in every
    checkpoint (ckpt_extra), and test.py loads them (load_ckpt).
    Optional section stylemix (shared / pooled options): StyleMix (section above), training only; its
    bank is filled in end_epoch, its hooks are registered in prepare (train.py only)."""

    needs_train_eval = True

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        o = cfg["otcfa"]
        demos = demos_for_dataset(cfg["data"]["dataset"])
        self.cols = [demos[a] for a in o["attrs"]]
        self.sizes = [len(DEMO_PRESETS[a]) for a in o["attrs"]]
        self.G = math.prod(self.sizes)
        self.mu = self.A = self.cell_ok = None        # set by start_epoch (per-cell maps)
        self._cf = None                               # (logits, labels) of the last train batch
        self.shift = o["cov"] in C.OTCFA_SHIFT_COV
        self.has_avg = self.shift
        self.st, self.st_epoch, self.epoch = None, None, 0   # shared / pooled statistics (end_epoch)
        self._t_prev, self._r = None, None
        self._flip = None                             # train flip rate of the last batch
        self.mixer, self._mix = None, None            # StyleMix (stylemix section; training only)
        sm = cfg.get("stylemix")
        if sm and train_df is not None:               # test.py gives no train_df: no mixer at test time
            self.mixer = StyleMixer(sm["layers"], train_df, p=sm["p"], alpha=sm["alpha"],
                                    partner=sm["partner"], seed=[cfg["seed"], 1])
            self._reset_mix_counts()

    def describe(self):
        o = self.cfg["otcfa"]
        if self.shift:
            return (f" | OT-CFA on {'x'.join(o['attrs'])} ({self.G} groups), lam {o['lam']}, cov {o['cov']}"
                    + (f", shift_kappa {o['shift_kappa']}" if "shift_kappa" in o else "")
                    + (f", eps {o['eps']}" if "eps" in o else "")
                    + f", from epoch {o['warmup']} (statistics at the end of each epoch from {o['warmup'] - 1});"
                    " averaged predictor logged as <split>_avg" + self._describe_mix())
        return (f" | OT-CFA on {'x'.join(o['attrs'])} ({self.G} groups), lam {o['lam']}, kappa {o['kappa']}, "
                f"cov {o['cov']}, min_cell {o['min_cell']}, from epoch {o['warmup']}"
                + (", NULL map (groups shuffled in each class)" if o["null_map"] else ""))

    def _describe_mix(self):
        sm = self.cfg.get("stylemix")
        if not sm:
            return ""
        return (f" | StyleMix at {'+'.join(sm['layers'])}, partner {sm['partner']} (same class and source), "
                f"p {sm['p']}, alpha {sm['alpha']}, from epoch {self.cfg['otcfa']['warmup']}")

    def _reset_mix_counts(self):
        K = self.cfg["data"]["num_classes"]
        self._counts = {k: np.zeros(K, dtype=np.int64) for k in ("seen", "partner", "mixed")}
        self._flips = {k: [0.0, 0] for k in ("mixed", "unmixed")}

    def prepare(self, net, loaders, out):
        """StyleMix: register the mixing hooks (they act only in train mode with draws set)."""
        if self.mixer is not None:
            for L in self.mixer.layers:
                backbone_layer(net, L).register_forward_hook(self.mixer.hook(L))
            n = len(self.mixer.source)
            unknown = int((self.mixer.source < 0).sum())
            df = loaders["train_df"]
            src, cnt = np.unique(style_sources(df)[0], return_counts=True)
            print(f"StyleMix: train sources {dict(zip(src.tolist(), cnt.tolist()))}"
                  f" ('' = unknown source: never mixed, never a partner; {unknown} of {n} = {unknown / n:.1%})")
            if unknown:
                cells = df[self.mixer.source < 0].groupby(["class_id", self.cols[0]]).size()
                top = cells.idxmax(), int(cells.max())
                if unknown / n > 0.10 or top[1] / unknown > 0.5:
                    print(f"WARNING StyleMix: {unknown / n:.1%} of train has no source; the largest (class, "
                          f"{self.cols[0]}) cell {top[0]} holds {top[1] / unknown:.0%} of them. These images "
                          "get no style mixing.")

    def _mix_active(self):
        return self.mixer is not None and self.mixer.ready and self.epoch >= self.cfg["otcfa"]["warmup"]

    def _write_mix_log(self, out, epoch):
        """One JSON line per epoch: shares of the train images with a partner and mixed (per class),
        flip rates of the mixed and unmixed rows, and the bank / batch statistics gap."""
        c, f = self._counts, self._flips
        seen = np.maximum(c["seen"], 1)
        info = {"epoch": epoch, "active": bool(c["seen"].sum()),
                "mixed_share": round(float(c["mixed"].sum() / max(c["seen"].sum(), 1)), 4),
                "mixed_share_per_class": np.round(c["mixed"] / seen, 4).tolist(),
                "no_partner_share_per_class": np.round(1 - c["partner"] / seen, 4).tolist(),
                "flip_mixed": round(f["mixed"][0] / f["mixed"][1], 4) if f["mixed"][1] else None,
                "flip_unmixed": round(f["unmixed"][0] / f["unmixed"][1], 4) if f["unmixed"][1] else None,
                "gap_bank_batch": self.mixer.pop_gap(),
                "bank": self.mixer.gap_info}          # bank used in this epoch: spread, group_diff per layer
        self._reset_mix_counts()
        if out is not None:
            with open(os.path.join(out, f"stylemix_seed{self.cfg['seed']}.txt"), "a") as fh:
                fh.write(json.dumps(info) + "\n")
        return info

    def start_epoch(self, net, loaders, out, epoch):
        self.epoch = epoch
        o = self.cfg["otcfa"]
        if self.shift or o["lam"] == 0 or epoch < o["warmup"]:
            return False
        dev = torch.device(self.device)
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):   # same RNG stream as ArcFace
            h, y, g = pre_norm_features(net, loaders["train_eval"], self.cols, self.sizes, dev)
        if o["null_map"]:                                 # own generator: the global RNG stream is not used
            g = permute_groups(y, g, torch.Generator().manual_seed(self.cfg["seed"] * 1000 + epoch))
        st = cell_stats(h, y, g, self.cfg["data"]["num_classes"], self.G, o["kappa"], o["eps"])
        A = gaussian_ot_maps(st["Sigma"], o["cov"])
        self.mu, self.A = st["mu"].float(), None if A is None else A.float()
        n = st["n"]
        self.cell_ok = (n >= o["min_cell"]) & (st["group_n"] > 0)[None]
        print(f"OT-CFA (epoch {epoch}): {int(n.sum())} images, cells n min {int(n.min())} / median "
              f"{int(n.median())}, {int((~self.cell_ok).sum())} cells below min_cell, |beta_g| "
              + " ".join(f"{v:.3f}" for v in st["beta"].norm(dim=1).tolist()))
        torch.save({k: v.float().cpu() for k, v in st.items()} | {"epoch": epoch, "attrs": o["attrs"]},
                   os.path.join(out, f"otcfa_stats_seed{self.cfg['seed']}.pt"))
        return False

    def end_epoch(self, net, loaders, out, epoch):
        """Shared / pooled options: fit the statistics with the weights after this epoch's training."""
        o = self.cfg["otcfa"]
        if not self.shift or epoch < o["warmup"] - 1:
            return
        if self.mixer is not None and epoch >= o["warmup"]:
            info = self._write_mix_log(out, epoch)
            print(f"StyleMix (epoch {epoch}): mixed share {info['mixed_share']}, flip mixed / unmixed "
                  f"{info['flip_mixed']} / {info['flip_unmixed']}, |mu_bank - mu_batch| {info['gap_bank_batch']}, "
                  f"bank {info['bank']}")
        dev = torch.device(self.device)
        sinks, handles = {}, []
        if self.mixer is not None:                        # StyleMix bank: layer statistics in the same pass
            for L in self.mixer.layers:
                sinks[L] = []
                handles.append(backbone_layer(net, L).register_forward_hook(
                    lambda m, i, o_, s=sinks[L]: s.append(layer_stats(o_).float().cpu())))
        try:
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):   # same RNG stream as ArcFace
                h, y, g = pre_norm_features(net, loaders["train_eval"], self.cols, self.sizes, dev)
        finally:
            for hd in handles:
                hd.remove()
        if self.mixer is not None:
            self.mixer.build_bank({L: torch.cat(v) for L, v in sinks.items()}, y.cpu().numpy(), g.cpu().numpy())
        st = shift_stats(h, y, g, self.cfg["data"]["num_classes"], self.G, o["cov"],
                         o.get("shift_kappa"), o.get("eps"))
        if o["cov"] == "random_shift":
            if self._r is None:                           # once per run, own generator
                self._r = random_directions(self.G, h.size(1),
                                            torch.Generator().manual_seed(self.cfg["seed"] * 1000 + 11))
            st["r"] = self._r.to(st["t"])
        empty = torch.nonzero(st["n"] == 0).tolist()
        if empty:
            print(f"OT-CFA {o['cov']} (epoch {epoch}): {len(empty)} empty (class, group) cells {empty[:10]}: "
                  "those classes are left out of t for that group")
        keep = g >= 0
        spread = (h[keep].double() - st["mu"][y[keep], g[keep]]).pow(2).sum(1).mean().sqrt()
        pairs = [(a, b) for a in range(self.G) for b in range(a + 1, self.G)]
        t = st["t"]
        cos_prev = ([F.cosine_similarity(t[a, b], self._t_prev[a, b], dim=0).item() for a, b in pairs]
                    if self._t_prev is not None else None)
        wsum = sum(st["w"][:, a, b] for a, b in pairs)
        info = {"epoch": epoch, "w_share": [round(v, 4) for v in (wsum / wsum.sum()).tolist()],
                "t_norm": [round(t[a, b].norm().item(), 4) for a, b in pairs],
                "t_rel": [round((t[a, b].norm() / spread).item(), 4) for a, b in pairs],
                "cos_prev": None if cos_prev is None else [round(v, 4) for v in cos_prev]}
        self._t_prev = t.clone()
        self.st = {k: v.float() for k, v in st.items()}
        self.st_epoch = epoch
        print(f"OT-CFA {o['cov']} (end of epoch {epoch}): |t| {info['t_norm']}, |t| / spread {info['t_rel']}, "
              f"cos with last epoch {info['cos_prev']}, class weight shares {info['w_share']}")
        if out is not None:
            with open(os.path.join(out, f"otcfa_shift_seed{self.cfg['seed']}.txt"), "a") as f:
                f.write(json.dumps(info) + "\n")

    def avg_ready(self):
        """The averaged predictor is used from epoch warmup on (statistics of the same weights)."""
        return self.shift and self.st is not None and self.epoch >= self.cfg["otcfa"]["warmup"]

    def ckpt_extra(self):
        if not self.shift:
            return {}
        return {"otcfa_stats": None if self.st is None else {k: v.cpu() for k, v in self.st.items()},
                "otcfa_stats_epoch": self.st_epoch}

    def load_ckpt(self, ck):
        if not self.shift:
            return
        if "otcfa_stats" not in ck:
            raise ValueError(f"OT-CFA {self.cfg['otcfa']['cov']}: the checkpoint has no saved statistics "
                             "(otcfa_stats); it was not made by this version of train.py")
        self.st = None if ck["otcfa_stats"] is None else {k: v.to(self.device) for k, v in ck["otcfa_stats"].items()}
        self.st_epoch, self.epoch = ck["otcfa_stats_epoch"], ck["epoch"]

    def train_logits(self, net, batch):
        y = batch["class_id"].to(self.device)
        self._mix = None
        if self._mix_active():                            # StyleMix: the hooks mix inside this forward
            use, has = self.mixer.draw(batch["image_id"], batch["class_id"],
                                       group_ids(batch, self.cols, self.sizes))
            yc = batch["class_id"].numpy()
            for k, v in (("seen", np.ones_like(use)), ("partner", has), ("mixed", use)):
                np.add.at(self._counts[k], yc, v.astype(np.int64))
            self._mix = torch.as_tensor(use)
        try:
            with PreNorm(net) as store:
                logits = net(batch["image"].to(self.device), y)
        finally:
            if self.mixer is not None:
                self.mixer.clear()
        self._cf = None
        g = None
        if self.mu is not None:
            g = group_ids(batch, self.cols, self.sizes).to(self.device)
            self._cf = cf_logits(net, store["h"], y, g, self.mu, self.A, self.G, self.cell_ok)
        if self.shift and self.st is not None and self.epoch >= self.cfg["otcfa"]["warmup"]:
            g = group_ids(batch, self.cols, self.sizes).to(self.device)
            h = store["h"]
            rows, ga, gb = cf_pairs(y, g, self.G)
            if rows.numel() > 0:
                st = {k: v.to(h.dtype) for k, v in self.st.items()}
                hc = shift_transport(h[rows], y[rows], ga, gb, st, self.cfg["otcfa"]["cov"])
                self._cf = (net.arcface(F.normalize(hc, p=2, dim=1), y[rows]), y[rows])
                with torch.no_grad():                     # share of shifted rows whose predicted class changes
                    cos = net.arcface.cosine
                    p_real = cos(F.normalize(h[rows], dim=1)).argmax(1)
                    p_cf = cos(F.normalize(hc, dim=1)).argmax(1)
                    flips = (p_real != p_cf).float()
                    self._flip = flips.mean()
                    if self._mix is not None:             # StyleMix: flip rates of mixed / unmixed rows
                        m = self._mix.to(flips.device)[rows]
                        for k, sel in (("mixed", m), ("unmixed", ~m)):
                            self._flips[k][0] += flips[sel].sum().item(); self._flips[k][1] += int(sel.sum())
        return logits

    def loss(self, logits, batch):
        real = self.criterion(logits, batch["class_id"].to(self.device))
        if self._cf is None:
            extra = {"real": real.detach(), "cf": torch.zeros((), device=real.device)}
            if self.shift:
                extra["flip"] = torch.zeros((), device=real.device)
            if self.mixer is not None:
                extra["mix"] = self._mix_share(real)
            return real, extra
        cf = self.criterion(*self._cf)
        extra = {"real": real.detach(), "cf": cf.detach()}
        if self.shift:
            extra["flip"] = self._flip
        if self.mixer is not None:
            extra["mix"] = self._mix_share(real)
        return real + self.cfg["otcfa"]["lam"] * cf, extra

    def _mix_share(self, like):
        return torch.zeros((), device=like.device) if self._mix is None else self._mix.float().mean().to(like.device)

    def predict_avg(self, net, batch):
        """Averaged predictor: s * the mean over the groups of the shifted cosines (section above).
        Needs the statistics (end_epoch or load_ckpt) and the group of each row."""
        if self.st is None:
            raise RuntimeError("OT-CFA predict_avg: no statistics yet")
        with PreNorm(net) as store:
            net(batch["image"].to(self.device))
        h = store["h"]
        g = group_ids(batch, self.cols, self.sizes).to(self.device)
        W = F.normalize(net.arcface.kernel, p=2, dim=0)
        st = {k: v.to(h.dtype) for k, v in self.st.items()}
        cos = averaged_cosine(h, g, W, st, self.cfg["otcfa"]["cov"], self.G)
        return cos.clamp(-1 + net.arcface.eps, 1 - net.arcface.eps) * net.arcface.s


# ---------------- ACT: adversarial cell transport ----------------
# Worst-case shift of each (class, group) cell, shared by all its rows in the batch, on h (the
# ArcHead output before the L2 norm). One normalized gradient step through the head only:
#     delta_k = rho * spread_k * grad_k / |grad_k|
#     adv:        grad_k = d/d(shift) of the cell's mean margin CE
#     competitor: grad_k = d/d(shift) of the cell's mean softplus(l_j - l_y), j a random other class (control)
#     random:     a Gaussian direction (control)
# spread_k: sqrt of the total variance of the cell's h, pooled over the train batches of the previous
# epoch (deviations from each batch's own cell mean, n_b - 1 degrees of freedom), so it is unbiased
# for small cells and the drift of the model between batches does not enter it.
# Robust loss: the same criterion (margin logits, CB weights) on normalize(h + delta_cell).
# weights: none -> plain mean over the rows; dro -> inside each class, the groups are weighted by
# q; the total weight of each class stays its share of the rows. q is updated once per epoch from
# the mean plain-CE robust loss of each cell over the epoch: q_k *= exp(eta * loss_k), then
# normalized inside each class (so every cell is updated, whether or not it is in a given batch).
# The first ACT epoch has q = 1/G (no losses yet); with warmup 0 the first epoch has no spread, so
# no robust loss. Inspired by Wasserstein DRO restricted to translations of a cell (Sinha et al.
# 2018) and by GroupDRO (Sagawa et al. 2020); one step, so no robustness certificate is claimed.

ACT_DIRECTION_MODES = ("adv", "competitor", "random")


def cell_index(y, g, num_groups):
    """Cell id y * G + g of each row with a known group (g >= 0), else -1."""
    return torch.where(g >= 0, y * num_groups + g, torch.full_like(y, -1))


def cell_directions(net, h, y, pos, num_cells, mode, generator=None, num_classes=None):
    """Unit direction (num_cells, d) of one shift per cell. pos: cell position of each row.
    h is detached, so no gradient reaches the model. competitor needs num_classes and generator."""
    d = h.shape[1]
    if mode == "random":
        return F.normalize(torch.randn(num_cells, d, generator=generator).to(h.device), dim=1)
    delta = torch.zeros(num_cells, d, device=h.device, dtype=h.dtype, requires_grad=True)
    logits = net.arcface(F.normalize(h.detach() + delta[pos], p=2, dim=1), y).float()
    if mode == "adv":
        per = F.cross_entropy(logits, y, reduction="none")
    else:                                                         # competitor: one random other class per cell
        cell_y = torch.zeros(num_cells, dtype=torch.long, device=h.device).index_put_((pos,), y)
        off = torch.randint(1, num_classes, (num_cells,), generator=generator).to(h.device)
        j = ((cell_y + off) % num_classes)[pos]
        per = F.softplus(logits.gather(1, j[:, None])[:, 0] - logits.gather(1, y[:, None])[:, 0])
    count = torch.bincount(pos, minlength=num_cells).to(per.dtype)
    (grad,) = torch.autograd.grad((per / count[pos]).sum(), delta)
    return F.normalize(grad, dim=1)


def per_sample_loss(criterion, logits, y):
    """The criterion per row (CB: class weight * CE; ce: CE); its mean is criterion(logits, y)."""
    ce = F.cross_entropy(logits, y, reduction="none")
    w = getattr(criterion, "class_weights", None)
    return ce if w is None else w[y] * ce


def dro_reduce(per, pos, cells, q, num_groups):
    """Robust loss with group weights q inside each class.
    per: loss of each row; pos: cell position of each row in `cells` (sorted cell ids); q: (C*G,) weights.
    Each class keeps its share of the rows; inside it, cell k gets q_k / (sum of q over the class's cells
    in the batch). With q proportional to the cell counts this is per.mean()."""
    K = len(cells)
    n_k = torch.bincount(pos, minlength=K).to(per.dtype)
    l_k = torch.zeros(K, dtype=per.dtype, device=per.device).index_add_(0, pos, per) / n_k
    cls_id = torch.unique(cells // num_groups, return_inverse=True)[1]
    q_k = q[cells].to(per.dtype)
    qhat = q_k / torch.zeros_like(q_k).index_add_(0, cls_id, q_k)[cls_id]
    n_c = torch.zeros_like(n_k).index_add_(0, cls_id, n_k)[cls_id]
    return (n_c * qhat * l_k).sum() / n_k.sum()


class ACT(ArcFace):
    """ArcFace + loss.name, plus act.lam * the same loss on whole (class, group) cells of the batch
    moved by one shift each (act.direction: adv = worst case; competitor, random = controls), of size
    act.rho * spread of the cell. Groups = joint value of act.attrs. act.weights: dro (groups weighted
    inside each class toward the higher robust loss, step act.eta per epoch; eta 0 = equal group
    weights) or none. From epoch act.warmup on. act.lam 0 or act.rho 0 -> exactly ArcFace + CB.
    No group at test time: predict is ArcFace's. Writes act_state_seed<seed>.txt (q and spread per epoch)."""

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        a = cfg["act"]
        demos = demos_for_dataset(cfg["data"]["dataset"])
        self.cols = [demos[x] for x in a["attrs"]]
        self.sizes = [len(DEMO_PRESETS[x]) for x in a["attrs"]]
        self.G, self.C = math.prod(self.sizes), cfg["data"]["num_classes"]
        n_cells = self.C * self.G
        self.spread = torch.zeros(n_cells, device=device)
        self.seen = torch.zeros(n_cells, dtype=torch.bool, device=device)
        self.q = torch.full((n_cells,), 1.0 / self.G, device=device)       # group weights inside each class
        self._ss = torch.zeros(n_cells, dtype=torch.float64, device=device)  # pooled within-batch sum of squares
        self._dof = torch.zeros(n_cells, dtype=torch.float64, device=device)
        self._loss_sum = torch.zeros(n_cells, dtype=torch.float64, device=device)
        self._loss_n = torch.zeros(n_cells, dtype=torch.float64, device=device)
        self.gen = torch.Generator().manual_seed(cfg["seed"] * 1000 + 7)    # controls: own RNG
        self.epoch, self._rob = 0, None

    def on(self):
        a = self.cfg["act"]
        return a["lam"] > 0 and a["rho"] > 0

    def active(self):
        return self.on() and self.epoch >= self.cfg["act"]["warmup"] and bool(self.seen.any())

    def describe(self):
        a = self.cfg["act"]
        return (f" | ACT on {'x'.join(a['attrs'])} ({self.G} groups), {a['direction']} shift, rho {a['rho']}, "
                f"lam {a['lam']}, weights {a['weights']} (eta {a['eta']} per epoch), from epoch {a['warmup']}")

    def start_epoch(self, net, loaders, out, epoch):
        self.epoch = epoch
        if not self.on():
            return False
        ok = self._dof > 0                                            # spread from the last epoch's batches
        self.spread[ok] = (self._ss[ok] / self._dof[ok]).sqrt().to(self.spread.dtype)
        self.seen |= ok
        a = self.cfg["act"]
        if a["weights"] == "dro" and a["eta"] > 0:
            m = self._loss_n > 0
            self.q[m] *= torch.exp(a["eta"] * self._loss_sum[m] / self._loss_n[m]).to(self.q.dtype)
            qv = self.q.view(self.C, self.G)
            qv /= qv.sum(1, keepdim=True)
        for t in (self._ss, self._dof, self._loss_sum, self._loss_n):
            t.zero_()
        if out is not None and epoch >= a["warmup"]:
            with open(os.path.join(out, f"act_state_seed{self.cfg['seed']}.txt"), "a") as f:
                f.write(json.dumps({"epoch": epoch, "q": [round(v, 5) for v in self.q.tolist()],
                                    "spread": [round(v, 4) for v in self.spread.tolist()]}) + "\n")
            q = self.q.view(self.C, self.G).cpu()
            print(f"ACT (epoch {epoch}): q per class " + " ".join("/".join(f"{v:.2f}" for v in r) for r in q.tolist()))
        return False

    @torch.no_grad()
    def _collect_spread(self, h, cid):
        h = h.detach().double()
        for k in torch.unique(cid[cid >= 0]).tolist():
            hk = h[cid == k]
            if len(hk) < 2:
                continue
            self._ss[k] += ((hk - hk.mean(0)) ** 2).sum()
            self._dof[k] += len(hk) - 1

    def train_logits(self, net, batch):
        y = batch["class_id"].to(self.device)
        self._rob = None
        if not self.on():
            return net(batch["image"].to(self.device), y)
        with PreNorm(net) as store:
            logits = net(batch["image"].to(self.device), y)
        h = store["h"]
        cid = cell_index(y, group_ids(batch, self.cols, self.sizes).to(self.device), self.G)
        self._collect_spread(h, cid)
        if not self.active():
            return logits
        rows = torch.nonzero((cid >= 0) & self.seen[cid.clamp(min=0)]).squeeze(1)
        if rows.numel() == 0:
            return logits
        cells, pos = torch.unique(cid[rows], return_inverse=True)
        a = self.cfg["act"]
        dirs = cell_directions(net, h[rows], y[rows], pos, len(cells), a["direction"], self.gen, self.C)
        shift = (a["rho"] * self.spread[cells])[:, None].to(h.dtype) * dirs.to(h.dtype)
        rob = net.arcface(F.normalize(h[rows] + shift[pos], p=2, dim=1), y[rows])
        self._rob = (rob, y[rows], pos, cells)
        return logits

    def loss(self, logits, batch):
        real = self.criterion(logits, batch["class_id"].to(self.device))
        if self._rob is None:
            return real, {"real": real.detach(), "robust": torch.zeros((), device=real.device)}
        rob, ry, pos, cells = self._rob
        per = per_sample_loss(self.criterion, rob, ry)
        if self.cfg["act"]["weights"] == "dro":
            robust = dro_reduce(per, pos, cells, self.q, self.G)
            with torch.no_grad():                                     # plain CE for the epoch-level q update
                ce = F.cross_entropy(rob.detach().float(), ry, reduction="none").double()
                self._loss_sum.index_add_(0, cells[pos], ce)
                self._loss_n.index_add_(0, cells[pos], torch.ones_like(ce))
        else:
            robust = per.mean()
        return real + self.cfg["act"]["lam"] * robust, {"real": real.detach(), "robust": robust.detach()}


# ---------------- CellMargin: per-(class, group) ArcFace margins (baseline for ACT) ----------------
# LDAM-style margins per cell (Cao et al. 2019; group-sensitive version: Kini et al. 2021):
#     m_k = cellmargin.m_max * (n_min / n_k) ** (1/4),  n_k = train images of cell k, n_min = smallest cell
# inside the angle: s * cos(theta + m_k) for the true class. Rows with an unknown group get arcface.m.

def cell_margins(n, m_max):
    """m_k = m_max * (n_min / n_k) ** (1/4), n_min = the smallest NON-EMPTY cell. An empty cell (no
    train image, so never used in training) gets m_max. An empty cell must not set n_min: with
    n_min = 1 every other margin would be close to 0."""
    n = torch.as_tensor(n, dtype=torch.float)
    if not (n > 0).any():
        raise ValueError("cellmargin: no train image has a known group")
    n_min = n[n > 0].min()
    return m_max * (n_min / torch.where(n > 0, n, n_min)) ** 0.25


class CellMargin(ArcFace):
    """ArcFace + loss.name with one additive angular margin per (class, group) cell of cellmargin.attrs,
    from the train counts. No group at test time: predict is ArcFace's (no margin)."""

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        c = cfg["cellmargin"]
        demos = demos_for_dataset(cfg["data"]["dataset"])
        self.cols = [demos[x] for x in c["attrs"]]
        self.sizes = [len(DEMO_PRESETS[x]) for x in c["attrs"]]
        self.G, self.C = math.prod(self.sizes), cfg["data"]["num_classes"]
        self.margins = None
        if train_df is not None:
            g = group_ids({col: torch.tensor(train_df[col].fillna(-1).to_numpy()).long() for col in self.cols},
                          self.cols, self.sizes)
            y = torch.tensor(train_df.class_id.to_numpy()).long()
            n = torch.zeros(self.C * self.G).index_add_(0, cell_index(y, g, self.G)[g >= 0], torch.ones(int((g >= 0).sum())))
            self.margins = cell_margins(n, c["m_max"]).to(device)
            empty = (n == 0).nonzero().squeeze(1).tolist()
            if empty:
                print(f"cell margins: cells {empty} (class * {self.G} + group) have no train image; "
                      "n_min is the smallest non-empty cell")
            print("cell margins (class x group): "
                  + " ".join("/".join(f"{v:.3f}" for v in r) for r in self.margins.view(self.C, self.G).tolist()))

    def describe(self):
        c = self.cfg["cellmargin"]
        return f" | cell margins on {'x'.join(c['attrs'])} ({self.G} groups), m_max {c['m_max']}"

    def train_logits(self, net, batch):
        y = batch["class_id"].to(self.device)
        cid = cell_index(y, group_ids(batch, self.cols, self.sizes).to(self.device), self.G)
        arc = net.arcface
        cos = arc.cosine(net.embed(batch["image"].to(self.device)))
        m = torch.where(cid >= 0, self.margins[cid.clamp(min=0)], torch.full_like(cos[:, 0], arc.m))
        margin = torch.zeros_like(cos).scatter_(1, y[:, None], m[:, None].to(cos.dtype))
        return (cos.acos() + margin).clamp(arc.eps, math.pi - arc.eps).cos() * arc.s

# ---------------- DAL ----------------
# Paper: Mohammad, Kasim, Guenther, "DAL: Dynamic Angular Loss for Imbalanced Medical Image
# Classification", BMVC 2026 (arXiv 2611.24597). Code: github.com/msalman95/DAL.
# DAL = BAAM (models.baam_margins: one margin per class from the class counts of the batch) + DWCE
# (loss.name: dwce). No group label. Model = ArcFaceModel; test time: s * cos(theta), no margin.

class DAL(ArcFace):
    """ArcFace with the BAAM margin of DAL in place of the fixed arcface.m. predict is ArcFace's."""

    def describe(self):
        d = self.cfg["dal"]
        return f" | BAAM margins in [{d['m_min']:g}, {d['m_max']:g}], s {d['s']:g}"

    def train_logits(self, net, batch):
        y = batch["class_id"].to(self.device)
        d, arc = self.cfg["dal"], net.arcface
        cos = arc.cosine(net.embed(batch["image"].to(self.device)))
        m = baam_margins(y, cos.shape[1], d["m_min"], d["m_max"])
        self._margin = m.mean()
        margin = torch.zeros_like(cos).scatter_(1, y[:, None], m[:, None].to(cos.dtype))
        return (cos.acos() + margin).clamp(arc.eps, math.pi - arc.eps).cos() * arc.s

    def loss(self, logits, batch):
        loss, extras = super().loss(logits, batch)
        return loss, {**extras, "margin": self._margin}


# ---------------- FairMoE ----------------
# Paper: Xu et al., "Incorporating Rather Than Eliminating: Achieving Fairness for Skin
# Disease Diagnosis Through Group-Specific Experts", MICCAI 2025 (arXiv 2506.17787).
# Official code: github.com/Gracellgg/FairMoE (train_moe.py). Model: scripts/models.py.

class FairMoE(Method):
    """MoE ResNet18 with one expert per group of fairmoe.attr. Loss: loss.name of the
    logits + fairmoe.mi_weight * the sum over the MoE layers of -I(group; expert)
    (official train_moe.py). The router takes the group label, in training and at test
    time (the authors: use the train router at test time); in eval mode the model
    changes nothing (alpha_k stays as saved). The test set needs the same attribute.
    fairmoe.router_input: image -> the routers see only the image; the group is used only in
    training (alpha_k, MI loss). In eval mode predict gives the model a group of zeros, so
    the prediction cannot depend on the label."""

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        self.col = demos_for_dataset(cfg["data"]["dataset"])[cfg["fairmoe"]["attr"]]
        self.use_group = cfg["fairmoe"]["router_input"] == "image+group"
        self._mi = None                                   # MI loss of the last train batch

    def describe(self):
        f = self.cfg["fairmoe"]
        return f" | experts by {f['attr']}, mi_weight {f['mi_weight']}, router input {f['router_input']}"

    def train_logits(self, net, batch):
        logits = self.predict(net, batch)
        self._mi = net.mi_loss()
        return logits

    def loss(self, logits, batch):
        ce = self.criterion(logits, batch["class_id"].to(self.device))
        return ce + self.cfg["fairmoe"]["mi_weight"] * self._mi, {"ce": ce.detach(), "mi": self._mi.detach()}

    def predict(self, net, batch):
        g = batch[self.col].to(self.device)
        if not self.use_group and not net.training:
            g = torch.zeros_like(g)                       # image-only router: no label at test time
        return net(batch["image"].to(self.device), g)


METHODS = {"Vanilla": Method, "ArcFace": ArcFace, "FairAdaBN": FairAdaBN, "GIM": GIM, "SCP": SCP,
           "OTCFA": OTCFA, "FairMoE": FairMoE, "ACT": ACT, "CellMargin": CellMargin, "DAL": DAL}


def get_method(cfg, device, train_df=None):
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method '{cfg['method']}' (expected one of {list(METHODS)})")
    return METHODS[cfg["method"]](cfg, device, train_df)
