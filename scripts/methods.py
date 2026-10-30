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
FairMoE routes each image by its group label in training and at test time.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts import config as C
from scripts import fairadabn as FA
from scripts.loss import ClassBalancedCELoss
from scripts.metrics import DEMO_PRESETS, demos_for_dataset
from scripts.models import ArcHead


def build_criterion(cfg, train_df):
    """ce -> plain cross-entropy; cb -> class-balanced CE with the class counts of the train split."""
    loss = cfg["loss"]
    if loss["name"] == "ce":
        return nn.CrossEntropyLoss()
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


class OTCFA(ArcFace):
    """ArcFace + loss.name, plus lam * the same loss on counterfactual features: the
    pre-norm feature h of each image of class y and group a, moved by the Gaussian OT map
    T_{y,a->b} to every other group b of otcfa.attrs (joint groups for several attributes).
    The maps come from the train split (eval transform), once per epoch from epoch
    otcfa.warmup on, with the current model. Only cells with >= otcfa.min_cell train images
    are sources or targets. otcfa.null_map: the groups are shuffled inside each class before the
    statistics (null-map control). No group at test time: predict is ArcFace's."""

    needs_train_eval = True

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        o = cfg["otcfa"]
        demos = demos_for_dataset(cfg["data"]["dataset"])
        self.cols = [demos[a] for a in o["attrs"]]
        self.sizes = [len(DEMO_PRESETS[a]) for a in o["attrs"]]
        self.G = math.prod(self.sizes)
        self.mu = self.A = self.cell_ok = None        # set by start_epoch
        self._cf = None                               # (logits, labels) of the last train batch

    def describe(self):
        o = self.cfg["otcfa"]
        return (f" | OT-CFA on {'x'.join(o['attrs'])} ({self.G} groups), lam {o['lam']}, kappa {o['kappa']}, "
                f"cov {o['cov']}, min_cell {o['min_cell']}, from epoch {o['warmup']}"
                + (", NULL map (groups shuffled in each class)" if o["null_map"] else ""))

    def start_epoch(self, net, loaders, out, epoch):
        o = self.cfg["otcfa"]
        if o["lam"] == 0 or epoch < o["warmup"]:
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

    def train_logits(self, net, batch):
        y = batch["class_id"].to(self.device)
        with PreNorm(net) as store:
            logits = net(batch["image"].to(self.device), y)
        self._cf = None
        if self.mu is not None:
            g = group_ids(batch, self.cols, self.sizes).to(self.device)
            self._cf = cf_logits(net, store["h"], y, g, self.mu, self.A, self.G, self.cell_ok)
        return logits

    def loss(self, logits, batch):
        real = self.criterion(logits, batch["class_id"].to(self.device))
        if self._cf is None:
            return real, {"real": real.detach(), "cf": torch.zeros((), device=real.device)}
        cf = self.criterion(*self._cf)
        return real + self.cfg["otcfa"]["lam"] * cf, {"real": real.detach(), "cf": cf.detach()}


# ---------------- FairMoE ----------------
# Paper: Xu et al., "Incorporating Rather Than Eliminating: Achieving Fairness for Skin
# Disease Diagnosis Through Group-Specific Experts", MICCAI 2025 (arXiv 2506.17787).
# Official code: github.com/Gracellgg/FairMoE (train_moe.py). Model: scripts/models.py.

class FairMoE(Method):
    """MoE ResNet18 with one expert per group of fairmoe.attr. Loss: loss.name of the
    logits + fairmoe.mi_weight * the sum over the MoE layers of -I(group; expert)
    (official train_moe.py). The router takes the group label, in training and at test
    time (the authors: use the train router at test time); in eval mode the model
    changes nothing (alpha_k stays as saved). The test set needs the same attribute."""

    def __init__(self, cfg, device, train_df=None):
        super().__init__(cfg, device, train_df)
        self.col = demos_for_dataset(cfg["data"]["dataset"])[cfg["fairmoe"]["attr"]]
        self._mi = None                                   # MI loss of the last train batch

    def describe(self):
        f = self.cfg["fairmoe"]
        return f" | experts by {f['attr']}, mi_weight {f['mi_weight']}"

    def train_logits(self, net, batch):
        logits = self.predict(net, batch)
        self._mi = net.mi_loss()
        return logits

    def loss(self, logits, batch):
        ce = self.criterion(logits, batch["class_id"].to(self.device))
        return ce + self.cfg["fairmoe"]["mi_weight"] * self._mi, {"ce": ce.detach(), "mi": self._mi.detach()}

    def predict(self, net, batch):
        return net(batch["image"].to(self.device), batch[self.col].to(self.device))


METHODS = {"Vanilla": Method, "ArcFace": ArcFace, "FairAdaBN": FairAdaBN, "GIM": GIM, "SCP": SCP,
           "OTCFA": OTCFA, "FairMoE": FairMoE}


def get_method(cfg, device, train_df=None):
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method '{cfg['method']}' (expected one of {list(METHODS)})")
    return METHODS[cfg["method"]](cfg, device, train_df)
