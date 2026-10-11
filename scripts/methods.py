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
returns True, train.py makes a new optimizer (and scheduler).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts import config as C
from scripts import fairadabn as FA
from scripts.loss import ClassBalancedCELoss
from scripts.metrics import DEMO_PRESETS, demos_for_dataset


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


METHODS = {"Vanilla": Method, "ArcFace": ArcFace, "FairAdaBN": FairAdaBN, "GIM": GIM, "SCP": SCP}


def get_method(cfg, device, train_df=None):
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method '{cfg['method']}' (expected one of {list(METHODS)})")
    return METHODS[cfg["method"]](cfg, device, train_df)
