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
    """<output_root>/<dataset>/<split>/<gim.stage1>/<gim.stage1_ckpt>_seed<seed>.pth"""
    g = cfg["gim"]
    d = cfg["data"]
    return os.path.join(cfg["output_root"], d["dataset"], d["split"], g["stage1"],
                        f"{g['stage1_ckpt']}_seed{cfg['seed']}.pth")


def check_stage1(cfg, s1):
    """Stop if the stage 1 run cannot be the start of this run."""
    if s1["method"] != "Vanilla":
        raise SystemExit(f"GIM: stage 1 must be a Vanilla run, got method {s1['method']}")
    for keys in (("model", "arch"), ("data", "dataset"), ("data", "split"), ("data", "num_classes"),
                 ("data", "image_size"), ("data", "crop_size")):
        a, b = cfg[keys[0]][keys[1]], s1[keys[0]][keys[1]]
        if a != b:
            raise SystemExit(f"GIM: {'.'.join(keys)} is {a!r}, but stage 1 has {b!r}")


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
        path = stage1_path(self.cfg)
        if not os.path.exists(path):
            raise SystemExit(f"GIM: stage 1 checkpoint not found: {path}")
        ck = torch.load(path, map_location=self.device)
        check_stage1(self.cfg, ck["config"])
        net.net.load_state_dict(ck["model"])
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


METHODS = {"Vanilla": Method, "ArcFace": ArcFace, "FairAdaBN": FairAdaBN, "GIM": GIM}


def get_method(cfg, device, train_df=None):
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method '{cfg['method']}' (expected one of {list(METHODS)})")
    return METHODS[cfg["method"]](cfg, device, train_df)
