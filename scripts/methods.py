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
"""
import torch.nn as nn

from scripts import fairadabn as FA
from scripts.loss import ClassBalancedCELoss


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

    def __init__(self, cfg, device, train_df=None):
        self.cfg, self.device = cfg, device
        self.criterion = build_criterion(cfg, train_df).to(device) if train_df is not None else None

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


METHODS = {"Vanilla": Method, "ArcFace": ArcFace, "FairAdaBN": FairAdaBN}


def get_method(cfg, device, train_df=None):
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method '{cfg['method']}' (expected one of {list(METHODS)})")
    return METHODS[cfg["method"]](cfg, device, train_df)
