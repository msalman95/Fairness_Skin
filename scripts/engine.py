"""Code shared by train.py and test.py: loaders, model, evaluation, logging."""
import random, warnings

import numpy as np, torch
from sklearn.metrics import balanced_accuracy_score

from scripts import config as C
from scripts.datasets import ISIC2019_CONDITIONS, build_isic2019_loaders, isic2019_paths
from scripts.metrics import (DEMO_PRESETS, compute_multi_demo_metrics, demos_for_dataset,
                             per_class_tpr)
from scripts.models import build_arcface, build_backbone, build_fairadabn, build_fairmoe, build_gim


# Overall val metrics used as stopping criteria: checkpoint best_<name> keeps the epoch
# with the highest val value of that metric (no worst-group criterion).
SELECT_OVERALL = {"acc": "Accuracy", "bacc": "Balanced_accuracy", "f1": "F1_score"}


def select_keys(cfg):
    """Checkpoint name -> val metric key that picks it (higher is better): best_acc, best_bacc,
    best_f1, then best_<axis> (val BAcc of the group in `select`) for each axis in `select`."""
    keys = {f"best_{n}": k for n, k in SELECT_OVERALL.items()}
    keys.update({f"best_{d}": f"{d}/{g}_BAcc" for d, g in cfg["select"].items()})
    return keys


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device(cfg):
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(f"device {cfg['device']} asked for, but CUDA is not available: using cpu")
        return torch.device("cpu")
    return torch.device(cfg["device"])


def eval_splits(cfg):
    """Splits evaluated every epoch: val (+ test for "paper") + hold_out_test_set."""
    _, splits = ISIC2019_CONDITIONS[cfg["data"]["split"]]
    return tuple(s for s in splits if s != "train") + ("hold_out_test_set",)


def build_loaders(cfg, train_eval=False):
    """train_eval=True: also "train_eval", the train split with the eval transform."""
    d = cfg["data"]
    if d["dataset"] != "isic2019":
        raise ValueError(f"dataset '{d['dataset']}' is not supported yet (only isic2019)")
    sampler_col = demos_for_dataset(d["dataset"])[cfg["sampler_attr"]]
    return build_isic2019_loaders(
        d["split"], sensitive_attr=sampler_col, batch_size=cfg["train"]["batch_size"],
        num_workers=d["num_workers"], train_shuffle=cfg["train"]["shuffle"],
        sampler=cfg["sampler"], sampler_attr=sampler_col, seed=cfg["seed"],
        image_size=d["image_size"], crop_size=d["crop_size"], train_eval=train_eval,
        **isic2019_paths(d["root"]))


def build_model(cfg, pretrained=None):
    m = cfg["model"]
    pretrained = m["pretrained"] if pretrained is None else pretrained
    if cfg["method"] == "FairAdaBN":
        f = cfg["fairadabn"]
        return build_fairadabn(m["arch"], cfg["data"]["num_classes"],
                               num_groups=len(DEMO_PRESETS[f["attr"]]),
                               pretrained=pretrained, copy_bn=f["copy_bn"])
    if cfg["method"] == "GIM":                   # weights come from the stage 1 checkpoint
        return build_gim(m["arch"], cfg["data"]["num_classes"],
                         num_groups=len(DEMO_PRESETS[cfg["gim"]["attr"]]))
    if cfg["method"] == "SCP":                   # one mask for all images (group 0)
        return build_gim(m["arch"], cfg["data"]["num_classes"], num_groups=1)
    if cfg["method"] == "FairMoE":                # one expert per group of fairmoe.attr
        return build_fairmoe(m["arch"], cfg["data"]["num_classes"],
                             n_experts=len(DEMO_PRESETS[cfg["fairmoe"]["attr"]]), pretrained=pretrained)
    if cfg["method"] in ("ArcFace", "OTCFA"):     # OTCFA: same model, no sub-centers
        a = cfg["arcface"]
        return build_arcface(m["arch"], cfg["data"]["num_classes"], embedding_dim=a["embedding_dim"],
                             s=a["s"], m=a["m"], dropout=a["dropout"], pretrained=pretrained,
                             subcenters=a.get("subcenters", 1))
    return build_backbone(m["arch"], cfg["data"]["num_classes"], pretrained=pretrained)


def group_bacc(lab, pred, groups):
    """Balanced accuracy inside each group, and the worst group, for each axis."""
    out = {}
    for d, g in groups.items():
        vals = []
        for gval, gname in DEMO_PRESETS[d].items():
            m = g == gval
            with warnings.catch_warnings():       # y_pred may hold classes absent from the group
                warnings.simplefilter("ignore")
                v = balanced_accuracy_score(lab[m], pred[m]) if m.any() else float("nan")
            out[f"{d}/{gname}_BAcc"] = v
            vals.append(v)
        out[f"{d}/worst_group_BAcc"] = float(np.nanmin(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out


@torch.no_grad()
def evaluate(net, loader, cfg, device, predict=None):
    """Metrics for the selected axes only; per-class TPR if the config asks for it.

    predict(net, batch) -> logits in batch row order. Default: net(images).
    Methods that need more than the images (e.g. FairAdaBN's group) give their own.
    """
    if predict is None:
        predict = lambda net, batch: net(batch["image"].to(device))
    demos = C.demos(cfg)
    num_classes = cfg["data"]["num_classes"]
    net.eval()
    P, L, G = [], [], {d: [] for d in demos}
    for batch in loader:
        P.append(predict(net, batch).argmax(1).cpu()); L.append(batch["class_id"])
        for d, col in demos.items():
            G[d].append(batch[col])
    pred = torch.cat(P).numpy(); lab = torch.cat(L).numpy()
    groups = {d: torch.cat(g).numpy() for d, g in G.items()}
    m = compute_multi_demo_metrics(lab, pred, groups, num_classes=num_classes,
                                   skip_empty_classes=cfg["metrics"]["skip_empty_classes"])
    m.update(group_bacc(lab, pred, groups))
    tpr = per_class_tpr(lab, pred, groups, num_classes) if cfg["metrics"]["save_per_class_tpr"] else None
    return m, tpr


def run_meta(cfg, **extra):
    """Fields of each log row. GIM and SCP rows also have stage1_ckpt; SCP rows with an
    epoch also have the pruning round of that epoch (1, 2, ...). Sub-center ArcFace rows
    (arcface.subcenters > 1) also have subcenters. OT-CFA rows also have the otcfa settings
    (otcfa_attrs, otcfa_lam, ...)."""
    d = cfg["data"]
    if cfg["method"] == "OTCFA":
        o = cfg["otcfa"]
        extra = {**{f"otcfa_{k}": ("+".join(v) if k == "attrs" else v) for k, v in o.items()}, **extra}
    if C.subcenters(cfg) > 1:
        extra = {"subcenters": C.subcenters(cfg), **extra}
    if cfg["method"] in C.STAGE1_SECTION:
        extra = {"stage1_ckpt": cfg[C.STAGE1_SECTION[cfg["method"]]]["stage1_ckpt"], **extra}
    if cfg["method"] == "SCP" and "epoch" in extra:
        extra = {"round": scp_round(cfg, extra["epoch"]), **extra}
    return dict(dataset=d["dataset"], demo="+".join(cfg["select"]), method=cfg["method"],
                config=cfg["name"], arch=cfg["model"]["arch"], num_classes=d["num_classes"],
                split=d["split"], sampler=cfg["sampler"], loss=cfg["loss"]["name"],
                seed=cfg["seed"], **extra)


def scp_round(cfg, epoch):
    """SCP pruning round (1, 2, ...) of a 0-based epoch: each round has epochs / rounds epochs."""
    return epoch // (cfg["train"]["epochs"] // cfg["scp"]["rounds"]) + 1


def fmt(m, cfg):
    keys = [("acc", "Accuracy"), ("BAcc", "Balanced_accuracy"), ("F1", "F1_score")]
    for d, g in cfg["select"].items():
        keys += [(f"{d}:{g}BAcc", f"{d}/{g}_BAcc"), (f"{d}:wgBAcc", f"{d}/worst_group_BAcc"),
                 (f"{d}:EOpp1a", f"{d}/EqOpp1_abs"), (f"{d}:EOddsa", f"{d}/EqOdds_abs")]
    return " ".join(f"{tag} {m[k]:.4f}" for tag, k in keys)
