"""Code shared by train.py and test.py: loaders, model, evaluation, logging."""
import random, warnings

import numpy as np, torch
from sklearn.metrics import balanced_accuracy_score

from scripts import config as C
from scripts.datasets import (DATASET_CONDITIONS, build_fitzpatrick17k_c_loaders, build_isic2019_loaders,
                             isic2019_paths)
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
    """Splits evaluated every epoch. ISIC 2019: val (+ test for "paper") + hold_out_test_set;
    Fitzpatrick17k-C: val + test."""
    d = cfg["data"]
    _, splits = DATASET_CONDITIONS[d["dataset"]][d["split"]]
    hold_out = ("hold_out_test_set",) if d["dataset"] == "isic2019" else ()
    return tuple(s for s in splits if s != "train") + hold_out


def build_loaders(cfg, train_eval=False):
    """train_eval=True: also "train_eval", the train split with the eval transform."""
    d = cfg["data"]
    sampler_col = demos_for_dataset(d["dataset"])[cfg["sampler_attr"]]
    if d["dataset"] == "fitzpatrick17k_c":
        return build_fitzpatrick17k_c_loaders(
            d["num_classes"], root=d["root"], sensitive_attr=sampler_col,
            batch_size=cfg["train"]["batch_size"], num_workers=d["num_workers"],
            train_shuffle=cfg["train"]["shuffle"], sampler=cfg["sampler"], sampler_attr=sampler_col,
            seed=cfg["seed"], image_size=d["image_size"], crop_size=d["crop_size"], train_eval=train_eval)
    if d["dataset"] != "isic2019":
        raise ValueError(f"unknown dataset '{d['dataset']}'")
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
                             n_experts=len(DEMO_PRESETS[cfg["fairmoe"]["attr"]]), pretrained=pretrained,
                             use_group=cfg["fairmoe"]["router_input"] == "image+group")
    if cfg["method"] == "DAL":                      # ArcFace model; the margin comes from the batch (BAAM)
        a = cfg["dal"]
        return build_arcface(m["arch"], cfg["data"]["num_classes"], embedding_dim=a["embedding_dim"],
                             s=a["s"], m=0.0, dropout=a["dropout"], pretrained=pretrained)
    if cfg["method"] in ("ArcFace", "OTCFA", "ACT", "CellMargin"):   # same model
        a = cfg["arcface"]
        return build_arcface(m["arch"], cfg["data"]["num_classes"], embedding_dim=a["embedding_dim"],
                             s=a["s"], m=a["m"], dropout=a["dropout"], pretrained=pretrained)
    return build_backbone(m["arch"], cfg["data"]["num_classes"], pretrained=pretrained)


def group_bacc(lab, pred, groups, sample_weight=None):
    """Balanced accuracy inside each group, and the worst group, for each axis
    (weighted if sample_weight is given)."""
    out = {}
    for d, g in groups.items():
        vals = []
        for gval, gname in DEMO_PRESETS[d].items():
            m = g == gval
            sw = None if sample_weight is None else sample_weight[m]
            with warnings.catch_warnings():       # y_pred may hold classes absent from the group
                warnings.simplefilter("ignore")
                v = balanced_accuracy_score(lab[m], pred[m], sample_weight=sw) if m.any() else float("nan")
            out[f"{d}/{gname}_BAcc"] = v
            vals.append(v)
        out[f"{d}/worst_group_BAcc"] = float(np.nanmin(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out


# Lesion-weighted val ("val_lesion"): on these split conditions, val holds every image of
# each of its lesions, so a lesion with many images would count many times. "val_lesion"
# gives each image the weight 1 / (val images of its lesion): each lesion counts 1 in total.
# The predictions are the same per-image predictions as "val"; only the weights change.
# The best_* checkpoints of these conditions are selected on "val_lesion".
LESION_VAL = {"lesion8020"}


def select_split(cfg):
    """Log split whose metrics pick the best_* checkpoints: val_lesion (lesion8020) or val."""
    return "val_lesion" if cfg["data"]["split"] in LESION_VAL else "val"


def ckpt_sets(cfg, has_avg=False):
    """[(log split, {checkpoint name: metric key})] of all best_* checkpoints of a run.
    select_split (val_lesion on lesion8020, else val): select_keys(cfg). On lesion8020 also
    plain (per-image) val: the same checkpoints with the suffix _val (best_bacc_val, ...).
    has_avg (averaged predictor): best_bacc_avg on <select split>_avg (and best_bacc_avg_val on val_avg)."""
    sel, keys = select_split(cfg), select_keys(cfg)
    sets = [(sel, keys)]
    if sel != "val":
        sets.append(("val", {f"{n}_val": k for n, k in keys.items()}))
    if has_avg:
        sets.append((f"{sel}_avg", {"best_bacc_avg": SELECT_OVERALL["bacc"]}))
        if sel != "val":
            sets.append(("val_avg", {"best_bacc_avg_val": SELECT_OVERALL["bacc"]}))
    return sets


def lesion_weights(df, cols=("class_id", "sex_binary", "age_binary")):
    """1 / (number of rows of the lesion) for each row of df, in row order.

    Stops if a row has no lesion_id, or if a column in cols has more than one value in a
    lesion (then a lesion would be in two classes or two groups, and its weight of 1 would
    be split over them)."""
    if "lesion_id" not in df.columns:
        raise ValueError("lesion-weighted metrics need a lesion_id column")
    lid = df["lesion_id"].astype("string").str.strip()
    if (lid.isna() | (lid == "")).any():
        raise ValueError(f"{int((lid.isna() | (lid == '')).sum())} rows have no lesion_id")
    for c in cols:
        if c in df.columns:
            n = df.groupby(lid)[c].nunique()
            if (n > 1).any():
                raise ValueError(f"{int((n > 1).sum())} lesions have more than one {c}, "
                                 f"e.g. {n.index[n > 1][:3].tolist()}")
    return 1.0 / df.groupby(lid)[df.columns[0]].transform("size").to_numpy(float)


@torch.no_grad()
def predict_split(net, loader, cfg, device, predict=None):
    """Per-image predictions, labels and group arrays (selected axes) of one split.

    predict(net, batch) -> logits in batch row order. Default: net(images).
    Methods that need more than the images (e.g. FairAdaBN's group) give their own.
    """
    if predict is None:
        predict = lambda net, batch: net(batch["image"].to(device))
    demos = C.demos(cfg)
    net.eval()
    P, L, G = [], [], {d: [] for d in demos}
    for batch in loader:
        P.append(predict(net, batch).argmax(1).cpu()); L.append(batch["class_id"])
        for d, col in demos.items():
            G[d].append(batch[col])
    pred = torch.cat(P).numpy(); lab = torch.cat(L).numpy()
    groups = {d: torch.cat(g).numpy() for d, g in G.items()}
    return pred, lab, groups


def split_metrics(pred, lab, groups, cfg, sample_weight=None):
    """Metrics for the selected axes; per-class TPR if the config asks for it (not weighted:
    it is None when sample_weight is given)."""
    num_classes = cfg["data"]["num_classes"]
    m = compute_multi_demo_metrics(lab, pred, groups, num_classes=num_classes,
                                   skip_empty_classes=cfg["metrics"]["skip_empty_classes"],
                                   sample_weight=sample_weight)
    m.update(group_bacc(lab, pred, groups, sample_weight))
    tpr = per_class_tpr(lab, pred, groups, num_classes) \
        if cfg["metrics"]["save_per_class_tpr"] and sample_weight is None else None
    return m, tpr


def evaluate(net, loader, cfg, device, predict=None):
    """Per-image metrics of one split: (metrics, per-class TPR or None)."""
    return split_metrics(*predict_split(net, loader, cfg, device, predict), cfg)


def evaluate_epoch(net, loaders, cfg, device, predict=None, preds=None):
    """{split: (metrics, tpr)} for every eval split, plus "val_lesion" (lesion-weighted val,
    from the same val predictions) on the conditions in LESION_VAL. preds: if a dict is given,
    the predicted classes of each eval split are put in it (split -> array)."""
    res = {}
    for s in eval_splits(cfg):
        pred, lab, groups = predict_split(net, loaders[s], cfg, device, predict)
        if preds is not None:
            preds[s] = pred
        res[s] = split_metrics(pred, lab, groups, cfg)
        if s == "val" and select_split(cfg) == "val_lesion":
            df = loaders[s].dataset.df            # eval loader: no shuffle, so df row order
            if len(df) != len(pred):
                raise RuntimeError(f"val has {len(df)} rows but {len(pred)} predictions")
            res["val_lesion"] = split_metrics(pred, lab, groups, cfg, sample_weight=lesion_weights(df))
    return res


def run_meta(cfg, **extra):
    """Fields of each log row. GIM and SCP rows also have stage1_ckpt; SCP rows with an
    epoch also have the pruning round of that epoch (1, 2, ...). OT-CFA rows also have the otcfa settings
    (otcfa_attrs, otcfa_lam, ...)."""
    d = cfg["data"]
    if cfg["method"] == "OTCFA":
        o = cfg["otcfa"]
        extra = {**{f"otcfa_{k}": ("+".join(v) if k == "attrs" else v) for k, v in o.items()}, **extra}
        if cfg.get("stylemix"):
            sm = cfg["stylemix"]
            extra = {**{f"stylemix_{k}": ("+".join(v) if k == "layers" else v) for k, v in sm.items()}, **extra}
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
