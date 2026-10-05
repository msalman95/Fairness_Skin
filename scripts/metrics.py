from sklearn import metrics
import numpy as np
import json
import os

# group-value -> readable name, per demographic axis
DEMO_PRESETS = {
    "skin_color": {0: "Light",  1: "Dark"},
    "age":        {0: "Young",  1: "Old"},
    "sex":        {0: "Female", 1: "Male"},
}

# dataset -> {demo axis: csv column}. ISIC 2019 reports both age and sex.
DATASET_DEMOS = {
    "isic2019":       {"age": "age_binary", "sex": "sex_binary"},
    "fitzpatrick17k": {"skin_color": "skin_color_binary"},
}

def demos_for_dataset(dataset):
    """Demographic axes (name -> column) to report for a dataset; ISIC* -> age + sex."""
    key = dataset.lower().replace("-", "").replace("_", "")
    if key.startswith("isic"):
        return dict(DATASET_DEMOS["isic2019"])
    if key.startswith("fitzpatrick"):
        return dict(DATASET_DEMOS["fitzpatrick17k"])
    raise KeyError(f"no demographic axes registered for dataset '{dataset}'")

# ---------------- FairMoE metric primitives (kept as the contract) ----------------
def _round4(v, nd=4):
    """Round a metric to nd decimals, leaving NaN as NaN."""
    v = float(v)
    return v if np.isnan(v) else round(v, nd)

def get_cm_values(y_true, y_pred, num_classes):
    MCM = metrics.multilabel_confusion_matrix(y_true, y_pred, labels=range(num_classes))
    return MCM[:, 0, 0], MCM[:, 1, 0], MCM[:, 1, 1], MCM[:, 0, 1]   # tn, fn, tp, fp

def get_multi_class_dp(y_pred_list, group_list, num_classes):
    dp_g1 = np.zeros(num_classes); dp_g2 = np.zeros(num_classes)
    for c in range(num_classes):
        dp_g1[c] = (y_pred_list[group_list == 0] == c).sum() / y_pred_list[group_list == 0].size
        dp_g2[c] = (y_pred_list[group_list == 1] == c).sum() / y_pred_list[group_list == 1].size
    return np.asarray([g1 - g2 for g1, g2 in zip(dp_g1, dp_g2)])

def _prf_divide(numerator, denominator, zero_division=0):
    mask = denominator == 0.0
    denominator = denominator.copy(); denominator[mask] = 1
    result = numerator / denominator
    if not np.any(mask):
        return result
    result[mask] = 0.0 if zero_division in [0] else 1.0
    return result

def compute_fairness_metrics(label_list, y_pred_list, group_list, zero_division=0, num_classes=None):
    """Gap metrics between group 0 and group 1 only. Any other group value (-1 = missing
    age/sex) is left out of both groups, so it does not change DP / EqOpp / EqOdds."""
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    if num_classes is None:
        num_classes = int(max(label_list.max(), y_pred_list.max()) + 1)
    keys = ['DP', 'EqOpp0', 'EqOpp1', 'EqOdds',
            'DP_abs', 'EqOpp0_abs', 'EqOpp1_abs', 'EqOdds_abs']
    if (group_list == 0).sum() == 0 or (group_list == 1).sum() == 0:
        return {k: float('nan') for k in keys}                  # both groups required
    tn, fn, tp, fp = get_cm_values(label_list[group_list == 0], y_pred_list[group_list == 0], num_classes)
    TPR1 = _prf_divide(tp, tp + fn, zero_division); TNR1 = _prf_divide(tn, tn + fp, zero_division); FPR1 = _prf_divide(fp, tn + fp, zero_division)
    tn, fn, tp, fp = get_cm_values(label_list[group_list == 1], y_pred_list[group_list == 1], num_classes)
    TPR2 = _prf_divide(tp, tp + fn, zero_division); TNR2 = _prf_divide(tn, tn + fp, zero_division); FPR2 = _prf_divide(fp, tn + fp, zero_division)
    dp = get_multi_class_dp(y_pred_list, group_list, num_classes)
    out = {
        'DP': np.sum(dp), 'EqOpp0': np.average(TNR1 - TNR2), 'EqOpp1': np.average(TPR1 - TPR2),
        'EqOdds': ((TPR1 - TPR2) + (FPR1 - FPR2)).mean() / 2,
        'DP_abs': np.sum(np.abs(dp)), 'EqOpp0_abs': np.average(np.abs(TNR1 - TNR2)),
        'EqOpp1_abs': np.average(np.abs(TPR1 - TPR2)),
        'EqOdds_abs': np.abs((TPR1 - TPR2) + (FPR1 - FPR2)).mean() / 2,
    }
    return {k: _round4(v) for k, v in out.items()}

# ---------------- per-group accuracy/precision/recall/f1 (generalized) ----------------
def cal_group_metrics(label_list, y_pred_list, group_list, demo_name="skin_color", group_names=None):
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    if group_names is None:
        group_names = DEMO_PRESETS.get(demo_name, {0: "Group0", 1: "Group1"})
    out = {}
    for gval, gname in group_names.items():
        m = group_list == gval
        if m.sum() == 0:
            for k in ("accuracy", "precision", "recall", "f1_score"):
                out[f"{gname}_{k}"] = float('nan')
            continue
        yt, yp = label_list[m], y_pred_list[m]
        out[f"{gname}_accuracy"]  = metrics.accuracy_score(yt, yp)
        out[f"{gname}_precision"] = metrics.precision_score(yt, yp, average='macro', zero_division=0)
        out[f"{gname}_recall"]    = metrics.recall_score(yt, yp, average='macro', zero_division=0)
        out[f"{gname}_f1_score"]  = metrics.f1_score(yt, yp, average='macro', zero_division=0)
    return out

# ---------------- final aggregator: overall + per-group (+avg/diff) + fairness ----------------
def compute_all_metrics(label_list, y_pred_list, group_list, num_classes=None,
                        demo_name="skin_color", group_names=None):
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    if num_classes is None:
        num_classes = int(max(label_list.max(), y_pred_list.max()) + 1)

    out = {
        "Accuracy":          metrics.accuracy_score(label_list, y_pred_list),
        "Balanced_accuracy": metrics.balanced_accuracy_score(label_list, y_pred_list),
        "Precision":         metrics.precision_score(label_list, y_pred_list, average='macro', zero_division=0),
        "Recall":            metrics.recall_score(label_list, y_pred_list, average='macro', zero_division=0),
        "F1_score":          metrics.f1_score(label_list, y_pred_list, average='macro', zero_division=0),
    }
    grp = cal_group_metrics(label_list, y_pred_list, group_list, demo_name, group_names)
    out.update(grp)

    # paper-style Avg / Diff across the two groups
    names = list((group_names or DEMO_PRESETS.get(demo_name, {0: "Group0", 1: "Group1"})).values())
    if len(names) == 2:
        a, b = names
        for met in ("accuracy", "precision", "recall", "f1_score"):
            va, vb = grp.get(f"{a}_{met}"), grp.get(f"{b}_{met}")
            if va is not None and vb is not None and not (np.isnan(va) or np.isnan(vb)):
                out[f"Avg_{met}"]  = (va + vb) / 2
                out[f"Diff_{met}"] = abs(va - vb)

    out.update(compute_fairness_metrics(label_list, y_pred_list, group_list, num_classes=num_classes))
    return {k: _round4(v) for k, v in out.items()}

# ---------------- several demographic axes at once (e.g. ISIC: age + sex) ----------------
def compute_multi_demo_metrics(label_list, y_pred_list, groups, num_classes=None, group_names=None):
    """Overall metrics once, then per-group + fairness metrics for each axis in `groups`.

    groups      : {demo_name: group array}, e.g. {"age": age_binary, "sex": sex_binary}.
                  Values other than the two group ids (e.g. -1 = missing) count in the overall
                  metrics but in no group.
    group_names : optional {demo_name: {gval: name}}; falls back to DEMO_PRESETS.
    Overall keys are unprefixed ("Accuracy", "F1_score", ...) and use all samples; per-axis
    keys are prefixed with the axis ("age/EqOpp1_abs", "sex/Female_accuracy", ...).
    "<axis>/Overall_*" are overall metrics on the rows with a valid group for that axis only.
    """
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list)
    if num_classes is None:
        num_classes = int(max(label_list.max(), y_pred_list.max()) + 1)
    overall = ("Accuracy", "Balanced_accuracy", "Precision", "Recall", "F1_score")
    out = {}
    for demo_name, group_list in groups.items():
        gn = (group_names or {}).get(demo_name)
        m = compute_all_metrics(label_list, y_pred_list, group_list, num_classes=num_classes,
                                demo_name=demo_name, group_names=gn)
        for k, v in m.items():
            if k in overall:
                out[k] = v
            else:
                out[f"{demo_name}/{k}"] = v
        # samples in neither group (e.g. -1 = missing): in the unprefixed overall metrics, out of
        # the gaps. "<demo>/Overall_*" uses only the valid rows, as the GIM reference code does.
        valid = np.isin(np.asarray(group_list), list(
            (gn or DEMO_PRESETS.get(demo_name, {0: "Group0", 1: "Group1"})).keys()))
        out[f"{demo_name}/n_excluded"] = int((~valid).sum())
        yt, yp = label_list[valid], y_pred_list[valid]
        if yt.size:
            out[f"{demo_name}/Overall_accuracy"]  = _round4(metrics.accuracy_score(yt, yp))
            out[f"{demo_name}/Overall_precision"] = _round4(metrics.precision_score(yt, yp, average='macro', zero_division=0))
            out[f"{demo_name}/Overall_recall"]    = _round4(metrics.recall_score(yt, yp, average='macro', zero_division=0))
            out[f"{demo_name}/Overall_f1_score"]  = _round4(metrics.f1_score(yt, yp, average='macro', zero_division=0))
    return out

# ---------------- per-class TPR (recall) for each group of each axis ----------------
def per_class_tpr(label_list, y_pred_list, groups, num_classes, group_names=None, zero_division=0):
    """TPR of every class inside every group: {demo: {group_name: {"tpr": [...], "support": [...]}}}.

    `support` is the number of true samples of the class in that group. A class with no
    true samples in a group gets TPR = NaN (saved as null), not `zero_division`, so that
    empty cells are not read as 0 recall.
    """
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list)
    out = {}
    for demo_name, group_list in groups.items():
        group_list = np.asarray(group_list)
        names = (group_names or {}).get(demo_name) or DEMO_PRESETS.get(demo_name, {0: "Group0", 1: "Group1"})
        out[demo_name] = {}
        for gval, gname in names.items():
            m = group_list == gval
            _, fn, tp, _ = get_cm_values(label_list[m], y_pred_list[m], num_classes)
            support = tp + fn
            tpr = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
            out[demo_name][gname] = {"tpr": [_round4(v) for v in tpr],
                                     "support": [int(v) for v in support]}
    return out

def save_per_class_tpr(tpr_dict, path, **meta):
    """Append one JSONL row {meta..., "per_class_tpr": tpr_dict}; NaN -> null."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and np.isnan(o):
            return None
        return o
    row = {**meta, "per_class_tpr": clean(tpr_dict)}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row

# ---------------- save one row to a JSONL log (dataset/demo/epoch/seed tagged) ----------------
def save_metrics(metric_dict, path, **meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    row = {**meta, **{k: (None if isinstance(v, float) and np.isnan(v) else _round4(v))
                      for k, v in metric_dict.items()}}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row