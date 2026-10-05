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
        'EqOdds_abs_sep': (np.abs(TPR1 - TPR2) + np.abs(FPR1 - FPR2)).mean()/2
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

# ---------------- save one row to a JSONL log (dataset/demo/epoch/seed tagged) ----------------
def save_metrics(metric_dict, path, **meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    row = {**meta, **{k: (None if isinstance(v, float) and np.isnan(v) else _round4(v))
                      for k, v in metric_dict.items()}}
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row