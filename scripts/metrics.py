from sklearn import metrics
import numpy as np
import json
import os

# group-value -> readable name, per demographic axis
DEMO_PRESETS = {
    "skin_color": {0: "Light",  1: "Dark"},     # Fitzpatrick17k-C: FST I-III / IV-VI
    "age":        {0: "Young",  1: "Old"},
    "sex":        {0: "Female", 1: "Male"},
}

# dataset -> {demo axis: csv column}. ISIC 2019 reports both age and sex; Fitzpatrick17k-C
# skin color (skin_color_binary: 0 light FST I-III, 1 dark FST IV-VI; unknown FST rows removed).
DATASET_DEMOS = {
    "isic2019":       {"age": "age_binary", "sex": "sex_binary"},
    "fitzpatrick17k_c": {"skin_color": "skin_color_binary"},
}

def demos_for_dataset(dataset):
    """Demographic axes (name -> column) to report for a dataset; ISIC* -> age + sex."""
    key = dataset.lower().replace("-", "").replace("_", "")
    if key.startswith("isic"):
        return dict(DATASET_DEMOS["isic2019"])
    if key.startswith("fitzpatrick"):
        return dict(DATASET_DEMOS["fitzpatrick17k_c"])
    raise KeyError(f"no demographic axes registered for dataset '{dataset}'")

# ---------------- FairMoE metric primitives (kept as the contract) ----------------
def _round4(v, nd=4):
    """Round a metric to nd decimals, leaving NaN as NaN."""
    v = float(v)
    return v if np.isnan(v) else round(v, nd)

def _check_num_classes(label_list, y_pred_list, num_classes):
    """num_classes comes from the main script (dataset-specific: ISIC 8, Fitzpatrick 3/9/114, ...),
    not from the data, so a split that lacks a class still averages over all classes."""
    if num_classes is None:
        raise ValueError("num_classes is required; pass the dataset's total number of classes")
    top = int(max(np.max(label_list), np.max(y_pred_list)))
    if top >= num_classes:
        raise ValueError(f"class id {top} found but num_classes={num_classes}")

def _sub(w, m):
    """sample_weight w restricted to mask m (None stays None)."""
    return None if w is None else w[m]

def get_cm_values(y_true, y_pred, num_classes, sample_weight=None):
    """Per-class tn, fn, tp, fp. With sample_weight these are sums of weights, not counts."""
    MCM = metrics.multilabel_confusion_matrix(y_true, y_pred, labels=range(num_classes),
                                              sample_weight=sample_weight)
    return MCM[:, 0, 0], MCM[:, 1, 0], MCM[:, 1, 1], MCM[:, 0, 1]   # tn, fn, tp, fp

def get_multi_class_dp(y_pred_list, group_list, num_classes, sample_weight=None):
    """Per-class (rate of prediction c in group 0) - (the same in group 1); weighted rates
    if sample_weight is given."""
    w = np.ones(len(y_pred_list)) if sample_weight is None else np.asarray(sample_weight, float)
    dp_g1 = np.zeros(num_classes); dp_g2 = np.zeros(num_classes)
    m1, m2 = group_list == 0, group_list == 1
    for c in range(num_classes):
        dp_g1[c] = w[m1][y_pred_list[m1] == c].sum() / w[m1].sum()
        dp_g2[c] = w[m2][y_pred_list[m2] == c].sum() / w[m2].sum()
    return np.asarray([g1 - g2 for g1, g2 in zip(dp_g1, dp_g2)])

def _prf_divide(numerator, denominator, zero_division=0):
    mask = denominator == 0.0
    denominator = denominator.copy(); denominator[mask] = 1
    result = numerator / denominator
    if not np.any(mask):
        return result
    result[mask] = 0.0 if zero_division in [0] else 1.0
    return result

def compute_fairness_metrics(label_list, y_pred_list, group_list, num_classes, zero_division=0,
                             skip_empty_classes=False, sample_weight=None):
    """Gap metrics between group 0 and group 1, averaged (EqOpp/EqOdds) or summed (DP) over classes.

    skip_empty_classes=False : every class counts. A class with no true samples in a group gets
                               TPR = 0 there (zero_division), as in the GIM reference code.
    skip_empty_classes=True  : a class counts only if both groups have at least one true sample
                               of it; the other classes are left out of every gap (DP included).
                               Also returns n_fair_classes = number of classes that counted.
    sample_weight : optional weight per sample (e.g. 1 / images of the lesion); rates are then
                    weighted. A class "has a true sample" if its weight in the group is > 0.
    """
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    _check_num_classes(label_list, y_pred_list, num_classes)
    keys = ['DP', 'EqOpp0', 'EqOpp1', 'EqOdds',
            'DP_abs', 'EqOpp0_abs', 'EqOpp1_abs', 'EqOdds_abs']
    if skip_empty_classes:
        keys.append('n_fair_classes')
    if (group_list == 0).sum() == 0 or (group_list == 1).sum() == 0:
        return {k: float('nan') for k in keys}                  # both groups required
    g0, g1 = group_list == 0, group_list == 1
    tn, fn, tp, fp = get_cm_values(label_list[g0], y_pred_list[g0], num_classes, _sub(w, g0))
    TPR1 = _prf_divide(tp, tp + fn, zero_division); TNR1 = _prf_divide(tn, tn + fp, zero_division); FPR1 = _prf_divide(fp, tn + fp, zero_division)
    pos1 = tp + fn
    tn, fn, tp, fp = get_cm_values(label_list[g1], y_pred_list[g1], num_classes, _sub(w, g1))
    TPR2 = _prf_divide(tp, tp + fn, zero_division); TNR2 = _prf_divide(tn, tn + fp, zero_division); FPR2 = _prf_divide(fp, tn + fp, zero_division)
    pos2 = tp + fn
    dp = get_multi_class_dp(y_pred_list, group_list, num_classes, w)
    keep = (pos1 > 0) & (pos2 > 0) if skip_empty_classes else np.ones(num_classes, dtype=bool)
    if not keep.any():
        out = {k: float('nan') for k in keys}
        out['n_fair_classes'] = 0
        return out
    dTPR, dTNR, dFPR, dp = (TPR1 - TPR2)[keep], (TNR1 - TNR2)[keep], (FPR1 - FPR2)[keep], dp[keep]
    out = {
        'DP': np.sum(dp), 'EqOpp0': np.average(dTNR), 'EqOpp1': np.average(dTPR),
        'EqOdds': (dTPR + dFPR).mean() / 2,
        'DP_abs': np.sum(np.abs(dp)), 'EqOpp0_abs': np.average(np.abs(dTNR)),
        'EqOpp1_abs': np.average(np.abs(dTPR)),
        'EqOdds_abs': np.abs(dTPR + dFPR).mean() / 2,
    }
    out = {k: _round4(v) for k, v in out.items()}
    if skip_empty_classes:
        out['n_fair_classes'] = int(keep.sum())
    return out

def eqopp1_min_n(label_list, y_pred_list, group_list, num_classes, min_n=30, sample_weight=None,
                 zero_division=0):
    """EqOpp1_abs over the classes with at least min_n true samples in BOTH groups (0 and 1):
    mean over those classes of |TPR_group0 - TPR_group1|. The other classes are left out.

    The count of a (class, group) cell is the sum of its sample weights: with the lesion weights
    (1 / images of the lesion, engine.lesion_weights) that is the number of lesions; without
    weights it is the number of images. Rows with a group other than 0 or 1 (e.g. -1) are not used.
    Returns {"EqOpp1_abs_min<min_n>": value (nan if no class is kept), "n_classes": int,
             "classes": list of the kept class ids}.
    Primary metric of the ACT go/no-go (fixed before the runs, 2026-11-10)."""
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    w = np.ones(len(label_list)) if sample_weight is None else np.asarray(sample_weight, float)
    _check_num_classes(label_list, y_pred_list, num_classes)
    key = f"EqOpp1_abs_min{min_n:g}"
    tpr, pos = [], []
    for gv in (0, 1):
        m = group_list == gv
        if not m.any():                                        # empty group: no class can be kept
            tpr.append(np.zeros(num_classes)); pos.append(np.zeros(num_classes)); continue
        tn, fn, tp, fp = get_cm_values(label_list[m], y_pred_list[m], num_classes, w[m])
        tpr.append(_prf_divide(tp, tp + fn, zero_division)); pos.append(tp + fn)
    keep = (pos[0] >= min_n - 1e-9) & (pos[1] >= min_n - 1e-9)    # tolerance: sums of 1/n weights
    if not keep.any():
        return {key: float("nan"), "n_classes": 0, "classes": []}
    gap = np.abs(tpr[0] - tpr[1])[keep]
    return {key: _round4(np.average(gap)), "n_classes": int(keep.sum()),
            "classes": np.flatnonzero(keep).tolist()}

# ---------------- per-group accuracy/precision/recall/f1 (generalized) ----------------
def cal_group_metrics(label_list, y_pred_list, group_list, demo_name="skin_color", group_names=None,
                      sample_weight=None):
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    if group_names is None:
        group_names = DEMO_PRESETS.get(demo_name, {0: "Group0", 1: "Group1"})
    out = {}
    for gval, gname in group_names.items():
        m = group_list == gval
        if m.sum() == 0:
            for k in ("accuracy", "precision", "recall", "f1_score"):
                out[f"{gname}_{k}"] = float('nan')
            continue
        yt, yp, sw = label_list[m], y_pred_list[m], _sub(w, m)
        out[f"{gname}_accuracy"]  = metrics.accuracy_score(yt, yp, sample_weight=sw)
        out[f"{gname}_precision"] = metrics.precision_score(yt, yp, average='macro', zero_division=0, sample_weight=sw)
        out[f"{gname}_recall"]    = metrics.recall_score(yt, yp, average='macro', zero_division=0, sample_weight=sw)
        out[f"{gname}_f1_score"]  = metrics.f1_score(yt, yp, average='macro', zero_division=0, sample_weight=sw)
    return out

# ---------------- final aggregator: overall + per-group (+avg/diff) + fairness ----------------
def compute_all_metrics(label_list, y_pred_list, group_list, num_classes,
                        demo_name="skin_color", group_names=None, skip_empty_classes=False,
                        sample_weight=None):
    """skip_empty_classes=False : the gap keys (DP, EqOpp0/1, EqOdds and their _abs) count every class
                               (a class with no true sample in a group has TPR 0 there; ISIC).
    skip_empty_classes=True  : the gap keys count only the classes with at least one true sample in
                               both groups (the other classes are ignored), plus n_fair_classes (how
                               many classes counted). Used for Fitzpatrick17k-C.
    sample_weight: optional weight per sample for every metric (None = each sample counts 1)."""
    sw = sample_weight
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list); group_list = np.asarray(group_list)
    _check_num_classes(label_list, y_pred_list, num_classes)

    out = {
        "Accuracy":          metrics.accuracy_score(label_list, y_pred_list, sample_weight=sw),
        "Balanced_accuracy": metrics.balanced_accuracy_score(label_list, y_pred_list, sample_weight=sw),
        "Precision":         metrics.precision_score(label_list, y_pred_list, average='macro', zero_division=0, sample_weight=sw),
        "Recall":            metrics.recall_score(label_list, y_pred_list, average='macro', zero_division=0, sample_weight=sw),
        "F1_score":          metrics.f1_score(label_list, y_pred_list, average='macro', zero_division=0, sample_weight=sw),
    }
    grp = cal_group_metrics(label_list, y_pred_list, group_list, demo_name, group_names, sample_weight=sw)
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

    out.update(compute_fairness_metrics(label_list, y_pred_list, group_list, num_classes=num_classes,
                                       skip_empty_classes=skip_empty_classes, sample_weight=sw))
    return {k: _round4(v) for k, v in out.items()}

# ---------------- several demographic axes at once (e.g. ISIC: age + sex) ----------------
def compute_multi_demo_metrics(label_list, y_pred_list, groups, num_classes, group_names=None,
                               skip_empty_classes=False, sample_weight=None):
    """Overall metrics once, then per-group + fairness metrics for each axis in `groups`.

    groups      : {demo_name: group array}, e.g. {"age": age_binary, "sex": sex_binary}.
    group_names : optional {demo_name: {gval: name}}; falls back to DEMO_PRESETS.
    skip_empty_classes : the gaps ignore the classes without a true sample in both groups (see compute_all_metrics).
    sample_weight : optional weight per sample, used by every metric (see compute_all_metrics).
    Overall keys are unprefixed ("Accuracy", "F1_score", ...); per-axis keys are prefixed
    with the axis ("age/EqOpp1_abs", "sex/Female_accuracy", ...).
    """
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list)
    _check_num_classes(label_list, y_pred_list, num_classes)
    overall = ("Accuracy", "Balanced_accuracy", "Precision", "Recall", "F1_score")
    out = {}
    for demo_name, group_list in groups.items():
        gn = (group_names or {}).get(demo_name)
        m = compute_all_metrics(label_list, y_pred_list, group_list, num_classes=num_classes,
                                demo_name=demo_name, group_names=gn,
                                skip_empty_classes=skip_empty_classes, sample_weight=sample_weight)
        for k, v in m.items():
            if k in overall:
                out[k] = v
            else:
                out[f"{demo_name}/{k}"] = v
    return out

# ---------------- per-class TPR (recall) for each group of each axis ----------------
def per_class_tpr(label_list, y_pred_list, groups, num_classes, group_names=None, zero_division=0):
    """TPR of every class inside every group: {demo: {group_name: {"tpr": [...], "support": [...]}}}.

    `support` is the number of true samples of the class in that group. A class with no
    true samples in a group gets TPR = NaN (saved as null), not `zero_division`, so that
    empty cells are not read as 0 recall.
    """
    label_list = np.asarray(label_list); y_pred_list = np.asarray(y_pred_list)
    _check_num_classes(label_list, y_pred_list, num_classes)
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