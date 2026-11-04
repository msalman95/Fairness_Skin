"""Tests for the best-checkpoint selection of train.py (one checkpoint per val stopping criterion).
Run: python -m pytest tests/test_checkpoints.py
"""
import os

import numpy as np
import torch
import torch.nn as nn
import yaml

from scripts import engine as E
from train import save_best

BASELINE = "configs/isic2019/baseline_paper.yaml"


def cfg():
    with open(BASELINE) as f:
        return yaml.safe_load(f)


def val_metrics(acc, bacc, f1, male, young):
    return {"Accuracy": acc, "Balanced_accuracy": bacc, "F1_score": f1,
            "sex/Male_BAcc": male, "age/Young_BAcc": young,
            "sex/worst_group_BAcc": 0.99, "age/worst_group_BAcc": 0.99}


def test_select_keys():
    assert E.select_keys(cfg()) == {
        "best_acc": "Accuracy", "best_bacc": "Balanced_accuracy", "best_f1": "F1_score",
        "best_sex": "sex/Male_BAcc", "best_age": "age/Young_BAcc"}


def test_save_best(tmp_path):
    c = cfg()
    net = nn.Linear(2, 2)
    best = {n: (-1.0, -1) for n in E.select_keys(c)}
    epochs = [val_metrics(0.5, 0.4, 0.3, 0.4, np.nan),
              val_metrics(0.6, 0.4, 0.2, 0.5, 0.1),     # bacc tie: epoch 0 stays
              val_metrics(0.55, 0.45, 0.25, 0.3, 0.2)]
    tags = []
    for epoch, m in enumerate(epochs):
        with torch.no_grad():
            net.bias.fill_(epoch)
        tags.append(save_best(net, m, best, str(tmp_path), c, epoch))
    want = {"best_acc": 1, "best_bacc": 2, "best_f1": 0, "best_sex": 1, "best_age": 2}
    assert {n: e for n, (_, e) in best.items()} == want
    assert tags[0] == "  <- best acc,bacc,f1,sex"     # nan never wins
    for n, e in want.items():
        ck = torch.load(os.path.join(tmp_path, f"{n}_seed{c['seed']}.pth"))
        assert ck["epoch"] == e and ck["model"]["bias"][0].item() == e
        assert ck["select_key"] == f"val/{E.select_keys(c)[n]}"
    assert not any("worst" in n for n in os.listdir(tmp_path))


# ---------------- lesion-weighted val (val_lesion, lesion8020) ----------------
import pandas as pd
import pytest

from scripts.metrics import compute_multi_demo_metrics

LESION_CFG = "configs/isic2019/baseline_lesion8020.yaml"


def lesion_cfg():
    with open(LESION_CFG) as f:
        return yaml.safe_load(f)


def test_select_split():
    assert E.select_split(cfg()) == "val"
    assert E.select_split(lesion_cfg()) == "val_lesion"


def toy_val():
    """Lesion A: 3 images of class 0, all correct. Lesions B, C: 1 image of class 1 each,
    B wrong. Image level: 4/5 correct; lesion-weighted: (1 + 0 + 1) / 3."""
    df = pd.DataFrame({"image": list("abcde"), "lesion_id": ["A", "A", "A", "B", "C"],
                       "class_id": [0, 0, 0, 1, 1], "sex_binary": [0, 0, 0, 1, 0],
                       "age_binary": [1, 1, 1, 0, 0]})
    pred = np.array([0, 0, 0, 0, 1])
    return df, pred


def test_lesion_weights():
    df, _ = toy_val()
    w = E.lesion_weights(df)
    assert np.allclose(w, [1 / 3, 1 / 3, 1 / 3, 1, 1])
    assert np.isclose(w.sum(), df.lesion_id.nunique())          # each lesion counts 1


@pytest.mark.parametrize("col,value", [("sex_binary", 1), ("age_binary", 0), ("class_id", 1)])
def test_lesion_weights_mixed_lesion(col, value):
    df, _ = toy_val()
    df.loc[0, col] = value                                       # lesion A now has two values
    with pytest.raises(ValueError, match=col):
        E.lesion_weights(df)


def test_lesion_weights_missing_id():
    df, _ = toy_val()
    df["lesion_id"] = df["lesion_id"].astype(object)
    df.loc[4, "lesion_id"] = None
    with pytest.raises(ValueError, match="no lesion_id"):
        E.lesion_weights(df)


def test_weighted_metrics():
    df, pred = toy_val()
    lab = df.class_id.to_numpy()
    groups = {"sex": df.sex_binary.to_numpy(), "age": df.age_binary.to_numpy()}
    c = lesion_cfg()
    m, _ = E.split_metrics(pred, lab, groups, c)
    mw, tpr = E.split_metrics(pred, lab, groups, c, sample_weight=E.lesion_weights(df))
    assert m["Accuracy"] == 0.8 and mw["Accuracy"] == round(2 / 3, 4)
    assert m["Balanced_accuracy"] == 0.75 and mw["Balanced_accuracy"] == 0.75   # per class: 1 and 1/2
    assert tpr is None
    # Male group = lesion B only (wrong); Female = A (3 images) + C
    assert mw["sex/Male_accuracy"] == 0.0 and mw["sex/Female_accuracy"] == 1.0
    # DP: P(pred 0 | Female) = 1/2 (lesion weights: A=1 of A+C=2), P(pred 0 | Male) = 1
    assert m["sex/DP_abs"] == round(abs(3 / 4 - 1) + abs(1 / 4 - 0), 4)
    assert mw["sex/DP_abs"] == 1.0


def test_unit_weights_same_as_none():
    rng = np.random.RandomState(0)
    lab = rng.randint(0, 8, 300); pred = np.where(rng.rand(300) < .6, lab, rng.randint(0, 8, 300))
    groups = {"sex": rng.randint(0, 2, 300), "age": rng.randint(0, 2, 300)}
    a = compute_multi_demo_metrics(lab, pred, groups, num_classes=8, skip_empty_classes=True)
    b = compute_multi_demo_metrics(lab, pred, groups, num_classes=8, skip_empty_classes=True,
                                   sample_weight=np.ones(300))
    assert a.keys() == b.keys()
    for k in a:
        assert (np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k], k
    assert E.group_bacc(lab, pred, groups) == E.group_bacc(lab, pred, groups, np.ones(300))


def test_save_best_lesion_select_key(tmp_path):
    c = lesion_cfg()
    best = {n: (-1.0, -1) for n in E.select_keys(c)}
    save_best(nn.Linear(2, 2), val_metrics(0.5, 0.4, 0.3, 0.4, 0.2), best, str(tmp_path), c, 0)
    ck = torch.load(os.path.join(tmp_path, f"best_bacc_seed{c['seed']}.pth"))
    assert ck["select_key"] == "val_lesion/Balanced_accuracy"
