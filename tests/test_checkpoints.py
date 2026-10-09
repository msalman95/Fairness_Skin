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
