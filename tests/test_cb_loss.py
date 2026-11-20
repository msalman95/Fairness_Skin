"""Tests for ClassBalancedCELoss, the loss config section and scripts/methods.py build_criterion.
Run: python -m pytest tests/test_cb_loss.py
"""
import glob
import os

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from scripts import config as C
from scripts import methods as M
from scripts.loss import ClassBalancedCELoss

COUNTS = [2713, 7725, 1994, 520, 1574, 143, 152, 377]


def raw(name):
    with open(f"configs/isic2019/{name}.yaml") as f:
        return yaml.safe_load(f)


def test_weights_match_cui_formula():
    beta = 0.9999
    w = (1 - beta) / (1 - np.power(beta, np.array(COUNTS, dtype=np.float64)))
    w = w / w.sum() * len(COUNTS)
    got = ClassBalancedCELoss(COUNTS, beta).class_weights
    assert np.allclose(got.numpy(), w, rtol=1e-6)
    assert got.sum().item() == pytest.approx(len(COUNTS), rel=1e-6)
    assert got.argmax().item() == 5 and got.argmin().item() == 1   # rarest class weighs most


def test_reduction_divides_by_batch_size():
    torch.manual_seed(0)
    logits, y = torch.randn(10, 8), torch.tensor([0, 1, 1, 1, 2, 5, 5, 6, 7, 3])
    crit = ClassBalancedCELoss(COUNTS)
    w = crit.class_weights
    ce = F.cross_entropy(logits, y, reduction="none")
    assert crit(logits, y).item() == pytest.approx((w[y] * ce).sum().item() / len(y), rel=1e-6)
    # Not the PyTorch weighted mean (divides by the sum of the batch weights).
    assert crit(logits, y).item() != pytest.approx(F.cross_entropy(logits, y, weight=w).item(), rel=1e-3)


def test_beta_zero_is_plain_ce():
    torch.manual_seed(0)
    logits, y = torch.randn(6, 8), torch.arange(6)
    assert ClassBalancedCELoss(COUNTS, beta=0.0)(logits, y).item() == pytest.approx(
        F.cross_entropy(logits, y).item(), rel=1e-6)


def test_gradient_and_device_buffer():
    crit = ClassBalancedCELoss(COUNTS)
    assert "class_weights" in dict(crit.named_buffers())
    logits = torch.randn(4, 8, requires_grad=True)
    crit(logits, torch.tensor([0, 5, 1, 7])).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("counts, beta", [([10, 0, 3], 0.99), ([10, 3], 1.0), ([10, 3], -0.1)])
def test_loss_errors(counts, beta):
    with pytest.raises(ValueError):
        ClassBalancedCELoss(counts, beta)


@pytest.mark.parametrize("split", ["paper", "lesion8020"])
def test_cb_configs_differ_only_in_name_sampler_loss(split):
    cb, base = raw(f"arcface_cb_{split}"), raw(f"arcface_{split}")
    assert cb["name"] == f"arcface_cb_{split}" and cb["sampler"] == "none" and cb["train"]["shuffle"]
    assert cb["loss"] == {"name": "cb", "beta": 0.9999}
    for c in (cb, base):
        c.pop("name"); c.pop("sampler")
    assert base.pop("loss") == {"name": "ce"}; cb.pop("loss")
    assert cb == base


def test_all_configs_validate_and_only_cb_configs_use_cb():
    """*_cb_* configs use cb, the DAL configs (dal_*) use dwce, all others ce."""
    for path in glob.glob("configs/isic2019/*.yaml"):
        cfg = C.load_config(path)
        name = os.path.basename(path)
        want = "cb" if "_cb_" in path else "dwce" if name.startswith("dal_") else "ce"
        assert cfg["loss"]["name"] == want, path


@pytest.mark.parametrize("name, change, msg", [
    ("arcface_cb_paper", lambda c: c.pop("loss"), "missing keys"),
    ("arcface_cb_paper", lambda c: c["loss"].update(name="focal"), "loss.name"),
    ("arcface_cb_paper", lambda c: c["loss"].update(beta=1.0), "loss.beta"),
    ("arcface_cb_paper", lambda c: c["loss"].pop("beta"), "missing keys"),
    ("arcface_paper", lambda c: c["loss"].update(beta=0.9999), "unknown keys"),
    ("fairadabn_sex_paper", lambda c: c["loss"].update(name="cb", beta=0.9999), "FairAdaBN"),
    ("fairadabn_sex_paper", lambda c: c["loss"].update(name="dwce"), "FairAdaBN"),
])
def test_loss_config_errors(name, change, msg):
    cfg = raw(name)
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_build_criterion_counts_train_classes_in_class_order():
    df = pd.DataFrame({"class_id": [7, 0, 0, 0, 3, 3, 1, 2, 4, 5, 6, 7, 7, 7]})
    cfg = C.load_config("configs/isic2019/arcface_cb_paper.yaml")
    crit = M.build_criterion(cfg, df)
    assert isinstance(crit, ClassBalancedCELoss)
    ref = ClassBalancedCELoss([3, 1, 1, 2, 1, 1, 1, 4], 0.9999).class_weights
    assert torch.allclose(crit.class_weights, ref)
    base = C.load_config("configs/isic2019/arcface_paper.yaml")
    assert type(M.build_criterion(base, df)) is nn.CrossEntropyLoss


@pytest.mark.parametrize("split", ["paper", "lesion8020"])
def test_baseline_cb_configs_differ_only_in_name_and_loss(split):
    cb, base = raw(f"baseline_cb_{split}"), raw(f"baseline_{split}")
    assert cb["name"] == f"baseline_cb_{split}" and cb["sampler"] == "none"
    assert cb["loss"] == {"name": "cb", "beta": 0.9999}
    for c in (cb, base):
        c.pop("name")
    assert base.pop("loss") == {"name": "ce"}; cb.pop("loss")
    assert cb == base
