"""Tests for the FairAdaBN config section, scripts/fairadabn.py and the method hooks.
Run: python -m pytest tests/test_fairadabn.py
"""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from scripts import config as C
from scripts import engine as E
from scripts import fairadabn as FA
from scripts.methods import get_method
from scripts.models import ResNet18FairAdaBN

BASELINE = "configs/isic2019/baseline_paper.yaml"
NUM_CLASSES = 8


def fairadabn_cfg(**fa):
    with open(BASELINE) as f:
        cfg = yaml.safe_load(f)
    cfg.update(method="FairAdaBN", sampler="group", sampler_attr="sex")
    cfg["fairadabn"] = {"attr": "sex", "spd": "hard", "lambda_spd": 1.0, "copy_bn": False, **fa}
    return cfg


# ---------------- config ----------------
@pytest.mark.parametrize("path", ["baseline_paper", "baseline_lesion8020",
                                  "baseline_classsampler_paper", "baseline_classsampler_lesion8020"])
def test_baseline_configs_still_load(path):
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    assert "fairadabn" not in cfg


def test_fairadabn_config_loads():
    cfg = C.validate(fairadabn_cfg(lambda_spd="1"))
    assert cfg["fairadabn"]["lambda_spd"] == 1.0


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("fairadabn"), "missing keys"),
    (lambda c: c["fairadabn"].update(attr="skin_color"), "fairadabn.attr"),
    (lambda c: c["fairadabn"].update(spd="argmax"), "fairadabn.spd"),
    (lambda c: c["fairadabn"].update(copy_bn="no"), "copy_bn"),
    (lambda c: c.update(sampler_attr="age"), "sampler_attr: sex"),
    (lambda c: c.update(method="Vanilla"), "unknown keys"),     # section on a baseline
])
def test_fairadabn_config_errors(change, msg):
    cfg = fairadabn_cfg()
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_sampler_none_any_attr():
    C.validate(fairadabn_cfg() | {"sampler": "none", "sampler_attr": "age"})


# ---------------- loss ----------------
def released_spd(preds, attrs, num_classes):
    """SPD_Loss.forward of the released main.py, with num_classes in place of 9."""
    spd = 0
    predictions = torch.zeros(size=(num_classes, 2))
    for i in range(len(preds)):
        predictions[preds[i]][attrs[i]] += 1
    n1 = torch.nonzero(attrs).shape[0]
    n0 = attrs.shape[0] - n1
    for i in range(num_classes):
        spd += torch.pow(predictions[i][0] / n0 - predictions[i][1] / n1, 2)
    return spd


def test_hard_spd_matches_released_and_has_no_gradient():
    torch.manual_seed(0)
    logits = torch.randn(32, NUM_CLASSES, requires_grad=True)
    groups = torch.randint(0, 2, (32,))
    s = FA.spd_loss(logits, groups, NUM_CLASSES, "hard")
    assert torch.isclose(s, released_spd(logits.argmax(1), groups, NUM_CLASSES))
    assert not s.requires_grad


def test_soft_spd_has_gradient():
    logits = torch.randn(16, NUM_CLASSES, requires_grad=True)
    groups = torch.tensor([0, 1] * 8)
    s = FA.spd_loss(logits, groups, NUM_CLASSES, "soft")
    s.backward()
    assert logits.grad.abs().sum() > 0


def test_spd_one_group_or_off_is_zero():
    logits = torch.randn(4, NUM_CLASSES)
    assert FA.spd_loss(logits, torch.zeros(4, dtype=torch.long), NUM_CLASSES) == 0
    assert FA.spd_loss(logits, torch.tensor([0, 1, 0, 1]), NUM_CLASSES, "off") == 0


def test_loss_is_ce_per_group_plus_spd():
    torch.manual_seed(1)
    logits = torch.randn(10, NUM_CLASSES)
    y = torch.randint(0, NUM_CLASSES, (10,))
    g = torch.tensor([0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
    loss, ce, s = FA.fairadabn_loss(logits, y, g, NUM_CLASSES, 2, "hard", 0.5)
    want = F.cross_entropy(logits[g == 0], y[g == 0]) + F.cross_entropy(logits[g == 1], y[g == 1])
    assert torch.isclose(ce, want) and torch.isclose(loss, want + 0.5 * s)
    # one group absent: its CE is left out, not NaN
    loss, ce, _ = FA.fairadabn_loss(logits, y, torch.ones(10, dtype=torch.long), NUM_CLASSES, 2)
    assert torch.isclose(ce, F.cross_entropy(logits, y)) and not torch.isnan(loss)


# ---------------- routing ----------------
def small_fairadabn():
    torch.manual_seed(0)
    net = ResNet18FairAdaBN(NUM_CLASSES, num_groups=2)
    with torch.no_grad():                         # make the two groups differ
        for m in net.modules():
            if isinstance(m, nn.ModuleList) and isinstance(m[0], nn.BatchNorm2d):
                m[1].bias.uniform_(-0.5, 0.5)
    return net.eval()


def test_group_forward_keeps_row_order():
    net = small_fairadabn()
    x = torch.randn(6, 3, 32, 32)
    g = torch.tensor([1, 0, 0, 1, 1, 0])
    with torch.no_grad():
        out = FA.group_forward(net, x, g, 2)
        for i in range(6):
            assert torch.allclose(out[i], net(x[i:i + 1], int(g[i]))[0], atol=1e-5)


def fake_loader(n=24, batch=8):
    torch.manual_seed(2)
    rows = [{"image": torch.randn(3, 32, 32), "class_id": i % NUM_CLASSES,
             "sex_binary": i % 2, "age_binary": (i // 2) % 2} for i in range(n)]
    return torch.utils.data.DataLoader(rows, batch_size=batch)


def test_evaluate_default_predict_unchanged():
    """A baseline net through evaluate() without predict gives the same metrics as before."""
    cfg = C.load_config(BASELINE)
    torch.manual_seed(3)
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, NUM_CLASSES))
    loader = fake_loader()
    m, _ = E.evaluate(net, loader, cfg, torch.device("cpu"))
    explicit = lambda net, b: net(b["image"])
    m2, _ = E.evaluate(net, loader, cfg, torch.device("cpu"), predict=explicit)
    assert m == m2 and "sex/worst_group_BAcc" in m and "age/EqOdds_abs" in m


def test_evaluate_routes_by_group():
    cfg = C.validate(fairadabn_cfg())
    net = small_fairadabn()
    loader = fake_loader()
    m, _ = E.evaluate(net, loader, cfg, torch.device("cpu"), predict=get_method(cfg, "cpu").predict)
    # same predictions by hand, one row at a time
    with torch.no_grad():
        pred = np.array([int(net(b["image"][i:i + 1], int(b["sex_binary"][i])).argmax())
                         for b in loader for i in range(len(b["class_id"]))])
    lab = np.array([int(y) for b in loader for y in b["class_id"]])
    assert np.isclose(m["Accuracy"], round(float((pred == lab).mean()), 4))
    assert "age/worst_group_BAcc" in m                    # the other axis is still logged


def test_build_model_dispatch():
    cfg = C.validate(fairadabn_cfg())
    assert isinstance(E.build_model(cfg, pretrained=False), ResNet18FairAdaBN)
    assert not isinstance(E.build_model(C.load_config(BASELINE), pretrained=False), ResNet18FairAdaBN)


# ---------------- method hooks (train.py / test.py) ----------------
def test_train_one_epoch_logs_ce_and_spd():
    import train as T
    cfg = C.validate(fairadabn_cfg())
    net = small_fairadabn()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tr = T.train_one_epoch(net, fake_loader(), opt, get_method(cfg, "cpu"), 0, "cpu")
    assert list(tr) == ["loss", "ce", "spd"]
    assert np.isclose(tr["loss"], tr["ce"] + tr["spd"])   # lambda_spd 1.0


def test_get_method_unknown():
    cfg = C.load_config(BASELINE)
    cfg["method"] = "Nope"
    with pytest.raises(ValueError, match="unknown method"):
        get_method(cfg, "cpu")
