"""Tests for DAL (Mohammad et al., BMVC 2026, arXiv 2611.24597): BAAM margins, DWCE, config and hooks.
The reference functions below are copies of the DAL repo code (github.com/msalman95/DAL @ e9a2189,
scripts/models.py BAAM and scripts/losses.py DWCE).
Run: python -m pytest tests/test_dal.py
"""
import math

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

from scripts import config as C
from scripts import engine as E
from scripts.loss import DynamicWeightedCrossEntropy
from scripts.methods import get_method
from scripts.models import ArcFaceModel, baam_margins

NUM_CLASSES = 8
CONFIG = "configs/isic2019/dal_lesion8020.yaml"


def raw(name):
    with open(f"configs/isic2019/{name}.yaml") as f:
        return yaml.safe_load(f)


# ---------------- reference: DAL repo ----------------

def ref_margins(labels, classnum, m_min, m_max):
    uniq, cnt = torch.unique(labels, return_counts=True)
    cnt = cnt.to(torch.float32)
    w_raw = torch.log1p(1.0 / (cnt + 1e-12))
    w_min, w_max = w_raw.min(), w_raw.max()
    denom = w_max - w_min
    if denom < 1e-12:
        margins = torch.full_like(w_raw, m_min)
    else:
        t = (w_raw - w_min) / (denom + 1e-12)
        margins = m_min + t * (m_max - m_min)
    m_class = torch.full((classnum,), m_min, dtype=torch.float32)
    m_class[uniq] = margins
    return m_class[labels]


def ref_baam_logits(emb, kernel, labels, s, m_min, m_max, eps=1e-4):
    kn = torch.div(kernel, torch.norm(kernel, 2, 0, True))
    cosine = torch.mm(emb, kn).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(cosine)
    idx = torch.arange(labels.size(0))
    theta_m = theta.clone()
    theta_m[idx, labels] = torch.clamp(theta_m[idx, labels] + ref_margins(labels, kernel.shape[1], m_min, m_max),
                                       min=eps, max=math.pi - eps)
    return torch.cos(theta_m) * s


def ref_dwce(logits, targets, num_classes):
    counts = torch.bincount(targets, minlength=num_classes).float()
    weights = torch.zeros_like(counts)
    present = counts > 0
    weights[present] = targets.size(0) / (counts[present] * num_classes)
    return F.cross_entropy(logits, targets, weight=weights)


# ---------------- helpers ----------------

def fake_loader(n_batches=2, bs=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"image": torch.randn(bs, 3, 32, 32, generator=g),
             "class_id": torch.randint(0, NUM_CLASSES, (bs,), generator=g),
             "sex_binary": torch.randint(0, 2, (bs,), generator=g),
             "age_binary": torch.randint(0, 2, (bs,), generator=g)} for _ in range(n_batches)]


def setup(seed=0):
    cfg = C.load_config(CONFIG, ["device=cpu"])
    loader = fake_loader()
    df = pd.DataFrame({"class_id": torch.cat([b["class_id"] for b in loader]).numpy()})
    torch.manual_seed(seed)
    net = E.build_model(cfg, pretrained=False)
    return cfg, net, get_method(cfg, "cpu", df), loader


# ---------------- config ----------------

def test_config_is_arcface_cb_with_dal_head_and_dwce():
    """Same settings as arcface_cb_lesion8020 except the head section (dal), dropout 0.4 and loss dwce."""
    ours, base = raw("dal_lesion8020"), raw("arcface_cb_lesion8020")
    dal, arc = ours.pop("dal"), base.pop("arcface")
    assert dal == {"s": 4.0, "m_min": 0.0, "m_max": 0.2, "embedding_dim": 256, "dropout": 0.4}
    assert arc["embedding_dim"] == dal["embedding_dim"] and arc["s"] == dal["s"]
    assert ours.pop("loss") == {"name": "dwce"}
    base.pop("loss")
    assert ours.pop("name") == "dal_lesion8020" and ours.pop("method") == "DAL"
    base.pop("name"); base.pop("method")
    assert ours == base and ours["sampler"] == "none"


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("dal"), "missing keys"),
    (lambda c: c["dal"].update(m=0.1), "unknown keys"),
    (lambda c: c.update(arcface={"s": 4.0, "m": 0.1, "embedding_dim": 256, "dropout": 0.2}), "unknown keys"),
    (lambda c: c["dal"].update(m_min=0.3), "dal: need"),
    (lambda c: c["dal"].update(m_max=2.0), "dal: need"),
    (lambda c: c["dal"].update(s=0), "dal.s"),
    (lambda c: c["dal"].update(dropout=1.0), "dal.dropout"),
    (lambda c: c["loss"].update(beta=0.9999), "unknown keys"),
    (lambda c: c["loss"].update(name="focal"), "loss.name"),
])
def test_config_errors(change, msg):
    cfg = raw("dal_lesion8020")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_dwce_for_other_methods():
    """loss.name: dwce works for ArcFace (an ablation); ACT refuses it (its robust loss needs fixed weights)."""
    cfg = C.load_config("configs/isic2019/arcface_cb_lesion8020.yaml", ["device=cpu"])
    cfg["loss"] = {"name": "dwce"}
    C.validate(cfg)
    act = raw("act_cb_lesion8020")
    act["loss"] = {"name": "dwce"}
    with pytest.raises(ValueError, match="ACT"):
        C.validate(act)


def test_model_and_out_dir():
    cfg = C.load_config(CONFIG, ["device=cpu"])
    net = E.build_model(cfg, pretrained=False)
    assert isinstance(net, ArcFaceModel)
    assert net.arcface.s == 4.0 and net.arcface.m == 0.0
    assert net.backbone.fc.layers[0].p == 0.4 and net.arcface.kernel.shape == (256, NUM_CLASSES)
    assert C.out_dir(cfg).endswith("lesion8020/dal_lesion8020")


# ---------------- BAAM margins ----------------

@pytest.mark.parametrize("labels", [
    torch.tensor([0] * 46 + [1] * 130 + [2] * 34 + [3] * 9 + [4] * 26 + [5] * 2 + [6] * 3 + [7] * 6),
    torch.tensor([1] * 10 + [3] * 1 + [7] * 4),
    torch.randint(0, NUM_CLASSES, (256,), generator=torch.Generator().manual_seed(3)),
])
def test_margins_equal_dal_repo(labels):
    ours = baam_margins(labels, NUM_CLASSES, 0.0, 0.2)
    assert torch.allclose(ours, ref_margins(labels, NUM_CLASSES, 0.0, 0.2))
    rare = labels.bincount(minlength=NUM_CLASSES)
    rare = torch.where(rare > 0, rare, rare.max() + 1).argmin()
    assert torch.allclose(ours[labels == rare], torch.tensor(0.2))
    assert torch.allclose(ours[labels == labels.bincount().argmax()], torch.tensor(0.0))


def test_margins_equal_counts_and_one_class_give_m_min():
    assert torch.equal(baam_margins(torch.tensor([0, 1, 2, 0, 1, 2]), NUM_CLASSES, 0.05, 0.2), torch.full((6,), 0.05))
    assert torch.equal(baam_margins(torch.tensor([4, 4, 4]), NUM_CLASSES, 0.05, 0.2), torch.full((3,), 0.05))


def test_margins_have_no_grad():
    assert not baam_margins(torch.tensor([0, 0, 1]), NUM_CLASSES).requires_grad


# ---------------- DWCE ----------------

def test_dwce_equals_dal_repo_and_class_macro_mean():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 5, (256,), generator=g)
    z = torch.randn(256, NUM_CLASSES, generator=g)
    ours = DynamicWeightedCrossEntropy(NUM_CLASSES)(z, y)
    assert torch.allclose(ours, ref_dwce(z, y, NUM_CLASSES))
    ce = F.cross_entropy(z, y, reduction="none")
    macro = torch.stack([ce[y == c].mean() for c in y.unique()]).mean()
    assert torch.allclose(ours, macro, atol=1e-6)


# ---------------- hooks ----------------

def test_train_logits_equal_dal_repo_baam():
    cfg, net, method, loader = setup()
    net.train()
    b = loader[0]
    torch.manual_seed(1)
    ours = method.train_logits(net, b)
    torch.manual_seed(1)
    emb = net.embed(b["image"])
    ref = ref_baam_logits(emb, net.arcface.kernel, b["class_id"], 4.0, 0.0, 0.2)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_predict_is_arcface_without_margin():
    cfg, net, method, loader = setup()
    net.eval()
    b = loader[0]
    with torch.no_grad():
        ours = method.predict(net, b)
        ref = net.arcface.cosine(net.embed(b["image"])) * 4.0
    assert torch.allclose(ours, ref)


def test_loss_is_dwce_and_logs_the_margin():
    cfg, net, method, loader = setup()
    net.train()
    b = loader[0]
    logits = method.train_logits(net, b)
    loss, extras = method.loss(logits, b)
    assert torch.allclose(loss, ref_dwce(logits, b["class_id"], NUM_CLASSES))
    assert set(extras) == {"margin"}
    assert torch.isclose(extras["margin"], baam_margins(b["class_id"], NUM_CLASSES).mean())


def test_step_runs_and_reaches_the_backbone():
    cfg, net, method, loader = setup()
    net.train()
    b = loader[0]
    loss, _ = method.loss(method.train_logits(net, b), b)
    loss.backward()
    assert net.backbone.conv1.weight.grad.abs().sum() > 0
    assert net.arcface.kernel.grad.abs().sum() > 0
