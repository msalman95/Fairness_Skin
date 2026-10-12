"""Tests for the ArcFace config, build_model and the ArcFace method hooks.
Run: python -m pytest tests/test_arcface.py
"""
import copy

import pandas as pd
import pytest
import torch
import yaml

import train as T
from scripts import config as C
from scripts import engine as E
from scripts.methods import get_method
from scripts.models import ArcFaceModel

NUM_CLASSES = 8
CONFIGS = ["arcface_paper", "arcface_lesion8020"]


def raw(path):
    with open(f"configs/isic2019/{path}.yaml") as f:
        return yaml.safe_load(f)


def fake_loader(n_batches=2, bs=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"image": torch.randn(bs, 3, 32, 32, generator=g),
             "class_id": torch.arange(bs) % NUM_CLASSES,
             "sex_binary": torch.arange(bs) % 2,
             "age_binary": (torch.arange(bs) // 2) % 2} for _ in range(n_batches)]


@pytest.mark.parametrize("path", CONFIGS)
def test_config_is_classsampler_baseline_plus_arcface(path):
    """Only name, method and the arcface section differ from the class-sampler baseline."""
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    assert cfg["arcface"] == {"s": 4.0, "m": 0.1, "embedding_dim": 128, "dropout": 0.2, "subcenters": 1}
    base = raw(path.replace("arcface", "baseline_classsampler"))
    ours = raw(path)
    assert ours.pop("arcface") and ours.pop("name") == path and ours.pop("method") == "ArcFace"
    base.pop("name"); base.pop("method")
    assert ours == base


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("arcface"), "missing keys"),
    (lambda c: c["arcface"].pop("m"), "missing keys"),
    (lambda c: c["arcface"].update(dropout=1.0), "arcface.dropout"),
    (lambda c: c["arcface"].pop("subcenters"), "missing keys"),
    (lambda c: c["arcface"].update(subcenters=0), "arcface.subcenters"),
    (lambda c: c["arcface"].update(subcenters=2.0), "arcface.subcenters"),
])
def test_config_errors(change, msg):
    cfg = raw("arcface_paper")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_arcface_section_only_for_arcface():
    cfg = raw("arcface_paper")
    cfg["method"] = "Vanilla"
    with pytest.raises(ValueError, match="unknown keys"):
        C.validate(cfg)


@pytest.mark.parametrize("arch", ["resnet18", "vgg11_bn"])
def test_build_model_dispatch(arch):
    cfg = C.load_config("configs/isic2019/arcface_paper.yaml", [f"model.arch={arch}"])
    net = E.build_model(cfg, pretrained=False)
    assert isinstance(net, ArcFaceModel)
    assert net.arcface.s == 4.0 and net.arcface.m == 0.1 and net.arcface.kernel.shape == (128, NUM_CLASSES)
    assert not isinstance(E.build_model(C.load_config("configs/isic2019/baseline_paper.yaml"),
                                        pretrained=False), ArcFaceModel)


def test_train_one_epoch_passes_labels():
    cfg = C.load_config("configs/isic2019/arcface_paper.yaml")
    torch.manual_seed(0)
    net = E.build_model(cfg, pretrained=False)
    seen = []
    orig = net.forward
    net.forward = lambda x, labels=None: (seen.append(labels is not None), orig(x, labels))[1]
    kernel0 = net.arcface.kernel.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    method = get_method(cfg, "cpu", pd.DataFrame({"class_id": range(NUM_CLASSES)}))
    tr = T.train_one_epoch(net, fake_loader(), opt, method, 0, "cpu")
    assert seen == [True, True] and list(tr) == ["loss"] and torch.isfinite(torch.tensor(tr["loss"]))
    assert not torch.equal(kernel0, net.arcface.kernel)


def test_evaluate_uses_no_margin():
    cfg = C.load_config("configs/isic2019/arcface_paper.yaml")
    torch.manual_seed(0)
    net = E.build_model(cfg, pretrained=False).eval()
    loader = fake_loader()
    m, _ = E.evaluate(net, loader, cfg, torch.device("cpu"), predict=get_method(cfg, "cpu").predict)
    with torch.no_grad():
        pred = torch.cat([(net.arcface.s * net.arcface.cosine(net.embed(b["image"]))).argmax(1)
                          for b in loader])
    lab = torch.cat([b["class_id"] for b in loader])
    assert m["Accuracy"] == round(float((pred == lab).float().mean()), 4)


# ---------------- Sub-center ArcFace ----------------

@pytest.mark.parametrize("split", ["paper", "lesion8020"])
def test_subcenter_configs_differ_only_in_name_and_subcenters(split):
    ours, base = raw(f"arcface_subcenter_cb_{split}"), raw(f"arcface_cb_{split}")
    assert ours.pop("name") == f"arcface_subcenter_cb_{split}" and base.pop("name")
    assert ours["arcface"].pop("subcenters") == 3 and base["arcface"].pop("subcenters") == 1
    assert ours == base


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_subcenter_out_dir_log_row_and_model(k):
    cfg = C.load_config("configs/isic2019/arcface_subcenter_cb_paper.yaml", [f"arcface.subcenters={k}"])
    assert C.out_dir(cfg) == f"outputs/isic2019/paper/arcface_subcenter_cb_paper/K{k}"
    assert E.run_meta(cfg)["subcenters"] == k
    assert E.build_model(cfg, pretrained=False).arcface.kernel.shape == (128, 8 * k)


def test_subcenters_1_keeps_old_out_dir_and_log_row():
    cfg = C.load_config("configs/isic2019/arcface_cb_paper.yaml")
    assert C.out_dir(cfg) == "outputs/isic2019/paper/arcface_cb_paper"
    assert "subcenters" not in E.run_meta(cfg)
