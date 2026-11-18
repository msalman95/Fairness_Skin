"""Tests for FairMoE: config section, MoEResNet18 (weight copy, routing, alpha_k, MI loss)
and the FairMoE method hooks. Run: python -m pytest tests/test_fairmoe.py
"""
import copy

import pandas as pd
import pytest
import torch
import yaml

from scripts import config as C
from scripts import engine as E
from scripts import methods as M
from scripts.models import MoEConv, MoEResNet18, build_backbone, moe_mi_loss

NUM_CLASSES = 8
CONFIGS = [f"fairmoe_{a}{v}_{sp}" for a in ("sex", "age") for v in ("", "_imgrouter")
           for sp in ("paper", "lesion8020")]


def raw(path):
    with open(f"configs/isic2019/{path}.yaml") as f:
        return yaml.safe_load(f)


def small_net(seed=0, use_group=True):
    torch.manual_seed(seed)
    net = build_backbone("resnet18", NUM_CLASSES, pretrained=False)
    return net, MoEResNet18(copy.deepcopy(net), use_group=use_group)


# ---------------- config ----------------
@pytest.mark.parametrize("path", CONFIGS)
def test_config_is_classsampler_baseline_plus_fairmoe(path):
    """Only name, method and the fairmoe section differ from the class-sampler baseline."""
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    parts = path.split("_")
    attr, split = parts[1], parts[-1]
    router_input = "image" if "imgrouter" in parts else "image+group"
    assert cfg["fairmoe"] == {"attr": attr, "mi_weight": 0.01, "router_input": router_input}
    ours, base = raw(path), raw(f"baseline_classsampler_{split}")
    for c in (ours, base):
        for k in ("name", "method", "fairmoe"):
            c.pop(k, None)
    assert ours == base


@pytest.mark.parametrize("change, msg", [
    (("attr", "skin"), "fairmoe.attr"),
    (("mi_weight", -1.0), "mi_weight"),
    (("router_input", "group"), "router_input"),
])
def test_config_errors(change, msg):
    cfg = raw("fairmoe_sex_paper")
    cfg["fairmoe"][change[0]] = change[1]
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


# ---------------- model ----------------
def test_experts_copy_the_conv_weight_and_have_their_own_bias():
    net, moe = small_net()
    assert len(moe.moe_convs) == 16
    for name in ("layer1.0.conv1", "layer4.1.conv2"):
        src, m = net.get_submodule(name), moe.get_submodule(name)
        assert all(torch.equal(e.weight, src.weight) for e in m.experts)
        assert all(e.bias is not None for e in m.experts)
        assert not torch.equal(m.experts[0].bias, m.experts[1].bias)   # random, as official


def test_zero_bias_is_the_plain_net():
    """With all expert biases at 0 the experts are the original conv, so any routing gives
    the plain ResNet18 output."""
    net, moe = small_net()
    for m in moe.moe_convs:
        for e in m.experts:
            e.bias.data.zero_()
    net.eval(); moe.eval()
    x = torch.randn(4, 3, 112, 112)
    with torch.no_grad():
        ref = net(x)
        for g in ([0, 0, 1, 1], [1, 1, 1, 1]):
            assert torch.allclose(moe(x, torch.tensor(g)), ref, atol=1e-5)


def test_alpha_updates_only_in_train_mode():
    _, moe = small_net()
    x, g = torch.randn(5, 3, 112, 112), torch.tensor([0, 0, 0, 1, 1])
    moe.train()
    moe(x, g)
    m = moe.moe_convs[0]
    assert torch.allclose(m.alpha_k, 1.0 / (torch.tensor([3.0, 2.0]) + 1e-6))
    assert moe.mi_loss().requires_grad
    state = {k: v.clone() for k, v in moe.state_dict().items()}
    moe.eval()
    with torch.no_grad():
        moe(x[:2], torch.tensor([1, 1]))
    for k, v in moe.state_dict().items():                    # nothing changes at test time
        assert torch.equal(v, state[k]), k
    assert float(moe.mi_loss()) == 0.0


def test_router_weights_use_alpha_and_sum_to_one():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(4, 6, 3, padding=1, bias=False)
    m = MoEConv(conv).eval()
    m.alpha_k = torch.tensor([1.0, 3.0])
    x, g = torch.randn(3, 4, 5, 5), torch.tensor([0, 1, 1])
    out = m(x, g)
    s = m.router(torch.cat([x.mean(dim=(2, 3)), g.view(-1, 1).float()], dim=1)) * torch.tensor([1.0, 3.0])
    w = s / (s.sum(1, keepdim=True) + 1e-6)
    assert torch.allclose(m.weights, w) and torch.allclose(w.sum(1), torch.ones(3), atol=1e-5)
    ref = w[:, 0, None, None, None] * m.experts[0](x) + w[:, 1, None, None, None] * m.experts[1](x)
    assert torch.allclose(out, ref, atol=1e-6)


def official_mi(scores_soft, sensitive_attribute, n_experts):
    """calculate_mi_loss of github.com/Gracellgg/FairMoE model.py (754799e)."""
    batch_size = scores_soft.size(0)
    joint_prob = torch.zeros(n_experts, n_experts)
    for i in range(n_experts):
        for j in range(n_experts):
            mask = (sensitive_attribute == i)
            joint_prob[i, j] = (scores_soft[mask, j].sum() / batch_size)
    p_c = joint_prob.sum(dim=1, keepdim=True)
    p_e = joint_prob.sum(dim=0, keepdim=True)
    eps = 1e-10
    mi = torch.sum(joint_prob * torch.log((joint_prob + eps) / (p_c * p_e + eps)))
    return -mi


@pytest.mark.parametrize("seed", range(3))
def test_mi_loss_matches_official(seed):
    torch.manual_seed(seed)
    w = torch.softmax(torch.randn(16, 2), dim=1)
    g = torch.randint(0, 2, (16,))
    assert torch.allclose(moe_mi_loss(w, g, 2), official_mi(w, g, 2), atol=1e-6)


def test_mi_loss_is_lowest_for_one_expert_per_group():
    g = torch.tensor([0, 0, 1, 1])
    split = moe_mi_loss(torch.eye(2)[g], g, 2)
    same = moe_mi_loss(torch.full((4, 2), 0.5), g, 2)
    assert float(split) < float(same) <= 1e-6                  # -log 2 vs 0


def test_group_out_of_range():
    _, moe = small_net()
    with pytest.raises(ValueError, match="group must be"):
        moe(torch.randn(2, 3, 112, 112), torch.tensor([0, 2]))


# ---------------- method ----------------
def method_and_net(path="fairmoe_age_paper"):
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    train_df = pd.DataFrame({"class_id": list(range(NUM_CLASSES)) * 2})
    torch.manual_seed(0)
    return cfg, M.get_method(cfg, "cpu", train_df), E.build_model(cfg, pretrained=False)


def batch(n=6):
    torch.manual_seed(1)
    return {"image": torch.randn(n, 3, 112, 112), "class_id": torch.randint(0, NUM_CLASSES, (n,)),
            "age_binary": torch.tensor([0, 1] * (n // 2)), "sex_binary": torch.tensor([1, 0] * (n // 2))}


def test_build_model_and_checkpoint_keep_alpha(tmp_path):
    cfg, method, net = method_and_net()
    assert isinstance(net, MoEResNet18) and net.n_experts == 2
    net.train()
    method.loss(method.train_logits(net, batch()), batch())
    torch.save(net.state_dict(), tmp_path / "m.pt")
    other = E.build_model(cfg, pretrained=False)
    other.load_state_dict(torch.load(tmp_path / "m.pt"))
    assert torch.equal(other.moe_convs[3].alpha_k, net.moe_convs[3].alpha_k)


def test_loss_is_ce_plus_weighted_mi():
    cfg, method, net = method_and_net()
    net.train()
    b = batch()
    loss, extra = method.loss(method.train_logits(net, b), b)
    assert set(extra) == {"ce", "mi"}
    assert torch.allclose(loss, extra["ce"] + 0.01 * extra["mi"])
    loss.backward()
    assert net.moe_convs[0].router[0].weight.grad is not None


def test_predict_uses_the_group_of_fairmoe_attr():
    _, method, net = method_and_net("fairmoe_age_paper")
    net.eval()
    b = batch()
    with torch.no_grad():
        a = method.predict(net, b)
        b2 = dict(b, age_binary=1 - b["age_binary"])
        assert not torch.allclose(a, method.predict(net, b2))
        b3 = dict(b, sex_binary=1 - b["sex_binary"])           # other axis: no change
        assert torch.equal(a, method.predict(net, b3))


def fake_loader(n=24, batch=8):
    torch.manual_seed(2)
    rows = [{"image": torch.randn(3, 64, 64), "class_id": i % NUM_CLASSES,
             "sex_binary": i % 2, "age_binary": (i // 2) % 2} for i in range(n)]
    return torch.utils.data.DataLoader(rows, batch_size=batch)


def test_train_one_epoch_and_evaluate():
    """train.py's epoch logs ce and mi; engine.evaluate (val and test.py) routes by the group
    and changes no buffer."""
    import train as T
    cfg, method, net = method_and_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    tr = T.train_one_epoch(net, fake_loader(), opt, method, 0, "cpu")
    assert list(tr) == ["loss", "ce", "mi"]
    assert abs(tr["loss"] - (tr["ce"] + 0.01 * tr["mi"])) < 1e-5
    state = {k: v.clone() for k, v in net.state_dict().items()}
    m, _ = E.evaluate(net, fake_loader(), cfg, torch.device("cpu"), predict=method.predict)
    assert "age/worst_group_BAcc" in m
    for k, v in net.state_dict().items():
        assert torch.equal(v, state[k]), k


# ---------------- image-only router (fairmoe.router_input: image) ----------------
def test_image_only_router_has_no_group_input():
    _, with_g = small_net(use_group=True)
    _, img = small_net(use_group=False)
    for a, b in zip(with_g.moe_convs, img.moe_convs):
        assert a.router[0].in_features == b.router[0].in_features + 1
    # image+group keeps the old state dict (old checkpoints still load)
    assert {k: v.shape for k, v in with_g.state_dict().items()} == \
           {k: v.shape for k, v in MoEResNet18(build_backbone("resnet18", NUM_CLASSES, pretrained=False)).state_dict().items()}


def test_image_only_router_ignores_the_group_in_eval_but_uses_it_in_training():
    _, moe = small_net(use_group=False)
    x = torch.randn(4, 3, 112, 112)
    moe.eval()
    with torch.no_grad():
        a = moe(x, torch.tensor([0, 0, 1, 1]))
        assert torch.equal(a, moe(x, torch.tensor([1, 1, 1, 0])))
    moe.train()
    moe(x, torch.tensor([0, 1, 1, 1]))                        # alpha_k and MI use the group
    assert torch.allclose(moe.moe_convs[0].alpha_k, 1.0 / (torch.tensor([1.0, 3.0]) + 1e-6))
    assert moe.mi_loss().requires_grad


def test_image_only_router_weights():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(4, 6, 3, padding=1, bias=False)
    m = MoEConv(conv, use_group=False).eval()
    m.alpha_k = torch.tensor([1.0, 3.0])
    x = torch.randn(3, 4, 5, 5)
    m(x, torch.tensor([0, 1, 1]))
    s = m.router(x.mean(dim=(2, 3))) * torch.tensor([1.0, 3.0])
    assert torch.allclose(m.weights, s / (s.sum(1, keepdim=True) + 1e-6))


def test_image_only_method_predict_does_not_use_the_label():
    cfg, method, net = method_and_net("fairmoe_age_imgrouter_paper")
    assert not net.use_group and not method.use_group
    net.eval()
    b = batch()
    with torch.no_grad():
        a = method.predict(net, b)
        assert torch.equal(a, method.predict(net, dict(b, age_binary=1 - b["age_binary"])))
    net.train()                                               # training: real labels for alpha_k / MI
    b2 = dict(b, age_binary=torch.tensor([0, 0, 0, 0, 0, 1]))
    loss, extra = method.loss(method.train_logits(net, b2), b2)
    assert torch.allclose(net.moe_convs[0].alpha_k, 1.0 / (torch.tensor([5.0, 1.0]) + 1e-6))
    loss.backward()
    assert net.moe_convs[0].router[0].weight.grad is not None


def test_image_only_train_one_epoch_and_evaluate():
    import train as T
    cfg, method, net = method_and_net("fairmoe_age_imgrouter_paper")
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    tr = T.train_one_epoch(net, fake_loader(), opt, method, 0, "cpu")
    assert list(tr) == ["loss", "ce", "mi"]
    m, _ = E.evaluate(net, fake_loader(), cfg, torch.device("cpu"), predict=method.predict)
    assert "age/EqOpp1_abs" in m
