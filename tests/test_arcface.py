"""Tests for the ArcFace config, build_model and the ArcFace method hooks, Sub-center ArcFace,
and OT-CFA (ArcFace + Gaussian OT counterfactual features).
Run: python -m pytest tests/test_arcface.py
"""
import copy
import os
import sys

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

import test as TE
import train as T
from scripts import config as C
from scripts import engine as E
from scripts import methods as M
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


# ---------------- OT-CFA ----------------

OT_CONFIG = "configs/isic2019/otcfa_cb_lesion8020.yaml"


def ot_cfg(*sets, **otcfa):
    cfg = C.load_config(OT_CONFIG, ["device=cpu", *sets])
    cfg["otcfa"].update(otcfa)
    return cfg


def ot_loader(n_batches=3, bs=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"image": torch.randn(bs, 3, 32, 32, generator=g),
             "class_id": torch.arange(bs) % NUM_CLASSES,
             "sex_binary": (torch.arange(bs) // NUM_CLASSES) % 2,
             "age_binary": torch.randint(0, 2, (bs,), generator=g)} for _ in range(n_batches)]


def ot_train_df(loader):
    return pd.DataFrame({"class_id": torch.cat([b["class_id"] for b in loader]).numpy()})


def spd(d, gen):
    X = torch.randn(d, d, generator=gen, dtype=torch.float64)
    return X @ X.T / d + 0.1 * torch.eye(d, dtype=torch.float64)


def test_otcfa_group_ids_joint_and_unknown():
    batch = {"sex_binary": torch.tensor([0, 1, 0, 1, -1, 1]), "age_binary": torch.tensor([0, 0, 1, 1, 1, 2])}
    assert M.group_ids(batch, ["sex_binary", "age_binary"], [2, 2]).tolist() == [0, 2, 1, 3, -1, -1]
    assert M.group_ids(batch, ["sex_binary"], [2]).tolist() == [0, 1, 0, 1, -1, 1]


def test_otcfa_cell_stats_kappa0_is_raw():
    gen = torch.Generator().manual_seed(0)
    h = torch.randn(200, 5, generator=gen, dtype=torch.float64)
    y, g = torch.arange(200) % 2, (torch.arange(200) // 2) % 3
    st = M.cell_stats(h, y, g, 2, 3, kappa=0.0, eps=1e-3)
    for c in range(2):
        for k in range(3):
            x = h[(y == c) & (g == k)]
            assert torch.allclose(st["mu"][c, k], x.mean(0))
            cov = torch.cov(x.T, correction=0) + 1e-3 * torch.eye(5, dtype=torch.float64)
            assert torch.allclose(st["Sigma"][c, k], cov)
    assert st["n"].sum() == 200


def test_otcfa_cell_stats_empty_cell_gets_pooled_values():
    gen = torch.Generator().manual_seed(1)
    h = torch.randn(3000, 4, generator=gen, dtype=torch.float64)
    y, g = torch.arange(3000) % 3, (torch.arange(3000) // 3) % 2
    drop = (y == 2) & (g == 1)                                          # class 2 has no group 1 image
    h, y, g = h[~drop], y[~drop], g[~drop]
    h[g == 1] += 2.0                                                    # group 1 offset in the other classes
    h[y == 2] += 5.0
    for kappa in (0.0, 10.0):
        st = M.cell_stats(h, y, g, 3, 2, kappa=kappa, eps=1e-3)
        assert torch.allclose(st["mu"][2, 1], st["alpha"][2] + st["beta"][1])
        r = h[y == 2] - h[y == 2].mean(0)
        assert torch.allclose(st["Sigma"][2, 1], r.T @ r / len(r) + 1e-3 * torch.eye(4, dtype=torch.float64))
    # the group offset is not biased by the class with one group only
    assert torch.allclose(st["beta"][1] - st["beta"][0], torch.full((4,), 2.0, dtype=torch.float64), atol=0.15)
    assert torch.allclose(st["mu"][2, 1] - h[y == 2].mean(0), torch.full((4,), 2.0, dtype=torch.float64), atol=0.15)


@pytest.mark.parametrize("unbalanced", [False, True])
def test_otcfa_additive_fit_exact_on_additive_means(unbalanced):
    """Exact on additive means, also for a strongly unbalanced design (100 backfitting
    iterations left an error of about 4e-2 on this design) and with empty cells."""
    gen = torch.Generator().manual_seed(6)
    a, b = torch.randn(4, 3, generator=gen, dtype=torch.float64), torch.randn(4, 3, generator=gen, dtype=torch.float64)
    if unbalanced:
        n = torch.tensor([[900, 10, 5, 1], [5, 800, 20, 2], [1, 2, 3, 500], [300, 300, 0, 0]], dtype=torch.float64)
    else:
        n = torch.randint(1, 50, (4, 4), generator=gen).double()
        n[0, 2] = 0                                                      # empty cell
    alpha, beta = M.additive_fit(a[:, None] + b[None], n)
    assert torch.allclose(alpha[:, None] + beta[None], a[:, None] + b[None], atol=1e-8)
    assert torch.allclose((n.sum(0)[:, None] * beta).sum(0), torch.zeros(3, dtype=torch.float64), atol=1e-8)


def test_otcfa_additive_fit_group_without_image_is_zero():
    n = torch.tensor([[5.0, 3.0, 0.0], [2.0, 7.0, 0.0]])
    alpha, beta = M.additive_fit(torch.randn(2, 3, 4, dtype=torch.float64), n.double())
    assert torch.equal(beta[2], torch.zeros(4, dtype=torch.float64))


def test_otcfa_cell_stats_large_kappa_goes_to_prior():
    gen = torch.Generator().manual_seed(2)
    h = torch.randn(400, 3, generator=gen, dtype=torch.float64)
    y, g = torch.arange(400) % 2, (torch.arange(400) // 2) % 2
    st = M.cell_stats(h, y, g, 2, 2, kappa=1e9, eps=1e-3)
    assert torch.allclose(st["mu"], st["alpha"][:, None] + st["beta"][None], atol=1e-6)
    assert torch.allclose(st["Sigma"][:, 0], st["Sigma"][:, 1], atol=1e-6)


def test_otcfa_cell_stats_skips_unknown_and_stops_on_empty_class():
    h = torch.randn(10, 2, dtype=torch.float64)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    g = torch.tensor([0, 1, 0, 1, 0, 1, -1, -1, -1, -1])
    assert M.cell_stats(h, y, g, 2, 2, 0.0, 1e-3)["n"].sum() == 6
    with pytest.raises(ValueError, match="no image with a known group"):
        M.cell_stats(h, y, g.masked_fill(y == 1, -1), 2, 2, 0.0, 1e-3)


def test_otcfa_full_map_pushes_gaussian_onto_target():
    """A S_a A = S_b and A symmetric positive definite (the W2-optimal linear map),
    and sampled points get the target mean and covariance."""
    gen = torch.Generator().manual_seed(3)
    d, C_, G = 6, 2, 3
    sigma = torch.stack([torch.stack([spd(d, gen) for _ in range(G)]) for _ in range(C_)])
    A = M.gaussian_ot_maps(sigma, "full")
    assert A.shape == (C_, G, G, d, d)
    for c in range(C_):
        for a in range(G):
            for b in range(G):
                Mab = A[c, a, b]
                assert torch.allclose(Mab @ sigma[c, a] @ Mab, sigma[c, b], atol=1e-8)
                assert torch.allclose(Mab, Mab.T) and torch.linalg.eigvalsh(Mab).min() > 0
            assert torch.allclose(A[c, a, a], torch.eye(d, dtype=torch.float64), atol=1e-8)
    mu = torch.randn(C_, G, d, generator=gen, dtype=torch.float64)
    L = torch.linalg.cholesky(sigma[1, 0])
    x = mu[1, 0] + torch.randn(200000, d, generator=gen, dtype=torch.float64) @ L.T
    n = len(x)
    t = M.transport(x, torch.ones(n, dtype=torch.long), torch.zeros(n, dtype=torch.long),
                    torch.full((n,), 2), mu, A)
    assert torch.allclose(t.mean(0), mu[1, 2], atol=0.02)
    assert torch.allclose(torch.cov(t.T), sigma[1, 2], atol=0.03)


def test_otcfa_full_map_is_minimal_movement():
    """Among maps that push N(0, S_a) onto N(0, S_b), the OT map moves points the least:
    compare with the whitening-colouring map S_b^(1/2) S_a^(-1/2) (also a valid push-forward)."""
    gen = torch.Generator().manual_seed(4)
    d = 5
    eye = torch.eye(d, dtype=torch.float64)
    sigma = torch.stack([spd(d, gen), spd(d, gen)])[None]
    A = M.gaussian_ot_maps(sigma, "full")[0, 0, 1]
    B = M._sym_pow(sigma[0, 1], 0.5) @ M._sym_pow(sigma[0, 0], -0.5)
    cost = lambda X: torch.trace((X - eye) @ sigma[0, 0] @ (X - eye).T)
    assert torch.allclose(B @ sigma[0, 0] @ B.T, sigma[0, 1], atol=1e-8)
    assert cost(A) <= cost(B) + 1e-10


def test_otcfa_diag_and_mean_maps():
    gen = torch.Generator().manual_seed(5)
    sigma = torch.diag_embed(torch.rand(2, 2, 4, generator=gen, dtype=torch.float64) + 0.1)
    A = M.gaussian_ot_maps(sigma, "diag")
    sd = torch.diagonal(sigma, dim1=-2, dim2=-1).sqrt()
    assert torch.allclose(A[1, 0, 1], sd[1, 1] / sd[1, 0])
    full = M.gaussian_ot_maps(sigma, "full")                            # diagonal Gaussians: same map
    assert torch.allclose(torch.diag_embed(A), full, atol=1e-8)
    assert M.gaussian_ot_maps(sigma, "mean") is None
    mu = torch.randn(2, 2, 4, generator=gen, dtype=torch.float64)
    h = torch.randn(3, 4, dtype=torch.float64)
    one, zero = torch.ones(3, dtype=torch.long), torch.zeros(3, dtype=torch.long)
    assert torch.allclose(M.transport(h, one, zero, one, mu, None), h - mu[1, 0] + mu[1, 1])


def test_otcfa_cf_pairs_and_cell_ok():
    y, g = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 2, -1, 1])
    rows, ga, gb = M.cf_pairs(y, g, 3)
    assert rows.tolist() == [0, 0, 1, 1, 3, 3]
    assert ga.tolist() == [0, 0, 2, 2, 1, 1]
    assert gb.tolist() == [1, 2, 0, 1, 2, 0]
    ok = torch.ones(2, 3, dtype=torch.bool)
    ok[1, 2] = False                                                     # cell (class 1, group 2): too small
    rows, ga, gb = M.cf_pairs(y, g, 3, ok)
    assert rows.tolist() == [0, 0, 3]                                    # row 1 is its source, row 3 its target
    assert list(zip(ga.tolist(), gb.tolist())) == [(0, 1), (0, 2), (1, 0)]


def test_otcfa_permute_groups_keeps_cell_sizes():
    y = torch.arange(400) % 4
    g = torch.randint(0, 3, (400,), generator=torch.Generator().manual_seed(0))
    g[:10] = -1
    p = M.permute_groups(y, g, torch.Generator().manual_seed(1))
    assert torch.equal(p[:10], g[:10]) and not torch.equal(p, g)
    for c in range(4):
        assert torch.equal(torch.bincount(p[(y == c) & (p >= 0)], minlength=3),
                           torch.bincount(g[(y == c) & (g >= 0)], minlength=3))


def ot_setup(lam=1.0, seed=0, **otcfa):
    cfg = ot_cfg(lam=lam, warmup=0, **{"min_cell": 0, **otcfa})
    loader = ot_loader()
    torch.manual_seed(seed)
    net = E.build_model(cfg, pretrained=False)
    method = get_method(cfg, "cpu", ot_train_df(loader))
    return cfg, net, method, {"train": loader, "train_eval": ot_loader(seed=1)}


def ot_step(net, method, loaders, tmp_path):
    method.start_epoch(net, loaders, str(tmp_path), 0)
    net.train()
    batch = loaders["train"][0]
    return method.loss(method.train_logits(net, batch), batch)


def test_otcfa_build_model_is_arcface_without_subcenters():
    cfg = ot_cfg()
    net = E.build_model(cfg, pretrained=False)
    assert isinstance(net, ArcFaceModel) and net.arcface.subcenters == 1
    assert get_method(cfg, "cpu").needs_train_eval


def test_otcfa_lam0_is_exactly_arcface_cb(tmp_path):
    """lam = 0: same loss as ArcFace + CB, no statistics pass, same RNG stream."""
    cfg, net, method, loaders = ot_setup(lam=0.0)
    acfg = C.load_config("configs/isic2019/arcface_cb_lesion8020.yaml", ["device=cpu"])
    torch.manual_seed(0)
    anet = E.build_model(acfg, pretrained=False)
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), anet.state_dict().values()))
    amethod = get_method(acfg, "cpu", ot_train_df(loaders["train"]))
    torch.manual_seed(7)
    loss, extra = ot_step(net, method, loaders, tmp_path)
    r1 = torch.rand(3)
    torch.manual_seed(7)
    anet.train()
    batch = loaders["train"][0]
    aloss, _ = amethod.loss(amethod.train_logits(anet, batch), batch)
    assert torch.equal(loss, aloss) and torch.equal(r1, torch.rand(3))
    assert method.mu is None and extra["cf"] == 0


@pytest.mark.parametrize("null_map", [False, True])
def test_otcfa_start_epoch_keeps_rng_and_mode(tmp_path, null_map):
    cfg, net, method, loaders = ot_setup(null_map=null_map)
    net.train()
    torch.manual_seed(3)
    assert method.start_epoch(net, loaders, str(tmp_path), 0) is False
    after = torch.rand(3)
    torch.manual_seed(3)
    assert torch.equal(after, torch.rand(3)) and net.training
    d = cfg["arcface"]["embedding_dim"]
    assert method.mu.shape == (NUM_CLASSES, 4, d) and method.A.shape == (NUM_CLASSES, 4, 4, d)   # diag
    saved = torch.load(tmp_path / f"otcfa_stats_seed{cfg['seed']}.pt")
    assert saved["n"].sum() == sum(len(b["class_id"]) for b in loaders["train_eval"])


def test_otcfa_null_changes_the_maps_not_the_cell_sizes(tmp_path):
    stats = {}
    for null_map in (False, True):
        cfg, net, method, loaders = ot_setup(null_map=null_map)
        method.start_epoch(net, loaders, str(tmp_path), 0)
        stats[null_map] = torch.load(tmp_path / f"otcfa_stats_seed{cfg['seed']}.pt")
    assert torch.equal(stats[False]["n"], stats[True]["n"])
    assert not torch.allclose(stats[False]["mu"], stats[True]["mu"])


@pytest.mark.parametrize("min_cell, rows", [(3, 16), (4, 0)])
def test_otcfa_min_cell_drops_small_cells(tmp_path, min_cell, rows):
    """The fake train_eval split has 3 images in every (class, sex) cell."""
    cfg, net, method, loaders = ot_setup(attrs=["sex"], min_cell=min_cell)
    method.start_epoch(net, loaders, str(tmp_path), 0)
    n = torch.load(tmp_path / f"otcfa_stats_seed{cfg['seed']}.pt")["n"]
    assert (n == 3).all() and torch.equal(method.cell_ok, n >= min_cell)
    net.train()
    method.train_logits(net, loaders["train"][0])
    assert (0 if method._cf is None else len(method._cf[1])) == rows


def test_otcfa_warmup_skips_term(tmp_path):
    cfg, net, method, loaders = ot_setup()
    cfg["otcfa"]["warmup"] = 2
    method.start_epoch(net, loaders, str(tmp_path), 1)
    assert method.mu is None
    method.start_epoch(net, loaders, str(tmp_path), 2)
    assert method.mu is not None


@pytest.mark.parametrize("cov", ["full", "diag", "mean"])
def test_otcfa_step_runs_and_cf_term_reaches_encoder(tmp_path, cov):
    cfg, net, method, loaders = ot_setup(cov=cov)
    loss, extra = ot_step(net, method, loaders, tmp_path)
    assert extra["cf"] > 0 and torch.isfinite(loss)
    assert torch.allclose(loss, extra["real"] + cfg["otcfa"]["lam"] * extra["cf"])
    logits, labels = method._cf
    assert len(labels) == 3 * len(loaders["train"][0]["class_id"])     # 4 groups: 3 counterfactuals per image
    net.zero_grad()
    method.criterion(logits, labels).backward()                          # counterfactual term only
    assert net.backbone.conv1.weight.grad.abs().sum() > 0
    assert net.arcface.kernel.grad.abs().sum() > 0


def test_otcfa_unknown_group_rows_are_skipped(tmp_path):
    cfg, net, method, loaders = ot_setup(attrs=["sex"])
    method.start_epoch(net, loaders, str(tmp_path), 0)
    batch = dict(loaders["train"][0])
    batch["sex_binary"] = batch["sex_binary"].clone()
    batch["sex_binary"][:4] = -1
    net.train()
    method.train_logits(net, batch)
    assert len(method._cf[1]) == len(batch["class_id"]) - 4             # 2 groups: 1 counterfactual per known image


def test_otcfa_cf_logits_match_manual_transport(tmp_path):
    cfg, net, method, loaders = ot_setup(attrs=["sex"], cov="full")
    method.start_epoch(net, loaders, str(tmp_path), 0)
    net.eval()                                                           # no dropout: same h twice
    batch = loaders["train"][0]
    method.train_logits(net, batch)
    with M.PreNorm(net) as store:
        net.embed(batch["image"])
    h, y, g = store["h"], batch["class_id"], batch["sex_binary"]
    hc = method.mu[y, 1 - g] + torch.einsum("rij,rj->ri", method.A[y, g, 1 - g], h - method.mu[y, g])
    want = net.arcface(F.normalize(hc, dim=1), y)
    assert torch.allclose(method._cf[0], want, atol=1e-5)


def test_otcfa_predict_needs_no_group():
    cfg, net, method, loaders = ot_setup()
    net.eval()
    batch = {"image": loaders["train"][0]["image"]}
    assert torch.equal(method.predict(net, batch), net(batch["image"]))


def test_otcfa_config_is_arcface_cb_plus_otcfa():
    ours, base = raw("otcfa_cb_lesion8020"), raw("arcface_cb_lesion8020")
    assert ours.pop("otcfa") and ours.pop("name") == "otcfa_cb_lesion8020" and ours.pop("method") == "OTCFA"
    base.pop("name"); base.pop("method"); base["arcface"].pop("subcenters")
    assert ours == base


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("otcfa"), "missing keys"),
    (lambda c: c["otcfa"].pop("null_map"), "missing keys"),
    (lambda c: c["arcface"].update(subcenters=1), "unknown keys"),
    (lambda c: c["otcfa"].update(attrs=[]), "otcfa.attrs"),
    (lambda c: c["otcfa"].update(attrs=["sex", "sex"]), "otcfa.attrs"),
    (lambda c: c["otcfa"].update(attrs=["skin_color"]), "otcfa.attrs"),
    (lambda c: c["otcfa"].update(attrs="sex"), "otcfa.attrs"),
    (lambda c: c["otcfa"].update(lam=-1), "otcfa: need"),
    (lambda c: c["otcfa"].update(eps=0), "otcfa: need"),
    (lambda c: c["otcfa"].update(cov="low_rank"), "otcfa.cov"),
    (lambda c: c["otcfa"].update(min_cell=-1), "otcfa.min_cell"),
    (lambda c: c["otcfa"].update(min_cell=2.5), "otcfa.min_cell"),
    (lambda c: c["otcfa"].update(null_map="yes"), "otcfa.null_map"),
    (lambda c: c["otcfa"].update(warmup=200), "otcfa.warmup"),
])
def test_otcfa_config_errors(change, msg):
    cfg = raw("otcfa_cb_lesion8020")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_otcfa_out_dir_and_log_row_have_the_settings():
    cfg = C.load_config(OT_CONFIG, ["otcfa.attrs=[sex]"])
    assert cfg["otcfa"]["attrs"] == ["sex"]
    assert C.out_dir(cfg) == "outputs/isic2019/lesion8020/otcfa_cb_lesion8020/sex_diag_lam1_k10_eps0.01_min10_w5"
    null = C.load_config(OT_CONFIG, ["otcfa.null_map=true", "otcfa.lam=0.3"])
    assert C.out_dir(null).endswith("/sex+age_diag_lam0.3_k10_eps0.01_min10_w5_null")
    row = E.run_meta(null)
    assert row["otcfa_attrs"] == "sex+age" and row["otcfa_lam"] == 0.3 and row["otcfa_null_map"] is True


def test_otcfa_train_and_test_run(tmp_path, monkeypatch):
    """train.py then test.py on fake data: no counterfactual term before the warmup, then a
    term > 0; all checkpoints and the statistics file are written; test.py reads them."""
    cfg = ot_cfg(f"output_root={tmp_path}", "train.epochs=4", "train.batch_size=16", "otcfa.warmup=1",
                 "otcfa.min_cell=0", "model.pretrained=false")       # fake cells have 1-2 images
    torch.manual_seed(2)
    data = [{"image": torch.randn(3, 64, 64), "class_id": i % NUM_CLASSES, "sex_binary": i % 2,
             "age_binary": (i // 3) % 2} for i in range(48)]
    loader = lambda: torch.utils.data.DataLoader(data, batch_size=16)

    class ValData(list):                  # lesion8020 val: train.py reads its df (lesion_id)
        df = pd.DataFrame({"lesion_id": [f"L{i % 24}" for i in range(48)],   # i, i+24: same
                           "class_id": [r["class_id"] for r in data],          # class, sex, age
                           "sex_binary": [r["sex_binary"] for r in data],
                           "age_binary": [r["age_binary"] for r in data]})
    val = torch.utils.data.DataLoader(ValData(data), batch_size=16)
    fake = {"train": loader(), "train_eval": loader(), "val": val, "hold_out_test_set": loader(),
            "train_df": pd.DataFrame({"class_id": [r["class_id"] for r in data]})}
    monkeypatch.setattr(E, "build_loaders", lambda c, train_eval=False: fake)
    monkeypatch.setattr(C, "from_args", lambda args: copy.deepcopy(cfg))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "x"])
    T.main()
    out = C.out_dir(cfg)
    with open(os.path.join(out, "log_seed42.txt")) as f:
        log = [yaml.safe_load(line) for line in f]
    assert log[0]["train/cf"] == 0 and all(r["train/cf"] > 0 for r in log[1:])
    assert all(r["otcfa_cov"] == "diag" for r in log)
    assert "val/Accuracy" in log[0] and "val_lesion/Accuracy" in log[0]   # lesion8020: both
    assert os.path.exists(os.path.join(out, "otcfa_stats_seed42.pt"))
    for name in E.select_keys(cfg):
        assert os.path.exists(os.path.join(out, f"{name}_seed42.pth"))
    monkeypatch.setattr(sys, "argv", ["test.py", "--config", "x"])
    TE.main()
    assert os.path.exists(os.path.join(out, "test_seed42.txt"))
