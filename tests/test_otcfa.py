"""OT-CFA shared / pooled maps (otcfa.cov: shared, pooled_mean, pooled_full, random_shift).
The tests of the per-cell options (mean, diag, full) are in test_arcface.py."""
import copy
import json
import math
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

NUM_CLASSES = 8
SHIFT_CONFIGS = {"shared": "otcfa_shared_cb_lesion8020", "pooled_mean": "otcfa_pooled_mean_cb_lesion8020",
                 "pooled_full": "otcfa_pooled_full_cb_lesion8020",
                 "random_shift": "otcfa_random_shift_cb_lesion8020"}
COVS = list(SHIFT_CONFIGS)


def raw(name):
    with open(f"configs/isic2019/{name}.yaml") as f:
        return yaml.safe_load(f)


def shift_cfg(cov, *sets):
    return C.load_config(f"configs/isic2019/{SHIFT_CONFIGS[cov]}.yaml", ["device=cpu", *sets])


def cells(n_per_cell, dim=6, G=2, C_=3, seed=0, group_offset=None, class_mix=None):
    """Features with a known cell mean (class c: 3 * e_c; group b: + group_offset[b])."""
    g = torch.Generator().manual_seed(seed)
    H, Y, Gs = [], [], []
    for c in range(C_):
        for b in range(G):
            n = n_per_cell[c][b] if isinstance(n_per_cell, list) else n_per_cell
            mean = torch.zeros(dim, dtype=torch.float64)
            mean[c] = 3.0
            if group_offset is not None:
                mean = mean + group_offset[b]
            H.append(mean + torch.randn(n, dim, generator=g, dtype=torch.float64))
            Y.append(torch.full((n,), c)); Gs.append(torch.full((n,), b))
    return torch.cat(H), torch.cat(Y), torch.cat(Gs)


def manual_t(h, y, g, a, b, C_):
    num = den = 0
    for c in range(C_):
        ha, hb = h[(y == c) & (g == a)], h[(y == c) & (g == b)]
        w = len(ha) * len(hb) / (len(ha) + len(hb))
        num = num + w * (hb.mean(0) - ha.mean(0)); den += w
    return num / den


# ---------------- config ----------------

@pytest.mark.parametrize("cov", COVS)
def test_shift_configs_are_otcfa_with_only_their_keys(cov):
    ours, base = raw(SHIFT_CONFIGS[cov]), raw("otcfa_cb_lesion8020")
    o = ours.pop("otcfa")
    expect = {"attrs", "lam", "cov", "warmup"} | set(C.OTCFA_COV_KEYS[cov])
    assert set(o) == expect and o["cov"] == cov and o["attrs"] == ["age"] and o["lam"] == 1.0 and o["warmup"] == 5
    if "shift_kappa" in o:
        assert o["shift_kappa"] == 300
    assert ours.pop("name") == SHIFT_CONFIGS[cov]
    base.pop("otcfa"); base.pop("name")
    assert ours == base                                     # everything else as otcfa_cb (= arcface_cb settings)
    cfg = shift_cfg(cov)
    assert cfg["arcface"]["embedding_dim"] == 256 and cfg["metrics"]["save_per_class_tpr"] is True


@pytest.mark.parametrize("cov, change, msg", [
    ("shared", lambda o: o.update(kappa=10), "unknown keys"),
    ("shared", lambda o: o.update(shift_kappa=300), "unknown keys"),
    ("shared", lambda o: o.update(eps=0.01), "unknown keys"),
    ("shared", lambda o: o.update(min_cell=10), "unknown keys"),
    ("shared", lambda o: o.update(null_map=False), "unknown keys"),
    ("pooled_mean", lambda o: o.update(eps=0.01), "unknown keys"),
    ("pooled_mean", lambda o: o.pop("shift_kappa"), "missing keys"),
    ("pooled_full", lambda o: o.pop("eps"), "missing keys"),
    ("pooled_full", lambda o: o.update(kappa=10), "unknown keys"),
    ("pooled_full", lambda o: o.update(shift_kappa=-1), "shift_kappa >= 0"),
    ("pooled_full", lambda o: o.update(eps=0), "eps > 0"),
    ("random_shift", lambda o: o.update(warmup=0), "otcfa.warmup"),
    ("shared", lambda o: o.update(cov="pooled"), "otcfa.cov"),
])
def test_shift_config_errors(cov, change, msg):
    cfg = raw(SHIFT_CONFIGS[cov])
    change(cfg["otcfa"])
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_old_otcfa_config_and_tag_unchanged():
    cfg = C.load_config("configs/isic2019/otcfa_cb_lesion8020.yaml")
    assert set(cfg["otcfa"]) == {"attrs", "lam", "kappa", "eps", "cov", "min_cell", "null_map", "warmup"}
    assert C.otcfa_tag(cfg) == "sex+age_diag_lam1_k10_eps0.01_min10_w5"
    with pytest.raises(ValueError, match="otcfa.warmup"):
        C.load_config("configs/isic2019/otcfa_cb_lesion8020.yaml", ["otcfa.warmup=-1"])
    assert C.load_config("configs/isic2019/otcfa_cb_lesion8020.yaml", ["otcfa.warmup=0"])["otcfa"]["warmup"] == 0


@pytest.mark.parametrize("cov, tag", [("pooled_full", "age_pooled_full_lam1_sk300_eps0.01_w5"),
                                      ("pooled_mean", "age_pooled_mean_lam1_sk300_w5"),
                                      ("shared", "age_shared_lam1_w5"),
                                      ("random_shift", "age_random_shift_lam1_w5")])
def test_shift_tags(cov, tag):
    cfg = shift_cfg(cov)
    assert C.out_dir(cfg) == f"outputs/isic2019/lesion8020/{SHIFT_CONFIGS[cov]}/{tag}"
    row = E.run_meta(cfg, epoch=0)
    assert row["otcfa_cov"] == cov and "otcfa_kappa" not in row


# ---------------- statistics ----------------

def test_shared_t_is_the_weighted_mean_and_antisymmetric():
    h, y, g = cells([[30, 10], [12, 50], [20, 20]])
    st = M.shift_stats(h, y, g, 3, 2, "shared")
    assert torch.allclose(st["t"][0, 1], manual_t(h, y, g, 0, 1, 3))
    assert torch.allclose(st["t"][1, 0], -st["t"][0, 1]) and st["t"][0, 0].abs().max() == 0
    assert torch.allclose(st["w"][:, 0, 1], torch.tensor([30 * 10 / 40, 12 * 50 / 62, 20 * 20 / 40], dtype=torch.float64))


def test_shared_t_finds_a_shift_common_to_the_classes():
    off = torch.zeros(2, 6, dtype=torch.float64)
    off[1, 5] = 2.0
    h, y, g = cells(400, group_offset=off)
    t = M.shift_stats(h, y, g, 3, 2, "shared")["t"][0, 1]
    assert torch.allclose(t, off[1], atol=0.2)


def test_three_groups_t_is_transitive():
    h, y, g = cells([[30, 10, 25], [12, 50, 9], [20, 20, 40]], G=3)
    t = M.shift_stats(h, y, g, 3, 3, "shared")["t"]
    for a in range(3):
        for b in range(3):
            for c in range(3):
                assert torch.allclose(t[a, c], t[a, b] + t[b, c])


def test_empty_cell_stops():
    h, y, g = cells([[30, 10], [12, 0], [20, 20]])
    with pytest.raises(ValueError, match=r"\(1, 1\)"):
        M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=10.0)
    st = M.shift_stats(h, y, g, 3, 2, "shared")                          # shared: class 1 gets weight 0
    assert st["w"][1, 0, 1] == 0 and st["w"][1, 1, 0] == 0 and torch.isfinite(st["t"]).all()
    h, y, g = cells([[30, 10], [12, 1], [20, 20]])
    M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=10.0)         # 1 image: a mean exists
    with pytest.raises(ValueError, match="fewer than 2"):
        M.shift_stats(h, y, g, 3, 2, "pooled_full", shift_kappa=10.0, eps=1e-2)


def test_pooled_mean_shrinks_toward_t():
    h, y, g = cells([[30, 10], [12, 50], [20, 20]])
    big = M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=1e12)
    assert torch.allclose(big["d"], big["t"][None].expand_as(big["d"]), atol=1e-8)
    raw_ = M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=0.0)
    for c in range(3):
        diff = h[(y == c) & (g == 1)].mean(0) - h[(y == c) & (g == 0)].mean(0)
        assert torch.allclose(raw_["d"][c, 0, 1], diff) and torch.allclose(raw_["d"][c, 1, 0], -diff)
    k = 100.0
    mid = M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=k)
    n_c = 2 * 12 * 50 / 62
    s = n_c / (n_c + k)
    diff = h[(y == 1) & (g == 1)].mean(0) - h[(y == 1) & (g == 0)].mean(0)
    assert torch.allclose(mid["d"][1, 0, 1], s * diff + (1 - s) * mid["t"][0, 1])
    assert mid["d"][:, [0, 1], [0, 1]].abs().max() == 0


def test_pooled_full_map_properties():
    gen = torch.Generator().manual_seed(1)
    dim = 5
    scale = torch.tensor([1.0, 2.0], dtype=torch.float64)
    H, Y, Gs = [], [], []
    for c in range(3):
        for b in range(2):
            n = 400
            H.append(3.0 * F.one_hot(torch.tensor(c), dim).double() + scale[b] * torch.randn(n, dim, generator=gen, dtype=torch.float64))
            Y.append(torch.full((n,), c)); Gs.append(torch.full((n,), b))
    h, y, g = torch.cat(H), torch.cat(Y), torch.cat(Gs)
    st = M.shift_stats(h, y, g, 3, 2, "pooled_full", shift_kappa=300.0, eps=1e-2)
    A = st["A"]
    w = st["w"][:, 0, 1]
    eye = 1e-2 * torch.eye(dim, dtype=torch.float64)

    def pooled(b):
        covs = []
        for c in range(3):
            r = h[(y == c) & (g == b)] - h[(y == c) & (g == b)].mean(0)
            covs.append(r.T @ r / len(r))
        return sum(wc * cv for wc, cv in zip(w, covs)) / w.sum() + eye
    Sa, Sb = pooled(0), pooled(1)
    assert torch.allclose(A[0, 1] @ Sa @ A[0, 1], Sb, atol=1e-8)                    # A Sigma_a A = Sigma_b
    assert torch.allclose(A[1, 0] @ A[0, 1], torch.eye(dim, dtype=torch.float64), atol=1e-8)   # inverse
    assert torch.allclose(A[0, 0], torch.eye(dim, dtype=torch.float64), atol=1e-8)
    assert torch.allclose(torch.diagonal(A[0, 1]).mean(), torch.tensor(2.0, dtype=torch.float64), atol=0.15)


def test_pooled_full_with_equal_covariances_is_pooled_mean():
    h, y, g = cells(300, dim=4)
    st = M.shift_stats(h, y, g, 3, 2, "pooled_full", shift_kappa=50.0, eps=1e-2)
    st["A"] = torch.eye(4, dtype=torch.float64).expand(2, 2, 4, 4)                 # identical covariances: A = I
    ga, gb = g.clone(), 1 - g
    full = M.shift_transport(h, y, ga, gb, st, "pooled_full")
    mean = M.shift_transport(h, y, ga, gb, st, "pooled_mean")
    assert torch.allclose(full, mean)
    est = M.shift_stats(h, y, g, 3, 2, "pooled_full", shift_kappa=50.0, eps=1e-2)["A"][0, 1]
    assert (est - torch.eye(4, dtype=torch.float64)).abs().max() < 0.2           # same true covariance -> A near I


def test_pooled_covariances_use_the_same_class_weights():
    """Young = mostly class 0, old = mostly class 1, classes with different spreads, no age effect:
    with the same class weights for both groups, the two pooled covariances agree."""
    gen = torch.Generator().manual_seed(3)
    dim, H, Y, Gs = 4, [], [], []
    for c, sd, (n0, n1) in [(0, 1.0, (4000, 1000)), (1, 3.0, (1000, 4000))]:
        for b, n in ((0, n0), (1, n1)):
            H.append(sd * torch.randn(n, dim, generator=gen, dtype=torch.float64))
            Y.append(torch.full((n,), c)); Gs.append(torch.full((n,), b))
    h, y, g = torch.cat(H), torch.cat(Y), torch.cat(Gs)
    A = M.shift_stats(h, y, g, 2, 2, "pooled_full", shift_kappa=0.0, eps=1e-2)["A"][0, 1]
    assert (A - torch.eye(dim, dtype=torch.float64)).abs().max() < 0.1


def test_random_directions():
    r = M.random_directions(3, 7, torch.Generator().manual_seed(0))
    assert torch.allclose(r[1, 0], -r[0, 1]) and r[2, 2].abs().max() == 0
    assert torch.allclose(r[0, 2].norm(), torch.tensor(1.0, dtype=torch.float64))


# ---------------- training step ----------------

def shift_loader(n_batches=3, bs=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"image": torch.randn(bs, 3, 32, 32, generator=g),
             "class_id": torch.arange(bs) % NUM_CLASSES,
             "sex_binary": (torch.arange(bs) // NUM_CLASSES) % 2,
             "age_binary": ((torch.arange(bs) // NUM_CLASSES) + torch.arange(bs)) % 2} for _ in range(n_batches)]


def shift_setup(cov, lam=1.0, seed=0, warmup=1):
    cfg = shift_cfg(cov, f"otcfa.lam={lam}", f"otcfa.warmup={warmup}")
    loader = shift_loader()
    torch.manual_seed(seed)
    net = E.build_model(cfg, pretrained=False)
    method = get_method(cfg, "cpu", pd.DataFrame({"class_id": torch.cat([b["class_id"] for b in loader]).numpy()}))
    return cfg, net, method, {"train": loader, "train_eval": shift_loader(seed=1)}


def fit(method, net, loaders, tmp_path, epoch=0):
    method.start_epoch(net, loaders, str(tmp_path), epoch)
    method.end_epoch(net, loaders, str(tmp_path), epoch)
    method.start_epoch(net, loaders, str(tmp_path), epoch + 1)


@pytest.mark.parametrize("cov", COVS)
def test_end_epoch_fit_keeps_rng_and_mode(cov, tmp_path):
    cfg, net, method, loaders = shift_setup(cov)
    net.train()
    method.start_epoch(net, loaders, str(tmp_path), 0)
    assert method.st is None
    torch.manual_seed(3)
    method.end_epoch(net, loaders, str(tmp_path), 0)              # warmup 1: first fit at the end of epoch 0
    after = torch.rand(3)
    torch.manual_seed(3)
    assert torch.equal(after, torch.rand(3)) and net.training and method.st_epoch == 0
    assert not method.avg_ready()                                 # epoch 0 < warmup
    method.start_epoch(net, loaders, str(tmp_path), 1)
    assert method.avg_ready()
    with open(tmp_path / f"otcfa_shift_seed{cfg['seed']}.txt") as f:
        info = json.loads(f.readline())
    assert info["epoch"] == 0 and len(info["w_share"]) == NUM_CLASSES and info["cos_prev"] is None


def test_no_fit_before_warmup_minus_one(tmp_path):
    cfg, net, method, loaders = shift_setup("shared", warmup=3)
    method.end_epoch(net, loaders, str(tmp_path), 1)
    assert method.st is None
    method.end_epoch(net, loaders, str(tmp_path), 2)
    assert method.st_epoch == 2


@pytest.mark.parametrize("cov", COVS)
def test_shift_step_uses_every_row_and_reaches_encoder(cov, tmp_path):
    cfg, net, method, loaders = shift_setup(cov)
    fit(method, net, loaders, tmp_path)
    net.train()
    batch = loaders["train"][0]
    loss, extra = method.loss(method.train_logits(net, batch), batch)
    assert extra["cf"] > 0 and 0 <= extra["flip"] <= 1
    assert torch.allclose(loss, extra["real"] + extra["cf"])
    assert len(method._cf[1]) == len(batch["class_id"])            # 2 groups: one shifted row per image
    loss.backward()
    assert net.backbone.conv1.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cov", COVS)
def test_shift_rows_match_the_formula(cov, tmp_path):
    cfg, net, method, loaders = shift_setup(cov)
    fit(method, net, loaders, tmp_path)
    net.train()
    batch = loaders["train"][0]
    torch.manual_seed(5)
    method.train_logits(net, batch)
    got = method._cf[0]
    torch.manual_seed(5)
    with M.PreNorm(net) as store:
        net(batch["image"], batch["class_id"])
    h, y = store["h"], batch["class_id"]
    g = batch["age_binary"]
    st = method.st
    if cov == "shared":
        hc = h + st["t"][g, 1 - g]
    elif cov == "random_shift":
        hc = h + st["t"][g, 1 - g].norm(dim=1, keepdim=True) * st["r"][g, 1 - g]
        assert torch.allclose((hc - h).norm(dim=1), st["t"][g, 1 - g].norm(dim=1), atol=1e-5)
    elif cov == "pooled_mean":
        hc = h + st["d"][y, g, 1 - g]
    else:
        m = st["mu"][y, g]
        hc = m + st["d"][y, g, 1 - g] + torch.einsum("rij,rj->ri", st["A"][g, 1 - g], h - m)
    assert torch.allclose(got, net.arcface(F.normalize(hc, dim=1), y), atol=1e-5)


def test_random_shift_r_is_fixed_and_uses_own_generator(tmp_path):
    cfg, net, method, loaders = shift_setup("random_shift")
    torch.manual_seed(9)
    fit(method, net, loaders, tmp_path)
    r0 = method.st["r"].clone()
    method.end_epoch(net, loaders, str(tmp_path), 1)
    assert torch.equal(method.st["r"], r0)
    cfg2, net2, method2, _ = shift_setup("random_shift")
    torch.manual_seed(123)                                        # the global stream does not matter
    fit(method2, net2, loaders, tmp_path)
    assert torch.equal(method2.st["r"], r0)


@pytest.mark.parametrize("cov", COVS)
def test_shift_lam0_is_exactly_arcface_cb(cov, tmp_path):
    """lam = 0: same loss as ArcFace + CB, same RNG stream (the statistics are fit for the averaged
    predictor, inside fork_rng)."""
    cfg, net, method, loaders = shift_setup(cov, lam=0.0)
    acfg = C.load_config("configs/isic2019/arcface_cb_lesion8020.yaml", ["device=cpu"])
    torch.manual_seed(0)
    anet = E.build_model(acfg, pretrained=False)
    amethod = get_method(acfg, "cpu", pd.DataFrame({"class_id": torch.cat([b["class_id"] for b in loaders["train"]]).numpy()}))
    torch.manual_seed(7)
    fit(method, net, loaders, tmp_path)
    net.train()
    batch = loaders["train"][0]
    loss, _ = method.loss(method.train_logits(net, batch), batch)
    r1 = torch.rand(3)
    torch.manual_seed(7)
    anet.train()
    aloss, _ = amethod.loss(amethod.train_logits(anet, batch), batch)
    assert torch.equal(loss, aloss) and torch.equal(r1, torch.rand(3))


def test_old_options_have_no_avg_and_no_ckpt_extra():
    cfg = C.load_config("configs/isic2019/otcfa_cb_lesion8020.yaml", ["device=cpu"])
    method = get_method(cfg, "cpu")
    assert not method.has_avg and method.ckpt_extra() == {} and not method.shift


# ---------------- averaged predictor ----------------

@pytest.mark.parametrize("cov", COVS)
def test_predict_avg_matches_the_formula(cov, tmp_path):
    cfg, net, method, loaders = shift_setup(cov)
    fit(method, net, loaders, tmp_path)
    net.eval()
    batch = dict(loaders["train"][1])
    batch["age_binary"] = batch["age_binary"].clone()
    batch["age_binary"][:3] = -1                                  # unknown group: plain score
    got = method.predict_avg(net, batch)
    with torch.no_grad(), M.PreNorm(net) as store:
        plain = net(batch["image"])
    h, g = store["h"], batch["age_binary"]
    W = F.normalize(net.arcface.kernel, dim=0)
    st, s = method.st, net.arcface.s
    exp = plain.clone()
    for i in range(len(g)):
        if g[i] < 0:
            continue
        a, b = int(g[i]), 1 - int(g[i])
        if cov in ("pooled_mean", "pooled_full"):              # means only, one shift per candidate class
            moved = torch.stack([F.normalize(h[i] + st["d"][c, a, b], dim=0) @ W[:, c] for c in range(NUM_CLASSES)])
        else:
            sh = st["t"][a, b] if cov == "shared" else st["t"][a, b].norm() * st["r"][a, b]
            moved = F.normalize(h[i] + sh, dim=0) @ W
        exp[i] = s * 0.5 * ((F.normalize(h[i], dim=0) @ W) + moved)
    assert torch.allclose(got, exp, atol=1e-5)
    assert torch.allclose(got[:3], plain[:3], atol=1e-6)
    assert torch.equal(method.predict(net, batch), net(batch["image"]))    # plain predictor: no group


# ---------------- train.py and test.py ----------------

def fake_data(n=48):
    torch.manual_seed(2)
    return [{"image": torch.randn(3, 64, 64), "class_id": i % NUM_CLASSES, "sex_binary": i % 2,
             "age_binary": (i // NUM_CLASSES) % 2} for i in range(n)]


@pytest.mark.parametrize("cov", ["pooled_full", "shared"])
def test_train_and_test_run(cov, tmp_path, monkeypatch):
    cfg = shift_cfg(cov, f"output_root={tmp_path}", "train.epochs=4", "train.batch_size=16",
                    "otcfa.warmup=2", "model.pretrained=false")
    data = fake_data()
    loader = lambda: torch.utils.data.DataLoader(data, batch_size=16)

    class ValData(list):
        df = pd.DataFrame({"lesion_id": [f"L{i % 16}" for i in range(48)],   # i, i+16, i+32: same cell
                           "class_id": [r["class_id"] for r in data],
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
        log = [json.loads(line) for line in f]
    assert [r["train/cf"] > 0 for r in log] == [False, False, True, True]          # term from epoch warmup
    for r in log[:2]:                                                               # no averaged predictor yet
        assert r["val_lesion_avg/Balanced_accuracy"] is None and r["val_avg/flip_rate"] is None
    for r in log[2:]:
        assert 0 <= r["val_avg/flip_rate"] <= 1 and r["val_lesion_avg/Balanced_accuracy"] is not None
        assert "hold_out_test_set_avg/age/EqOpp1_abs" in r
    shifts = [json.loads(l) for l in open(os.path.join(out, "otcfa_shift_seed42.txt"))]
    assert [s["epoch"] for s in shifts] == [1, 2, 3]                                 # end of epoch warmup - 1 on
    assert os.path.exists(os.path.join(out, "per_class_tpr_seed42.txt"))
    best = torch.load(os.path.join(out, "best_bacc_avg_seed42.pth"))
    assert best["epoch"] >= 2 and best["otcfa_stats_epoch"] == best["epoch"]
    assert best["select_key"] == "val_lesion_avg/Balanced_accuracy"
    for name in [n for _, keys in E.ckpt_sets(cfg, True) for n in keys]:            # lesion8020: also on plain val
        assert os.path.exists(os.path.join(out, f"{name}_seed42.pth"))
    assert torch.load(os.path.join(out, "best_bacc_val_seed42.pth"))["select_key"] == "val/Balanced_accuracy"
    assert torch.load(os.path.join(out, "best_bacc_avg_val_seed42.pth"))["select_key"] == "val_avg/Balanced_accuracy"
    last = torch.load(os.path.join(out, "last_seed42.pth"))
    assert last["otcfa_stats_epoch"] == 3 and last["otcfa_stats"] is not None

    # test.py: the saved statistics give the same averaged metrics as the last epoch of training
    monkeypatch.setattr(sys, "argv", ["test.py", "--config", "x", "--ckpt", "last"])
    TE.main()
    rows = [json.loads(l) for l in open(os.path.join(out, "test_seed42.txt"))]
    avg = [r for r in rows if r["eval_split"] == "hold_out_test_set_avg"]
    plain = [r for r in rows if r["eval_split"] == "hold_out_test_set"]
    assert len(avg) == len(plain) == 1 and avg[0]["predictor"] == "avg" and plain[0]["primary"] is True
    for k in ("Accuracy", "Balanced_accuracy", "age/EqOpp1_abs"):
        assert avg[0][k] == log[-1][f"hold_out_test_set_avg/{k}"]
        assert plain[0][k] == log[-1][f"hold_out_test_set/{k}"]

    # default checkpoints include best_bacc_avg; its primary predictor is the averaged one
    monkeypatch.setattr(sys, "argv", ["test.py", "--config", "x"])
    TE.main()
    rows = [json.loads(l) for l in open(os.path.join(out, "test_seed42.txt"))]
    prim = [r for r in rows if r["ckpt"] == "best_bacc_avg" and r["primary"]]
    assert prim and all(r["predictor"] == "avg" for r in prim)

    # a checkpoint without the statistics stops test.py
    ck = torch.load(os.path.join(out, "last_seed42.pth"))
    ck.pop("otcfa_stats")
    torch.save(ck, os.path.join(out, "bad.pth"))
    monkeypatch.setattr(sys, "argv", ["test.py", "--config", "x", "--ckpt", os.path.join(out, "bad.pth")])
    with pytest.raises(ValueError, match="no saved statistics"):
        TE.main()


def test_ckpt_sets():
    les = shift_cfg("shared")
    sets = E.ckpt_sets(les, True)
    assert [s for s, _ in sets] == ["val_lesion", "val", "val_lesion_avg", "val_avg"]
    assert sets[1][1] == {f"{n}_val": k for n, k in E.select_keys(les).items()}
    assert sets[3][1] == {"best_bacc_avg_val": "Balanced_accuracy"}
    paper = C.load_config("configs/isic2019/arcface_cb_paper.yaml")
    assert E.ckpt_sets(paper) == [("val", E.select_keys(paper))]                 # paper split: unchanged


# ---------------- StyleMix (stylemix section of OT-CFA shared / pooled) ----------------

import numpy as np

SM_CONFIGS = ["otcfa_shared_cb_stylemix_cross_lesion8020", "otcfa_shared_cb_stylemix_same_lesion8020",
              "otcfa_shared_cb_stylemix_cross_l23_lesion8020", "arcface_cb_stylemix_cross_lesion8020"]


def sm_df(y, age, src, lesion=None):
    """train_df with image, class_id, age_binary and lesion_id '<src>_<lesion>' ('' src -> no lesion_id)."""
    n = len(y)
    lesion = np.arange(n) if lesion is None else lesion
    lid = [f"{s}_{l:07d}" if s else None for s, l in zip(src, lesion)]
    return pd.DataFrame({"image": [f"IM{i}" for i in range(n)], "class_id": y, "age_binary": age, "lesion_id": lid})


def toy_mixer(N=400, C_=64, partner="cross", p=1.0, seed=0, layers=("layer2",)):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 8, N); age = rng.integers(0, 2, N)
    src = rng.choice(["HAM", "BCN", "MSK4", ""], N, p=[.4, .3, .2, .1])
    df = sm_df(y, age, src, lesion=rng.integers(0, N // 2, N))        # some lesions have 2+ images
    m = M.StyleMixer(layers, df, p=p, alpha=0.1, partner=partner, seed=1)
    stats = {L: torch.randn(N, 2 * C_, generator=torch.Generator().manual_seed(seed)) * 0.3 for L in layers}
    m.build_bank(stats, y, age)
    return m, df, stats


def test_data_sources():
    assert M.data_sources(["HAM_0000118", "BCN_0003925", "MSK4_0011169", None, "", " HAM_1 "]) == \
        ["HAM", "BCN", "MSK4", "", "", "HAM"]


@pytest.mark.parametrize("partner", ["cross", "same"])
def test_stylemix_pools(partner):
    m, df, _ = toy_mixer(partner=partner)
    rows = np.arange(len(df))
    use, has = m.draw(df["image"], df["class_id"], df["age_binary"])
    _, idx, _, r = m.draws
    i, u = idx.numpy(), use
    y, age, src, les = df["class_id"].to_numpy(), df["age_binary"].to_numpy(), m.source, m.lesion
    assert (r.numpy() == rows).all() and u.any()
    assert (y[i[u]] == y[u]).all() and (src[i[u]] == src[u]).all()
    want = 1 - age[u] if partner == "cross" else age[u]
    assert (age[i[u]] == want).all()
    assert (les[i[u]] != les[u]).all() and (i[u] != rows[u]).all()     # never the same lesion or image
    assert not has[src < 0].any() and not (src[i[u]] < 0).any()         # unknown source: never mixed or partner
    assert np.array_equal(u, has)                                       # p = 1: every image with a partner


def test_stylemix_p0_no_change_and_no_torch_rng():
    m, df, _ = toy_mixer(p=0.0)
    x = torch.rand(6, 64, 8, 8)
    state = torch.random.get_rng_state()
    use, _ = m.draw(df["image"][:6], df["class_id"][:6], df["age_binary"][:6])
    out = m.hook("layer2")(torch.nn.Identity().train(), None, x)
    assert not use.any() and out is None and torch.equal(state, torch.random.get_rng_state())


def test_stylemix_full_swap_and_eval():
    m, df, stats = toy_mixer()
    x = torch.rand(5, 64, 8, 8)
    m.draws = (torch.ones(5, dtype=torch.bool), torch.arange(5), torch.zeros(5), torch.arange(5))   # lam = 0
    out = m.hook("layer2")(torch.nn.Identity().train(), None, x)
    assert torch.allclose(M.layer_stats(out), stats["layer2"][:5], atol=1e-4)
    assert m.hook("layer2")(torch.nn.Identity().eval(), None, x) is None
    m.draws = (torch.ones(5, dtype=torch.bool), torch.arange(5), torch.ones(5), torch.arange(5))    # lam = 1
    assert torch.allclose(m.hook("layer2")(torch.nn.Identity().train(), None, x), x, atol=1e-5)


def test_stylemix_gradient_blocked():
    m, df, stats = toy_mixer(C_=4)
    x = torch.rand(2, 4, 5, 5, requires_grad=True)
    m.draws = (torch.tensor([True, False]), torch.tensor([3, 0]), torch.tensor([0.3, 1.0]), torch.tensor([0, 1]))
    m.hook("layer2")(torch.nn.Identity().train(), None, x).sum().backward()
    sd = (x.detach().var((2, 3)) + M.STYLE_EPS).sqrt()
    expect = (0.3 * sd[0] + 0.7 * stats["layer2"][3, 4:].exp()) / sd[0]
    assert torch.allclose(x.grad[0], expect[:, None, None].expand(4, 5, 5), atol=1e-5)
    assert torch.allclose(x.grad[1], torch.ones_like(x.grad[1]))


def test_stylemix_two_layers_one_reference_and_clear():
    import torchvision
    net = torchvision.models.resnet18(weights=None); net.fc = torch.nn.Identity()
    imgs = torch.randn(4, 3, 64, 64)
    net.eval(); st = {}
    hs = [getattr(net, L).register_forward_hook(lambda mod, i, o, L=L: st.__setitem__(L, M.layer_stats(o).detach()))
          for L in ("layer2", "layer3")]
    with torch.no_grad():
        net(imgs)
    for h in hs:
        h.remove()
    df = sm_df(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), ["HAM"] * 4)
    m = M.StyleMixer(["layer2", "layer3"], df, p=1.0, seed=2)
    m.build_bank(st, df["class_id"], df["age_binary"])
    hs = [getattr(net, L).register_forward_hook(m.hook(L)) for L in m.layers]
    net.train()
    m.draw(df["image"], df["class_id"], df["age_binary"])
    use, idx, lam, _ = m.draws
    assert use.all() and idx.tolist() == [1, 0, 3, 2]
    seen = []
    hs.append(net.layer3.register_forward_hook(lambda mod, i, o: seen.append(None if m.draws is None else m.draws[1].clone())))
    out = net(imgs); m.clear(); out2 = net(imgs)
    for h in hs:
        h.remove()
    assert torch.equal(seen[0], idx) and seen[1] is None and not torch.allclose(out, out2)


def test_stylemix_configs():
    base = raw("otcfa_shared_cb_lesion8020")
    for name in SM_CONFIGS:
        r = raw(name)
        sm = r.pop("stylemix")
        assert set(sm) == {"layers", "p", "alpha", "partner"}
        r["name"], r["otcfa"]["lam"] = base["name"], r["otcfa"]["lam"]
        lam = r["otcfa"].pop("lam"); b = copy.deepcopy(base); b["otcfa"].pop("lam")
        assert r == b                                    # B's settings, plus stylemix (C: otcfa.lam 0)
        assert lam == (0.0 if name.startswith("arcface") else 1.0)
        C.load_config(f"configs/isic2019/{name}.yaml")


@pytest.mark.parametrize("change, msg", [
    ({"stylemix.partner": "any"}, "stylemix.partner"), ({"stylemix.layers": "[layer5]"}, "stylemix.layers"),
    ({"stylemix.layers": "[]"}, "stylemix.layers"), ({"stylemix.p": "1.5"}, "stylemix.p"),
    ({"stylemix.alpha": "0"}, "stylemix.alpha"), ({"model.arch": "vgg11_bn"}, "resnet18"),
    ({"otcfa.attrs": "[sex, age]"}, "one axis")])
def test_stylemix_config_errors(change, msg):
    with pytest.raises(ValueError, match=msg):
        C.load_config("configs/isic2019/otcfa_shared_cb_stylemix_cross_lesion8020.yaml", [f"{k}={v}" for k, v in change.items()])


def test_stylemix_section_only_where_allowed(tmp_path):
    r = raw("otcfa_shared_cb_stylemix_cross_lesion8020")
    for change in ({"method": "ArcFace", "otcfa": None}, {"otcfa": {**r["otcfa"], "cov": "diag", "kappa": 10.0,
                   "eps": 0.01, "min_cell": 10, "null_map": False}}):
        bad = {k: v for k, v in {**r, **change}.items() if v is not None}
        p = tmp_path / "bad.yaml"; p.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError):
            C.load_config(str(p))
    r["stylemix"] = None                                 # null = off: the same as OT-CFA shared
    p = tmp_path / "null.yaml"; p.write_text(yaml.safe_dump(r))
    cfg = C.load_config(str(p))
    assert "stylemix" not in cfg and C.stylemix_tag(cfg) == ""


def sm_loader(n_batches=3, bs=16, seed=0):
    batches = shift_loader(n_batches, bs, seed)
    for k, b in enumerate(batches):
        b["image_id"] = [f"IM{k * bs + i}" for i in range(bs)]
    return batches


def sm_setup(sets=(), seed=0, warmup=1, name="otcfa_shared_cb_stylemix_cross_lesion8020"):
    cfg = C.load_config(f"configs/isic2019/{name}.yaml", ["device=cpu", f"otcfa.warmup={warmup}", *sets])
    loader = sm_loader()
    y = torch.cat([b["class_id"] for b in loader]).numpy()
    age = torch.cat([b["age_binary"] for b in loader]).numpy()
    df = sm_df(y, age, ["HAM", "BCN"] * (len(y) // 2))
    torch.manual_seed(seed)
    net = E.build_model(cfg, pretrained=False)
    method = get_method(cfg, "cpu", df)
    loaders = {"train": loader, "train_eval": sm_loader(), "train_df": df}
    method.prepare(net, loaders, None)
    return cfg, net, method, loaders


def run_epochs(method, net, loaders, tmp_path, epochs):
    """Train-free run of the hooks: per epoch, start_epoch, the loss of each batch, end_epoch."""
    losses = []
    for epoch in range(epochs):
        method.start_epoch(net, loaders, str(tmp_path), epoch)
        net.train()
        for batch in loaders["train"]:
            loss, extra = method.loss(method.train_logits(net, batch), batch)
            losses.append((loss.detach(), {k: v for k, v in extra.items() if k != "mix"}))
        method.end_epoch(net, loaders, str(tmp_path), epoch)
    return losses


def test_stylemix_off_and_p0_are_exactly_otcfa_shared(tmp_path):
    """No section, and p 0: the same losses and the same torch RNG stream as OT-CFA shared, also in the
    epochs with a bank (warmup 1: bank from the end of epoch 0, mixing from epoch 1)."""
    res = []
    for kind in ("plain", "p0"):
        if kind == "plain":
            cfg = shift_cfg("shared", "otcfa.warmup=1")
            _, _, _, loaders = sm_setup()
            torch.manual_seed(0)
            net = E.build_model(cfg, pretrained=False)
            method = get_method(cfg, "cpu", loaders["train_df"])
        else:
            cfg, net, method, loaders = sm_setup(["stylemix.p=0"])
            assert method.mixer is not None
        (tmp_path / kind).mkdir()
        torch.manual_seed(7)
        losses = run_epochs(method, net, loaders, tmp_path / kind, 3)
        res.append((losses, torch.rand(3)))
        if kind == "p0":
            assert method.mixer.ready
    (l1, r1), (l2, r2) = res
    assert torch.equal(r1, r2)
    for (a, ea), (b, eb) in zip(l1, l2):
        assert torch.equal(a, b) and all(torch.equal(ea[k], eb[k]) for k in ea)


def test_stylemix_mixes_from_warmup_and_logs(tmp_path):
    cfg, net, method, loaders = sm_setup(["stylemix.p=1"])
    method.start_epoch(net, loaders, str(tmp_path), 0)
    net.train()
    batch = loaders["train"][0]
    _, extra = method.loss(method.train_logits(net, batch), batch)
    assert extra["mix"] == 0                                         # epoch 0: no bank yet
    method.end_epoch(net, loaders, str(tmp_path), 0)
    assert method.mixer.ready and set(method.mixer.bank) == {"layer2"}
    assert method.mixer.bank["layer2"].shape == (48, 256)            # resnet18 layer2: 128 channels
    method.start_epoch(net, loaders, str(tmp_path), 1)
    net.train()
    torch.manual_seed(3)
    loss, extra = method.loss(method.train_logits(net, batch), batch)
    assert extra["mix"] > 0 and method.mixer.draws is None           # draws cleared after the forward
    torch.manual_seed(3)
    with M.PreNorm(net) as store:
        net(batch["image"], batch["class_id"])                       # no draws: no mixing
    real = method.criterion(net.arcface(F.normalize(store["h"], dim=1), batch["class_id"]), batch["class_id"])
    assert not torch.allclose(real, extra["real"])
    method.end_epoch(net, loaders, str(tmp_path), 1)
    info = json.loads(open(tmp_path / "stylemix_seed42.txt").readline())
    assert info["epoch"] == 1 and info["active"] and 0 < info["mixed_share"] <= 1
    assert len(info["mixed_share_per_class"]) == NUM_CLASSES and info["flip_mixed"] is not None
    assert info["gap_bank_batch"]["layer2"] > 0
    assert info["bank"]["layer2"]["spread"] > 0 and info["bank"]["layer2"]["group_diff"] is not None


def test_stylemix_eval_untouched(tmp_path):
    cfg, net, method, loaders = sm_setup(["stylemix.p=1"])
    run_epochs(method, net, loaders, tmp_path, 2)
    batch = loaders["train"][0]
    net.eval()
    with torch.no_grad():
        plain = method.predict(net, batch)
        avg = method.predict_avg(net, batch)
        method.mixer.draw(batch["image_id"], batch["class_id"], batch["age_binary"])   # draws set, eval mode
        assert torch.equal(method.predict(net, batch), plain) and torch.equal(method.predict_avg(net, batch), avg)
    method.mixer.clear()
    assert get_method(cfg, "cpu").mixer is None                       # test.py: no train_df -> no mixer


def test_stylemix_train_and_test_run(tmp_path, monkeypatch):
    cfg = C.load_config("configs/isic2019/otcfa_shared_cb_stylemix_same_lesion8020.yaml",
                        ["device=cpu", f"output_root={tmp_path}", "train.epochs=3", "train.batch_size=16",
                         "otcfa.warmup=1", "model.pretrained=false"])
    data = [dict(r, image_id=f"IM{i}") for i, r in enumerate(fake_data())]
    train_df = sm_df(np.array([r["class_id"] for r in data]), np.array([r["age_binary"] for r in data]),
                     ["HAM"] * 48, lesion=np.arange(48) % 24)
    loader = lambda: torch.utils.data.DataLoader(data, batch_size=16)

    class ValData(list):
        df = pd.DataFrame({"lesion_id": [f"L{i % 16}" for i in range(48)],
                           "class_id": [r["class_id"] for r in data],
                           "sex_binary": [r["sex_binary"] for r in data],
                           "age_binary": [r["age_binary"] for r in data]})
    fake = {"train": loader(), "train_eval": loader(), "val": torch.utils.data.DataLoader(ValData(data), batch_size=16),
            "hold_out_test_set": loader(), "train_df": train_df}
    monkeypatch.setattr(E, "build_loaders", lambda c, train_eval=False: fake)
    monkeypatch.setattr(C, "from_args", lambda args: copy.deepcopy(cfg))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "x"])
    T.main()
    out = C.out_dir(cfg)
    assert out.endswith("age_shared_lam1_w1_sm-layer2_same_p0.5_a0.1")
    log = [json.loads(line) for line in open(os.path.join(out, "log_seed42.txt"))]
    assert log[0]["train/mix"] == 0 and all(r["train/mix"] > 0 for r in log[1:])
    assert log[0]["stylemix_partner"] == "same" and log[0]["stylemix_layers"] == "layer2"
    sm_log = [json.loads(l) for l in open(os.path.join(out, "stylemix_seed42.txt"))]
    assert [s["epoch"] for s in sm_log] == [1, 2]
    ck = torch.load(os.path.join(out, "best_bacc_avg_seed42.pth"))
    assert not any("stylemix" in k or "bank" in k for k in ck)     # nothing new in the checkpoint

    # the checkpoint loads into the plain OT-CFA shared model (no new parameters)
    plain = shift_cfg("shared", "otcfa.warmup=1")
    net = E.build_model(plain, pretrained=False)
    net.load_state_dict(ck["model"])
    m = get_method(plain, "cpu"); m.load_ckpt(ck)
    assert m.avg_ready()
    monkeypatch.setattr(sys, "argv", ["test.py", "--config", "x", "--ckpt", "last"])
    TE.main()
    rows = [json.loads(l) for l in open(os.path.join(out, "test_seed42.txt"))]
    plain_rows = [r for r in rows if r["eval_split"] == "hold_out_test_set"]
    assert plain_rows[0]["Accuracy"] == log[-1]["hold_out_test_set/Accuracy"]
