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
        M.shift_stats(h, y, g, 3, 2, "shared")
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
