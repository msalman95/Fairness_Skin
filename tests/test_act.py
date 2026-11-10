"""Tests for ACT (adversarial cell transport) and its CellMargin baseline: config, the cell shift,
the spread, the group weights and the hooks.
Run: python -m pytest tests/test_act.py
"""
import json

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

from scripts import config as C
from scripts import engine as E
from scripts import methods as M
from scripts.methods import get_method
from scripts.models import ArcFaceModel

NUM_CLASSES = 8
CONFIG = "configs/isic2019/act_cb_lesion8020.yaml"
CM_CONFIG = "configs/isic2019/cellmargin_cb_lesion8020.yaml"


def raw(name):
    with open(f"configs/isic2019/{name}.yaml") as f:
        return yaml.safe_load(f)


def act_cfg(**act):
    cfg = C.load_config(CONFIG, ["device=cpu"])
    cfg["act"].update(act)
    return cfg


def fake_loader(n_batches=2, bs=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"image": torch.randn(bs, 3, 32, 32, generator=g),
             "class_id": torch.arange(bs) % NUM_CLASSES,
             "sex_binary": (torch.arange(bs) // NUM_CLASSES) % 2,
             "age_binary": torch.randint(0, 2, (bs,), generator=g)} for _ in range(n_batches)]


def train_df(loader):
    return pd.DataFrame({k: torch.cat([b[k] for b in loader]).numpy() for k in ("class_id", "age_binary", "sex_binary")})


def setup(seed=0, **act):
    cfg = act_cfg(**{"warmup": 1, **act})
    loader = fake_loader()
    torch.manual_seed(seed)
    net = E.build_model(cfg, pretrained=False)
    return cfg, net, get_method(cfg, "cpu", train_df(loader)), loader


def epoch(method, net, loader, ep, out=None):
    """One train epoch without optimizer steps; returns the (loss, extras) of each batch."""
    method.start_epoch(net, {}, out, ep)
    net.train()
    return [method.loss(method.train_logits(net, b), b) for b in loader]


def ready(seed=0, **act):
    """Method after the warmup epoch (epoch 0): spread known, robust loss on from epoch 1."""
    cfg, net, method, loader = setup(seed, **act)
    epoch(method, net, loader, 0)
    return cfg, net, method, loader


# ---------------- config ----------------

def test_config_is_arcface_cb_plus_act():
    ours, base = raw("act_cb_lesion8020"), raw("arcface_cb_lesion8020")
    assert ours.pop("act") and ours.pop("name") == "act_cb_lesion8020" and ours.pop("method") == "ACT"
    base.pop("name"); base.pop("method")
    assert ours == base


def test_cellmargin_config_is_arcface_cb_plus_cellmargin():
    ours, base = raw("cellmargin_cb_lesion8020"), raw("arcface_cb_lesion8020")
    assert ours.pop("cellmargin") and ours.pop("name") == "cellmargin_cb_lesion8020" and ours.pop("method") == "CellMargin"
    base.pop("name"); base.pop("method")
    assert ours == base


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("act"), "missing keys"),
    (lambda c: c["act"].update(attrs=[]), "act.attrs"),
    (lambda c: c["act"].update(attrs=["skin_color"]), "act.attrs"),
    (lambda c: c["act"].update(rho=-1), "act: need"),
    (lambda c: c["act"].update(eta=-0.1), "act: need"),
    (lambda c: c["act"].update(ema=0.9), "unknown keys"),
    (lambda c: c["act"].update(direction="pgd"), "act.direction"),
    (lambda c: c["act"].update(weights="cvar"), "act.weights"),
    (lambda c: c["act"].update(warmup=200), "act.warmup"),
])
def test_config_errors(change, msg):
    cfg = raw("act_cb_lesion8020")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


@pytest.mark.parametrize("change, msg", [
    (lambda c: c["cellmargin"].update(attrs=["skin_color"]), "cellmargin.attrs"),
    (lambda c: c["cellmargin"].update(m_max=2.0), "cellmargin.m_max"),
])
def test_cellmargin_config_errors(change, msg):
    cfg = raw("cellmargin_cb_lesion8020")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_model_and_out_dir():
    cfg = act_cfg()
    assert isinstance(E.build_model(cfg, pretrained=False), ArcFaceModel)
    assert C.out_dir(cfg).endswith("act_cb_lesion8020/age_adv_dro_rho0.25_lam1_eta0.5_w5")
    dirs = {C.out_dir(C.load_config(CONFIG, [s])) for s in
            ("act.direction=random", "act.direction=competitor", "act.weights=none", "act.eta=0")}
    assert len(dirs) == 4 and C.out_dir(cfg) not in dirs
    cm = C.load_config(CM_CONFIG, ["device=cpu"])
    assert isinstance(E.build_model(cm, pretrained=False), ArcFaceModel)
    assert C.out_dir(cm).endswith("cellmargin_cb_lesion8020/age_mmax0.3")


# ---------------- pieces ----------------

def test_cell_index():
    y = torch.tensor([0, 1, 2, 3]); g = torch.tensor([1, 0, -1, 1])
    assert M.cell_index(y, g, 2).tolist() == [1, 2, -1, 7]


def cell_setup():
    cfg, net, method, loader = setup()
    net.eval()
    batch = loader[0]
    with M.PreNorm(net) as store:
        net.embed(batch["image"])
    h, y = store["h"].detach(), batch["class_id"]
    cells, pos = torch.unique(M.cell_index(y, batch["age_binary"], 2), return_inverse=True)
    return net, h, y, cells, pos


def test_adv_direction_raises_the_cell_loss_more_than_the_controls():
    net, h, y, cells, pos = cell_setup()
    gen = torch.Generator().manual_seed(0)
    d = {m: M.cell_directions(net, h, y, pos, len(cells), m, gen, NUM_CLASSES) for m in M.ACT_DIRECTION_MODES}
    for v in d.values():
        assert torch.allclose(v.norm(dim=1), torch.ones(len(cells)), atol=1e-5)

    def cell_loss(shift):
        ce = F.cross_entropy(net.arcface(F.normalize(h + shift[pos], dim=1), y), y, reduction="none")
        return torch.zeros(len(cells)).index_add_(0, pos, ce.detach()) / torch.bincount(pos)

    base, eps = cell_loss(torch.zeros_like(d["adv"])), 0.5
    up = {m: (cell_loss(eps * v) - base).mean() for m, v in d.items()}
    assert (cell_loss(eps * d["adv"]) > base).all() and up["adv"] > up["random"] and up["adv"] >= up["competitor"]
    assert up["competitor"] > 0                       # toward another class: the loss goes up, but less


def test_competitor_direction_raises_the_competitor_logit():
    net, h, y, cells, pos = cell_setup()
    gen = torch.Generator().manual_seed(3)
    d = M.cell_directions(net, h, y, pos, len(cells), "competitor", gen, NUM_CLASSES)
    gen = torch.Generator().manual_seed(3)                              # same draw of j
    cell_y = torch.zeros(len(cells), dtype=torch.long).index_put_((pos,), y)
    j = ((cell_y + torch.randint(1, NUM_CLASSES, (len(cells),), generator=gen)) % NUM_CLASSES)[pos]
    assert (j != y).all()

    def pair(shift):
        lg = net.arcface(F.normalize(h + shift[pos], dim=1), y)
        return (lg.gather(1, j[:, None]) - lg.gather(1, y[:, None]))[:, 0].detach()

    assert (pair(0.3 * d) > pair(torch.zeros_like(d))).float().mean() > 0.9


def test_directions_do_not_touch_model_grads():
    cfg, net, method, loader = setup()
    batch = loader[0]
    with M.PreNorm(net) as store:
        net.embed(batch["image"])
    y = batch["class_id"]
    pos = torch.unique(y, return_inverse=True)[1]
    for mode in ("adv", "competitor"):
        M.cell_directions(net, store["h"], y, pos, int(pos.max()) + 1, mode, torch.Generator(), NUM_CLASSES)
    assert all(p.grad is None for p in net.parameters())


def test_dro_reduce_with_count_weights_is_the_mean_and_shifts_weight():
    per = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cid = torch.tensor([0, 0, 1, 2, 2, 3])                  # class 0: cells 0, 1; class 1: cells 2, 3 (G = 2)
    cells, pos = torch.unique(cid, return_inverse=True)
    q = torch.tensor([2 / 3, 1 / 3, 2 / 3, 1 / 3])           # proportional to the cell counts
    robust = M.dro_reduce(per, pos, cells, q, 2)
    assert torch.allclose(robust, per.mean())
    assert M.dro_reduce(per, pos, cells, torch.tensor([0.1, 0.9, 0.1, 0.9]), 2) > robust


# ---------------- spread ----------------

def test_spread_is_the_pooled_within_batch_spread_of_the_last_epoch():
    """spread_k^2 = sum over batches of sum |h - mean_batch|^2 / sum (n_b - 1), from the epoch before."""
    cfg, net, method, loader = setup()
    store_h = []
    method.start_epoch(net, {}, None, 0)
    net.train()
    for b in loader:
        with M.PreNorm(net) as store:
            torch.manual_seed(11)                                       # same dropout as the method's pass
            net.embed(b["image"])
        store_h.append(store["h"].detach().double())
        torch.manual_seed(11)
        method.train_logits(net, b)
    k = 2 * 3 + 1                                                       # class 3, old
    ss = dof = 0.0
    for b, h in zip(loader, store_h):
        hk = h[M.cell_index(b["class_id"], b["age_binary"], 2) == k]
        if len(hk) >= 2:
            ss += ((hk - hk.mean(0)) ** 2).sum().item(); dof += len(hk) - 1
    assert method.spread[k] == 0                                        # epoch 0: nothing yet
    method.start_epoch(net, {}, None, 1)
    assert dof > 0 and abs(method.spread[k].item() - (ss / dof) ** 0.5) < 1e-4


def test_spread_ignores_a_shift_between_batches():
    """A constant offset added to one batch (model drift) does not change the pooled spread."""
    method = M.ACT(act_cfg(), "cpu")
    g = torch.Generator().manual_seed(0)
    h1, h2 = torch.randn(6, 4, generator=g), torch.randn(6, 4, generator=g)
    cid = torch.zeros(6, dtype=torch.long)
    method._collect_spread(h1, cid); method._collect_spread(h2, cid)
    a = method._ss[0].item()
    method._ss.zero_(); method._dof.zero_()
    method._collect_spread(h1, cid); method._collect_spread(h2 + 10.0, cid)
    assert abs(method._ss[0].item() - a) < 1e-5 * a                    # float32 rounding of h2 + 10 only


# ---------------- method ----------------

@pytest.mark.parametrize("off", [{"lam": 0.0}, {"rho": 0.0}])
def test_off_is_exactly_arcface_cb(off):
    """lam = 0 or rho = 0: same loss as ArcFace + CB and the same RNG stream."""
    cfg, net, method, loader = setup(**off)
    acfg = C.load_config("configs/isic2019/arcface_cb_lesion8020.yaml", ["device=cpu"])
    torch.manual_seed(0)
    anet = E.build_model(acfg, pretrained=False)
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), anet.state_dict().values()))
    amethod = get_method(acfg, "cpu", train_df(loader))
    epoch(method, net, loader, 0)
    torch.manual_seed(5)
    (loss, extra), = epoch(method, net, loader[:1], 1)
    r = torch.rand(3)
    torch.manual_seed(5)
    anet.train()
    aloss, _ = amethod.loss(amethod.train_logits(anet, loader[0]), loader[0])
    assert torch.equal(loss, aloss) and torch.equal(r, torch.rand(3)) and extra["robust"] == 0


def test_warmup_and_first_epoch():
    cfg, net, method, loader = setup(warmup=2)
    for ep in (0, 1):
        assert all(e["robust"] == 0 for _, e in epoch(method, net, loader, ep))
    assert all(e["robust"] > 0 for _, e in epoch(method, net, loader, 2))
    cfg, net, method, loader = setup(warmup=0)                          # no spread in epoch 0: no robust loss
    assert all(e["robust"] == 0 for _, e in epoch(method, net, loader, 0))
    assert all(e["robust"] > 0 for _, e in epoch(method, net, loader, 1))


@pytest.mark.parametrize("direction, weights", [("adv", "dro"), ("adv", "none"), ("competitor", "dro"), ("random", "dro")])
def test_step_runs_and_robust_term_reaches_encoder(direction, weights):
    cfg, net, method, loader = ready(direction=direction, weights=weights)
    torch.manual_seed(1)
    (loss, extra), = epoch(method, net, loader[:1], 1)
    after = torch.rand(3)
    assert torch.isfinite(loss) and extra["robust"] > 0
    assert torch.allclose(loss, extra["real"] + cfg["act"]["lam"] * extra["robust"])
    net.zero_grad()
    rob, ry, pos, cells = method._rob
    M.per_sample_loss(method.criterion, rob, ry).mean().backward()      # robust term only
    assert net.backbone.conv1.weight.grad.abs().sum() > 0
    if direction != "adv":                                              # own generator: global RNG untouched
        cfg2, net2, method2, _ = ready(direction="adv", weights=weights)
        torch.manual_seed(1)
        epoch(method2, net2, loader[:1], 1)
        assert torch.equal(after, torch.rand(3))


def test_shift_only_on_cells_with_a_spread():
    cfg, net, method, loader = ready(weights="none")
    epoch(method, net, loader[:1], 1)
    seen = method.seen.nonzero().squeeze(1)
    assert seen.numel() > 0 and (method.spread[seen] > 0).all()
    assert set(method._rob[3].tolist()) <= set(seen.tolist())


def test_q_is_updated_once_per_epoch_from_the_epoch_losses(tmp_path):
    cfg, net, method, loader = ready(eta=1.0)
    epoch(method, net, loader, 1, str(tmp_path))
    q1 = method.q.clone()
    assert torch.allclose(q1, torch.full_like(q1, 0.5))                 # first ACT epoch: q = 1/G
    l = (method._loss_sum / method._loss_n.clamp(min=1)).float()
    seen = method._loss_n > 0
    assert seen.any()
    epoch(method, net, loader, 2, str(tmp_path))
    expect = q1 * torch.where(seen, torch.exp(l), torch.ones_like(l))
    expect = (expect.view(NUM_CLASSES, 2) / expect.view(NUM_CLASSES, 2).sum(1, keepdim=True)).flatten()
    assert torch.allclose(method.q, expect, atol=1e-5)
    assert not torch.allclose(method.q, q1)
    state = [json.loads(x) for x in (tmp_path / f"act_state_seed{cfg['seed']}.txt").read_text().splitlines()]
    assert [s["epoch"] for s in state] == [1, 2] and len(state[1]["q"]) == 2 * NUM_CLASSES


def test_q_is_fixed_with_eta_zero_or_no_dro():
    for kw in ({"eta": 0.0}, {"weights": "none"}):
        cfg, net, method, loader = ready(**kw)
        for ep in (1, 2, 3):
            epoch(method, net, loader, ep)
        assert torch.equal(method.q, torch.full_like(method.q, 0.5))


def test_q_update_uses_plain_ce_not_the_cb_weights():
    cfg, net, method, loader = ready()
    epoch(method, net, loader[:1], 1)
    rob, ry, pos, cells = method._rob
    ce = F.cross_entropy(rob.detach().float(), ry, reduction="none").double()
    expect = torch.zeros_like(method._loss_sum).index_add_(0, cells[pos], ce)
    assert torch.allclose(method._loss_sum, expect)


def test_unknown_group_rows_are_skipped():
    cfg, net, method, loader = ready()
    batch = dict(loader[0])
    batch["age_binary"] = batch["age_binary"].clone()
    batch["age_binary"][:8] = -1
    epoch(method, net, [batch], 1)
    assert len(method._rob[1]) <= len(batch["class_id"]) - 8


def test_predict_needs_no_group():
    cfg, net, method, loader = ready()
    net.eval()
    batch = {"image": loader[0]["image"]}
    assert torch.equal(method.predict(net, batch), net(batch["image"]))


# ---------------- CellMargin ----------------

def cm_setup(**c):
    cfg = C.load_config(CM_CONFIG, ["device=cpu"])
    cfg["cellmargin"].update(c)
    loader = fake_loader()
    torch.manual_seed(0)
    net = E.build_model(cfg, pretrained=False)
    return cfg, net, get_method(cfg, "cpu", train_df(loader)), loader


def test_cell_margins_follow_the_train_counts():
    cfg, net, method, loader = cm_setup()
    df = train_df(loader)
    n = df.groupby(["class_id", "age_binary"]).size().reindex(
        pd.MultiIndex.from_product([range(NUM_CLASSES), range(2)]), fill_value=0).clip(lower=1).values
    n = torch.tensor(n, dtype=torch.float)
    assert torch.allclose(method.margins, 0.3 * (n.min() / n) ** 0.25)
    assert method.margins.max() == pytest.approx(0.3)


def test_cellmargin_with_one_margin_is_arcface():
    """All cells the same size -> every margin m_max; with m_max = arcface.m the logits are ArcFace's."""
    cfg, net, method, loader = cm_setup(m_max=0.1)
    method.margins = torch.full_like(method.margins, 0.1)
    net.train()
    torch.manual_seed(2)
    ours = method.train_logits(net, loader[0])
    torch.manual_seed(2)
    ref = net(loader[0]["image"], loader[0]["class_id"])
    assert torch.allclose(ours, ref, atol=1e-5)


def test_cellmargin_uses_the_cell_margin_and_arcface_m_for_unknown():
    cfg, net, method, loader = cm_setup()
    net.eval()
    b = dict(loader[0]); b["age_binary"] = b["age_binary"].clone(); b["age_binary"][0] = -1
    logits = method.train_logits(net, b)
    arc = net.arcface
    cos = arc.cosine(net.embed(b["image"]))
    y = b["class_id"]
    cid = M.cell_index(y, b["age_binary"], 2)
    for i in (0, 1):
        m = arc.m if cid[i] < 0 else method.margins[cid[i]].item()
        t = torch.acos(cos[i, y[i]]) + m
        assert logits[i, y[i]].item() == pytest.approx((torch.cos(t) * arc.s).item(), abs=1e-4)
        other = [c for c in range(NUM_CLASSES) if c != y[i]]
        assert torch.allclose(logits[i, other], cos[i, other] * arc.s, atol=1e-5)
    assert torch.equal(method.predict(net, {"image": b["image"]}), net(b["image"]))


def test_cell_margins_ignore_an_empty_cell():
    """One empty train cell must not set n_min (else all other margins go to ~0)."""
    n = torch.tensor([100.0, 200.0, 0.0, 1600.0])
    m = M.cell_margins(n, 0.3)
    assert m[0] == pytest.approx(0.3) and m[2] == pytest.approx(0.3)          # smallest non-empty; empty -> m_max
    assert m[3] == pytest.approx(0.3 * (100 / 1600) ** 0.25)
    with pytest.raises(ValueError, match="no train image"):
        M.cell_margins(torch.zeros(4), 0.3)


def test_cellmargin_with_an_empty_train_cell():
    cfg = C.load_config(CM_CONFIG, ["device=cpu"])
    loader = fake_loader()
    df = train_df(loader)
    df = df[~((df.class_id == 5) & (df.age_binary == 0))]                     # no young DF in train
    method = get_method(cfg, "cpu", df)
    n = df.groupby(["class_id", "age_binary"]).size()
    assert method.margins.max() == pytest.approx(0.3) and method.margins[5 * 2 + 0] == pytest.approx(0.3)
    smallest = n.idxmin()
    assert method.margins[smallest[0] * 2 + smallest[1]] == pytest.approx(0.3)
    assert (method.margins > 0.3 * (1 / n.max()) ** 0.25 * 1.01).all()        # not collapsed by n_min = 1


# ---------------- primary metric of the go/no-go ----------------

from scripts import metrics as MT


def test_eqopp1_min_n_keeps_only_classes_with_enough_samples_in_both_groups():
    # class 0: 40 + 40 rows (kept), TPR 1.0 vs 0.5; class 1: 40 + 10 rows (left out); class 2: 35 + 30 (kept), TPR 0.8 vs 0.8
    y, p, g = [], [], []
    def add(c, grp, n, n_right):
        y.extend([c] * n); g.extend([grp] * n); p.extend([c] * n_right + [(c + 1) % 3] * (n - n_right))
    add(0, 0, 40, 40); add(0, 1, 40, 20)
    add(1, 0, 40, 10); add(1, 1, 10, 10)
    add(2, 0, 35, 28); add(2, 1, 30, 24)
    out = MT.eqopp1_min_n(y, p, g, 3, min_n=30)
    assert out["classes"] == [0, 2] and out["n_classes"] == 2
    assert out["EqOpp1_abs_min30"] == pytest.approx((0.5 + 0.0) / 2)
    full = MT.compute_fairness_metrics(y, p, g, 3)["EqOpp1_abs"]               # all classes: class 1 counts too
    assert full == pytest.approx((0.5 + 0.75 + 0.0) / 3, abs=1e-4)


def test_eqopp1_min_n_counts_lesions_with_lesion_weights():
    # class 0, group 0: 40 images from 20 lesions (weight 1/2 each) -> 20 lesions < 30: left out
    y = [0] * 70; p = [0] * 70; g = [0] * 40 + [1] * 30
    w = [0.5] * 40 + [1.0] * 30
    assert MT.eqopp1_min_n(y, p, g, 2, min_n=30)["n_classes"] == 1             # images: 40 and 30
    out = MT.eqopp1_min_n(y, p, g, 2, min_n=30, sample_weight=w)
    assert out["n_classes"] == 0 and out["classes"] == []
    assert out["EqOpp1_abs_min30"] != out["EqOpp1_abs_min30"]                 # nan
    assert MT.eqopp1_min_n(y, p, g, 2, min_n=20, sample_weight=w)["classes"] == [0]


def test_eqopp1_min_n_ignores_unknown_group_and_empty_group():
    y = [0] * 60 + [0] * 5; p = [0] * 30 + [1] * 30 + [0] * 5; g = [0] * 30 + [1] * 30 + [-1] * 5
    out = MT.eqopp1_min_n(y, p, g, 2, min_n=30)
    assert out["classes"] == [0] and out["EqOpp1_abs_min30"] == pytest.approx(1.0)
    assert MT.eqopp1_min_n([0] * 40, [0] * 40, [0] * 40, 2, min_n=30)["n_classes"] == 0   # no group 1
