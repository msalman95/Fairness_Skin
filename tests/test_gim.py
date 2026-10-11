"""Tests for GIM: config section, scheduler none, MaskedResNet18, get_sensitive_channel, the masks
and the GIM method hooks. Run: python -m pytest tests/test_gim.py
"""
import copy
import os

import pytest
import torch
import torch.nn.functional as F
import yaml

import train as T
from scripts import config as C
from scripts import engine as E
from scripts import methods as M
from scripts.models import MaskedResNet18, build_backbone

NUM_CLASSES = 8
CONFIGS = ["gim_sex_paper", "gim_sex_lesion8020", "gim_age_paper", "gim_age_lesion8020"]


def raw(path):
    with open(f"configs/isic2019/{path}.yaml") as f:
        return yaml.safe_load(f)


# ---------------- config ----------------
@pytest.mark.parametrize("path", CONFIGS)
def test_config_is_baseline_plus_gim(path):
    """Only name, method, gim, pretrained, epochs, lr, weight decay and scheduler differ
    from the baseline of the same split."""
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    attr, split = path.split("_")[1:]
    assert cfg["gim"] == {"attr": attr, "ratio": 0.02, "stage1": f"baseline_{split}", "stage1_ckpt": "last"}
    assert cfg["train"]["optimizer"] == {"name": "adam", "lr": 1e-5, "weight_decay": 0.0}
    assert cfg["train"]["scheduler"] == {"name": "none"} and cfg["train"]["epochs"] == 10
    ours, base = raw(path), raw(f"baseline_{split}")
    for c in (ours, base):
        for k in ("name", "method", "gim"):
            c.pop(k, None)
        c["model"].pop("pretrained")
        c["train"].pop("epochs"); c["train"].pop("optimizer"); c["train"].pop("scheduler")
    assert ours == base


@pytest.mark.parametrize("path", ["baseline_paper", "baseline_lesion8020", "arcface_paper",
                                  "fairadabn_sex_paper", "baseline_cb_paper"])
def test_other_configs_still_load(path):
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    assert cfg["train"]["scheduler"] == {"name": "step", "step_size": 160, "gamma": 0.1}
    assert "gim" not in cfg


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("gim"), "missing keys"),
    (lambda c: c["gim"].update(attr="skin_color"), "gim.attr"),
    (lambda c: c["gim"].update(ratio=0.001), "gim.ratio"),
    (lambda c: c["gim"].update(ratio=1.0), "gim.ratio"),
    (lambda c: c["gim"].update(stage1_ckpt="worst"), "stage1_ckpt"),
    (lambda c: c["model"].update(pretrained=True), "pretrained: false"),
    (lambda c: c.update(method="Vanilla"), "unknown keys"),                 # gim on a baseline
    (lambda c: c["train"]["scheduler"].update(step_size=10), "unknown keys"),   # none has no keys
    (lambda c: c["train"]["scheduler"].update(name="cosine"), "scheduler.name"),
])
def test_config_errors(change, msg):
    cfg = raw("gim_sex_paper")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_build_scheduler_none():
    cfg = C.load_config("configs/isic2019/gim_sex_paper.yaml")
    opt = torch.optim.Adam(torch.nn.Linear(2, 2).parameters(), lr=1e-5)
    assert T.build_scheduler(cfg, opt) is None
    base = C.load_config("configs/isic2019/baseline_paper.yaml")
    assert isinstance(T.build_scheduler(base, opt), torch.optim.lr_scheduler.StepLR)


# ---------------- model ----------------
def small_net(seed=0):
    torch.manual_seed(seed)
    return build_backbone("resnet18", NUM_CLASSES, pretrained=False).eval()


def test_all_ones_mask_is_the_plain_net():
    net = small_net()
    gim = MaskedResNet18(net, 2).eval()
    x, g = torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 1, 0])
    with torch.no_grad():
        assert torch.allclose(gim(x, g), net(x), atol=1e-6)


def test_mask_by_group():
    """Each row uses the mask of its own group, at the layer4 output."""
    net = small_net()
    gim = MaskedResNet18(net, 2).eval()
    gim.masks[0, :10] = 0
    gim.masks[1, 100:110] = 0
    x, g = torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 1, 0])
    with torch.no_grad():
        out = gim(x, g)
        f = gim.layer4(x)
        for i in range(4):
            fi = f[i:i + 1] * gim.masks[g[i]].view(1, -1, 1, 1)
            want = net.fc(torch.flatten(net.avgpool(fi), 1))
            assert torch.allclose(out[i:i + 1], want, atol=1e-6)


def test_stage1_weights_load_and_masks_in_checkpoint():
    """Stage 1 (plain resnet18) keys load into .net; the masks are in the state dict, so
    test.py (build_model + load_state_dict) gets the trained masks back."""
    gim = MaskedResNet18(build_backbone("resnet18", NUM_CLASSES, pretrained=False), 2)
    gim.net.load_state_dict(small_net(1).state_dict())
    gim.masks[1, 5] = 0
    cfg = C.load_config("configs/isic2019/gim_sex_paper.yaml")
    fresh = E.build_model(cfg)
    assert isinstance(fresh, MaskedResNet18) and fresh.masks.shape == (2, 512)
    fresh.load_state_dict(gim.state_dict())
    assert fresh.masks[1, 5] == 0 and fresh.masks.sum() == 2 * 512 - 1


# ---------------- score and masks ----------------
def reference_score(f_own, f_other):
    """Loop version of paper Eq. 1 and 2 for one group (slow, for the test only)."""
    n, c, _ = f_own.shape
    s = torch.zeros(c)
    for ch in range(c):
        a = F.normalize(f_own[:, ch], dim=-1)
        b = F.normalize(f_other[:, ch], dim=-1)
        mu_a = F.normalize(a.mean(0), dim=0)
        mu_b = F.normalize(b.mean(0), dim=0)
        tot = 0.0
        for i in range(n):
            ca, cb = a[i] @ mu_a, a[i] @ mu_b
            tot += torch.log(torch.exp(ca) / (torch.exp(ca) + torch.exp(cb)))
        s[ch] = tot / n
    return s


def test_get_sensitive_channel_matches_reference():
    torch.manual_seed(4)
    fa, fb = torch.rand(7, 5, 4), torch.rand(9, 5, 4)
    assert torch.allclose(M.get_sensitive_channel(fa, fb), reference_score(fa, fb), atol=1e-5)


def test_get_sensitive_channel_low_for_a_channel_that_looks_like_the_other_group():
    """Channel 0 separates the groups; in channel 1 the own group looks like the other one."""
    own = torch.tensor([[1.0, 0.0], [0.0, 1.0]]).expand(6, 2, 2).clone()
    other = torch.tensor([[0.0, 1.0], [0.0, 1.0]]).expand(6, 2, 2).clone()
    s = M.get_sensitive_channel(own, other)
    assert s[0] > s[1]


def test_gim_masks_k_lowest_per_group():
    scores = torch.tensor([[5.0, 1.0, 3.0, 0.0, 4.0], [0.0, 2.0, 1.0, 3.0, 4.0]])
    m = M.gim_masks(scores, 0.4)                       # int(0.4 * 5) = 2
    assert m.tolist() == [[1, 0, 1, 0, 1], [0, 1, 0, 1, 1]]


# ---------------- method hooks ----------------
def fake_loader(n=12, batch=4):
    torch.manual_seed(2)
    rows = [{"image": torch.randn(3, 64, 64), "class_id": i % NUM_CLASSES,
             "sex_binary": i % 2, "age_binary": (i // 3) % 2} for i in range(n)]
    return torch.utils.data.DataLoader(rows, batch_size=batch)


def gim_cfg(tmp_path, **gim):
    cfg = C.load_config("configs/isic2019/gim_sex_paper.yaml")
    cfg["output_root"] = str(tmp_path)
    cfg["gim"].update(gim)
    return cfg


def write_stage1(cfg, net, changes=()):
    base = copy.deepcopy(C.load_config("configs/isic2019/baseline_paper.yaml"))
    base["output_root"] = cfg["output_root"]
    for (sec, k), v in dict(changes).items():
        base[sec][k] = v
    path = M.stage1_path(cfg)
    os.makedirs(os.path.dirname(path))
    torch.save({"model": net.state_dict(), "epoch": 199, "config": base}, path)
    return path


def test_stage1_path_uses_seed_and_ckpt(tmp_path):
    cfg = gim_cfg(tmp_path, stage1_ckpt="best_bacc")
    cfg["seed"] = 43
    assert M.stage1_path(cfg) == os.path.join(str(tmp_path), "isic2019", "paper", "baseline_paper",
                                              "best_bacc_seed43.pth")


def test_out_dir_has_one_subfolder_per_stage1_ckpt(tmp_path):
    """GIM runs from different stage 1 checkpoints do not overwrite each other; log rows
    say which checkpoint; other methods keep <name>/."""
    a, b = gim_cfg(tmp_path, stage1_ckpt="last"), gim_cfg(tmp_path, stage1_ckpt="best_bacc")
    base = os.path.join(str(tmp_path), "isic2019", "paper", "gim_sex_paper")
    assert C.out_dir(a) == os.path.join(base, "stage1_last")
    assert C.out_dir(b) == os.path.join(base, "stage1_best_bacc")
    assert E.run_meta(b, epoch=0)["stage1_ckpt"] == "best_bacc"
    van = C.load_config("configs/isic2019/baseline_paper.yaml")
    assert C.out_dir(van) == os.path.join("outputs", "isic2019", "paper", "baseline_paper")
    assert "stage1_ckpt" not in E.run_meta(van)


@pytest.mark.parametrize("attr, col", [("sex", "sex_binary"), ("age", "age_binary")])
def test_prepare_loads_stage1_and_sets_masks(tmp_path, attr, col):
    cfg = gim_cfg(tmp_path, attr=attr, ratio=0.02)
    stage1 = small_net(5)
    write_stage1(cfg, stage1)
    net = E.build_model(cfg)
    out = tmp_path / "run"; out.mkdir()
    loader = fake_loader()
    M.get_method(cfg, "cpu").prepare(net, {"train_eval": loader}, str(out))

    for k, v in stage1.state_dict().items():
        assert torch.equal(net.net.state_dict()[k], v)
    # the same scores and masks by hand, from the stage 1 net
    with torch.no_grad():
        feats = torch.cat([MaskedResNet18(stage1, 2).layer4(b["image"]).flatten(2) for b in loader])
    groups = torch.cat([b[col] for b in loader])
    want = torch.stack([M.get_sensitive_channel(feats[groups == g], feats[groups != g]) for g in (0, 1)])
    saved = torch.load(out / "gim_scores_seed42.pt")
    assert torch.allclose(saved["scores"], want, atol=1e-6)
    assert torch.equal(net.masks, M.gim_masks(want, 0.02))
    assert (net.masks == 0).sum(1).tolist() == [10, 10]


def test_prepare_stops_on_missing_or_other_stage1(tmp_path):
    cfg = gim_cfg(tmp_path)
    net = E.build_model(cfg)
    with pytest.raises(SystemExit, match="not found"):
        M.get_method(cfg, "cpu").prepare(net, {"train_eval": fake_loader()}, str(tmp_path))
    write_stage1(cfg, small_net(), {("data", "crop_size"): 224})
    with pytest.raises(SystemExit, match="crop_size"):
        M.get_method(cfg, "cpu").prepare(net, {"train_eval": fake_loader()}, str(tmp_path))


def test_train_and_predict_use_the_group_mask(tmp_path):
    cfg = gim_cfg(tmp_path)
    net = E.build_model(cfg).eval()
    net.masks[1] = 0                                    # Male: every channel masked
    method = M.get_method(cfg, "cpu", train_df=None)
    b = next(iter(fake_loader()))
    with torch.no_grad():
        logits = method.predict(net, b)
    male = b["sex_binary"] == 1
    bias = net.net.fc.bias.expand(int(male.sum()), -1)
    assert torch.allclose(logits[male], bias, atol=1e-6)      # masked out: only the fc bias
    assert not torch.allclose(logits[~male], net.net.fc.bias.expand(int((~male).sum()), -1))
    assert M.METHODS["GIM"].needs_train_eval and not M.METHODS["Vanilla"].needs_train_eval
