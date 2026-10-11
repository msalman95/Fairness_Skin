"""Tests for SCP: config section, SNNL-Fair score, pruning, the SCP method hooks and a
3-round train.py run on fake data. Run: python -m pytest tests/test_scp.py
"""
import copy
import math
import os
import sys

import pandas as pd
import pytest
import torch
import yaml

import train as T
from scripts import config as C
from scripts import engine as E
from scripts import methods as M
from scripts.models import MaskedResNet18, build_backbone

NUM_CLASSES = 8
CONFIGS = ["scp_sex_paper", "scp_sex_lesion8020", "scp_age_paper", "scp_age_lesion8020"]


def raw(path):
    with open(f"configs/isic2019/{path}.yaml") as f:
        return yaml.safe_load(f)


# ---------------- config ----------------
@pytest.mark.parametrize("path", CONFIGS)
def test_config_is_gim_plus_scp(path):
    """Only name, method, the method section and epochs differ from the GIM config of the
    same attribute and split (same fine-tune settings, 3 rounds x 10 epochs)."""
    cfg = C.load_config(f"configs/isic2019/{path}.yaml")
    attr, split = path.split("_")[1:]
    assert cfg["scp"] == {"attr": attr, "ratio": 0.02, "rounds": 3, "temperature": 1.0,
                          "score_batch": 128, "stage1": f"baseline_{split}", "stage1_ckpt": "last"}
    assert cfg["train"]["epochs"] == 30 and cfg["model"] == {"arch": "resnet18", "pretrained": False}
    ours, gim = raw(path), raw(f"gim_{attr}_{split}")
    for c in (ours, gim):
        for k in ("name", "method", "scp", "gim"):
            c.pop(k, None)
        c["train"].pop("epochs")
    assert ours == gim


@pytest.mark.parametrize("change, msg", [
    (lambda c: c.pop("scp"), "missing keys"),
    (lambda c: c["scp"].update(attr="skin_color"), "scp.attr"),
    (lambda c: c["scp"].update(ratio=0.001), "scp.ratio"),
    (lambda c: c["scp"].update(ratio=0.4), "scp.ratio"),              # 3 x 204 >= 512
    (lambda c: c["scp"].update(rounds=0), "scp.rounds"),
    (lambda c: c["train"].update(epochs=31), "multiple of"),
    (lambda c: c["scp"].update(temperature=0), "scp.temperature"),
    (lambda c: c["scp"].update(score_batch=1), "scp.score_batch"),
    (lambda c: c["scp"].update(stage1_ckpt="worst"), "scp.stage1_ckpt"),
    (lambda c: c["model"].update(pretrained=True), "pretrained: false"),
    (lambda c: c.update(gim={"attr": "sex"}), "unknown keys"),
    (lambda c: c.update(method="GIM"), "missing keys"),
])
def test_config_errors(change, msg):
    cfg = raw("scp_sex_paper")
    change(cfg)
    with pytest.raises(ValueError, match=msg):
        C.validate(cfg)


def test_out_dir_and_round_in_log_rows(tmp_path):
    cfg = C.load_config("configs/isic2019/scp_sex_paper.yaml", [f"output_root={tmp_path}"])
    assert C.out_dir(cfg) == os.path.join(str(tmp_path), "isic2019", "paper", "scp_sex_paper", "stage1_last")
    rows = [E.run_meta(cfg, epoch=e) for e in (0, 9, 10, 19, 20, 29)]
    assert [r["round"] for r in rows] == [1, 1, 2, 2, 3, 3]
    assert rows[0]["stage1_ckpt"] == "last" and rows[0]["method"] == "SCP"
    assert "round" not in E.run_meta(cfg)                               # no epoch, no round
    assert M.stage1_path(cfg) == os.path.join(str(tmp_path), "isic2019", "paper", "baseline_paper",
                                              "last_seed42.pth")


# ---------------- score ----------------
def reference_scores(feats, groups, T, b, perm):
    """Loop version of paper Eq. 1 (slow, for the test only)."""
    n, c, _ = feats.shape
    out = torch.zeros(c, dtype=torch.float64)
    nb = n // b
    for t in range(nb):
        idx = perm[t * b:(t + 1) * b]
        for k in range(c):
            m = feats[idx, k].double()
            g = groups[idx]
            vals = []
            for i in range(b):
                num = sum(math.exp(-((m[i] - m[j]) ** 2).sum().item() / T)
                          for j in range(b) if j != i and g[j] == g[i])
                den = sum(math.exp(-((m[i] - m[p]) ** 2).sum().item() / T) for p in range(b) if p != i)
                if any(g[j] == g[i] for j in range(b) if j != i):
                    vals.append(-math.log(num / den))
            out[k] += sum(vals) / len(vals)
    return (out / nb).float()


def test_snnl_fair_scores_match_the_paper_formula():
    torch.manual_seed(0)
    feats, groups = torch.rand(22, 3, 4), torch.randint(0, 2, (22,))
    perm = torch.randperm(22, generator=torch.Generator().manual_seed(7))
    got = M.snnl_fair_scores(feats, groups, 0.5, 6, torch.Generator().manual_seed(7))
    assert torch.allclose(got, reference_scores(feats, groups, 0.5, 6, perm), atol=1e-5)


def test_channel_that_separates_the_groups_scores_lowest():
    torch.manual_seed(1)
    groups = torch.arange(40) % 2
    feats = torch.rand(40, 4, 6)
    feats[:, 2] += 5.0 * groups[:, None]                 # channel 2 tells the groups apart
    s = M.snnl_fair_scores(feats, groups, 1.0, 10, torch.Generator().manual_seed(0))
    assert s.argmin().item() == 2
    assert s[2] < 0.01 and all(s[k] > 0.3 for k in (0, 1, 3))


def test_large_distances_give_no_nan():
    """exp(-d) underflows for large d; the log-space form still gives finite scores."""
    torch.manual_seed(2)
    feats, groups = 1e3 * torch.rand(20, 3, 16), torch.arange(20) % 2
    s = M.snnl_fair_scores(feats, groups, 1.0, 10, torch.Generator().manual_seed(0))
    assert torch.isfinite(s).all()


def test_last_partial_batch_dropped_and_too_few_images():
    feats, groups = torch.rand(10, 2, 3), torch.arange(10) % 2
    with pytest.raises(ValueError, match="fewer than one score batch"):
        M.snnl_fair_scores(feats, groups, 1.0, 11)
    perm = torch.randperm(10, generator=torch.Generator().manual_seed(3))
    got = M.snnl_fair_scores(feats, groups, 1.0, 4, torch.Generator().manual_seed(3))
    assert torch.allclose(got, reference_scores(feats, groups, 1.0, 4, perm), atol=1e-5)  # 2 batches


def test_scp_prune_skips_pruned_channels():
    scores = torch.tensor([0.1, 0.5, 0.2, 0.9, 0.3, 0.4, 0.8, 0.7, 0.6, 1.0])
    mask = torch.ones(10)
    mask[0] = 0                                          # pruned in an earlier round
    new_mask, new = M.scp_prune(scores, 0.2, mask)       # int(0.2 * 10) = 2
    assert sorted(new.tolist()) == [2, 4]
    assert torch.where(new_mask == 0)[0].tolist() == [0, 2, 4]


# ---------------- model and method hooks ----------------
def small_net(seed=0):
    torch.manual_seed(seed)
    return build_backbone("resnet18", NUM_CLASSES, pretrained=False).eval()


def rows(n=24):
    torch.manual_seed(2)
    return [{"image": torch.randn(3, 64, 64), "class_id": i % NUM_CLASSES,
             "sex_binary": i % 2, "age_binary": (i // 3) % 2} for i in range(n)]


def loader(data, batch=8):
    return torch.utils.data.DataLoader(data, batch_size=batch)


def scp_cfg(tmp_path, *sets):
    return C.load_config("configs/isic2019/scp_sex_paper.yaml",
                         [f"output_root={tmp_path}", "scp.score_batch=8", *sets])


def write_stage1(cfg, net, method="Vanilla"):
    base = copy.deepcopy(C.load_config("configs/isic2019/baseline_paper.yaml"))
    base["method"] = method
    path = M.stage1_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": net.state_dict(), "epoch": 199, "config": base}, path)
    return path


def test_one_mask_for_all_images(tmp_path):
    cfg = scp_cfg(tmp_path)
    net = E.build_model(cfg)
    assert isinstance(net, MaskedResNet18) and net.masks.shape == (1, 512)
    net.eval()
    net.masks[0] = 0                                     # every channel pruned
    b = next(iter(loader(rows())))
    with torch.no_grad():
        logits = M.get_method(cfg, "cpu").predict(net, b)
    assert torch.allclose(logits, net.net.fc.bias.expand(len(logits), -1), atol=1e-6)
    fresh = E.build_model(cfg)                           # test.py: masks come from the checkpoint
    fresh.load_state_dict(net.state_dict())
    assert fresh.masks.sum() == 0


def test_rounds_prune_and_accumulate(tmp_path):
    cfg = scp_cfg(tmp_path)
    stage1 = small_net(5)
    write_stage1(cfg, stage1)
    net = E.build_model(cfg)
    method = M.get_method(cfg, "cpu")
    loaders = {"train_eval": loader(rows())}
    out = tmp_path / "run"; out.mkdir()
    method.prepare(net, loaders, str(out))
    for k, v in stage1.state_dict().items():
        assert torch.equal(net.net.state_dict()[k], v)

    with torch.no_grad():                                # round 1 by hand, from the stage 1 net
        feats = torch.cat([MaskedResNet18(stage1, 1).layer4(b["image"]).flatten(2) for b in loaders["train_eval"]])
    groups = torch.tensor([r["sex_binary"] for r in rows()])
    want = M.snnl_fair_scores(feats, groups, 1.0, 8, torch.Generator().manual_seed(42 * 100 + 1))

    changed = [method.start_epoch(net, loaders, str(out), e) for e in range(30)]
    assert [e for e, c in enumerate(changed) if c] == [0, 10, 20]
    saved = torch.load(out / "scp_scores_seed42.pt")
    assert [r["round"] for r in saved["rounds"]] == [1, 2, 3]
    assert torch.allclose(saved["rounds"][0]["scores"], want, atol=1e-5)
    assert sorted(saved["rounds"][0]["new"]) == sorted(torch.argsort(want)[:10].tolist())
    pruned = [set(r["pruned"]) for r in saved["rounds"]]
    assert [len(p) for p in pruned] == [10, 20, 30] and pruned[0] < pruned[1] < pruned[2]
    assert torch.where(net.masks[0] == 0)[0].tolist() == sorted(pruned[2])


def test_stage1_must_be_vanilla_and_exist(tmp_path):
    cfg = scp_cfg(tmp_path)
    net = E.build_model(cfg)
    with pytest.raises(SystemExit, match="SCP: stage 1 checkpoint not found"):
        M.get_method(cfg, "cpu").prepare(net, {}, str(tmp_path))
    write_stage1(cfg, small_net(), method="GIM")
    with pytest.raises(SystemExit, match="SCP: stage 1 must be a Vanilla run"):
        M.get_method(cfg, "cpu").prepare(net, {}, str(tmp_path))


def test_other_methods_never_change_the_model():
    cfg = C.load_config("configs/isic2019/gim_sex_paper.yaml")
    assert not any(M.get_method(cfg, "cpu").start_epoch(None, {}, "", e) for e in range(10))


# ---------------- train.py, 3 rounds ----------------
def test_train_runs_three_rounds(tmp_path, monkeypatch, capsys):
    """train.py on fake data: 6 epochs in 3 rounds; a new optimizer at each round; the
    log rows have the round; each checkpoint holds the mask of its own epoch."""
    cfg = scp_cfg(tmp_path, "train.epochs=6", "device=cpu", "train.batch_size=8")
    write_stage1(cfg, small_net(3))
    data = rows()
    fake = {"train": loader(data), "train_eval": loader(data), "val": loader(data),
            "test": loader(data), "hold_out_test_set": loader(data),
            "train_df": pd.DataFrame({"class_id": [r["class_id"] for r in data]})}
    monkeypatch.setattr(E, "build_loaders", lambda c, train_eval=False: fake)
    monkeypatch.setattr(C, "from_args", lambda args: copy.deepcopy(cfg))
    made = []
    real = T.build_optimizer
    monkeypatch.setattr(T, "build_optimizer", lambda c, n: made.append(1) or real(c, n))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "x"])
    T.main()

    assert len(made) == 4                                # before the loop + rounds 1, 2, 3
    out = C.out_dir(cfg)
    with open(os.path.join(out, "log_seed42.txt")) as f:
        log = [yaml.safe_load(line) for line in f]
    assert [(r["epoch"], r["round"]) for r in log] == [(0, 1), (1, 1), (2, 2), (3, 2), (4, 3), (5, 3)]
    last = torch.load(os.path.join(out, "last_seed42.pth"))
    assert (last["model"]["masks"] == 0).sum() == 30
    for name in E.select_keys(cfg):
        ck = torch.load(os.path.join(out, f"{name}_seed42.pth"))
        assert (ck["model"]["masks"] == 0).sum() == 10 * E.scp_round(cfg, ck["epoch"])
    assert "round 3 (epoch 4)" in capsys.readouterr().out
