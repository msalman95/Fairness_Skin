"""Fitzpatrick17k-C loader, configs and the OT-CFA shared shift with empty cells."""
import glob
import os

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from scripts import config as C
from scripts import engine as E
from scripts import methods as M
from scripts.datasets import (FITZ_LABEL_COLUMNS, build_fitzpatrick17k_c_loaders,
                              load_fitzpatrick17k_c)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NINE = ["inflammatory", "benign dermal", "malignant melanoma"]          # 3 "nine" labels are enough here


def _rows(part, n, labels, fst, qc=None):
    return [dict(filepath=f"f{lab}/{part}_{i}.jpg", fst=fst[i % len(fst)], partition=part, label=lab,
                 nine_partition_label=NINE[int(lab[-1]) % 3], three_partition_label="x",
                 qc=(qc[i] if qc else np.nan))
            for i, lab in enumerate(labels[i % len(labels)] for i in range(n))]


def _csv(tmp_path, images=False):
    labels = ["d0", "d1", "d2", "d3", "d4", "d5"]
    rows = (_rows("train", 24, labels, [1, 2, 3, 4, 5, 6, 0], qc=["3 Wrongly labelled"] + [np.nan] * 23)
            + _rows("val", 12, labels, [3, 4, 0], qc=[np.nan, "1 Diagnostic"] + [np.nan] * 10)
            + _rows("test", 12, labels, [6, 1]))
    df = pd.DataFrame(rows)
    root = tmp_path / "fitz"
    root.mkdir()
    df.to_csv(root / "Fitzpatrick17k-C.csv", index=False)
    if images:
        for fp in df.filepath:
            p = root / "data" / "finalfitz17k" / fp
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((20, 24, 3), np.uint8)).save(p)
    return root, df


def test_load_filters_and_encodes(tmp_path, monkeypatch):
    root, raw = _csv(tmp_path)
    monkeypatch.setitem(FITZ_LABEL_COLUMNS, 6, "label")                 # a 6-class toy task
    d = load_fitzpatrick17k_c(6, root=str(root), verbose=False)
    tr = d["train"]
    assert "train_0.jpg" not in " ".join(tr.image)                      # qc "3 Wrongly labelled" removed
    assert all((x.fst > 0).all() for x in d.values())                   # fst 0 (unknown) removed
    assert len(d["val"]) == 8 and len(d["test"]) == 12                  # qc "1 Diagnostic" is kept
    assert (tr.skin_color_binary == (tr.fst >= 4)).all()                # light I-III 0, dark IV-VI 1
    assert tr.groupby("label").class_id.first().to_dict() == {f"d{i}": i for i in range(6)}   # sorted train labels
    assert (d["test"].image == d["test"].filepath).all()


def test_load_nine_and_errors(tmp_path, monkeypatch):
    root, raw = _csv(tmp_path)
    with pytest.raises(ValueError, match="expected 9"):                 # the toy CSV has 3 nine labels
        load_fitzpatrick17k_c(9, root=str(root), verbose=False)
    with pytest.raises(ValueError, match="must be one of"):
        load_fitzpatrick17k_c(8, root=str(root), verbose=False)
    monkeypatch.setitem(FITZ_LABEL_COLUMNS, 3, "nine_partition_label")
    d = load_fitzpatrick17k_c(3, root=str(root), verbose=False)
    assert sorted(d["train"].nine_partition_label.unique()) == sorted(NINE)
    raw.loc[raw.partition == "test", "label"] = "only_in_test"
    raw.to_csv(root / "Fitzpatrick17k-C.csv", index=False)
    monkeypatch.setitem(FITZ_LABEL_COLUMNS, 6, "label")
    with pytest.raises(ValueError, match="not in train"):
        load_fitzpatrick17k_c(6, root=str(root), verbose=False)


def test_loaders_batches(tmp_path, monkeypatch):
    root, _ = _csv(tmp_path, images=True)
    monkeypatch.setitem(FITZ_LABEL_COLUMNS, 6, "label")
    L = build_fitzpatrick17k_c_loaders(6, root=str(root), batch_size=4, num_workers=0, sampler="group",
                                       image_size=16, crop_size=14, train_eval=True)
    assert set(L) == {"train", "val", "test", "train_df", "train_eval"}
    b = next(iter(L["test"]))
    assert set(b) == {"image", "class_id", "sensitive", "skin_color_binary", "image_id"}
    assert b["image"].shape == (4, 3, 14, 14)
    assert torch.equal(b["sensitive"], b["skin_color_binary"])


def test_all_fitzpatrick_configs_load():
    files = sorted(glob.glob(os.path.join(ROOT, "configs", "fitzpatrick17k_c", "*", "*.yaml")))
    assert len(files) == 33
    names = set()
    for f in files:
        cfg = C.load_config(f)
        k = os.path.basename(os.path.dirname(f))
        assert cfg["data"]["num_classes"] == {"9cls": 9, "114cls": 114}[k]
        assert cfg["name"].endswith("_" + k) and cfg["select"] == {"skin_color": "Dark"}
        assert E.eval_splits(cfg) == ("val", "test")
        assert E.select_split(cfg) == "val"
        assert set(E.select_keys(cfg)) == {"best_acc", "best_bacc", "best_f1", "best_skin_color"}
        assert cfg["metrics"]["save_per_class_tpr"] == (k == "9cls")
        assert cfg["metrics"]["skip_empty_classes"] is True
        names.add(cfg["name"])
    assert len(names) == len(files)                                     # no shared output folder


def test_config_checks():
    path = os.path.join(ROOT, "configs", "fitzpatrick17k_c", "9cls", "baseline.yaml")
    with pytest.raises(ValueError, match="data.split"):
        C.load_config(path, ["data.split=lesion8020"])
    with pytest.raises(ValueError, match="num_classes"):
        C.load_config(path, ["data.num_classes=8"])
    with pytest.raises(ValueError, match="select"):
        C.load_config(path, ["select={sex: Male}"])
    with open(os.path.join(ROOT, "configs", "fitzpatrick17k_c", "9cls", "otcfa_cb.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["stylemix"] = {"layers": ["layer2"], "p": 0.5, "alpha": 0.1, "partner": "cross"}
    with pytest.raises(ValueError, match="stylemix needs an otcfa.cov"):     # per-cell cov: no bank pass
        C.validate(cfg)


def test_shared_shift_empty_cell():
    """shared: an empty (class, group) cell gives its class weight 0 in t, so t equals t without that class."""
    g_ = torch.Generator().manual_seed(0)
    h = torch.randn(60, 5, generator=g_)
    y = torch.arange(60) % 3
    g = (torch.arange(60) // 3) % 2
    g[(y == 2)] = 0                                                     # class 2: no image in group 1
    st = M.shift_stats(h, y, g, 3, 2, "shared")
    assert st["n"][2, 1] == 0 and torch.isfinite(st["t"]).all() and torch.isfinite(st["mu"]).all()
    keep = y < 2
    ref = M.shift_stats(h[keep], y[keep], g[keep], 2, 2, "shared")
    assert torch.allclose(st["t"], ref["t"])
    with pytest.raises(ValueError, match="fewer than 1"):
        M.shift_stats(h, y, g, 3, 2, "pooled_mean", shift_kappa=10.0)
    with pytest.raises(ValueError, match="no class with images in both"):
        M.shift_stats(h, y, torch.zeros_like(g), 3, 2, "shared")


def test_fairness_gaps_ignore_classes_missing_in_a_group():
    """skip_empty_classes: a class with no true image in light or in dark is left out of every gap."""
    from scripts.metrics import compute_all_metrics
    lab = np.array([0, 0, 1, 1, 2, 2, 2])
    grp = np.array([0, 1, 0, 1, 0, 0, 0])                 # class 2: light only
    pred = np.array([0, 1, 1, 1, 2, 0, 2])
    m = compute_all_metrics(lab, pred, grp, num_classes=3, skip_empty_classes=True)
    assert m["n_fair_classes"] == 2 and not any(k.endswith("_skip") for k in m)
    # class 0: TPR light 1, dark 0; class 1: TPR 1, 1 -> EqOpp1_abs = mean(1, 0) over classes 0, 1 only
    assert m["EqOpp1_abs"] == 0.5
    full = compute_all_metrics(lab, pred, grp, num_classes=3)
    assert full["EqOpp1_abs"] == round((1 + 0 + 2 / 3) / 3, 4) and "n_fair_classes" not in full


@pytest.mark.parametrize("layout", ["filepath", "orig_img_name"])
def test_image_column_matches_disk(tmp_path, monkeypatch, layout):
    """Images in class folders (filepath) or flat as <md5hash>.jpg (original download): both load."""
    root, df = _csv(tmp_path)
    df["new_img_name"] = df.filepath.str.split("/").str[1]
    df["orig_img_name"] = [f"{i:032x}.jpg" for i in range(len(df))]
    df.to_csv(root / "Fitzpatrick17k-C.csv", index=False)
    for fp in df[layout]:
        p = root / "data" / "finalfitz17k" / fp
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((20, 24, 3), np.uint8)).save(p)
    monkeypatch.setitem(FITZ_LABEL_COLUMNS, 6, "label")
    L = build_fitzpatrick17k_c_loaders(6, root=str(root), batch_size=4, num_workers=0,
                                       image_size=16, crop_size=14)
    assert (L["train_df"].image == L["train_df"][layout]).all()
    assert next(iter(L["val"]))["image"].shape == (4, 3, 14, 14)
    (root / "data" / "finalfitz17k" / df[layout].iloc[-1]).unlink()      # one test image missing
    with pytest.raises(FileNotFoundError, match="no image column"):
        build_fitzpatrick17k_c_loaders(6, root=str(root), num_workers=0)


def test_sources_from_url():
    """Source website: host of url; a row with no url gets the host its url_alphanum starts with."""
    from scripts.datasets import fitzpatrick17k_c_sources
    df = pd.DataFrame({"url": ["https://www.dermaamin.com/a/b.jpg", "http://atlasdermatologico.com.br/x.jpg",
                               np.nan, np.nan],
                       "url_alphanum": ["httpswwwdermaamincomabjpg", "httpatlasdermatologicocombrxjpg",
                                        "httpwwwdermaamincomsiteimagesq.jpg", "httpotherhostcomz.jpg"]})
    assert fitzpatrick17k_c_sources(df).tolist() == ["dermaamin.com", "atlasdermatologico.com.br",
                                                     "dermaamin.com", ""]
    assert fitzpatrick17k_c_sources(df.drop(columns=["url", "url_alphanum"])).tolist() == [""] * 4


def test_stylemix_partner_same_class_and_source_without_lesion_id():
    """No lesion_id: the source column picks the pool, each image is its own lesion, '' never mixes."""
    df = pd.DataFrame({"image": [f"i{k}" for k in range(8)], "class_id": [0] * 8,
                       "source": ["a", "a", "a", "b", "b", "a", "b", ""]})
    g = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    mx = M.StyleMixer(["layer2"], df, p=1.0, alpha=0.1, partner="cross", seed=0)
    mx.build_bank({"layer2": torch.zeros(8, 4)}, df.class_id.to_numpy(), g)
    assert sorted(mx.candidates(0, 0, 0).tolist()) == [1, 2]            # source a, other group
    assert mx.candidates(3, 0, 0).tolist() == [4, 6]                    # source b
    assert mx.candidates(7, 0, 1) is None                               # unknown source: never mixed
    assert 7 not in mx.candidates(5, 0, 0)                              # ... and never a partner
    same = M.StyleMixer(["layer2"], df, p=1.0, alpha=0.1, partner="same", seed=0)
    same.build_bank({"layer2": torch.zeros(8, 4)}, df.class_id.to_numpy(), g)
    assert same.candidates(0, 0, 0).tolist() == [5]                     # never the image itself
