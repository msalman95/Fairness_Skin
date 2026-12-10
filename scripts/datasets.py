"""ISIC 2019 and Fitzpatrick17k-C datasets, transforms and samplers.

ISIC 2019 reads fixed split CSVs made one time by make_isic2019_splits.py
(no split is made at train time). Two conditions:

    "paper"      -> isic2019_paper_image_s4242_{train,val,test}.csv
                    image level 60/20/20, stratified on class_id, seed 4242
                    (same calls as isic2019_holdout_score_v2 in the paper code)
                    on all rows, then rows with a missing sex/age removed
    "lesion8020" -> isic2019_lesion_8020_s4242_{train,val}.csv
                    80/20 train/val: per class, 20% of its lesion IDs go to val
                    (rows with a missing sex/age removed before the split)

Both conditions also give "hold_out_test_set": the separate ISIC 2019 test
set (its own CSV and image folder), which is never part of a split.

Quick use:
    loaders = build_isic2019_loaders("paper")
    loaders["train"], loaders["val"], loaders["test"], loaders["hold_out_test_set"]
    loaders = build_isic2019_loaders("lesion8020")
    loaders["train"], loaders["val"], loaders["hold_out_test_set"]

Fitzpatrick17k-C (Abhishek et al., Scientific Data 2025) uses the fixed `partition` column of
Fitzpatrick17k-C.csv (no split is made here), condition "fixed" (train / val / test):
    loaders = build_fitzpatrick17k_c_loaders(num_classes=9)     # or 114
    loaders["train"], loaders["val"], loaders["test"]
"""
import hashlib
import json
import os
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import InterpolationMode

from scripts.augment import AutoAugment, Cutout_v0

# Paper code uses mean 0 / std 1 (setMean 0, setStd 1), i.e. only ToTensor's [0, 1] scaling.
NORM_MEAN = [0.0, 0.0, 0.0]
NORM_STD = [1.0, 1.0, 1.0]


def default_transform(image_size=128, crop_size=112, train=False):
    """Simple augmentation (not used by train.py). For the paper replication,
    use paper_transform()."""
    if train:
        return T.Compose([
            T.Resize(image_size),                          # shorter side -> image_size
            T.RandomCrop(crop_size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(NORM_MEAN, NORM_STD),
        ])
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(crop_size),                           # deterministic match to RandomCrop
        T.ToTensor(),
        T.Normalize(NORM_MEAN, NORM_STD),
    ])


def make_weighted_sampler(df, balance_by="class", class_col="class_id",
                          sensitive_col=None, power=1.0, num_samples=None,
                          replacement=True, seed=None):
    """
    Build a WeightedRandomSampler from the (already-split) TRAIN dataframe.
      balance_by : 'class' (disease) | 'group' (sensitive) | 'cell' (class x sensitive)
      power      : 1.0 = inverse frequency (as get_weighted_sampler in the paper code);
                   0.5 = gentler sqrt sampling
    df row order MUST match the Dataset's order (pass the same df you built the
    train Dataset from), so weights align index-for-index.
    """
    df = df.reset_index(drop=True)
    col = lambda c: df[c].astype(str)
    if balance_by == "class":
        key = col(class_col)
    elif balance_by == "group":
        assert sensitive_col, "sensitive_col required for balance_by='group'"
        key = col(sensitive_col)
    elif balance_by == "cell":
        assert sensitive_col, "sensitive_col required for balance_by='cell'"
        key = col(class_col) + "_" + col(sensitive_col)
    else:
        raise ValueError(f"unknown balance_by={balance_by!r}")

    counts = key.map(key.value_counts())
    weights = torch.as_tensor((1.0 / counts.to_numpy()) ** power, dtype=torch.double)

    gen = None
    if seed is not None:
        gen = torch.Generator(); gen.manual_seed(int(seed))
    return WeightedRandomSampler(weights, num_samples or len(df),
                                 replacement=replacement, generator=gen)


def seed_worker(worker_id):
    """Seed numpy/random in each DataLoader worker (AutoAugment and Cutout use them)."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


# ======================================================================
# ISIC 2019
# ======================================================================

ISIC2019_ROOT = "/local/scratch/datasets/Medical/ISIC2019"


def isic2019_paths(root=ISIC2019_ROOT):
    """Paths under the ISIC 2019 root folder (the split CSVs are in root too)."""
    return dict(root=root,
                image_dir=os.path.join(root, "ISIC_2019_Training_Input"),
                hold_out_csv=os.path.join(root, "ISIC_2019_test_clean.csv"),
                hold_out_image_dir=os.path.join(root, "ISIC_2019_Test_Input"))


_DEFAULT = isic2019_paths()
ISIC2019_TRAIN_IMAGE_DIR = _DEFAULT["image_dir"]
HOLD_OUT_TEST_CSV = _DEFAULT["hold_out_csv"]
HOLD_OUT_TEST_IMAGE_DIR = _DEFAULT["hold_out_image_dir"]
ISIC2019_CONDITIONS = {
    "paper": ("isic2019_paper_image_s4242", ("train", "val", "test")),
    "lesion8020": ("isic2019_lesion_8020_s4242", ("train", "val")),
}


def paper_transform(train, image_size=128, crop_size=112):
    """Same order and values as ISIC2019_Augmentations in the paper code
    (dataloaders/isic2019_data.py, used by isic2019_dataloader_score_v2).
    AutoAugment and Cutout_v0 are copied from the paper code (scripts/augment.py)."""
    if not train:
        return T.Compose([T.Resize(image_size), T.CenterCrop(crop_size),
                          T.ToTensor(), T.Normalize(NORM_MEAN, NORM_STD)])
    affine = [T.RandomAffine(180, scale=(0.8, 1.2), shear=10, interpolation=m)
              for m in (InterpolationMode.NEAREST, InterpolationMode.BICUBIC,
                        InterpolationMode.BILINEAR)]
    return T.Compose([
        T.Resize(image_size),                       # shorter side -> 128
        T.RandomCrop(crop_size),                    # 112
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice(affine),                     # full rotation, scale, shear
        T.ColorJitter(brightness=32. / 255., saturation=0.5),
        AutoAugment(),                              # CIFAR-10 policy
        Cutout_v0(n_holes=1, length=16),             # on PIL, before ToTensor (as in paper)
        T.ToTensor(),
        T.Normalize(NORM_MEAN, NORM_STD),
    ])


def _image_list_hash(images):
    """Order-free hash of a split's image ids (same as make_isic2019_splits.py)."""
    return hashlib.sha256("\n".join(sorted(map(str, images))).encode()).hexdigest()


ISIC2019_ATTRS = ("sex_binary", "age_binary")   # sex: female 0, male 1


def _check_attrs(df, path, attrs=ISIC2019_ATTRS):
    """Stop if a sensitive attribute is missing (NaN or -1): some methods need it."""
    for c in attrs:
        if c not in df.columns:
            raise ValueError(f"{path} has no column '{c}'")
        v = pd.to_numeric(df[c], errors="coerce")
        n = int((v.isna() | (v == -1)).sum())
        if n:
            raise ValueError(f"{path}: {n} rows have a missing '{c}'. Remove those rows "
                             f"(make_isic2019_splits.py does this for the split CSVs).")


def load_isic2019_split(condition, split, root=ISIC2019_ROOT, check_hash=True):
    """Read one split CSV. Row order is kept as saved.
    With check_hash, the image list must match <prefix>_manifest.json."""
    if condition not in ISIC2019_CONDITIONS:
        raise ValueError(f"condition must be one of {list(ISIC2019_CONDITIONS)}, got {condition!r}")
    prefix, splits = ISIC2019_CONDITIONS[condition]
    if split not in splits:
        raise ValueError(f"condition {condition!r} has splits {splits}, not {split!r}")
    path = os.path.join(root, f"{prefix}_{split}.csv")
    df = pd.read_csv(path)
    _check_attrs(df, path)
    if check_hash:
        manifest = os.path.join(root, f"{prefix}_manifest.json")
        if not os.path.exists(manifest):
            warnings.warn(f"no manifest at {manifest}: cannot check that {path} is the fixed split")
        else:
            with open(manifest) as f:
                want = json.load(f)["splits"][split]["image_list_sha256"]
            if _image_list_hash(df["image"]) != want:
                raise RuntimeError(f"{path} does not match its manifest; the split changed")
    return df


def load_hold_out_test_set(csv_path=HOLD_OUT_TEST_CSV):
    """Read the separate ISIC 2019 test set CSV (same columns as the split CSVs)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"hold_out_test_set CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    _check_attrs(df, csv_path)
    return df


class ImageCSVDataset(Dataset):
    """Images listed in a split CSV / df (image, class_id, and the attrs columns).

    Image path: <image_dir>/<image><image_ext>. ISIC 2019: image is the image id, image_ext
    ".jpg", attrs age_binary + sex_binary. Fitzpatrick17k-C: image is the relative filepath
    (with .jpg), image_ext "", attrs skin_color_binary. Pass either csv_path or a pre-sliced df.
    The split dfs have no missing attribute values (those rows are removed before).
    """
    def __init__(self, csv_path=None, image_dir=None, df=None, transform=None,
                 sensitive_attr="sex_binary", image_ext=".jpg",
                 image_size=128, crop_size=112, attrs=None):
        if df is not None:
            self.df = df.reset_index(drop=True)
        elif csv_path is not None:
            self.df = pd.read_csv(csv_path).reset_index(drop=True)
        else:
            raise ValueError("provide either csv_path or df")
        assert image_dir is not None, "image_dir is required"
        assert "class_id" in self.df.columns, "csv must contain class_id"
        assert sensitive_attr in self.df.columns, f"csv must contain '{sensitive_attr}'"

        self.image_dir = image_dir
        self.image_ext = image_ext
        self.sensitive_attr = sensitive_attr
        self.attrs = ISIC2019_ATTRS if attrs is None else tuple(attrs)
        self.transform = transform if transform is not None else \
            paper_transform(train=False, image_size=image_size, crop_size=crop_size)

    def __len__(self):
        return len(self.df)

    def _path(self, image_id):
        return os.path.join(self.image_dir, f"{image_id}{self.image_ext}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._path(row["image"])
        try:
            img = Image.open(path).convert("RGB")   # paper: io.imread + gray2rgb
        except FileNotFoundError:
            raise FileNotFoundError(f"image not found: {path}")
        return {
            "image": self.transform(img),
            "class_id": int(row["class_id"]),
            "sensitive": int(row[self.sensitive_attr]),   # the selected group axis
            **{a: int(row.get(a, -1)) for a in self.attrs},
            "image_id": row["image"],
        }

    def cell_counts(self):
        """(class_id x sensitive) counts, the joint-cell table."""
        return self.df.groupby(["class_id", self.sensitive_attr]).size().unstack(fill_value=0)

    def check_images(self):
        """One-time hygiene: report any rows whose image file is missing."""
        miss = [i for i in self.df["image"] if not os.path.exists(self._path(i))]
        print(f"{len(miss)}/{len(self.df)} images missing")
        return miss


def _make_loaders(dfs, image_dir, attrs, image_ext, sensitive_attr, batch_size, num_workers,
                  train_shuffle, sampler, sampler_attr, seed, image_size, crop_size, train_eval,
                  extra_eval=()):
    """DataLoaders of the split dfs ({split: df}, "train" gets the paper augmentation and the
    sampler, the other splits the eval transform, no shuffle), + "train_df" (+ "train_eval").
    extra_eval: (name, df, image_dir) eval sets with their own image folder (hold_out_test_set)."""
    if sampler not in ("none", "class", "group"):
        raise ValueError(f"sampler must be none | class | group, got {sampler!r}")
    gen = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              worker_init_fn=seed_worker)
    eval_tf = paper_transform(False, image_size, crop_size)
    ds_kw = dict(sensitive_attr=sensitive_attr, image_ext=image_ext, attrs=attrs)

    def eval_loader(df, img_dir):
        ds = ImageCSVDataset(df=df, image_dir=img_dir, transform=eval_tf, **ds_kw)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)

    out = {}
    for split, df in dfs.items():
        if split != "train":
            out[split] = eval_loader(df, image_dir)
            continue
        ds = ImageCSVDataset(df=df, image_dir=image_dir,
                             transform=paper_transform(True, image_size, crop_size), **ds_kw)
        smp = None if sampler == "none" else \
            make_weighted_sampler(ds.df, balance_by=sampler, sensitive_col=sampler_attr, seed=seed)
        out[split] = DataLoader(ds, batch_size=batch_size, sampler=smp,
                                shuffle=train_shuffle and smp is None,
                                generator=gen, **kw)
        out["train_df"] = ds.df
        if train_eval:
            out["train_eval"] = eval_loader(df, image_dir)
    for name, df, img_dir in extra_eval:
        out[name] = eval_loader(df, img_dir)
    return out


def build_isic2019_loaders(condition, image_dir=ISIC2019_TRAIN_IMAGE_DIR,
                           sensitive_attr="sex_binary", batch_size=64, num_workers=8,
                           root=ISIC2019_ROOT, hold_out_test_set=True,
                           hold_out_csv=HOLD_OUT_TEST_CSV,
                           hold_out_image_dir=HOLD_OUT_TEST_IMAGE_DIR,
                           train_shuffle=False, sampler="none", sampler_attr="sex_binary",
                           seed=4242,
                           image_size=128, crop_size=112, check_hash=True, train_eval=False):
    """DataLoaders for one condition, with the paper's augmentation on train.

    Returns a dict with the condition's splits ("train", "val"[, "test"]),
    "hold_out_test_set" (if hold_out_test_set=True) and "train_df".

    train_shuffle=False matches isic2019_dataloader_score_v2 in the paper code:
    its train DataLoader has no shuffle and no sampler (the row order is the
    random order from train_test_split, the same in every epoch).
    sampler: "none" | "class" (inverse class frequency, as get_weighted_sampler in
    the paper code) | "group" (inverse frequency of sampler_attr, e.g. sex_binary).
    A sampler overrides shuffle.
    train_eval=True also gives "train_eval": the train split with the eval transform,
    in row order (for methods that score the train images, e.g. GIM).
    """
    if condition not in ISIC2019_CONDITIONS:
        raise ValueError(f"condition must be one of {list(ISIC2019_CONDITIONS)}, got {condition!r}")
    _, splits = ISIC2019_CONDITIONS[condition]
    dfs = {split: load_isic2019_split(condition, split, root, check_hash) for split in splits}
    extra = [("hold_out_test_set", load_hold_out_test_set(hold_out_csv), hold_out_image_dir)] \
        if hold_out_test_set else []
    return _make_loaders(dfs, image_dir, ISIC2019_ATTRS, ".jpg", sensitive_attr, batch_size,
                         num_workers, train_shuffle, sampler, sampler_attr, seed, image_size,
                         crop_size, train_eval, extra)


# ======================================================================
# Fitzpatrick17k-C
# ======================================================================
# Abhishek, Jain, Hamarneh, "Investigating the Quality of DermaMNIST and Fitzpatrick17k
# Dermatological Image Datasets", Scientific Data 12, 196 (2025). We use only its cleaned CSV
# (Fitzpatrick17k-C.csv, 11,394 images) with its fixed train / val / test `partition`.

FITZ_ROOT = "/local/scratch/datasets/Medical/Fitzpatrick"
FITZ_CONDITIONS = {"fixed": (None, ("train", "val", "test"))}   # (no split files: the CSV's partition)
# num_classes -> label column: 9 = nine_partition_label (main task), 114 = label (all diseases).
FITZ_LABEL_COLUMNS = {9: "nine_partition_label", 114: "label"}
FITZ_ATTRS = ("skin_color_binary",)     # light (FST I-III) 0, dark (FST IV-VI) 1
FITZ_DROP_QC = "3 Wrongly labelled"


def fitzpatrick17k_c_paths(root=FITZ_ROOT):
    """Paths under the Fitzpatrick root folder: the cleaned CSV and the image folder
    (image = <image_dir>/<file name column>, see fitzpatrick17k_c_image_column)."""
    return dict(root=root, csv=os.path.join(root, "Fitzpatrick17k-C.csv"),
                image_dir=os.path.join(root, "data", "finalfitz17k"))


def load_fitzpatrick17k_c(num_classes, csv_path=None, root=FITZ_ROOT, verbose=True):
    """{split: df} of Fitzpatrick17k-C, from the fixed `partition` column (no re-split).

    Removes the rows with qc "3 Wrongly labelled" and the rows with an unknown skin type
    (fst 0, the original -1): every split then has a known group for every row.
    Label: FITZ_LABEL_COLUMNS[num_classes]; class_id = index in the sorted list of the train
    labels, the same map for val and test (a val / test label not in train stops the run).
    skin_color_binary: 0 light (fst 1-3), 1 dark (fst 4-6). image = filepath (build_fitzpatrick17k_c_loaders may switch it to the column that matches the files)."""
    if num_classes not in FITZ_LABEL_COLUMNS:
        raise ValueError(f"Fitzpatrick17k-C num_classes must be one of {list(FITZ_LABEL_COLUMNS)}, "
                         f"got {num_classes}")
    path = csv_path or fitzpatrick17k_c_paths(root)["csv"]
    df = pd.read_csv(path)
    col = FITZ_LABEL_COLUMNS[num_classes]
    for c in ("filepath", "partition", "fst", "qc", col):
        if c not in df.columns:
            raise ValueError(f"{path} has no column '{c}'")
    n0 = len(df)
    df = df[df["qc"].astype("string").str.strip().fillna("") != FITZ_DROP_QC]
    n_qc = n0 - len(df)
    fst = pd.to_numeric(df["fst"], errors="coerce")
    bad = ~fst.isin([0, 1, 2, 3, 4, 5, 6])
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} rows have fst not in 0-6")
    df = df[fst != 0].copy()
    n_unknown = n0 - n_qc - len(df)
    _, splits = FITZ_CONDITIONS["fixed"]
    other = set(df["partition"]) - set(splits)
    if other:
        raise ValueError(f"{path}: unknown partition values {sorted(other)}")
    classes = sorted(df.loc[df["partition"] == "train", col].unique())
    if len(classes) != num_classes:
        raise ValueError(f"{path}: train has {len(classes)} classes in '{col}', expected {num_classes}")
    unseen = set(df[col]) - set(classes)
    if unseen:
        raise ValueError(f"{path}: val/test labels not in train: {sorted(unseen)[:5]}")
    df["class_id"] = df[col].map({c: i for i, c in enumerate(classes)}).astype(int)
    df["fst"] = df["fst"].astype(int)
    df["skin_color_binary"] = (df["fst"] >= 4).astype(int)
    df["image"] = df["filepath"]
    df["source"] = fitzpatrick17k_c_sources(df)
    out = {s: df[df["partition"] == s].reset_index(drop=True) for s in splits}
    if verbose:
        print(f"Fitzpatrick17k-C ({col}, {num_classes} classes): {n0} rows, removed {n_qc} "
              f"(qc '{FITZ_DROP_QC}') and {n_unknown} (fst 0 = unknown); "
              + ", ".join(f"{s} {len(d)} (light {int((d.skin_color_binary == 0).sum())} / "
                          f"dark {int((d.skin_color_binary == 1).sum())})" for s, d in out.items()))
    return out


# Image file name columns of Fitzpatrick17k-C.csv, in the order they are tried:
# filepath = <class folder>/<new name> (the -C release layout), new_img_name = the new name in one
# folder, orig_img_name = <md5hash>.jpg (the original Fitzpatrick17k download, one folder).
FITZ_IMAGE_COLUMNS = ("filepath", "new_img_name", "orig_img_name")


def fitzpatrick17k_c_image_column(dfs, image_dir):
    """The first column of FITZ_IMAGE_COLUMNS whose files all exist in image_dir (all splits).
    Stops with the number of missing files per column if no column fits."""
    df = pd.concat(dfs.values())
    missing = {}
    for col in FITZ_IMAGE_COLUMNS:
        if col not in df.columns:
            continue
        miss = [f for f in df[col].astype(str) if not os.path.exists(os.path.join(image_dir, f))]
        if not miss:
            return col
        missing[col] = (len(miss), miss[0])
    raise FileNotFoundError(
        f"Fitzpatrick17k-C: no image column of the CSV matches the files in {image_dir} "
        f"({len(df)} images). Missing per column: "
        + "; ".join(f"{c}: {n} (e.g. {ex})" for c, (n, ex) in missing.items()))


def fitzpatrick17k_c_sources(df):
    """Source website of each row (used by StyleMix): the host of `url` without "www."
    (dermaamin.com, atlasdermatologico.com.br). A row with no url gets the host whose letters and
    digits start its url_alphanum (the url without punctuation); "" if none matches (unknown source)."""
    if "url" not in df.columns:
        return pd.Series("", index=df.index)
    host = df["url"].astype("string").str.extract(r"^https?://(?:www\.)?([^/]+)", expand=False)
    known = sorted(set(host.dropna()))
    if "url_alphanum" in df.columns:
        alnum = df["url_alphanum"].astype("string").fillna("")
        for h in known:
            key = "".join(ch for ch in h if ch.isalnum())
            hit = host.isna() & alnum.str.replace(r"^https?(www)?", "", regex=True).str.startswith(key)
            host = host.mask(hit, h)
    return host.fillna("").astype(str)


def build_fitzpatrick17k_c_loaders(num_classes, root=FITZ_ROOT, sensitive_attr="skin_color_binary",
                                   batch_size=64, num_workers=8, train_shuffle=True,
                                   sampler="none", sampler_attr="skin_color_binary", seed=4242,
                                   image_size=128, crop_size=112, train_eval=False):
    """DataLoaders "train", "val", "test" (+ "train_df", "train_eval") of Fitzpatrick17k-C, with
    the same transforms and samplers as ISIC 2019 (see build_isic2019_loaders)."""
    p = fitzpatrick17k_c_paths(root)
    dfs = load_fitzpatrick17k_c(num_classes, p["csv"])
    col = fitzpatrick17k_c_image_column(dfs, p["image_dir"])
    if col != "filepath":
        print(f"Fitzpatrick17k-C: images found by the column '{col}' in {p['image_dir']}")
    for df in dfs.values():
        df["image"] = df[col].astype(str)
    return _make_loaders(dfs, p["image_dir"], FITZ_ATTRS, "", sensitive_attr, batch_size,
                         num_workers, train_shuffle, sampler, sampler_attr, seed, image_size,
                         crop_size, train_eval)


# dataset -> {split condition: (file prefix or None, splits)}
DATASET_CONDITIONS = {"isic2019": ISIC2019_CONDITIONS, "fitzpatrick17k_c": FITZ_CONDITIONS}
