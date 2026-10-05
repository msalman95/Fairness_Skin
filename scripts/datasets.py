"""Datasets, transforms and samplers for ISIC 2019 and Fitzpatrick17k.

ISIC 2019 reads fixed split CSVs made one time by make_isic2019_splits.py
(no split is made at train time). Two conditions:

    "paper"      -> isic2019_paper_image_s4242_{train,val,test}.csv
                    image level 60/20/20, stratified on class_id, seed 4242
                    (same calls as isic2019_holdout_score_v2 in the paper code)
    "lesion8020" -> isic2019_lesion_8020_s4242_{train,val}.csv
                    80/20 train/val, grouped by lesion_id, stratified on class_id

Quick use:
    loaders = build_isic2019_loaders("paper", image_dir=".../ISIC_2019_Training_Input")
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

# Paper code uses mean 0 / std 1 (setMean 0, setStd 1), i.e. only ToTensor's [0, 1] scaling.
NORM_MEAN = [0.0, 0.0, 0.0]
NORM_STD = [1.0, 1.0, 1.0]


def _int_or(v, default=-1):
    """int(v), or `default` when v is missing (NaN/None) or not a number."""
    try:
        return default if pd.isna(v) else int(v)
    except (TypeError, ValueError):
        return default


def default_transform(image_size=128, crop_size=112, train=False):
    """Simple augmentation (used by Fitzpatrick17k and the old ISIC baseline).
    For the ISIC 2019 paper replication, use paper_transform()."""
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
    col = lambda c: df[c].fillna(-1).astype(str)     # missing attribute = its own group (-1)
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
ISIC2019_CONDITIONS = {
    "paper": ("isic2019_paper_image_s4242", ("train", "val", "test")),
    "lesion8020": ("isic2019_lesion_8020_s4242", ("train", "val")),
}


class _CutoutPIL:
    """Stand-in for Cutout_v0 (DeVries & Taylor, 2017): n_holes squares of
    length x length set to 0, centre uniform in the image, clipped at the border."""
    def __init__(self, n_holes=1, length=16):
        self.n_holes, self.length = n_holes, length

    def __call__(self, img):
        a = np.array(img)
        h, w = a.shape[:2]
        for _ in range(self.n_holes):
            y, x = np.random.randint(h), np.random.randint(w)
            y1, y2 = max(0, y - self.length // 2), min(h, y + self.length // 2)
            x1, x2 = max(0, x - self.length // 2), min(w, x + self.length // 2)
            a[y1:y2, x1:x2] = 0
        return Image.fromarray(a)


def _paper_autoaug_cutout():
    """AutoAugment and Cutout_v0 from the paper repo (dataloaders.data_utils).
    If that module is not on the path, use stand-ins and warn."""
    try:
        from dataloaders.data_utils import AutoAugment, Cutout_v0
        return AutoAugment(), Cutout_v0(n_holes=1, length=16)
    except ImportError:
        warnings.warn("dataloaders.data_utils not found: using torchvision AutoAugment "
                      "(ImageNet policy) and a stand-in Cutout. The augmentation is NOT "
                      "identical to the paper.")
        return T.AutoAugment(T.AutoAugmentPolicy.IMAGENET), _CutoutPIL(1, 16)


def paper_transform(train, image_size=128, crop_size=112):
    """Same order and values as ISIC2019_Augmentations in the paper code."""
    if not train:
        return T.Compose([T.Resize(image_size), T.CenterCrop(crop_size),
                          T.ToTensor(), T.Normalize(NORM_MEAN, NORM_STD)])
    autoaug, cutout = _paper_autoaug_cutout()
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
        autoaug,
        cutout,                                     # on PIL, before ToTensor (as in paper)
        T.ToTensor(),
        T.Normalize(NORM_MEAN, NORM_STD),
    ])


def _image_list_hash(images):
    """Order-free hash of a split's image ids (same as make_isic2019_splits.py)."""
    return hashlib.sha256("\n".join(sorted(map(str, images))).encode()).hexdigest()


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


class ISIC2019Dataset(Dataset):
    """ISIC 2019 over a split CSV (image, class_id, age_binary, sex_binary, ...).

    Pass either csv_path or a pre-sliced df. A missing age/sex value gives -1
    (the paper split keeps those rows, as the paper code does).
    """
    def __init__(self, csv_path=None, image_dir=None, df=None, transform=None,
                 sensitive_attr="sex_binary", image_ext=".jpg",
                 image_size=128, crop_size=112):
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
            "sensitive": _int_or(row[self.sensitive_attr]),   # the selected group axis
            "age_binary": _int_or(row.get("age_binary")),
            "sex_binary": _int_or(row.get("sex_binary")),
            "image_id": row["image"],
        }

    def cell_counts(self):
        """(class_id x sensitive) counts, the joint-cell table. Missing -> -1."""
        s = self.df[self.sensitive_attr].fillna(-1)
        return self.df.groupby(["class_id", s]).size().unstack(fill_value=0)

    def check_images(self):
        """One-time hygiene: report any rows whose image file is missing."""
        miss = [i for i in self.df["image"] if not os.path.exists(self._path(i))]
        print(f"{len(miss)}/{len(self.df)} images missing")
        return miss


def build_isic2019_loaders(condition, image_dir, sensitive_attr="sex_binary",
                           batch_size=64, num_workers=8, root=ISIC2019_ROOT,
                           train_shuffle=False, weighted_sampler=False, seed=4242,
                           image_size=128, crop_size=112, check_hash=True):
    """DataLoaders for one condition, with the paper's augmentation on train.

    Returns {"train", "val"[, "test"]} DataLoaders and "train_df".

    train_shuffle=False matches isic2019_dataloader_score_v2 in the paper code:
    its train DataLoader has no shuffle and no sampler (the row order is the
    random order from train_test_split, the same in every epoch).
    weighted_sampler=True uses inverse class frequency (overrides shuffle).
    """
    _, splits = ISIC2019_CONDITIONS[condition]
    gen = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              worker_init_fn=seed_worker)
    out = {}
    for split in splits:
        df = load_isic2019_split(condition, split, root, check_hash)
        train = split == "train"
        ds = ISIC2019Dataset(df=df, image_dir=image_dir, sensitive_attr=sensitive_attr,
                             transform=paper_transform(train, image_size, crop_size))
        if train:
            sampler = make_weighted_sampler(df, balance_by="class", seed=seed) \
                if weighted_sampler else None
            out[split] = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                                    shuffle=train_shuffle and sampler is None,
                                    generator=gen, **kw)
            out["train_df"] = ds.df
        else:
            out[split] = DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)
    return out


# ======================================================================
# Fitzpatrick17k
# ======================================================================

class Fitzpatrick17kDataset(Dataset):
    """Fitzpatrick17k over a cleaned CSV.

    Expected columns:
      md5hash            image id  -> file is <md5hash>.jpg in image_dir
      class_id           encoded disease label for the chosen granularity (3/9/114)
      skin_color_binary  0 = light (FST 1-3), 1 = dark (FST 4-6)
      fitzpatrick        (optional) raw FST 1-6, returned if present
    Pass either csv_path or a pre-sliced df (the df route is for the seeded train/val split).
    """
    def __init__(self, csv_path=None, image_dir=None, df=None, transform=None,
                 sensitive_attr="skin_color_binary", label_column="class_id",
                 id_column="md5hash", image_ext=".jpg", image_size=256, crop_size=224):
        if df is not None:
            self.df = df.reset_index(drop=True)
        elif csv_path is not None:
            self.df = pd.read_csv(csv_path).reset_index(drop=True)
        else:
            raise ValueError("provide either csv_path or df")
        assert image_dir is not None, "image_dir is required"
        assert label_column in self.df.columns,   f"csv must contain '{label_column}'"
        assert sensitive_attr in self.df.columns,  f"csv must contain '{sensitive_attr}'"
        assert id_column in self.df.columns,       f"csv must contain '{id_column}'"

        self.image_dir = image_dir
        self.image_ext = image_ext
        self.sensitive_attr = sensitive_attr
        self.label_column = label_column
        self.id_column = id_column
        self.transform = transform if transform is not None else default_transform(image_size, crop_size, train=False)

    def __len__(self):
        return len(self.df)

    def _path(self, image_id):
        return os.path.join(self.image_dir, f"{image_id}{self.image_ext}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._path(row[self.id_column])
        try:
            img = Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"image not found: {path}")
        out = {
            "image": self.transform(img),
            "class_id": int(row[self.label_column]),
            "sensitive": int(row[self.sensitive_attr]),
            "skin_color_binary": int(row.get("skin_color_binary", -1)),
            "image_id": row[self.id_column],
        }
        if "fitzpatrick" in row:
            out["fitzpatrick"] = int(row["fitzpatrick"])
        return out

    def cell_counts(self):
        return self.df.groupby([self.label_column, self.sensitive_attr]).size().unstack(fill_value=0)

    def check_images(self):
        miss = [r[self.id_column] for _, r in self.df.iterrows()
                if not os.path.exists(self._path(r[self.id_column]))]
        print(f"{len(miss)}/{len(self.df)} images missing")
        return miss


FITZ_LABEL_COLUMN = {3: "three_partition_label", 9: "nine_partition_label", 114: "label"}

def prepare_fitzpatrick_df(df, num_classes, drop_unknown_skin=True):
    """Raw Groh fitzpatrick17k.csv -> clean, encoded pool.

    num_classes picks the label column (3 -> three_partition_label, 9 -> nine_partition_label,
    114 -> label), encodes a fixed sorted class_id, binarizes skin tone from `fitzpatrick`
    (1-3 light=0, 4-6 dark=1), and drops unknown/invalid skin types. Returns columns:
      md5hash, class_id, label_name, fitzpatrick, skin_color_binary, skin_tone
    """
    if isinstance(df, str):
        df = pd.read_csv(df)
    if num_classes not in FITZ_LABEL_COLUMN:
        raise ValueError(f"num_classes must be one of {list(FITZ_LABEL_COLUMN)}, got {num_classes}")
    label_col = FITZ_LABEL_COLUMN[num_classes]
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    df = df.dropna(subset=[label_col])
    df["fitzpatrick"] = pd.to_numeric(df["fitzpatrick"], errors="coerce")
    if drop_unknown_skin:
        df = df[df["fitzpatrick"].isin([1, 2, 3, 4, 5, 6])]

    classes = sorted(df[label_col].astype(str).unique())
    if len(classes) != num_classes:
        print(f"[warn] found {len(classes)} unique '{label_col}' values, expected {num_classes}")
    class_to_id = {c: i for i, c in enumerate(classes)}
    df["class_id"] = df[label_col].astype(str).map(class_to_id)
    df["skin_color_binary"] = (df["fitzpatrick"] >= 4).astype(int)
    df["skin_tone"] = df["skin_color_binary"].map({0: "light", 1: "dark"})

    keep = ["md5hash", "class_id", label_col, "fitzpatrick", "skin_color_binary", "skin_tone"]
    return df[keep].rename(columns={label_col: "label_name"}).reset_index(drop=True)
