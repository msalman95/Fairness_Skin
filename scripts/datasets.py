"""ISIC 2019 dataset, transforms and samplers.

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
"""
import hashlib
import importlib
import json
import os
import random
import sys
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


PAPER_REPO_ENV = "GIM_REPO"   # path to a local clone of Gracellgg/Group-Interference-Marking


def _load_paper_data_utils(paper_repo=None):
    """Load dataloaders/data_utils.py from a local clone of the paper repo.
    The paper repo has no license, so its code is not copied here; it is
    loaded from your clone (paper_repo, or the GIM_REPO env var)."""
    paper_repo = paper_repo or os.environ.get(PAPER_REPO_ENV)
    if paper_repo:
        folder = os.path.abspath(os.path.join(paper_repo, "dataloaders"))
        if not os.path.exists(os.path.join(folder, "data_utils.py")):
            raise FileNotFoundError(f"data_utils.py not found in {folder}")
        # Import as a top-level module (not via the paper's package __init__,
        # which needs skimage and sklearn). sys.path also reaches spawned workers.
        if folder not in sys.path:
            sys.path.insert(0, folder)
        mod = importlib.import_module("data_utils")
        if os.path.dirname(os.path.abspath(mod.__file__)) != folder:
            raise ImportError(f"another 'data_utils' module is already imported: {mod.__file__}")
        return mod
    try:
        from dataloaders import data_utils   # paper repo already on sys.path
        return data_utils
    except ImportError:
        return None


def _paper_autoaug_cutout(paper_repo=None):
    """AutoAugment and Cutout_v0 from the paper repo. If it is not found,
    use stand-ins and warn: torchvision AutoAugment with the CIFAR-10 policy
    (the same 25 sub-policies as the paper's list, but other op code and
    magnitude ranges) and a Cutout with the same rule as Cutout_v0."""
    mod = _load_paper_data_utils(paper_repo)
    if mod is not None:
        return mod.AutoAugment(), mod.Cutout_v0(n_holes=1, length=16)
    warnings.warn(f"paper repo not found (set {PAPER_REPO_ENV} or paper_repo=): using "
                  "stand-in AutoAugment and Cutout. The augmentation is NOT identical "
                  "to the paper.")
    return T.AutoAugment(T.AutoAugmentPolicy.CIFAR10), _CutoutPIL(1, 16)


def paper_transform(train, image_size=128, crop_size=112, paper_repo=None):
    """Same order and values as ISIC2019_Augmentations in the paper code
    (dataloaders/isic2019_data.py, used by isic2019_dataloader_score_v2)."""
    if not train:
        return T.Compose([T.Resize(image_size), T.CenterCrop(crop_size),
                          T.ToTensor(), T.Normalize(NORM_MEAN, NORM_STD)])
    autoaug, cutout = _paper_autoaug_cutout(paper_repo)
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


class ISIC2019Dataset(Dataset):
    """ISIC 2019 over a split CSV (image, class_id, age_binary, sex_binary, ...).

    Pass either csv_path or a pre-sliced df. The split CSVs have no missing
    age/sex values (make_isic2019_splits.py removes those rows).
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
            "sensitive": int(row[self.sensitive_attr]),   # the selected group axis
            "age_binary": int(row.get("age_binary", -1)),
            "sex_binary": int(row.get("sex_binary", -1)),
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


def build_isic2019_loaders(condition, image_dir=ISIC2019_TRAIN_IMAGE_DIR,
                           sensitive_attr="sex_binary", batch_size=64, num_workers=8,
                           root=ISIC2019_ROOT, hold_out_test_set=True,
                           hold_out_csv=HOLD_OUT_TEST_CSV,
                           hold_out_image_dir=HOLD_OUT_TEST_IMAGE_DIR,
                           train_shuffle=False, sampler="none", sampler_attr="sex_binary",
                           seed=4242,
                           image_size=128, crop_size=112, check_hash=True,
                           paper_repo=None):
    """DataLoaders for one condition, with the paper's augmentation on train.

    Returns a dict with the condition's splits ("train", "val"[, "test"]),
    "hold_out_test_set" (if hold_out_test_set=True) and "train_df".

    train_shuffle=False matches isic2019_dataloader_score_v2 in the paper code:
    its train DataLoader has no shuffle and no sampler (the row order is the
    random order from train_test_split, the same in every epoch).
    sampler: "none" | "class" (inverse class frequency, as get_weighted_sampler in
    the paper code) | "group" (inverse frequency of sampler_attr, e.g. sex_binary).
    A sampler overrides shuffle.
    paper_repo: local clone of the paper repo, for its AutoAugment and Cutout_v0
    (or set the GIM_REPO env var). Without it, stand-ins are used.
    """
    if condition not in ISIC2019_CONDITIONS:
        raise ValueError(f"condition must be one of {list(ISIC2019_CONDITIONS)}, got {condition!r}")
    if sampler not in ("none", "class", "group"):
        raise ValueError(f"sampler must be none | class | group, got {sampler!r}")
    _, splits = ISIC2019_CONDITIONS[condition]
    gen = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              worker_init_fn=seed_worker)
    eval_tf = paper_transform(False, image_size, crop_size)

    def eval_loader(df, img_dir):
        ds = ISIC2019Dataset(df=df, image_dir=img_dir, sensitive_attr=sensitive_attr,
                             transform=eval_tf)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)

    out = {}
    for split in splits:
        df = load_isic2019_split(condition, split, root, check_hash)
        if split != "train":
            out[split] = eval_loader(df, image_dir)
            continue
        ds = ISIC2019Dataset(df=df, image_dir=image_dir, sensitive_attr=sensitive_attr,
                             transform=paper_transform(True, image_size, crop_size, paper_repo))
        smp = None if sampler == "none" else \
            make_weighted_sampler(ds.df, balance_by=sampler, sensitive_col=sampler_attr, seed=seed)
        out[split] = DataLoader(ds, batch_size=batch_size, sampler=smp,
                                shuffle=train_shuffle and smp is None,
                                generator=gen, **kw)
        out["train_df"] = ds.df
    if hold_out_test_set:
        out["hold_out_test_set"] = eval_loader(load_hold_out_test_set(hold_out_csv),
                                               hold_out_image_dir)
    return out
