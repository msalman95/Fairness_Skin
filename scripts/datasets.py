import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torch
from torch.utils.data import WeightedRandomSampler

# IMAGENET_MEAN = [0.485, 0.456, 0.406]
# IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGENET_MEAN = [0.0, 0.0, 0.0]
IMAGENET_STD  = [1.0, 1.0, 1.0]

def default_transform(image_size=128, crop_size=112, train=False):
    if train:
        return T.Compose([
            T.Resize(image_size),                          # shorter side -> image_size
            T.RandomCrop(crop_size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(crop_size),                           # deterministic match to RandomCrop
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class ISIC2019Dataset(Dataset):
    """ISIC-2019 over a cleaned CSV (image, class_id, age_binary, sex_binary, ...).

    Pass either csv_path or a pre-sliced df (the df route is what the seeded
    train/val split will use, so train/val can carry different transforms).
    """
    def __init__(self, csv_path=None, image_dir=None, df=None, transform=None,
                 sensitive_attr="age_binary", image_ext=".jpg", image_size=224):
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
        self.transform = transform if transform is not None else default_transform(image_size, train=False)

    def __len__(self):
        return len(self.df)

    def _path(self, image_id):
        return os.path.join(self.image_dir, f"{image_id}{self.image_ext}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._path(row["image"])
        try:
            img = Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"image not found: {path}")
        return {
            "image": self.transform(img),
            "class_id": int(row["class_id"]),
            "sensitive": int(row[self.sensitive_attr]),     # the selected group axis
            "age_binary": int(row.get("age_binary", -1)),
            "sex_binary": int(row.get("sex_binary", -1)),
            "image_id": row["image"],
        }

    def cell_counts(self):
        """(class_id × sensitive) counts — the joint-cell table."""
        return self.df.groupby(["class_id", self.sensitive_attr]).size().unstack(fill_value=0)

    def check_images(self):
        """One-time hygiene: report any rows whose image file is missing."""
        miss = [r["image"] for _, r in self.df.iterrows() if not os.path.exists(self._path(r["image"]))]
        print(f"{len(miss)}/{len(self.df)} images missing")
        return miss

def make_weighted_sampler(df, balance_by="class", class_col="class_id",
                          sensitive_col=None, power=1.0, num_samples=None,
                          replacement=True, seed=None):
    """
    Build a WeightedRandomSampler from the (already-split) TRAIN dataframe.
      balance_by : 'class' (disease) | 'group' (sensitive) | 'cell' (class x sensitive)
      power      : 1.0 = inverse frequency; 0.5 = gentler sqrt sampling
    df row order MUST match the Dataset's order (pass the same df you built the
    train ISIC2019Dataset from), so weights align index-for-index.
    """
    df = df.reset_index(drop=True)
    if balance_by == "class":
        key = df[class_col].astype(str)
    elif balance_by == "group":
        assert sensitive_col, "sensitive_col required for balance_by='group'"
        key = df[sensitive_col].astype(str)
    elif balance_by == "cell":
        assert sensitive_col, "sensitive_col required for balance_by='cell'"
        key = df[class_col].astype(str) + "_" + df[sensitive_col].astype(str)
    else:
        raise ValueError(f"unknown balance_by={balance_by!r}")

    counts = key.map(key.value_counts())
    weights = torch.as_tensor((1.0 / counts.to_numpy()) ** power, dtype=torch.double)

    gen = None
    if seed is not None:
        gen = torch.Generator(); gen.manual_seed(int(seed))
    return WeightedRandomSampler(weights, num_samples or len(df),
                                 replacement=replacement, generator=gen)


import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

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