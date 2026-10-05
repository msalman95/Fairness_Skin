#!/usr/bin/env python3
"""Make fixed ISIC 2019 splits. Run ONE time; training code only reads the CSVs.

Two conditions (both stratified on class_id only; age and sex are not used):

  --split_by image   (default) Paper split. Same calls as
                     isic2019_holdout_score_v2: train_test_split(test_size=0.4)
                     then train_test_split(test_size=0.5), stratify=class_id,
                     random_state=4242. Image level. 60/20/20 train/val/test.
                     The split is made on ALL rows (as in the paper), then rows
                     with a missing attribute are removed from each part. Thus
                     each kept image is in the same part as in the paper split.
                     Files: isic2019_paper_image_s4242_{train,val,test}.csv

  --split_by lesion  Train/val 80/20 by lesion_id: for each class, a seeded
                     random 20% of its lesion IDs go to val, so all images of one
                     lesion stay in one split. Rows with no lesion_id all go to
                     train (change with --no_lesion_id own|drop).
                     No test split (you have a separate test set).
                     Rows with a missing attribute are removed BEFORE the split.
                     Rows are saved in a seeded random order.
                     Files: isic2019_lesion_8020_s4242_{train,val}.csv

Rows with a missing --attrs value (NaN or -1; default sex_binary, age_binary)
are not in the output CSVs, because some methods need the sensitive attribute.
The manifest and <prefix>_excluded.csv record the removed rows.
A <prefix>_manifest.json holds seed, versions, input hash and per-split hashes.

To reproduce the paper's images, the input must hold the same rows in the same
order as the paper's input CSV (train_test_split depends on row order).
The script keeps the CSV row order and never sorts.

Example:
  python make_isic2019_splits.py --csv ISIC_2019_clean.csv --split_by image
  python make_isic2019_splits.py --csv ISIC_2019_clean.csv --split_by lesion
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DEFAULT_OUT = "/local/scratch/datasets/Medical/ISIC2019"
N_ISIC2019_TRAIN = 25331  # images in the official ISIC 2019 training set


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def image_list_hash(images):
    """Order-free hash of a split's image ids."""
    return hashlib.sha256("\n".join(sorted(map(str, images))).encode()).hexdigest()


def load_and_check(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for c in ["image", "class_id"]:
        if c not in df.columns:
            sys.exit(f"[error] CSV has no column '{c}'")
    df["image"] = df["image"].astype(str).str.strip()
    if df["image"].duplicated().any():
        sys.exit(f"[error] duplicated image ids, e.g. {df.loc[df['image'].duplicated(), 'image'].head().tolist()}")
    if df["class_id"].isna().any():
        sys.exit(f"[error] {df['class_id'].isna().sum()} rows have no class_id")
    df["class_id"] = df["class_id"].astype(int)
    if len(df) != N_ISIC2019_TRAIN:
        print(f"[warn] CSV has {len(df)} rows, the ISIC 2019 training set has {N_ISIC2019_TRAIN}. "
              f"If the paper used all images, the paper split will NOT be reproduced.")
    return df


def missing_mask(df, attrs):
    """True for rows with a missing attribute (NaN or -1)."""
    m = np.zeros(len(df), bool)
    for c in attrs:
        if c not in df.columns:
            sys.exit(f"[error] CSV has no column '{c}'")
        v = pd.to_numeric(df[c], errors="coerce")
        m |= (v.isna() | (v == -1)).to_numpy()
    return m


def split_by_image(df, seed):
    """Exact copy of the split calls in isic2019_holdout_score_v2."""
    from sklearn.model_selection import train_test_split
    train, val_and_test, _, _ = train_test_split(
        df, df["class_id"], test_size=0.4, random_state=seed, stratify=df["class_id"])
    val, test, _, _ = train_test_split(
        val_and_test, val_and_test["class_id"], test_size=0.5, random_state=seed,
        stratify=val_and_test["class_id"])
    # Keep the row order that train_test_split returns (the paper saved it that way).
    return {"train": train, "val": val, "test": test}


def lesion_groups(df):
    """Lesion key per row (a row with no lesion_id gets the key "I:<image>")."""
    if "lesion_id" not in df.columns:
        sys.exit("[error] --split_by lesion needs a lesion_id column")
    lid = df["lesion_id"].astype("string").str.strip()
    has = (lid.notna() & (lid != "")).to_numpy()
    group = np.where(has, "L:" + lid.fillna(""), "I:" + df["image"])
    return group, has


def split_by_lesion(df, seed, val_frac, no_lesion_id="train"):
    """For each class, put a seeded random val_frac of its lesion IDs in val.

    A lesion goes to the class of most of its images (ties: smaller class_id),
    so all images of one lesion are in the same split.
    no_lesion_id: "train" -> rows with no lesion_id all go to train (default)
                  "own"   -> a row with no lesion_id is a lesion of one image
                  "drop"  -> rows with no lesion_id are not used
    """
    group, has = lesion_groups(df)
    df = df.assign(group_id=group)
    info = {"rows_with_lesion_id": int(has.sum()),
            "rows_without_lesion_id": int((~has).sum()),
            "unique_lesion_ids": int(pd.Series(group[has]).nunique()),
            "no_lesion_id": no_lesion_id}
    if no_lesion_id == "drop":
        df = df[has]
    split_df = df if no_lesion_id != "train" else df[has]

    counts = split_df.groupby(["group_id", "class_id"]).size().reset_index(name="n")
    counts = counts.sort_values(["group_id", "n", "class_id"], ascending=[True, False, True])
    lesion_class = counts.drop_duplicates("group_id").set_index("group_id")["class_id"]
    n_cls = split_df.groupby("group_id")["class_id"].nunique()
    info["lesions_with_more_than_one_class"] = int((n_cls > 1).sum())
    if info["lesions_with_more_than_one_class"]:
        print(f"[warn] {info['lesions_with_more_than_one_class']} lesion ids have more than one "
              f"class_id; each goes to the class of most of its images")

    rng = np.random.RandomState(seed)
    val_groups, per_class = set(), {}
    for c in sorted(lesion_class.unique()):
        lesions = np.sort(lesion_class.index[lesion_class == c].to_numpy())
        n_val = int(round(val_frac * len(lesions)))
        val_groups.update(rng.permutation(lesions)[:n_val])
        per_class[int(c)] = {"lesions": len(lesions), "val_lesions": n_val}
    info["lesions_per_class"] = per_class

    is_val = df["group_id"].isin(val_groups).to_numpy()
    # Random (seeded) row order, as train_test_split gives in the paper split;
    # else a loader with no shuffle would see one class per batch.
    out = {"train": df[~is_val].sample(frac=1, random_state=seed),
           "val": df[is_val].sample(frac=1, random_state=seed)}
    tr, va = set(out["train"]["group_id"]), set(out["val"]["group_id"])
    assert not tr & va, "lesion leak: a lesion is in train and val"
    return out, info


def lesion_overlap(parts):
    """Lesions that appear in more than one split (for the image-level split)."""
    if "lesion_id" not in next(iter(parts.values())).columns:
        return None
    seen = {k: set(v["lesion_id"].dropna().astype(str)) for k, v in parts.items()}
    names = list(seen)
    return {f"{a}&{b}": len(seen[a] & seen[b]) for i, a in enumerate(names) for b in names[i + 1:]}


def report(parts):
    rows = []
    for s, p in parts.items():
        r = {"split": s, "n": len(p)}
        r.update({f"class_{k}": v for k, v in p["class_id"].value_counts().sort_index().items()})
        rows.append(r)
    t = pd.DataFrame(rows).set_index("split").fillna(0).astype(int)
    t.insert(1, "frac", (t["n"] / t["n"].sum()).round(4))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split_by", choices=["image", "lesion"], default="image")
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--val_frac", type=float, default=0.2, help="lesion split only")
    ap.add_argument("--attrs", nargs="+", default=["sex_binary", "age_binary"],
                    help="rows with a missing value (NaN or -1) in any of these are removed")
    ap.add_argument("--no_lesion_id", choices=["own", "train", "drop"], default="train",
                    help="lesion split only: rows with no lesion_id all go to train (train), "
                         "are each their own lesion (own), or are not used (drop)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if a.split_by == "image":
        prefix = f"isic2019_paper_image_s{a.seed}"
    else:
        prefix = f"isic2019_lesion_{round(100 * (1 - a.val_frac))}{round(100 * a.val_frac)}_s{a.seed}"
    manifest_path = os.path.join(a.out_dir, f"{prefix}_manifest.json")
    if os.path.exists(manifest_path) and not a.overwrite:
        sys.exit(f"[error] {manifest_path} exists. This split is already made; use it as is.")
    os.makedirs(a.out_dir, exist_ok=True)

    df = load_and_check(a.csv)
    miss = missing_mask(df, a.attrs)
    excluded = df[miss]
    print(f"[info] {int(miss.sum())}/{len(df)} rows have a missing {a.attrs} value and are removed")
    info = None
    if a.split_by == "image":
        # Split all rows first (paper calls), then remove rows with a missing attribute.
        parts = split_by_image(df, a.seed)
        removed = {s: int(p.index.isin(excluded.index).sum()) for s, p in parts.items()}
        parts = {s: p[~p.index.isin(excluded.index)] for s, p in parts.items()}
    else:
        removed = None
        parts, info = split_by_lesion(df[~miss].reset_index(drop=True), a.seed, a.val_frac,
                                      a.no_lesion_id)
        print("[info] lesion groups:", info)
    if removed is not None:
        print("[info] rows removed per split:", removed)

    overlap = lesion_overlap(parts)
    table = report(parts)
    print(table.to_string())
    print("[info] lesion ids shared between splits:", overlap)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_by": a.split_by, "seed": a.seed,
        "val_frac": a.val_frac if a.split_by == "lesion" else None,
        "input_csv": os.path.abspath(a.csv), "input_csv_sha256": sha256_file(a.csv),
        "input_rows": len(df),
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": __import__("sklearn").__version__},
        "attrs": a.attrs, "rows_removed_missing_attr": int(miss.sum()),
        "rows_removed_per_split": removed,
        "lesion_groups": info, "lesion_ids_shared_between_splits": overlap,
        "splits": {},
    }
    for s, p in parts.items():
        p = p.astype({c: int for c in a.attrs})   # no missing values are left
        path = os.path.join(a.out_dir, f"{prefix}_{s}.csv")
        p.to_csv(path, index=False)
        manifest["splits"][s] = {"file": os.path.basename(path), "rows": len(p),
                                 "image_list_sha256": image_list_hash(p["image"])}
        print(f"[done] {path}")
    excluded.to_csv(os.path.join(a.out_dir, f"{prefix}_excluded.csv"), index=False)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[done] {manifest_path}")


if __name__ == "__main__":
    main()
