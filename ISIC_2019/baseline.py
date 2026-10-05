import os, random
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.datasets import ISIC2019Dataset, default_transform, make_weighted_sampler
from scripts.models import build_backbone
from scripts.metrics import (compute_multi_demo_metrics, demos_for_dataset, per_class_tpr,
                             save_metrics, save_per_class_tpr)

# ---------------- config ----------------
SPLIT_DIR      = "/local/scratch/datasets/Medical/ISIC2019/"
IMAGE_DIR      = "/local/scratch/datasets/Medical/ISIC2019/ISIC_2019_Training_Input/"
TEST_IMAGE_DIR = "/local/scratch/datasets/Medical/ISIC2019/ISIC_2019_Test_Input/"
TEST_CSV       = "/local/scratch/datasets/Medical/ISIC2019/ISIC_2019_test_clean.csv"
SPLIT_PREFIX   = "isic2019_8cls"
SEED           = 46                 # <-- change to 43,44,45,46 and rerun (one seed at a time)
OUT_DIR        = "isic2019_8cls/Vanilla/"
RUN_NAME       = f"Vanilla_seed{SEED}"
NUM_CLASSES    = 8
DATASET        = "isic2019"
SENSITIVE      = "age_binary"         # axis used by the dataset's "sensitive" key
DEMOS          = demos_for_dataset(DATASET)   # ISIC -> {"age": "age_binary", "sex": "sex_binary"}
SAVE_PER_CLASS_TPR = False          # True -> also log per-class TPR per group to *_per_class_tpr.txt
SKIP_EMPTY_CLASSES = False          # True -> also log "<metric>_skip" gaps that ignore classes missing from a group
ARCH           = "resnet18"
EPOCHS         = 200
LR             = 1e-4
BATCH_SIZE     = 256
IMAGE_SIZE, CROP_SIZE = 128, 112
NUM_WORKERS    = 4
PRETRAINED     = True
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_split():
    def rd(path):
        assert os.path.exists(path), f"missing split csv: {path}"
        return pd.read_csv(path).reset_index(drop=True)
    return (rd(os.path.join(SPLIT_DIR, f"{SPLIT_PREFIX}_train.csv")),
            rd(os.path.join(SPLIT_DIR, f"{SPLIT_PREFIX}_val.csv")),
            rd(TEST_CSV))

def make_loader(df, train, sampler=None, image_dir=IMAGE_DIR):
    ds = ISIC2019Dataset(df=df, image_dir=image_dir, sensitive_attr=SENSITIVE,
                         transform=default_transform(IMAGE_SIZE, CROP_SIZE, train=train))
    return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler,
                      shuffle=(sampler is None and train),
                      num_workers=NUM_WORKERS, pin_memory=True, drop_last=train)

def train_one_epoch(net, loader, optimizer, criterion, epoch):
    net.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc=f"epoch {epoch:3d}", leave=False)
    for batch in pbar:
        img = batch["image"].to(DEVICE); y = batch["class_id"].to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(net(img), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * y.size(0); n += y.size(0)
        pbar.set_postfix(loss=f"{total / n:.4f}")
    return total / n

@torch.no_grad()
def evaluate(net, loader):
    net.eval()
    P, L, G = [], [], {d: [] for d in DEMOS}
    for batch in loader:
        img = batch["image"].to(DEVICE)
        P.append(net(img).argmax(1).cpu()); L.append(batch["class_id"])
        for d, col in DEMOS.items():
            G[d].append(batch[col])
    pred = torch.cat(P).numpy(); lab = torch.cat(L).numpy()
    groups = {d: torch.cat(g).numpy() for d, g in G.items()}
    m = compute_multi_demo_metrics(lab, pred, groups, num_classes=NUM_CLASSES,
                                   skip_empty_classes=SKIP_EMPTY_CLASSES)
    tpr = per_class_tpr(lab, pred, groups, NUM_CLASSES) if SAVE_PER_CLASS_TPR else None
    return m, tpr

PRINT_KEYS = [("acc", "Accuracy"), ("BAcc", "Balanced_accuracy"), ("P", "Precision"),
              ("R", "Recall"), ("F1", "F1_score")]
for _d in DEMOS:
    PRINT_KEYS += [(f"{_d}:EOpp0a", f"{_d}/EqOpp0_abs"), (f"{_d}:EOpp1a", f"{_d}/EqOpp1_abs"),
                   (f"{_d}:EOddsa", f"{_d}/EqOdds_abs")]

def fmt(m):
    return " ".join(f"{tag} {m[k]:.4f}" for tag, k in PRINT_KEYS)

def main():
    seed_everything(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"{RUN_NAME}.txt")
    tpr_path = os.path.join(OUT_DIR, f"{RUN_NAME}_per_class_tpr.txt")

    train_df, val_df, test_df = load_split()
    assert train_df.class_id.nunique() == NUM_CLASSES, "split is missing classes"
    print(f"seed {SEED}: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    sampler = make_weighted_sampler(train_df, balance_by="class", seed=SEED)
    train_loader = make_loader(train_df, train=True, sampler=sampler)
    val_loader   = make_loader(val_df,   train=False)
    test_loader  = make_loader(test_df,  train=False, image_dir=TEST_IMAGE_DIR)

    net = build_backbone(ARCH, NUM_CLASSES, pretrained=PRETRAINED).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)

    best_sel = -1.0
    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(net, train_loader, optimizer, criterion, epoch)
        val_m,  val_tpr  = evaluate(net, val_loader)
        test_m, test_tpr = evaluate(net, test_loader)

        combined = {f"val/{k}": v for k, v in val_m.items()}
        combined.update({f"test/{k}": v for k, v in test_m.items()})
        meta = dict(dataset=DATASET, demo="+".join(DEMOS), method="Vanilla",
                    num_classes=NUM_CLASSES, split=SPLIT_PREFIX, seed=SEED, epoch=epoch)
        save_metrics(combined, log_path, **meta)
        if SAVE_PER_CLASS_TPR:
            save_per_class_tpr({"val": val_tpr, "test": test_tpr}, tpr_path, **meta)

        sel = val_m["F1_score"]
        torch.save(net.state_dict(), os.path.join(OUT_DIR, f"last_seed{SEED}.pth"))
        tag = ""
        if sel > best_sel:
            best_sel = sel
            torch.save(net.state_dict(), os.path.join(OUT_DIR, f"best_seed{SEED}.pth"))
            tag = "  <- best"
        print(f"epoch {epoch:3d} | loss {train_loss:.4f} | VAL  {fmt(val_m)}")
        print(f"                       | TEST {fmt(test_m)}{tag}")

    print(f"done (seed {SEED}). best val PRF = {best_sel:.4f}; weights + log in '{OUT_DIR}'")

if __name__ == "__main__":
    main()
