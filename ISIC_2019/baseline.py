"""Vanilla ResNet18 baseline on ISIC 2019, with the training settings of the paper
code (Group-Interference-Marking: run_pretraining.py + configs/pre_train_isic.yaml).

Split: the "paper" condition (60/20/20, seed 4242) from scripts/datasets.py, plus
the separate hold_out_test_set. Each epoch logs the val, test and hold_out_test_set
metrics. Model selection: worst-group balanced accuracy on val (SELECT_ATTR).
This selection rule is ours: the paper code keeps best val accuracy, best val loss
and the final epoch, and its mask stage loads the final epoch. last_seed*.pth is
that final-epoch model.
"""
import os, random, warnings
import numpy as np, torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from scripts.datasets import build_isic2019_loaders
from scripts.models import build_backbone
from scripts.metrics import (DEMO_PRESETS, compute_multi_demo_metrics, demos_for_dataset,
                             per_class_tpr, save_metrics, save_per_class_tpr)

# ---------------- config ----------------
CONDITION      = "paper"            # train/val/test of the paper split (+ hold_out_test_set)
SEED           = 42                 # <-- change and rerun (one seed at a time)
OUT_DIR        = "isic2019_8cls/Vanilla/"
RUN_NAME       = f"Vanilla_seed{SEED}"
NUM_CLASSES    = 8
DATASET        = "isic2019"
SENSITIVE      = "sex_binary"       # value of the dataset's "sensitive" key (paper: sex)
SELECT_ATTR    = "sex"              # axis for worst-group val BAcc model selection ("sex" | "age")
DEMOS          = demos_for_dataset(DATASET)   # ISIC -> {"age": "age_binary", "sex": "sex_binary"}
SAVE_PER_CLASS_TPR = False          # True -> also log per-class TPR per group to *_per_class_tpr.txt
SKIP_EMPTY_CLASSES = False          # True -> also log "<metric>_skip" gaps that ignore classes missing from a group
PAPER_REPO     = os.environ.get("GIM_REPO")   # local clone of the paper repo, for AutoAugment + Cutout_v0
# Paper settings (configs/pre_train_isic.yaml, run_pretraining.py, utils/utils.py)
ARCH           = "resnet18"
PRETRAINED     = True               # ImageNet (torchvision IMAGENET1K_V1)
EPOCHS         = 200
LR             = 1e-4
WEIGHT_DECAY   = 1e-4               # Adam weight_decay
STEP_SIZE, GAMMA = 160, 0.1         # StepLR, stepped once per epoch
BATCH_SIZE     = 1024
NUM_WORKERS    = 16
IMAGE_SIZE, CROP_SIZE = 128, 112
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

SPLITS = ("val", "test", "hold_out_test_set")   # evaluated every epoch

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def group_bacc(lab, pred, groups):
    """Balanced accuracy inside each group, and the worst group, for each axis."""
    out = {}
    for d, g in groups.items():
        vals = []
        for gval, gname in DEMO_PRESETS[d].items():
            m = g == gval
            with warnings.catch_warnings():       # y_pred may hold classes absent from the group
                warnings.simplefilter("ignore")
                v = balanced_accuracy_score(lab[m], pred[m]) if m.any() else float("nan")
            out[f"{d}/{gname}_BAcc"] = v
            vals.append(v)
        out[f"{d}/worst_group_BAcc"] = float(np.nanmin(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out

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
    m.update(group_bacc(lab, pred, groups))
    tpr = per_class_tpr(lab, pred, groups, NUM_CLASSES) if SAVE_PER_CLASS_TPR else None
    return m, tpr

PRINT_KEYS = [("acc", "Accuracy"), ("BAcc", "Balanced_accuracy"), ("F1", "F1_score")]
for _d in DEMOS:
    PRINT_KEYS += [(f"{_d}:wgBAcc", f"{_d}/worst_group_BAcc"), (f"{_d}:EOpp1a", f"{_d}/EqOpp1_abs"),
                   (f"{_d}:EOddsa", f"{_d}/EqOdds_abs")]

def fmt(m):
    return " ".join(f"{tag} {m[k]:.4f}" for tag, k in PRINT_KEYS)

def main():
    assert SELECT_ATTR in DEMOS, f"SELECT_ATTR must be one of {list(DEMOS)}"
    sel_key = f"{SELECT_ATTR}/worst_group_BAcc"
    seed_everything(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"{RUN_NAME}.txt")
    tpr_path = os.path.join(OUT_DIR, f"{RUN_NAME}_per_class_tpr.txt")

    # Paper train loader: no shuffle, no sampler (isic2019_dataloader_score_v2).
    loaders = build_isic2019_loaders(CONDITION, sensitive_attr=SENSITIVE, batch_size=BATCH_SIZE,
                                     num_workers=NUM_WORKERS, train_shuffle=False,
                                     weighted_sampler=False, seed=SEED, image_size=IMAGE_SIZE,
                                     crop_size=CROP_SIZE, paper_repo=PAPER_REPO)
    train_df = loaders["train_df"]
    assert train_df.class_id.nunique() == NUM_CLASSES, "split is missing classes"
    print(f"seed {SEED}: train={len(loaders['train'].dataset)} "
          + " ".join(f"{s}={len(loaders[s].dataset)}" for s in SPLITS))

    net = build_backbone(ARCH, NUM_CLASSES, pretrained=PRETRAINED).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, STEP_SIZE, GAMMA)

    best_sel, best_epoch = -1.0, -1
    for epoch in range(EPOCHS):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(net, loaders["train"], optimizer, criterion, epoch)
        scheduler.step()
        res = {s: evaluate(net, loaders[s]) for s in SPLITS}

        combined = {"train/loss": train_loss}
        for s, (m, _) in res.items():
            combined.update({f"{s}/{k}": v for k, v in m.items()})
        meta = dict(dataset=DATASET, demo="+".join(DEMOS), method="Vanilla",
                    num_classes=NUM_CLASSES, split=CONDITION, select=f"val/{sel_key}",
                    seed=SEED, epoch=epoch, lr=lr)   # lr in meta: save_metrics rounds values to 4 dp
        save_metrics(combined, log_path, **meta)
        if SAVE_PER_CLASS_TPR:
            save_per_class_tpr({s: tpr for s, (_, tpr) in res.items()}, tpr_path, **meta)

        sel = res["val"][0][sel_key]
        torch.save(net.state_dict(), os.path.join(OUT_DIR, f"last_seed{SEED}.pth"))
        tag = ""
        if not np.isnan(sel) and sel > best_sel:
            best_sel, best_epoch = sel, epoch
            torch.save(net.state_dict(), os.path.join(OUT_DIR, f"best_seed{SEED}.pth"))
            tag = "  <- best"
        print(f"epoch {epoch:3d} | loss {train_loss:.4f} | VAL  {fmt(res['val'][0])}{tag}")
        print(f"                       | TEST {fmt(res['test'][0])}")
        print(f"                       | HOLD {fmt(res['hold_out_test_set'][0])}")

    print(f"done (seed {SEED}). best val {sel_key} = {best_sel:.4f} at epoch {best_epoch}; "
          f"weights + log in '{OUT_DIR}'")

if __name__ == "__main__":
    main()
