"""Train a baseline from a YAML config.

    python train.py --config configs/isic2019/baseline_paper.yaml --seed 42 [--device cuda:0]
                    [--set train.epochs=1 model.arch=vgg11_bn ...]

Each epoch logs the metrics of every eval split (val, test for the "paper" split,
hold_out_test_set) for the axes in `select`. One checkpoint is kept for each val
stopping criterion (scripts/engine.py select_keys): best_acc, best_bacc and best_f1
(best val Accuracy, Balanced_accuracy, macro F1_score), and best_<axis> for each axis
in `select` (best val BAcc of the given group). The first epoch wins ties. The last
epoch is saved as last. Files are <name>_seed<seed>.pth.
Outputs go to <output_root>/<dataset>/<split>/<name>/, with the resolved config.
"""
import os

import numpy as np, torch, yaml
import torch.nn as nn
from tqdm import tqdm

from scripts import config as C
from scripts import engine as E
from scripts.loss import ClassBalancedCELoss
from scripts.metrics import save_metrics, save_per_class_tpr


def build_optimizer(cfg, net):
    o = cfg["train"]["optimizer"]
    if o["name"] == "adam":
        return torch.optim.Adam(net.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    raise ValueError(f"unknown optimizer '{o['name']}' (expected adam)")


def build_criterion(cfg, train_df):
    """ce -> plain cross-entropy; cb -> class-balanced CE with the class counts of the train split."""
    loss = cfg["loss"]
    if loss["name"] == "ce":
        return nn.CrossEntropyLoss()
    counts = train_df.class_id.value_counts().reindex(range(cfg["data"]["num_classes"]), fill_value=0)
    criterion = ClassBalancedCELoss(counts.tolist(), beta=loss["beta"])
    print(f"class-balanced CE (beta {loss['beta']}): train images per class {counts.tolist()}, "
          f"weights {[round(w, 4) for w in criterion.class_weights.tolist()]}")
    return criterion


def build_scheduler(cfg, optimizer):
    s = cfg["train"]["scheduler"]
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, s["step_size"], s["gamma"])
    raise ValueError(f"unknown scheduler '{s['name']}' (expected step)")


def train_one_epoch(net, loader, optimizer, criterion, epoch, device, with_labels=False):
    """with_labels: the model takes the labels in the train forward (ArcFace margin)."""
    net.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc=f"epoch {epoch:3d}", leave=False)
    for batch in pbar:
        img = batch["image"].to(device); y = batch["class_id"].to(device)
        optimizer.zero_grad()
        loss = criterion(net(img, y) if with_labels else net(img), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * y.size(0); n += y.size(0)
        pbar.set_postfix(loss=f"{total / n:.4f}")
    return total / n


def save_ckpt(net, path, cfg, epoch, **extra):
    torch.save({"model": net.state_dict(), "epoch": epoch, "config": cfg, **extra}, path)


def save_best(net, val_metrics, best, out, cfg, epoch):
    """Save each best_* checkpoint whose val metric beats its best so far.
    best: checkpoint name -> (val value, epoch), updated in place. Returns the log tag."""
    improved = []
    for name, k in E.select_keys(cfg).items():
        v = val_metrics[k]
        if not np.isnan(v) and v > best[name][0]:
            best[name] = (v, epoch)
            save_ckpt(net, os.path.join(out, f"{name}_seed{cfg['seed']}.pth"), cfg, epoch,
                      select_key=f"val/{k}", select_value=float(v))
            improved.append(name[len("best_"):])
    return f"  <- best {','.join(improved)}" if improved else ""


def summary(best, cfg):
    keys = E.select_keys(cfg)
    return "; ".join(f"{keys[n]} {v:.4f} at epoch {e}" for n, (v, e) in best.items())


def main():
    cfg = C.from_args(C.parser("Train a baseline from a YAML config.").parse_args())
    if cfg["method"] == "FairAdaBN":
        raise SystemExit("this is a FairAdaBN config: run train_fairadabn.py")
    seed, num_classes = cfg["seed"], cfg["data"]["num_classes"]
    device = E.get_device(cfg)
    out = C.out_dir(cfg)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"config_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    log_path = os.path.join(out, f"log_seed{seed}.txt")
    tpr_path = os.path.join(out, f"per_class_tpr_seed{seed}.txt")
    splits = E.eval_splits(cfg)

    E.seed_everything(seed)
    loaders = E.build_loaders(cfg)
    assert loaders["train_df"].class_id.nunique() == num_classes, "split is missing classes"
    print(f"{cfg['name']} seed {seed}: train={len(loaders['train'].dataset)} "
          + " ".join(f"{s}={len(loaders[s].dataset)}" for s in splits))

    with_labels = cfg["method"] == "ArcFace"
    if with_labels and len(loaders["train"].sampler) % cfg["train"]["batch_size"] == 1:
        raise SystemExit("the last train batch has 1 image: the BatchNorm1d of the ArcFace head "
                         "cannot train on it. Change train.batch_size.")
    net = E.build_model(cfg).to(device)
    criterion = build_criterion(cfg, loaders["train_df"]).to(device)
    optimizer = build_optimizer(cfg, net)
    scheduler = build_scheduler(cfg, optimizer)

    best = {n: (-1.0, -1) for n in E.select_keys(cfg)}   # ckpt name -> (best val value, epoch)
    for epoch in range(cfg["train"]["epochs"]):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(net, loaders["train"], optimizer, criterion, epoch, device,
                                     with_labels)
        scheduler.step()
        res = {s: E.evaluate(net, loaders[s], cfg, device) for s in splits}

        combined = {"train/loss": train_loss}
        for s, (m, _) in res.items():
            combined.update({f"{s}/{k}": v for k, v in m.items()})
        meta = E.run_meta(cfg, epoch=epoch, lr=lr)   # lr in meta: save_metrics rounds values to 4 dp
        save_metrics(combined, log_path, **meta)
        if cfg["metrics"]["save_per_class_tpr"]:
            save_per_class_tpr({s: tpr for s, (_, tpr) in res.items()}, tpr_path, **meta)

        save_ckpt(net, os.path.join(out, f"last_seed{seed}.pth"), cfg, epoch)
        tag = save_best(net, res["val"][0], best, out, cfg, epoch)
        print(f"epoch {epoch:3d} | loss {train_loss:.4f} | {'val':<17} {E.fmt(res['val'][0], cfg)}{tag}")
        for s in splits[1:]:
            print(f"{'':27}| {s:<17} {E.fmt(res[s][0], cfg)}")

    print(f"done (seed {seed}). best val {summary(best, cfg)}; weights + log in '{out}'")


if __name__ == "__main__":
    main()
