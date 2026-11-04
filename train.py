"""Train a model from a YAML config (any method: Vanilla, ArcFace, FairAdaBN, GIM, SCP).

    python train.py --config configs/isic2019/baseline_paper.yaml --seed 42 [--device cuda:0]
                    [--set train.epochs=1 model.arch=vgg11_bn ...]

The parts of a training step and of a prediction that change between methods (the
forward pass, the loss, the eval forward pass, and a prepare step before the first
epoch: GIM loads its stage 1 model and finds its masks there; a step before each epoch:
SCP prunes channels at the start of each round, and then gets a new optimizer) are in
scripts/methods.py.

Each epoch logs the metrics of every eval split (val, test for the "paper" split,
hold_out_test_set) for the axes in `select`. On lesion8020 it also logs val_lesion: val with
each image weighted by 1 / (val images of its lesion), so each lesion counts once; the
best_* checkpoints of lesion8020 are selected on val_lesion. One checkpoint is kept for each val
stopping criterion (scripts/engine.py select_keys): best_acc, best_bacc and best_f1
(best val Accuracy, Balanced_accuracy, macro F1_score), and best_<axis> for each axis
in `select` (best val BAcc of the given group). The first epoch wins ties. The last
epoch is saved as last. Files are <name>_seed<seed>.pth. The log has train/loss, and
the extra loss terms of the method (FairAdaBN: train/ce and train/spd).
Outputs go to <output_root>/<dataset>/<split>/<name>/, with the resolved config.
"""
import os

import numpy as np, torch, yaml
from tqdm import tqdm

from scripts import config as C
from scripts import engine as E
from scripts.methods import METHODS, get_method
from scripts.metrics import save_metrics, save_per_class_tpr


def build_optimizer(cfg, net):
    o = cfg["train"]["optimizer"]
    if o["name"] == "adam":
        return torch.optim.Adam(net.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    raise ValueError(f"unknown optimizer '{o['name']}' (expected adam)")


def build_scheduler(cfg, optimizer):
    """StepLR, or None for scheduler name none (constant lr)."""
    s = cfg["train"]["scheduler"]
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, s["step_size"], s["gamma"])
    if s["name"] == "none":
        return None
    raise ValueError(f"unknown scheduler '{s['name']}' (expected step | none)")


def train_one_epoch(net, loader, optimizer, method, epoch, device):
    """Mean over the images of the loss and of each extra loss term of the method."""
    net.train()
    tot, n = {}, 0
    pbar = tqdm(loader, desc=f"epoch {epoch:3d}", leave=False)
    for batch in pbar:
        optimizer.zero_grad()
        loss, extra = method.loss(method.train_logits(net, batch), batch)
        loss.backward()
        optimizer.step()
        bs = batch["class_id"].size(0); n += bs
        for k, v in {"loss": loss, **extra}.items():
            tot[k] = tot.get(k, 0.0) + v.item() * bs
        pbar.set_postfix({k: f"{v / n:.4f}" for k, v in tot.items()})
    return {k: v / n for k, v in tot.items()}


def save_ckpt(net, path, cfg, epoch, **extra):
    torch.save({"model": net.state_dict(), "epoch": epoch, "config": cfg, **extra}, path)


def save_best(net, val_metrics, best, out, cfg, epoch):
    """Save each best_* checkpoint whose val metric beats its best so far. val_metrics are
    the metrics of E.select_split(cfg): val, or val_lesion (lesion-weighted) on lesion8020.
    best: checkpoint name -> (val value, epoch), updated in place. Returns the log tag."""
    improved = []
    for name, k in E.select_keys(cfg).items():
        v = val_metrics[k]
        if not np.isnan(v) and v > best[name][0]:
            best[name] = (v, epoch)
            save_ckpt(net, os.path.join(out, f"{name}_seed{cfg['seed']}.pth"), cfg, epoch,
                      select_key=f"{E.select_split(cfg)}/{k}", select_value=float(v))
            improved.append(name[len("best_"):])
    return f"  <- best {','.join(improved)}" if improved else ""


def summary(best, cfg):
    keys = E.select_keys(cfg)
    return "; ".join(f"{keys[n]} {v:.4f} at epoch {e}" for n, (v, e) in best.items())


def main():
    cfg = C.from_args(C.parser("Train a model from a YAML config.").parse_args())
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
    loaders = E.build_loaders(cfg, train_eval=METHODS[cfg["method"]].needs_train_eval)
    assert loaders["train_df"].class_id.nunique() == num_classes, "split is missing classes"

    net = E.build_model(cfg).to(device)
    method = get_method(cfg, device, loaders["train_df"])
    print(f"{cfg['name']} seed {seed}: train={len(loaders['train'].dataset)} "
          + " ".join(f"{s}={len(loaders[s].dataset)}" for s in splits) + method.describe())
    method.check(loaders)
    method.prepare(net, loaders, out)
    optimizer = build_optimizer(cfg, net)
    scheduler = build_scheduler(cfg, optimizer)

    best = {n: (-1.0, -1) for n in E.select_keys(cfg)}   # ckpt name -> (best val value, epoch)
    for epoch in range(cfg["train"]["epochs"]):
        if method.start_epoch(net, loaders, out, epoch):     # the model changed (SCP pruning)
            optimizer = build_optimizer(cfg, net)
            scheduler = build_scheduler(cfg, optimizer)
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(net, loaders["train"], optimizer, method, epoch, device)
        if scheduler is not None:
            scheduler.step()
        res = E.evaluate_epoch(net, loaders, cfg, device, predict=method.predict)

        combined = {f"train/{k}": v for k, v in tr.items()}
        for s, (m, _) in res.items():
            combined.update({f"{s}/{k}": v for k, v in m.items()})
        meta = E.run_meta(cfg, epoch=epoch, lr=lr)   # lr in meta: save_metrics rounds values to 4 dp
        save_metrics(combined, log_path, **meta)
        if cfg["metrics"]["save_per_class_tpr"]:
            save_per_class_tpr({s: tpr for s, (_, tpr) in res.items() if tpr is not None}, tpr_path, **meta)

        save_ckpt(net, os.path.join(out, f"last_seed{seed}.pth"), cfg, epoch)
        sel = E.select_split(cfg)
        tag = save_best(net, res[sel][0], best, out, cfg, epoch)
        head = f"epoch {epoch:3d} | " + " ".join(f"{k} {v:.4f}" for k, v in tr.items()) + " "
        order = [sel] + [s for s in res if s != sel]
        for i, s in enumerate(order):
            print(f"{head if i == 0 else '':{len(head)}}| {s:<17} {E.fmt(res[s][0], cfg)}{tag if i == 0 else ''}")

    print(f"done (seed {seed}). best val {summary(best, cfg)}; weights + log in '{out}'")


if __name__ == "__main__":
    main()
