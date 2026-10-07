"""Train FairAdaBN (Xu et al., MICCAI 2023) from a YAML config.

    python train_fairadabn.py --config configs/isic2019/fairadabn_sex_paper.yaml --seed 42
                              [--device cuda:0] [--set train.epochs=1 fairadabn.spd=soft ...]

Each batch is split by the group on the fairadabn.attr axis; each part goes through
the BN of its group. Loss = CE of each group (mean over its rows), summed, plus
lambda_spd * SPD (scripts/fairadabn.py). With spd: hard (paper, released code) the
SPD term uses argmax, so it has no gradient: it is logged, but does not change training.

Logging, checkpoints and selection are as in train.py: every eval split is logged
every epoch, best_<axis> is the best val BAcc of the group given in `select`, and
last is the last epoch. The log also has train/ce and train/spd.
"""
import os

import numpy as np, torch, yaml
from tqdm import tqdm

from scripts import config as C
from scripts import engine as E
from scripts import fairadabn as FA
from scripts.metrics import save_metrics, save_per_class_tpr
from train import build_optimizer, build_scheduler, save_ckpt


def train_one_epoch(net, loader, optimizer, cfg, epoch, device):
    f = cfg["fairadabn"]
    col, n_groups, num_classes = FA.group_col(cfg), FA.num_groups(cfg), cfg["data"]["num_classes"]
    net.train()
    tot = {"loss": 0.0, "ce": 0.0, "spd": 0.0}
    n = 0
    pbar = tqdm(loader, desc=f"epoch {epoch:3d}", leave=False)
    for batch in pbar:
        img = batch["image"].to(device); y = batch["class_id"].to(device); g = batch[col].to(device)
        optimizer.zero_grad()
        logits = FA.group_forward(net, img, g, n_groups)
        loss, ce, spd = FA.fairadabn_loss(logits, y, g, num_classes, n_groups,
                                          spd=f["spd"], lambda_spd=f["lambda_spd"])
        loss.backward()
        optimizer.step()
        bs = y.size(0); n += bs
        for k, v in (("loss", loss), ("ce", ce), ("spd", spd)):
            tot[k] += v.item() * bs
        pbar.set_postfix(ce=f"{tot['ce'] / n:.4f}", spd=f"{tot['spd'] / n:.4f}")
    return {k: v / n for k, v in tot.items()}


def main():
    cfg = C.from_args(C.parser("Train FairAdaBN from a YAML config.").parse_args())
    if cfg["method"] != "FairAdaBN":
        raise SystemExit(f"method is {cfg['method']}, not FairAdaBN: run train.py")
    seed, num_classes = cfg["seed"], cfg["data"]["num_classes"]
    device = E.get_device(cfg)
    out = C.out_dir(cfg)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"config_seed{seed}.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    log_path = os.path.join(out, f"log_seed{seed}.txt")
    tpr_path = os.path.join(out, f"per_class_tpr_seed{seed}.txt")
    sel_keys = {d: f"{d}/{g}_BAcc" for d, g in cfg["select"].items()}
    splits = E.eval_splits(cfg)

    E.seed_everything(seed)
    loaders = E.build_loaders(cfg)
    assert loaders["train_df"].class_id.nunique() == num_classes, "split is missing classes"
    print(f"{cfg['name']} seed {seed}: train={len(loaders['train'].dataset)} "
          + " ".join(f"{s}={len(loaders[s].dataset)}" for s in splits)
          + f" | routing by {cfg['fairadabn']['attr']}, spd={cfg['fairadabn']['spd']}")

    net = E.build_model(cfg).to(device)
    optimizer = build_optimizer(cfg, net)
    scheduler = build_scheduler(cfg, optimizer)
    predict = FA.make_predict(cfg, device)

    best = {d: (-1.0, -1) for d in sel_keys}   # axis -> (best val group BAcc, epoch)
    for epoch in range(cfg["train"]["epochs"]):
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(net, loaders["train"], optimizer, cfg, epoch, device)
        scheduler.step()
        res = {s: E.evaluate(net, loaders[s], cfg, device, predict=predict) for s in splits}

        combined = {f"train/{k}": v for k, v in tr.items()}
        for s, (m, _) in res.items():
            combined.update({f"{s}/{k}": v for k, v in m.items()})
        meta = E.run_meta(cfg, epoch=epoch, lr=lr)
        save_metrics(combined, log_path, **meta)
        if cfg["metrics"]["save_per_class_tpr"]:
            save_per_class_tpr({s: tpr for s, (_, tpr) in res.items()}, tpr_path, **meta)

        save_ckpt(net, os.path.join(out, f"last_seed{seed}.pth"), cfg, epoch)
        tag = ""
        for d, k in sel_keys.items():
            sel = res["val"][0][k]
            if not np.isnan(sel) and sel > best[d][0]:
                best[d] = (sel, epoch)
                save_ckpt(net, os.path.join(out, f"best_{d}_seed{seed}.pth"), cfg, epoch,
                          select_key=f"val/{k}", select_value=float(sel))
                tag += f"  <- best {d}"
        print(f"epoch {epoch:3d} | ce {tr['ce']:.4f} spd {tr['spd']:.4f} | "
              f"{'val':<17} {E.fmt(res['val'][0], cfg)}{tag}")
        for s in splits[1:]:
            print(f"{'':35}| {s:<17} {E.fmt(res[s][0], cfg)}")

    summary = "; ".join(f"{sel_keys[d]} {v:.4f} at epoch {e}" for d, (v, e) in best.items())
    print(f"done (seed {seed}). best val {summary}; weights + log in '{out}'")


if __name__ == "__main__":
    main()
