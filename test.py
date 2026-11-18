"""Evaluate the saved checkpoints of a run (made by train.py) on its test sets, for any method.

    python test.py --config configs/isic2019/baseline_paper.yaml --seed 42
                   [--ckpt best_bacc best_sex last | path/to/model.pth] [--splits test hold_out_test_set]

Default checkpoints: every best_* checkpoint train.py saves (best_acc, best_bacc, best_f1,
best_<axis> for each axis in `select`), plus last; on lesion8020 also the same checkpoints
selected on plain val (suffix _val, scripts/engine.py ckpt_sets).
Default splits: every eval split except val ("paper": test + hold_out_test_set;
"lesion8020": hold_out_test_set, which is its test set).
Methods that need the sensitive attribute at test time (FairAdaBN, GIM) take it from each
batch (scripts/methods.py predict). GIM and SCP masks are in their checkpoints.
OT-CFA shared / pooled options: also best_bacc_avg, and every checkpoint is evaluated with the plain
and the averaged predictor (eval_split <split>_avg, with the statistics saved in the checkpoint;
"primary" marks the predictor the checkpoint was selected for).
Writes one JSONL row per (checkpoint, split) to test_seed<seed>.txt in the run folder.
"""
import os

import torch

from scripts import config as C
from scripts import engine as E
from scripts.methods import get_method
from scripts.metrics import save_metrics, save_per_class_tpr


def run(cfg, args):
    """Evaluate the checkpoints in args.ckpt on args.splits."""
    seed, out = cfg["seed"], C.out_dir(cfg)
    device = E.get_device(cfg)

    all_splits = E.eval_splits(cfg)
    splits = args.splits or [s for s in all_splits if s != "val"]
    for s in splits:
        if s not in all_splits:
            raise ValueError(f"split '{s}' not in {all_splits} for split condition {cfg['data']['split']}")

    method = get_method(cfg, device)
    names = args.ckpt or [n for _, keys in E.ckpt_sets(cfg, method.has_avg) for n in keys] + ["last"]
    ckpts = {n: n if n.endswith(".pth") else os.path.join(out, f"{n}_seed{seed}.pth") for n in names}
    for n, path in ckpts.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint '{n}' not found: {path}")

    E.seed_everything(seed)
    loaders = E.build_loaders(cfg)
    net = E.build_model(cfg, pretrained=False).to(device)   # weights come from the checkpoint
    log_path = os.path.join(out, f"test_seed{seed}.txt")
    tpr_path = os.path.join(out, f"test_per_class_tpr_seed{seed}.txt")

    for n, path in ckpts.items():
        ck = torch.load(path, map_location=device)
        net.load_state_dict(ck["model"])
        method.load_ckpt(ck)                    # OT-CFA shared / pooled: the saved statistics
        print(f"{n} (epoch {ck['epoch']}): {path}")
        predictors = [("plain", method.predict, "")]
        if method.has_avg:
            if method.avg_ready():
                predictors.append(("avg", method.predict_avg, "_avg"))
            else:
                print(f"  (no averaged predictor: epoch {ck['epoch']} is before otcfa.warmup)")
        primary = "avg" if "_avg" in n else "plain"
        for s in splits:
            for pred_name, predict, suffix in predictors:
                m, tpr = E.evaluate(net, loaders[s], cfg, device, predict=predict)
                extra = {"predictor": pred_name, "primary": pred_name == primary} if method.has_avg else {}
                meta = E.run_meta(cfg, ckpt=n, epoch=ck["epoch"], eval_split=s + suffix, **extra)
                save_metrics(m, log_path, **meta)
                if tpr is not None:
                    save_per_class_tpr({s + suffix: tpr}, tpr_path, **meta)
                print(f"  {s + suffix:<21} {E.fmt(m, cfg)}")
    print(f"results in '{log_path}'")


def main():
    p = C.parser("Evaluate the saved checkpoints of a run on its test sets.")
    p.add_argument("--ckpt", nargs="*", help="checkpoint names (best_bacc, best_sex, last, ...) or .pth paths")
    p.add_argument("--splits", nargs="*", help="splits to evaluate (default: all except val)")
    args = p.parse_args()
    run(C.from_args(args), args)


if __name__ == "__main__":
    main()
