"""Evaluate the saved checkpoints of a run (made by train.py) on its test sets.

    python test.py --config configs/isic2019/baseline_paper.yaml --seed 42
                   [--ckpt best_bacc best_sex last | path/to/model.pth] [--splits test hold_out_test_set]

Default checkpoints: every best_* checkpoint train.py saves (best_acc, best_bacc, best_f1,
best_<axis> for each axis in `select`), plus last.
Default splits: every eval split except val ("paper": test + hold_out_test_set;
"lesion8020": hold_out_test_set, which is its test set).
Writes one JSONL row per (checkpoint, split) to test_seed<seed>.txt in the run folder.
"""
import os

import torch

from scripts import config as C
from scripts import engine as E
from scripts.metrics import save_metrics, save_per_class_tpr


def run(cfg, args, make_predict=None):
    """Evaluate the checkpoints in args.ckpt on args.splits.
    make_predict(cfg, device) -> predict hook for engine.evaluate (None: net(images))."""
    seed, out = cfg["seed"], C.out_dir(cfg)
    device = E.get_device(cfg)

    all_splits = E.eval_splits(cfg)
    splits = args.splits or [s for s in all_splits if s != "val"]
    for s in splits:
        if s not in all_splits:
            raise ValueError(f"split '{s}' not in {all_splits} for split condition {cfg['data']['split']}")

    names = args.ckpt or list(E.select_keys(cfg)) + ["last"]
    ckpts = {n: n if n.endswith(".pth") else os.path.join(out, f"{n}_seed{seed}.pth") for n in names}
    for n, path in ckpts.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint '{n}' not found: {path}")

    E.seed_everything(seed)
    loaders = E.build_loaders(cfg)
    net = E.build_model(cfg, pretrained=False).to(device)   # weights come from the checkpoint
    predict = make_predict(cfg, device) if make_predict else None
    log_path = os.path.join(out, f"test_seed{seed}.txt")
    tpr_path = os.path.join(out, f"test_per_class_tpr_seed{seed}.txt")

    for n, path in ckpts.items():
        ck = torch.load(path, map_location=device)
        net.load_state_dict(ck["model"])
        print(f"{n} (epoch {ck['epoch']}): {path}")
        for s in splits:
            m, tpr = E.evaluate(net, loaders[s], cfg, device, predict=predict)
            meta = E.run_meta(cfg, ckpt=n, epoch=ck["epoch"], eval_split=s)
            save_metrics(m, log_path, **meta)
            if tpr is not None:
                save_per_class_tpr({s: tpr}, tpr_path, **meta)
            print(f"  {s:<17} {E.fmt(m, cfg)}")
    print(f"results in '{log_path}'")


def parser(description):
    p = C.parser(description)
    p.add_argument("--ckpt", nargs="*", help="checkpoint names (best_bacc, best_sex, last, ...) or .pth paths")
    p.add_argument("--splits", nargs="*", help="splits to evaluate (default: all except val)")
    return p


def main():
    args = parser("Evaluate the saved checkpoints of a run on its test sets.").parse_args()
    cfg = C.from_args(args)
    if cfg["method"] == "FairAdaBN":
        raise SystemExit("this is a FairAdaBN config: run test_fairadabn.py")
    run(cfg, args)


if __name__ == "__main__":
    main()
