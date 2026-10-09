"""Evaluate the saved checkpoints of a FairAdaBN run (made by train_fairadabn.py).

    python test_fairadabn.py --config configs/isic2019/fairadabn_sex_paper.yaml --seed 42
                             [--ckpt best_bacc best_sex last | path/to/model.pth] [--splits test hold_out_test_set]

FairAdaBN needs the sensitive attribute at test time: each image goes through the
BN of its group on the fairadabn.attr axis. Everything else is as in test.py
(same checkpoints, splits and log format, in test_seed<seed>.txt).
"""
from scripts import config as C
from scripts import fairadabn as FA
import test as T


def main():
    args = T.parser("Evaluate the saved checkpoints of a FairAdaBN run on its test sets.").parse_args()
    cfg = C.from_args(args)
    if cfg["method"] != "FairAdaBN":
        raise SystemExit(f"method is {cfg['method']}, not FairAdaBN: run test.py")
    T.run(cfg, args, make_predict=FA.make_predict)


if __name__ == "__main__":
    main()
