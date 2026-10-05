# Fairness_Skin

Demographic fairness in skin lesion classification (ISIC 2019 for now).

## Run

Each experiment is one YAML file in `configs/<dataset>/`. Run from the repo root:

```bash
python train.py --config configs/isic2019/baseline_paper.yaml --seed 42
python test.py  --config configs/isic2019/baseline_paper.yaml --seed 42
```

- `--seed` and `--device` override the config. `--set key=value ...` overrides any key,
  for example `--set train.epochs=1 model.arch=vgg11_bn sampler=class`.
- Outputs go to `outputs/<dataset>/<split>/<name>/`: `log_seed*.txt` (one JSONL row per
  epoch for every eval split), `best_<axis>_seed*.pth`, `last_seed*.pth`,
  `config_seed*.yaml` (the resolved config) and, from `test.py`, `test_seed*.txt`.

## Config keys

| key | values |
|---|---|
| `data.dataset` | `isic2019` |
| `data.split` | `paper` (60/20/20: val, test, hold_out_test_set) or `lesion8020` (80/20 by lesion: val, hold_out_test_set as the test set) |
| `select` | axis -> group, e.g. `{sex: Male, age: Young}`. Each axis gets `best_<axis>` (best val BAcc of that group). Only these axes are logged. |
| `sampler` | `none`, `class` (inverse class frequency) or `group` (inverse frequency of `sampler_attr`) |
| `model.arch` | `resnet18` or `vgg11_bn` (ImageNet-pretrained) |
| `train.*` | epochs, batch size, shuffle, optimizer (`adam`), scheduler (`step`) |
| `metrics.*` | `save_per_class_tpr`, `skip_empty_classes` |

Configs:
- `configs/isic2019/baseline_paper.yaml`: paper training settings on the paper split
  (batch 256 and a shuffled train loader are ours).
- `configs/isic2019/baseline_lesion8020.yaml`: the same on the lesion split.
