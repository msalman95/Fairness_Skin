# Fairness_Skin

Fairness benchmarking for skin lesion classification on ISIC 2019 and Fitzpatrick17k.

## Plan

Most fairness papers on these datasets report results on random image-level splits.
Published audits show that these splits leak: the same lesion, or a near duplicate
image, can be in train and test. Thus we cannot tell whether a reported fairness
gain is real.

**Research question:** Do fairness results hold when the evaluation is free of
leakage and duplicates, and has enough samples per group?

The research has two goals:

1. **Original splits vs. lesion-based splits.** Train and evaluate the same methods on
   the original (paper) image-level split and on a lesion-level split. Compare the
   accuracy and fairness results.
2. **Stopping criteria.** Compare how the model selection rule (for example the last
   epoch, best val BAcc of one group, or best worst-group BAcc) changes the results.

### Datasets (summary)

- **ISIC 2019:** many lesions have more than one image, so an image-level split puts the
  same lesion in train and test. We split by lesion ID and use the official test set
  (8,238 images) as `hold_out_test_set`, only for final evaluation.
- **Fitzpatrick17k:** has many near duplicates and label errors, and the original
  benchmark had no separate test set. We use the cleaned Fitzpatrick17k-C (ref. 2) with its
  fixed `partition` (train 7,975 / val 1,139 / test 2,280 in the CSV). We remove the rows with
  qc "3 Wrongly labelled" and the rows with unknown skin type (fst 0): train 7,770 / val 1,099 /
  test 2,217. Group: light (FST I-III) / dark (FST IV-VI), as FairAdaBN and FairMoE.
  Main task 9 classes (`nine_partition_label`); also 114 classes (`label`). At 114 classes the
  test set has very few images per class and skin-tone group, so we report only aggregate metrics there.

This is an internal benchmark for now. We save all splits and cleaning lists so that
we can release them later if the results justify it.

### This week (2026-10-05)

Done:
- [x] ISIC 2019 splits: "paper" (60/20/20, seed 4242) and "lesion8020" (80/20 by lesion
      ID), both stratified on class only, with no missing sex or age. Separate
      `hold_out_test_set` (PR #1).
- [x] Metrics for sex and age groups, with optional per-class TPR (PR #2).
- [x] Models: ResNet18 and VGG11-BN, ImageNet-pretrained (PR #3).
- [x] Paper baseline: paper settings with batch 256 and a shuffled train loader. Best
      models by val Male BAcc and val Young BAcc, plus the last epoch (PR #4, #5).
- [x] One checkpoint for each val stopping criterion: best val Acc, BAcc and F1, best
      val BAcc of each group in `select`, and the last epoch.
- [x] Lesion-weighted val on lesion8020 (`val_lesion/...` keys): each val image has the
      weight 1 / (val images of its lesion), so each lesion counts once. The best_*
      checkpoints of lesion8020 are selected on it; `val/...` (per image) is still logged.
- [x] YAML configs, with `train.py` and `test.py` in place of `ISIC_2019/baseline.py`,
      and a sampler option (none, class or group) (PR #7).
- [x] Class-sampler baseline configs for both splits.
- [x] FairAdaBN (Xu et al., MICCAI 2023) with ResNet18: configs routed by sex or by
      age, and group-sampler baseline configs as its control (PR #11, #12, #13).
- [x] One `train.py` and one `test.py` for all methods: the parts that change between
      methods are hooks in `scripts/methods.py`.
- [x] ArcFace (Deng et al., CVPR 2019) baseline with `train.py` / `test.py` and a class
      sampler, for both splits (PR #14, #15).
- [x] ArcFace with the class-balanced CE loss (Cui et al., CVPR 2019) and no sampler,
      for both splits, with plain-baseline CB configs as its control.
- [x] GIM (the paper's method) with ResNet18 and the paper's channel score: group
      channel masks by sex or by age, fine-tuned from a baseline run.
- [x] SCP (Kong et al., MICCAI 2024) with ResNet18 and the paper's SNNL-Fair score:
      3 rounds of channel pruning by sex or by age, fine-tuned from a baseline run.
- [x] OT-CFA (our method, lesion split only): ArcFace + CB, plus the same loss on
      class-conditional Gaussian OT "counterfactual" features between demographic groups,
      with a null-map control.
- [x] OT-CFA shared / pooled maps (age): one within-class age shift shared by the classes
      (or per-class shifts shrunk toward it, plus one OT map between pooled covariances),
      with a random-direction control; plain and averaged (group-aware) predictors.
- [x] OT-CFA shared + StyleMix (age): within-class style mixing at resnet18 layer2 with a
      partner of the same class and data source from the other age group (training only), with a
      same-age-group control.
- [x] FairMoE (Xu et al., MICCAI 2025) with ResNet18: one expert per sex or age group in
      every block conv, with the train router (group label as input) also at test time.
- [x] FairMoE image-only router variant (`fairmoe.router_input: image`): no group label at
      test time; kept next to the label-input version for comparison.
- [x] DAL (Mohammad et al., BMVC 2026, arXiv 2611.24597; class imbalance, no group label,
      lesion split only): ArcFace model with a batch-adaptive margin per class (BAAM) and the
      dynamically weighted CE (`loss.name: dwce`), with our training settings.

Left (proposal, to be corrected):
- [ ] Run the baseline on the paper split and on the lesion split, for some seeds.
- [ ] Compare the stopping criteria on the same runs.
- [x] Add Fitzpatrick17k-C to `scripts/datasets.py`.
- [ ] Add more fairness methods (for example FairPrune).

## Steps

The code expects the data in `/local/scratch/datasets/Medical/ISIC2019/`:
`ISIC_2019_Training_Input/`, `ISIC_2019_Test_Input/`, `ISIC_2019_test_clean.csv`,
and your cleaned training CSV.

### 1. Install

```bash
pip install torch torchvision numpy pandas scipy scikit-learn pyyaml tqdm pillow pytest
```

All code is in this repo. `scripts/augment.py` is a copy of the paper's AutoAugment
(CIFAR-10 policy) and Cutout_v0 from
[Group-Interference-Marking](https://github.com/Gracellgg/Group-Interference-Marking)
(`dataloaders/data_utils.py`, commit `db92638`). That repo has no license file, so
check the license before you publish code that includes this file. To test:

```bash
python -m pytest tests/
```

### 2. Make the splits (one time)

```bash
python scripts/make_isic2019_splits.py --csv ISIC_2019_clean.csv --split_by image    # paper
python scripts/make_isic2019_splits.py --csv ISIC_2019_clean.csv --split_by lesion   # lesion8020
```

Each condition writes its split CSVs and a `*_manifest.json` (seed, versions, hashes).
The script stops if the split is already there.

### 3. Train and test

Each experiment is one YAML file in `configs/<dataset>/`. Run from the repo root:

```bash
python train.py --config configs/isic2019/baseline_paper.yaml --seed 42
python test.py  --config configs/isic2019/baseline_paper.yaml --seed 42
```

- `--seed` and `--device` override the config. `--set key=value ...` overrides any key,
  for example `--set train.epochs=1 model.arch=vgg11_bn sampler=class`.
- The same two scripts run every method (`method:` in the config). The parts that change
  between methods (the train forward pass, the loss, the eval forward pass) are hooks of
  a class in `scripts/methods.py`. Every batch has the sensitive attributes of each image,
  so a method that needs them at train or test time (FairAdaBN, GIM, FairMoE) takes them from the
  batch. A method that starts from a trained model (GIM, SCP) loads it in the `prepare`
  hook, which `train.py` calls once before the first epoch. A method that changes the
  model during training (SCP) does it in the `start_epoch` hook, which `train.py` calls
  before each epoch; when the model changes, `train.py` makes a new optimizer.
  To add a method: write a subclass of `Method`, add it to `METHODS`, give its config
  section in `scripts/config.py` (`METHOD_SCHEMA`) and its model in `engine.build_model`.
- Outputs go to `outputs/<dataset>/<split>/<name>/`: `log_seed*.txt` (one JSONL row per
  epoch for every eval split), one checkpoint per val stopping criterion
  (`best_acc`, `best_bacc`, `best_f1`, `best_<axis>` and `last`, as `<name>_seed*.pth`),
  `config_seed*.yaml` (the resolved config) and, from `test.py`, `test_seed*.txt`.
- On `lesion8020`, val holds all images of each of its lesions (2 per lesion on average,
  more for MEL). Thus the log also has `val_lesion/...`: the same per-image predictions,
  with the weight 1 / (val images of the lesion) for each image in every metric (fairness
  gaps and group BAcc too). The best_* checkpoints of `lesion8020` use these keys (the
  checkpoint's `select_key` says which). The same checkpoints are also selected on plain
  (per-image) `val/...`, with the suffix `_val` (`best_bacc_val`, `best_age_val`, ...), and
  `test.py` evaluates both sets. The code stops if a val row has no `lesion_id`, or
  if a lesion has two classes, sexes or age groups. The hold-out test set has no
  `lesion_id`, so `test.py` stays per image. Runs on `lesion8020` from before this change
  selected best_* on `val/...`.

### Config keys

| key | values |
|---|---|
| `data.dataset` | `isic2019` or `fitzpatrick17k_c` |
| `data.root` | ISIC 2019 folder with the split CSVs, `ISIC_2019_Training_Input/`, `ISIC_2019_Test_Input/` and `ISIC_2019_test_clean.csv`; Fitzpatrick: the folder with `Fitzpatrick17k-C.csv` and `data/finalfitz17k/` (images as `<filepath>`, or flat as `<new_img_name>` or `<orig_img_name>` = `<md5hash>.jpg`: the loader uses the CSV column that matches the files) |
| `data.split` | ISIC: `paper` (60/20/20: val, test, hold_out_test_set) or `lesion8020` (80/20 by lesion: val, hold_out_test_set as the test set); Fitzpatrick: `fixed` (the CSV's partition: val, test) |
| `data.num_classes` | ISIC 8; Fitzpatrick 9 (`nine_partition_label`) or 114 (`label`): it also picks the label column |
| `select` | axis -> group, e.g. `{sex: Male, age: Young}`. Each axis gets `best_<axis>` (best val BAcc of that group). Only these axes are logged. |
| `sampler` | `none`, `class` (inverse class frequency) or `group` (inverse frequency of `sampler_attr`) |
| `loss.*` | `name`: `ce` (cross-entropy), `cb` (class-balanced CE, Cui et al. 2019; not for FairAdaBN) or `dwce` (DAL's dynamically weighted CE: class weights B / (n_c * C) from the counts of each batch; not for FairAdaBN or ACT); `beta`: beta of the class weights, only in configs with `name: cb` |
| `model.arch` | `resnet18` or `vgg11_bn` (ImageNet-pretrained) |
| `train.*` | epochs, batch size, shuffle, optimizer (`adam`), scheduler (`step` with `step_size` and `gamma`, or `none`: constant lr) |
| `metrics.*` | `save_per_class_tpr`, `skip_empty_classes` (true: the fairness gaps DP, EqOpp, EqOdds count only the classes with a true image in every group of the axis, and the log has `n_fair_classes`; Fitzpatrick true, ISIC false) |
| `arcface.*` | only for `method: ArcFace` and `OTCFA`: `s` (logit scale), `m` (angular margin, radians), `embedding_dim`, `dropout` (of the head) |
| `dal.*` | only for `method: DAL`: `s` (logit scale), `m_min`, `m_max` (margin of the most frequent and of the rarest class in each batch, radians; BAAM: min-max of log(1 + 1/n_c) over the classes in the batch), `embedding_dim`, `dropout` (of the head) |
| `fairadabn.*` | only for `method: FairAdaBN`: `attr` (`sex` or `age`, the axis that picks the BN set; must equal `sampler_attr` with `sampler: group`), `spd` (`hard`, `soft` or `off`), `lambda_spd`, `copy_bn` |
| `gim.*` | only for `method: GIM` (ResNet18, `model.pretrained: false`): `attr` (`sex` or `age`, the axis whose groups get their own mask), `ratio` (masked channels per group = `int(ratio * 512)`), `stage1` (run name of the stage 1 model, same split), `stage1_ckpt` (`last` or a `best_*` checkpoint of that run; the seed is the seed of this run) |
| `otcfa.*` | only for `method: OTCFA`: `attrs` (list of axes; the group is their joint value, e.g. `[sex, age]` -> 4 groups), `lam` (weight of the counterfactual loss; 0 = ArcFace + CB), `kappa` (shrinkage of a cell to its class prior, in images), `eps` (ridge on each cell covariance), `cov` (`diag`, `mean` or `full`; or `shared`, `pooled_mean`, `pooled_full`, `random_shift`, with `shift_kappa` (shrinkage of a class shift toward t, in images) and their own keys, see below), `min_cell` (fewer train images: the cell is not a source or a target), `null_map` (shuffle the groups inside each class: the null control), `warmup` (first epoch with the term) |
| `fairmoe.*` | only for `method: FairMoE` (ResNet18): `attr` (`sex` or `age`, one expert per group), `mi_weight` (weight of the MI loss), `router_input` (`image+group`: the router takes the group label, in training and at test time, so the test set needs it; `image`: the router sees only the image, and the label is used only in training for alpha_k and the MI loss) |
| `scp.*` | only for `method: SCP` (ResNet18, `model.pretrained: false`): `attr` (`sex` or `age`, the label of the score), `ratio` (channels pruned per round = `int(ratio * 512)`), `rounds` (prune rounds; `train.epochs` must be a multiple), `temperature` (T of the score), `score_batch` (images per score batch), `stage1`, `stage1_ckpt` (as for GIM) |

Fitzpatrick17k-C configs (`configs/fitzpatrick17k_c/9cls/` and `.../114cls/`): the same method
and training settings as the ISIC `*_lesion8020` config named in each header, on the axis
`skin_color` (light / dark), `select: {skin_color: Dark}`, output names `<method>_9cls` /
`<method>_114cls`. 9 classes: baseline, baseline_cb, baseline_classsampler, baseline_groupsampler,
arcface_cb, fairadabn, gim, scp (stage 1 = baseline_9cls), fairmoe, fairmoe_imgrouter, otcfa_cb,
otcfa_shared_cb, act_cb, cellmargin_cb, dal. 114 classes: baseline, baseline_cb, baseline_classsampler,
baseline_groupsampler, arcface_cb, fairadabn, fairmoe, fairmoe_imgrouter, dal, otcfa_shared_cb
(save_per_class_tpr off). StyleMix (`otcfa_shared_cb_stylemix_{cross,same,cross_l23}`, 9cls and 114cls): Fitzpatrick has no lesion_id, so
the source is the website of the image (host of `url`, or of `url_alphanum` when `url` is empty), and each image is its own
lesion. Also `otcfa_pooled_full_cb` (9cls only: 114 classes have empty dark cells) and `otcfa_cb` (114cls).
OT-CFA `shared` / `random_shift` allow an empty (class, group) cell (114 classes: 2 classes have
no dark train image): that class gets weight 0 in t for the pair; `pooled_*` still stop.

Configs:
- `configs/isic2019/baseline_paper.yaml`: paper training settings on the paper split
  (batch 256 and a shuffled train loader are ours).
- `configs/isic2019/baseline_lesion8020.yaml`: the same on the lesion split.
- `configs/isic2019/baseline_classsampler_paper.yaml` and
  `configs/isic2019/baseline_classsampler_lesion8020.yaml`: the same baselines with
  `sampler: class` (WeightedRandomSampler, inverse class frequency, with replacement;
  one epoch draws as many images as the train set has). The sampler replaces the shuffle.
- `configs/isic2019/baseline_groupsampler_{sex,age}_{paper,lesion8020}.yaml`: the same
  baselines with `sampler: group` on sex or on age. They are the control for FairAdaBN,
  which uses the same sampler.
- `configs/isic2019/fairadabn_{sex,age}_{paper,lesion8020}.yaml`: FairAdaBN routed by sex
  or by age, with the baseline training settings and `sampler: group` on the same axis
  (as the released code). Notes on FairAdaBN:
  - Each BN on the main path of a residual block has one BN per group. The stem BN and the
    shortcut BN are shared, as the paper says. The test set needs the same attribute.
  - Loss = CE of each group (mean over its rows), summed, + `lambda_spd` x SPD (paper Eq. 4,
    alpha = 1.0). With `spd: hard` (the paper and the released code), SPD uses argmax
    predictions, so it has no gradient: it is logged as `train/spd` but does not change
    training. `spd: soft` (mean softmax probabilities) is our differentiable variant.
  - `copy_bn: false` loads only the ImageNet conv weights and keeps every BN at default
    init, as the released code does. `copy_bn: true` copies the ImageNet BN into each group.
- `configs/isic2019/arcface_{paper,lesion8020}.yaml`: ArcFace with the settings of the
  class-sampler baselines. They run with `train.py` and `test.py`. Notes on ArcFace:
  - The last Linear of the backbone becomes a head: Dropout (0.4) -> Linear (to 256) ->
    BatchNorm1d -> L2-norm. The logits are `s * cos(theta)` to one normalized weight
    vector per class.
  - Train: the true class gets the angular margin, `s * cos(theta + m)`; loss = CE.
    Eval and test: `s * cos(theta)`, no margin, no labels.
  - `s = 4.0` and `m = 0.1` are ours. The ArcFace
    paper uses `s = 64` and `m = 0.5` for face recognition.
- `configs/isic2019/arcface_cb_{paper,lesion8020}.yaml`: the same ArcFace runs with
  `sampler: none` (shuffled train loader) and `loss.name: cb`. Thus they compare
  re-weighting the loss with re-sampling the data. Notes on the loss:
  - Class weight `(1 - beta) / (1 - beta^n)`, with `n` = train images of the class
    (train split only, counted at the start of each run), normalized to sum to the
    number of classes. `beta = 0.9999` gives weights close to inverse class frequency.
  - Loss = sum of the weighted per-image CE divided by the batch size, as in the
    official code. This is not `F.cross_entropy(weight=...)`, which divides by the sum
    of the weights in the batch.
  - The name is from Cui et al. It is not "Balanced Softmax" (Ren et al., NeurIPS 2020),
    which adds the log class prior to the logits.
- `configs/isic2019/baseline_cb_{paper,lesion8020}.yaml`: the plain baselines with
  `loss.name: cb` (no sampler). They are the control for `arcface_cb_*`: they show how
  much of a change comes from the loss and how much from ArcFace.
- `configs/isic2019/gim_{sex,age}_{paper,lesion8020}.yaml`: GIM (ref. 8) with masks by
  sex or by age. Train the baseline of the same split and seed first (stage 1). Notes on GIM:
  - Outputs go to `outputs/<dataset>/<split>/<name>/stage1_<gim.stage1_ckpt>/`, so runs
    from different stage 1 checkpoints are kept apart: for example
    `--set gim.stage1_ckpt=best_bacc` (same `--set` for `test.py`). Log and test rows
    have a `stage1_ckpt` field.
  - Stage 1: `gim.stage1_ckpt` of `outputs/<dataset>/<split>/<gim.stage1>/`, with the seed
    of this run (`--seed 43` uses `<stage1_ckpt>_seed43.pth`). Its split, arch, number
    of classes, image size and crop size must be the same as in this config.
  - Score: the layer4 maps of every train image (eval transform) from the frozen stage 1
    model. For each group and channel, the paper score (Eq. 1 and 2): each spatial vector
    is L2-normalized, a group prototype is the normalized mean of its vectors, and the
    score is the mean over the group of the log softmax of the cosines to the own and to
    the other prototype. The `int(0.02 * 512) = 10` lowest-score channels of each group
    are masked. The scores and masks are saved to `gim_scores_seed*.pt` in the run folder.
  - Fine-tune: the whole network, with the layer4 output multiplied by the mask of the
    group of each image (train and test). Adam lr 1e-5, no weight decay, no scheduler,
    10 epochs; other settings as the baseline. The masks are in every checkpoint.
  - We use the paper's score, not the one in the reference code, which is a different
    function and masks the highest scores. In the reference ResNet scripts,
    `top_k = 0`, so they mask no channel.

- `configs/isic2019/scp_{sex,age}_{paper,lesion8020}.yaml`: SCP (ref. 9) pruning by sex or
  by age. Train the baseline of the same split and seed first (stage 1, as for GIM). Notes:
  - Outputs go to `outputs/<dataset>/<split>/<name>/stage1_<scp.stage1_ckpt>/`. Log and
    test rows have `stage1_ckpt` and `round` (the pruning round of the epoch).
  - One run trains `train.epochs` = 30 epochs in `scp.rounds` = 3 rounds of 10, with no
    reload between rounds. Before each round, the layer4 maps of the current model are
    taken for every train image (eval transform), and each channel gets the SNNL-Fair
    score (paper Eq. 1) of the `scp.attr` label: in batches of 128 (seeded shuffle, the
    last partial batch dropped), the mean over the images of
    `-log( sum_{j != i, same group} exp(-|m_i - m_j|^2 / T) / sum_{p != i} exp(-|m_i - m_p|^2 / T) )`,
    with T = 1, then the mean over the batches. A low score means the channel separates
    the groups. The `int(0.02 * 512) = 10` lowest-score channels not pruned yet are
    pruned: 10 per round, 30 in total. The scores and the pruned channels of each round
    are saved to `scp_scores_seed*.pt` in the run folder.
  - Pruning sets the layer4 output channel to 0 for every image (the same point as the
    GIM mask), so the test set does not need the attribute. Each round gets a new
    optimizer: Adam lr 1e-5, no weight decay, no scheduler (the GIM settings; the paper
    gives none for ISIC). The best_* and last checkpoints are picked over all 30 epochs,
    and each holds the mask of its epoch.
  - Differences from the official code (Fitzpatrick17k and VGG-11 only): the code uses
    the cosine distance and counts the image itself in the same-group sum; we use the
    paper's squared Euclidean distance and leave the image out. The code prunes the
    weights of the last conv layer of VGG-11; in ResNet18, the skip connection is added
    after the last conv, so we prune the layer4 output instead. The paper starts its
    ISIC result from a FairPrune model; we start from our baseline.

- `configs/isic2019/otcfa_cb_lesion8020.yaml`: OT-CFA, our method, with the settings of
  `arcface_cb_lesion8020` plus an `otcfa` section. Notes:
  - h is the ArcFace head output before the L2 norm (a forward hook; the model does not
    change, and a checkpoint loads into a plain ArcFace model). At test time the model is
    plain ArcFace: no group input.
  - Before each epoch from `otcfa.warmup` on, h of every train image (eval transform, eval
    mode) gives the mean and covariance of each (class, group) cell. Each cell is shrunk
    to its class with `w = n / (n + kappa)`: the mean toward an additive (class + group)
    weighted least-squares fit of the cell means, the covariance toward the pooled
    within-group covariance of the class, plus `eps * I`.
  - Map from group a to group b inside class y: `T(h) = mu_yb + A (h - mu_ya)`.
    `cov: full`: the Gaussian W2-optimal map (Knott & Smith 1984). `diag`: the ratio of
    the standard deviations per dimension. `mean`: `A = I`. In 128 dimensions, `full` is
    mostly estimation noise for cells much smaller than about 1000 images, so the config
    uses `diag`.
  - Loss: CB loss of h + `lam` * the CB loss of `normalize(T(h))` toward the same class,
    for every other group b. Only cells with >= `min_cell` train images are sources or
    targets. The log has `train/real` and `train/cf`.
  - `null_map: true`: the groups are shuffled inside each class before the statistics. The
    cell sizes stay the same, but no cell has a true group difference. Use it as the
    control: if it gives the same result, the effect is not from the group transport.
  - Outputs go to `outputs/<dataset>/<split>/<name>/<settings>/`, for example
    `sex+age_diag_lam1_k10_eps0.01_min10_w5/` (`_null` at the end for the control), so a
    `--set otcfa.*` sweep does not overwrite other runs (same `--set` for `test.py`). Log
    and test rows have `otcfa_*` fields. Each run writes the last statistics to
    `otcfa_stats_seed*.pt`.

- `configs/isic2019/otcfa_shared_cb_stylemix_{cross,same,cross_l23}_lesion8020.yaml` and
  `arcface_cb_stylemix_cross_lesion8020.yaml`: OT-CFA shared (the settings of
  `otcfa_shared_cb_lesion8020.yaml`) plus the optional `stylemix` section (StyleMix section of
  `scripts/methods.py`): `layers` (resnet18 stages, e.g. `[layer2]`), `p` (share of the images with a
  partner that are mixed, per image), `alpha` (lam ~ Beta(alpha, alpha)), `partner` (`cross`: other
  age group; `same`: same age group, the control). The partner has the same class and data source
  (lesion_id text before the first `_`), never the same lesion; images with no lesion_id are never
  mixed and never a partner. The partner statistics come from a bank filled in the end-of-epoch
  statistics pass (eval mode), so mixing starts at `otcfa.warmup`. No section (or `stylemix: null`)
  = exactly OT-CFA. Nothing changes at test time or in the checkpoint. `stylemix_seed*.txt` has, per
  epoch, the mixed shares (per class), the no-partner shares, the train flip rates of mixed and
  unmixed rows, and |mu_bank - mu_batch| against the bank spread and the age-group difference.
  The `arcface_cb_stylemix` config is run C (`otcfa.lam: 0`: no shifted-feature term).

- `configs/isic2019/otcfa_{pooled_full,shared,random_shift,pooled_mean}_cb_lesion8020.yaml`:
  OT-CFA with shared / pooled maps on age (one file per run; formulas in the OT-CFA section of
  `scripts/methods.py`). `otcfa.cov`: `shared` (h + t), `pooled_mean` (h + d_c, the class shift
  shrunk toward t with `shift_kappa`), `pooled_full` (also the OT map between the pooled
  within-class covariances of the two groups, ridge `eps`), `random_shift` (control: the same
  size as t in a random direction). The config check accepts only the keys of each option
  (`kappa`, `min_cell`, `null_map` are for `mean`/`diag`/`full` only), and `warmup >= 1`. Notes:
  - The statistics are fit at the end of each epoch (after its training steps, before its
    evaluation) from epoch `warmup - 1` on, from all (class, group) cells; an empty cell stops
    the run. `otcfa_shift_seed*.txt` has, per epoch, the class weight shares, |t|, |t| / spread
    and the cosine of t with the last epoch's t. `train/flip`: share of shifted train rows whose
    predicted class changes.
  - Two predictors: plain (no group; the main method) and averaged (the mean of the scores of h
    and of h moved to the other group, with mean shifts only; it needs the group). The averaged
    metrics are logged as `<split>_avg/...` (NaN before `warmup`), with `flip_rate`; the
    checkpoint `best_bacc_avg` is selected on `val_lesion_avg/Balanced_accuracy` (and
    `best_bacc_avg_val` on `val_avg/Balanced_accuracy`). Every
    checkpoint has the statistics of its epoch, and `test.py` evaluates each checkpoint with
    both predictors (`eval_split` `<split>_avg`, `primary` marks the predictor it was selected for).

- `configs/isic2019/fairmoe_{sex,age}_{paper,lesion8020}.yaml`: FairMoE (ref. 10), with the
  settings of `baseline_classsampler_{paper,lesion8020}` (the official code also uses a class
  sampler) plus a `fairmoe` section. Notes:
  - Model (official `MoEResNet18`): conv1 and conv2 of each ResNet18 block (16 layers) are 2
    expert convs, mixed per image with the weights of a router. The stem, the downsample
    convs, the BNs and fc are not MoE. Each expert gets the ImageNet conv weight and its own
    random bias (`bias=True`, default init, as in the official code).
  - Router: the global mean of the layer input plus the group label (0 or 1) ->
    Linear(C+1, 128) -> ReLU -> Linear(128, 2) -> softmax, times `alpha_k = 1 / (images of
    group k in the batch)`, normalized to sum 1. Expert k is the expert of group k.
  - Loss: CE + `mi_weight` (0.01, paper; official code default 0.1) * the sum over the 16
    layers of -I(group; expert). The log has `train/ce` and `train/mi`.
  - Test time: the official code uses a second router without the group label
    (`router_test`), but that router is never trained. As the authors said, we use the train
    router, with the group label, at test time too. In eval mode nothing is updated: alpha_k
    keeps its value from the last train batch before the checkpoint was saved (it is a
    buffer in the checkpoint). If that last batch is small, its group ratio can be far
    from the split's.
  - The paper uses VGG-11 for ISIC 2019, but the official code has only a MoE ResNet18.
- `configs/isic2019/fairmoe_{sex,age}_imgrouter_{paper,lesion8020}.yaml`: the same as the
  FairMoE configs above, with `fairmoe.router_input: image`. The router input is only the
  global mean of the layer input (Linear(C, 128)); the paper writes the router score as
  s_k(x). The group label is used only in training: for alpha_k and for the MI loss, which
  trains the router to split the groups from the image alone. At test time `predict` gives
  the model a group of zeros, so the prediction cannot use the label. Reason (2026-11-18
  audit): with the label as router input, the model learns an age-specific class prior,
  which raised the age TPR gaps above the class-sampler baseline.
- `configs/isic2019/dal_lesion8020.yaml`: DAL (ref. 11), with the settings of
  `arcface_cb_lesion8020.yaml` (Adam, 200 epochs, batch 256, no sampler), not the settings of
  the DAL repo (SGD, 30 epochs with 5 frozen, batch 128, 224 px without augmentation). It uses
  no group label: it is a class-imbalance comparison, like ArcFace + CB. Changes from
  `arcface_cb_lesion8020.yaml`: the margin of each image is BAAM's (from the class counts of its
  batch, in [`m_min`, `m_max`] = [0, 0.2], the DAL repo values; `s` 4.0), the loss is DWCE
  (the mean, over the classes in the batch, of the mean CE of each class). No sampler: with a class sampler the batches are near balanced, so BAAM and DWCE
  have almost no effect. Test time: s * cos(theta), no margin. The log has `train/margin`
  (mean BAAM margin of the batch).

## References

1. Cassidy et al. Analysis of the ISIC image datasets: Usage, benchmarks and
   recommendations. Medical Image Analysis, 2022.
2. Abhishek, Jain, Hamarneh. Investigating the Quality of DermaMNIST and Fitzpatrick17k
   Dermatological Image Datasets. Scientific Data, 2025.
3. Gröger et al. CleanPatrick: A Benchmark for Image Data Cleaning. Journal of
   Data-centric Machine Learning Research, 2026.
4. Xu, Zhao, Quan, Yao, Zhou. FairAdaBN: Mitigating Unfairness with Adaptive Batch
   Normalization and Its Application to Dermatological Disease Classification. MICCAI 2023.
   Code: https://github.com/XuZikang/FairAdaBN
5. Deng, Guo, Xue, Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face
   Recognition. CVPR 2019.
6. Cui, Jia, Lin, Song, Belongie. Class-Balanced Loss Based on Effective Number of
   Samples. CVPR 2019. Code: https://github.com/richardaecn/class-balanced-loss
7. Ren, Yu, Sheng, Ma, Zhao, Yi, Li. Balanced Meta-Softmax for Long-Tailed Visual
   Recognition. NeurIPS 2020.
8. Group-Conditioned Representation Modulation for Fair Skin Disease Diagnosis.
   Code: https://github.com/Gracellgg/Group-Interference-Marking
9. Kong, Chiu, Zeng, Chen, Ho, Hu, Shi. Achieving Fairness Through Channel Pruning for
   Dermatological Disease Diagnosis. MICCAI 2024. arXiv:2405.08681.
   Code: https://github.com/Kqp1227/Sensitive-Channel-Pruning
10. Xu, Duan, Liu, Li, Jiang, Lemmon, Jin, Shi. Incorporating Rather Than Eliminating:
    Achieving Fairness for Skin Disease Diagnosis Through Group-Specific Experts. MICCAI 2025.
    arXiv 2506.17787. Code: https://github.com/Gracellgg/FairMoE
11. Mohammad, Kasım, Günther. DAL: Dynamic Angular Loss for Imbalanced Medical Image
    Classification. BMVC 2026. arXiv 2611.24597. Code: https://github.com/msalman95/DAL
