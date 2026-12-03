"""Read and check a YAML experiment config (configs/<dataset>/<name>.yaml).

Each config is complete by itself (no inheritance). A missing or unknown key
stops the run, so a typo cannot fall back to a silent default.
"""
import argparse
import copy
import os

import yaml

from scripts.datasets import DATASET_CONDITIONS, FITZ_LABEL_COLUMNS
from scripts.metrics import DEMO_PRESETS, demos_for_dataset

# Expected keys. A dict value is a nested section; None is a leaf.
SCHEMA = {
    "name": None, "method": None, "seed": None, "device": None,
    "data": {"dataset": None, "root": None, "split": None, "num_classes": None, "image_size": None,
             "crop_size": None, "num_workers": None},
    "select": None,
    "sampler": None, "sampler_attr": None,
    "loss": {"name": None},
    "model": {"arch": None, "pretrained": None},
    "train": {"epochs": None, "batch_size": None, "shuffle": None,
              "optimizer": {"name": None, "lr": None, "weight_decay": None},
              "scheduler": {"name": None}},
    "metrics": {"save_per_class_tpr": None, "skip_empty_classes": None},
    "output_root": None,
}
# Sections that only some methods have: method -> {section: schema}.
METHOD_SCHEMA = {
    "FairAdaBN": {"fairadabn": {"attr": None, "spd": None, "lambda_spd": None, "copy_bn": None}},
    "ArcFace": {"arcface": {"s": None, "m": None, "embedding_dim": None, "dropout": None}},
    "GIM": {"gim": {"attr": None, "ratio": None, "stage1": None, "stage1_ckpt": None}},
    "SCP": {"scp": {"attr": None, "ratio": None, "rounds": None, "temperature": None,
                    "score_batch": None, "stage1": None, "stage1_ckpt": None}},
    # ArcFace head, plus the OT-CFA term (OT-CFA section of scripts/methods.py).
    "OTCFA": {"arcface": {"s": None, "m": None, "embedding_dim": None, "dropout": None},
              "otcfa": {"attrs": None, "lam": None, "cov": None, "warmup": None}},   # + OTCFA_COV_KEYS[cov]
    "FairMoE": {"fairmoe": {"attr": None, "mi_weight": None, "router_input": None}},
    # ArcFace head, plus the ACT term (adversarial cell transport, ACT section of scripts/methods.py).
    "ACT": {"arcface": {"s": None, "m": None, "embedding_dim": None, "dropout": None},
            "act": {"attrs": None, "lam": None, "rho": None, "direction": None, "weights": None,
                    "eta": None, "warmup": None}},
    # ArcFace head with one margin per (class, group) cell (baseline for ACT).
    "CellMargin": {"arcface": {"s": None, "m": None, "embedding_dim": None, "dropout": None},
                   "cellmargin": {"attrs": None, "m_max": None}},
    # ArcFace model with DAL's batch-adaptive margin (no arcface.m: the margin comes from the batch).
    "DAL": {"dal": {"s": None, "m_min": None, "m_max": None, "embedding_dim": None, "dropout": None}},
}
FAIRMOE_ROUTER_INPUTS = ("image+group", "image")   # router input: image features + group label, or image only
ACT_DIRECTIONS = ("adv", "competitor", "random")
ACT_WEIGHTS = ("dro", "none")
OTCFA_CELL_COV = ("full", "diag", "mean")                 # per-cell maps, fit at the start of each epoch
OTCFA_SHIFT_COV = ("shared", "pooled_mean", "pooled_full", "random_shift")   # shared / pooled maps, fit at the end
OTCFA_COV = OTCFA_CELL_COV + OTCFA_SHIFT_COV
# otcfa.cov -> its extra keys in the otcfa section (only the options that use a key have it).
OTCFA_COV_KEYS = {
    **{c: {"kappa": None, "eps": None, "min_cell": None, "null_map": None} for c in OTCFA_CELL_COV},
    "shared": {}, "random_shift": {},
    "pooled_mean": {"shift_kappa": None},
    "pooled_full": {"shift_kappa": None, "eps": None},
}
# Optional section of OTCFA (shared / pooled options): StyleMix (StyleMix section of scripts/methods.py).
# Absent -> off (exactly OT-CFA). Mixing starts at otcfa.warmup (first epoch with a bank).
STYLEMIX_SCHEMA = {"layers": None, "p": None, "alpha": None, "partner": None}
STYLEMIX_LAYERS = ("layer1", "layer2", "layer3", "layer4")
STYLEMIX_PARTNERS = ("cross", "same")        # partner from the other group, or the same group (control)
# Methods that start from a trained run (stage 1) -> their config section.
STAGE1_SECTION = {"GIM": "gim", "SCP": "scp"}
SAMPLERS = ("none", "class", "group")
SPD_MODES = ("hard", "soft", "off")
# Loss name -> its extra keys in the loss section (only the loss that uses a key has it).
LOSS_SCHEMA = {"ce": {}, "cb": {"beta": None}, "dwce": {}}
# Scheduler name -> its extra keys in train.scheduler (none: constant lr).
SCHEDULER_SCHEMA = {"step": {"step_size": None, "gamma": None}, "none": {}}
GIM_CHANNELS = 512                                # resnet18 layer4 (GIM and SCP)


def _check_keys(cfg, schema, where="config"):
    if not isinstance(cfg, dict):
        raise ValueError(f"{where} must be a mapping")
    missing = set(schema) - set(cfg)
    unknown = set(cfg) - set(schema)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    for k, sub in schema.items():
        if sub is not None:
            _check_keys(cfg[k], sub, f"{where}.{k}")


def _set(cfg, dotted, value):
    """--set train.epochs=1 -> cfg["train"]["epochs"] = 1 (value parsed as YAML)."""
    *path, last = dotted.split(".")
    node = cfg
    for p in path:
        node = node[p]
    if last not in node:
        raise KeyError(f"--set: unknown key '{dotted}'")
    node[last] = yaml.safe_load(value)


def validate(cfg):
    schema = {**SCHEMA, **METHOD_SCHEMA.get(cfg.get("method"), {})}
    loss_name = cfg["loss"].get("name") if isinstance(cfg.get("loss"), dict) else None
    if loss_name is not None and loss_name not in LOSS_SCHEMA:
        raise ValueError(f"loss.name must be one of {list(LOSS_SCHEMA)}, got {loss_name!r}")
    schema["loss"] = {"name": None, **LOSS_SCHEMA.get(loss_name, {})}
    sch = (cfg.get("train") or {}).get("scheduler")
    sch_name = sch.get("name") if isinstance(sch, dict) else None
    if sch_name is not None and sch_name not in SCHEDULER_SCHEMA:
        raise ValueError(f"train.scheduler.name must be one of {list(SCHEDULER_SCHEMA)}, got {sch_name!r}")
    schema["train"] = {**SCHEMA["train"], "scheduler": {"name": None, **SCHEDULER_SCHEMA.get(sch_name, {})}}
    if cfg.get("method") == "OTCFA" and isinstance(cfg.get("otcfa"), dict):
        cov = cfg["otcfa"].get("cov")
        if cov not in OTCFA_COV:
            raise ValueError(f"otcfa.cov must be one of {OTCFA_COV}, got {cov!r}")
        schema["otcfa"] = {**METHOD_SCHEMA["OTCFA"]["otcfa"], **OTCFA_COV_KEYS[cov]}
        if "stylemix" in cfg and cfg["stylemix"] is None:
            del cfg["stylemix"]                       # stylemix: null = off, the same as no section
        if "stylemix" in cfg:
            schema["stylemix"] = STYLEMIX_SCHEMA
    _check_keys(cfg, schema)
    d = cfg["data"]
    if d["dataset"] not in DATASET_CONDITIONS:
        raise ValueError(f"data.dataset must be one of {list(DATASET_CONDITIONS)}, got {d['dataset']!r}")
    demos = demos_for_dataset(d["dataset"])
    conditions = DATASET_CONDITIONS[d["dataset"]]
    if d["split"] not in conditions:
        raise ValueError(f"data.split must be one of {list(conditions)} for {d['dataset']}, got {d['split']!r}")
    if d["dataset"] == "fitzpatrick17k_c" and d["num_classes"] not in FITZ_LABEL_COLUMNS:
        raise ValueError(f"data.num_classes must be one of {list(FITZ_LABEL_COLUMNS)} for fitzpatrick17k_c "
                         f"(9: nine_partition_label, 114: label), got {d['num_classes']!r}")
    if not isinstance(cfg["select"], dict) or not cfg["select"]:
        raise ValueError("select: give at least one axis, e.g. {sex: Male}")
    for axis, group in cfg["select"].items():
        if axis not in demos:
            raise ValueError(f"select: axis '{axis}' not in {list(demos)} for {d['dataset']}")
        if group not in DEMO_PRESETS[axis].values():
            raise ValueError(f"select: group '{group}' not in {list(DEMO_PRESETS[axis].values())}")
    if cfg["sampler"] not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {cfg['sampler']!r}")
    if cfg["sampler_attr"] not in demos:
        raise ValueError(f"sampler_attr '{cfg['sampler_attr']}' not in {list(demos)}")
    loss = cfg["loss"]
    if loss["name"] == "cb":
        loss["beta"] = float(loss["beta"])
        if not 0.0 <= loss["beta"] < 1.0:
            raise ValueError(f"loss.beta must be in [0, 1), got {loss['beta']}")
    if cfg["method"] == "FairAdaBN":
        if loss["name"] != "ce":
            raise ValueError("FairAdaBN has its own CE + SPD loss: set loss.name: ce")
        f = cfg["fairadabn"]
        if f["attr"] not in demos:
            raise ValueError(f"fairadabn.attr '{f['attr']}' not in {list(demos)}")
        if f["spd"] not in SPD_MODES:
            raise ValueError(f"fairadabn.spd must be one of {SPD_MODES}, got {f['spd']!r}")
        if not isinstance(f["copy_bn"], bool):
            raise ValueError(f"fairadabn.copy_bn must be true or false, got {f['copy_bn']!r}")
        if cfg["sampler"] == "group" and cfg["sampler_attr"] != f["attr"]:
            raise ValueError(f"sampler: group balances '{cfg['sampler_attr']}', but FairAdaBN "
                             f"routes by '{f['attr']}'; set sampler_attr: {f['attr']}")
        f["lambda_spd"] = float(f["lambda_spd"])
    if cfg["method"] == "GIM":
        g = cfg["gim"]
        if g["attr"] not in demos:
            raise ValueError(f"gim.attr '{g['attr']}' not in {list(demos)}")
        g["ratio"] = float(g["ratio"])
        if not 1 <= int(g["ratio"] * GIM_CHANNELS) < GIM_CHANNELS:
            raise ValueError(f"gim.ratio {g['ratio']} masks {int(g['ratio'] * GIM_CHANNELS)} of "
                             f"{GIM_CHANNELS} channels (must be at least 1 and less than all)")
    if cfg["method"] == "SCP":
        p = cfg["scp"]
        if p["attr"] not in demos:
            raise ValueError(f"scp.attr '{p['attr']}' not in {list(demos)}")
        p["ratio"], p["temperature"] = float(p["ratio"]), float(p["temperature"])
        if not isinstance(p["rounds"], int) or p["rounds"] < 1:
            raise ValueError(f"scp.rounds must be an integer >= 1, got {p['rounds']!r}")
        k = int(p["ratio"] * GIM_CHANNELS)
        if not 1 <= k * p["rounds"] < GIM_CHANNELS:
            raise ValueError(f"scp.ratio {p['ratio']} prunes {k} channels per round, {k * p['rounds']} "
                             f"of {GIM_CHANNELS} in {p['rounds']} rounds (must be at least 1 and less than all)")
        if cfg["train"]["epochs"] % p["rounds"]:
            raise ValueError(f"train.epochs ({cfg['train']['epochs']}) must be a multiple of "
                             f"scp.rounds ({p['rounds']}): each round has the same number of epochs")
        if p["temperature"] <= 0:
            raise ValueError(f"scp.temperature must be > 0, got {p['temperature']}")
        if not isinstance(p["score_batch"], int) or p["score_batch"] < 2:
            raise ValueError(f"scp.score_batch must be an integer >= 2, got {p['score_batch']!r}")
    if cfg["method"] in STAGE1_SECTION:
        sec = STAGE1_SECTION[cfg["method"]]
        ckpt = cfg[sec]["stage1_ckpt"]
        if not (ckpt == "last" or str(ckpt).startswith("best_")):
            raise ValueError(f"{sec}.stage1_ckpt must be last or a best_* checkpoint, got {ckpt!r}")
        if cfg["model"]["pretrained"] is not False:
            raise ValueError(f"{cfg['method']} starts from the {sec}.stage1 checkpoint: "
                             "set model.pretrained: false")
    if cfg["method"] in ("ArcFace", "OTCFA", "ACT", "CellMargin"):
        a = cfg["arcface"]
        a["s"], a["m"], a["dropout"] = float(a["s"]), float(a["m"]), float(a["dropout"])
        if not 0.0 <= a["dropout"] < 1.0:
            raise ValueError(f"arcface.dropout must be in [0, 1), got {a['dropout']}")
    if cfg["method"] == "OTCFA":
        o = cfg["otcfa"]
        if not isinstance(o["attrs"], list) or not o["attrs"] or len(set(o["attrs"])) != len(o["attrs"]):
            raise ValueError(f"otcfa.attrs must be a non-empty list of different axes, got {o['attrs']!r}")
        for attr in o["attrs"]:
            if attr not in demos:
                raise ValueError(f"otcfa.attrs: '{attr}' not in {list(demos)}")
        o["lam"] = float(o["lam"])
        if o["lam"] < 0:
            raise ValueError(f"otcfa: need lam >= 0, got {o['lam']}")
        if "kappa" in o:
            o["kappa"] = float(o["kappa"])
            if o["kappa"] < 0:
                raise ValueError(f"otcfa: need kappa >= 0, got {o['kappa']}")
        if "eps" in o:
            o["eps"] = float(o["eps"])
            if o["eps"] <= 0:
                raise ValueError(f"otcfa: need eps > 0, got {o['eps']}")
        if "shift_kappa" in o:
            o["shift_kappa"] = float(o["shift_kappa"])
            if o["shift_kappa"] < 0:
                raise ValueError(f"otcfa: need shift_kappa >= 0, got {o['shift_kappa']}")
        if "min_cell" in o and (not isinstance(o["min_cell"], int) or isinstance(o["min_cell"], bool) or o["min_cell"] < 0):
            raise ValueError(f"otcfa.min_cell must be an integer >= 0, got {o['min_cell']!r}")
        if "null_map" in o and not isinstance(o["null_map"], bool):
            raise ValueError(f"otcfa.null_map must be true or false, got {o['null_map']!r}")
        low = 1 if o["cov"] in OTCFA_SHIFT_COV else 0   # shift options: first fit at the end of epoch warmup - 1
        if not isinstance(o["warmup"], int) or isinstance(o["warmup"], bool) or not low <= o["warmup"] < cfg["train"]["epochs"]:
            raise ValueError(f"otcfa.warmup must be an integer in [{low}, train.epochs) for cov {o['cov']}, "
                             f"got {o['warmup']!r}")
    if "stylemix" in cfg:
        _validate_stylemix(cfg, demos)
    for method, sec in (("ACT", "act"), ("CellMargin", "cellmargin")):
        if cfg["method"] != method:
            continue
        attrs = cfg[sec]["attrs"]
        if not isinstance(attrs, list) or not attrs or len(set(attrs)) != len(attrs):
            raise ValueError(f"{sec}.attrs must be a non-empty list of different axes, got {attrs!r}")
        for attr in attrs:
            if attr not in demos:
                raise ValueError(f"{sec}.attrs: '{attr}' not in {list(demos)}")
    if cfg["method"] == "ACT":
        if loss["name"] == "dwce":
            raise ValueError("ACT's robust loss needs fixed class weights per row: set loss.name: ce or cb")
        a = cfg["act"]
        a["lam"], a["rho"], a["eta"] = float(a["lam"]), float(a["rho"]), float(a["eta"])
        if a["lam"] < 0 or a["rho"] < 0 or a["eta"] < 0:
            raise ValueError(f"act: need lam >= 0, rho >= 0, eta >= 0, got {a['lam']}, {a['rho']}, {a['eta']}")
        if a["direction"] not in ACT_DIRECTIONS:
            raise ValueError(f"act.direction must be one of {ACT_DIRECTIONS}, got {a['direction']!r}")
        if a["weights"] not in ACT_WEIGHTS:
            raise ValueError(f"act.weights must be one of {ACT_WEIGHTS}, got {a['weights']!r}")
        if not isinstance(a["warmup"], int) or isinstance(a["warmup"], bool) or not 0 <= a["warmup"] < cfg["train"]["epochs"]:
            raise ValueError(f"act.warmup must be an integer in [0, train.epochs), got {a['warmup']!r}")
    if cfg["method"] == "CellMargin":
        c = cfg["cellmargin"]
        c["m_max"] = float(c["m_max"])
        if not 0 <= c["m_max"] < 1.5:
            raise ValueError(f"cellmargin.m_max must be in [0, 1.5) radians, got {c['m_max']}")
    if cfg["method"] == "DAL":
        a = cfg["dal"]
        for k in ("s", "m_min", "m_max", "dropout"):
            a[k] = float(a[k])
        if a["s"] <= 0:
            raise ValueError(f"dal.s must be > 0, got {a['s']}")
        if not 0.0 <= a["m_min"] <= a["m_max"] < 1.5:
            raise ValueError(f"dal: need 0 <= m_min <= m_max < 1.5 radians, got {a['m_min']}, {a['m_max']}")
        if not 0.0 <= a["dropout"] < 1.0:
            raise ValueError(f"dal.dropout must be in [0, 1), got {a['dropout']}")
    if cfg["method"] == "FairMoE":
        f = cfg["fairmoe"]
        if f["attr"] not in demos:
            raise ValueError(f"fairmoe.attr '{f['attr']}' not in {list(demos)}")
        f["mi_weight"] = float(f["mi_weight"])
        if f["mi_weight"] < 0:
            raise ValueError(f"fairmoe.mi_weight must be >= 0, got {f['mi_weight']}")
        if f["router_input"] not in FAIRMOE_ROUTER_INPUTS:
            raise ValueError(f"fairmoe.router_input must be one of {FAIRMOE_ROUTER_INPUTS}, got {f['router_input']!r}")
    # PyYAML reads "1e-4" (no dot) as a string; make the numbers numbers.
    opt, sch = cfg["train"]["optimizer"], cfg["train"]["scheduler"]
    opt["lr"], opt["weight_decay"] = float(opt["lr"]), float(opt["weight_decay"])
    if sch["name"] == "step":
        sch["gamma"] = float(sch["gamma"])
    return cfg


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        _set(cfg, key, value)
    return validate(cfg)


def _validate_stylemix(cfg, demos):
    sm, o = cfg["stylemix"], cfg["otcfa"]
    if cfg["data"]["dataset"] != "isic2019":
        raise ValueError("stylemix needs the lesion_id sources of ISIC 2019 (not in this dataset)")
    if o["cov"] not in OTCFA_SHIFT_COV:
        raise ValueError(f"stylemix needs an otcfa.cov with an end-of-epoch pass {OTCFA_SHIFT_COV}, got {o['cov']!r}")
    if len(o["attrs"]) != 1:
        raise ValueError(f"stylemix needs one axis in otcfa.attrs (two groups), got {o['attrs']}")
    if cfg["model"]["arch"] != "resnet18":
        raise ValueError(f"stylemix needs model.arch resnet18, got {cfg['model']['arch']!r}")
    L = sm["layers"]
    if not isinstance(L, list) or not L or len(set(L)) != len(L) or any(x not in STYLEMIX_LAYERS for x in L):
        raise ValueError(f"stylemix.layers must be a non-empty list of different names in {STYLEMIX_LAYERS}, got {L!r}")
    sm["p"], sm["alpha"] = float(sm["p"]), float(sm["alpha"])
    if not 0.0 <= sm["p"] <= 1.0:
        raise ValueError(f"stylemix.p must be in [0, 1], got {sm['p']}")
    if sm["alpha"] <= 0:
        raise ValueError(f"stylemix.alpha must be > 0, got {sm['alpha']}")
    if sm["partner"] not in STYLEMIX_PARTNERS:
        raise ValueError(f"stylemix.partner must be one of {STYLEMIX_PARTNERS}, got {sm['partner']!r}")


def out_dir(cfg):
    """<output_root>/<dataset>/<split>/<name>/; GIM and SCP add stage1_<stage1_ckpt>/, so
    runs from different stage 1 checkpoints do not overwrite each other. OT-CFA adds otcfa_tag(cfg)/
    (a --set sweep of the otcfa settings, or the null control, gets its own folder); ACT adds act_tag(cfg)/,
    CellMargin <attrs>_mmax<m_max>/."""
    d = cfg["data"]
    path = os.path.join(cfg["output_root"], d["dataset"], d["split"], cfg["name"])
    if cfg["method"] in STAGE1_SECTION:
        path = os.path.join(path, f"stage1_{cfg[STAGE1_SECTION[cfg['method']]]['stage1_ckpt']}")
    if cfg["method"] == "OTCFA":
        path = os.path.join(path, otcfa_tag(cfg))
    if cfg["method"] == "ACT":
        path = os.path.join(path, act_tag(cfg))
    if cfg["method"] == "CellMargin":
        c = cfg["cellmargin"]
        path = os.path.join(path, f"{'+'.join(c['attrs'])}_mmax{c['m_max']:g}")
    return path


def act_tag(cfg):
    """All act settings in one folder name, e.g. age_adv_dro_rho0.25_lam1_eta0.5_w5."""
    a = cfg["act"]
    return (f"{'+'.join(a['attrs'])}_{a['direction']}_{a['weights']}_rho{a['rho']:g}_lam{a['lam']:g}"
            f"_eta{a['eta']:g}_w{a['warmup']}")


def otcfa_tag(cfg):
    """All otcfa settings in one folder name, e.g. sex+age_diag_lam1_k10_eps0.01_min10_w5 (+ _null);
    shared / pooled options: e.g. age_pooled_full_lam1_sk300_eps0.01_w5, age_shared_lam1_w5."""
    o = cfg["otcfa"]
    if o["cov"] in OTCFA_SHIFT_COV:
        return (f"{'+'.join(o['attrs'])}_{o['cov']}_lam{o['lam']:g}"
                + (f"_sk{o['shift_kappa']:g}" if "shift_kappa" in o else "")
                + (f"_eps{o['eps']:g}" if "eps" in o else "") + f"_w{o['warmup']}" + stylemix_tag(cfg))
    return (f"{'+'.join(o['attrs'])}_{o['cov']}_lam{o['lam']:g}_k{o['kappa']:g}_eps{o['eps']:g}"
            f"_min{o['min_cell']}_w{o['warmup']}" + ("_null" if o["null_map"] else ""))


def stylemix_tag(cfg):
    """'' without stylemix, else e.g. _sm-layer2_cross_p0.5_a0.1."""
    sm = cfg.get("stylemix")
    if not sm:
        return ""
    return f"_sm-{'+'.join(sm['layers'])}_{sm['partner']}_p{sm['p']:g}_a{sm['alpha']:g}"


def demos(cfg):
    """Selected axes -> CSV column, e.g. {"sex": "sex_binary", "age": "age_binary"}."""
    all_demos = demos_for_dataset(cfg["data"]["dataset"])
    return {axis: all_demos[axis] for axis in cfg["select"]}


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/isic2019/baseline_paper.yaml "
                                                     "or configs/fitzpatrick17k_c/9cls/baseline.yaml")
    p.add_argument("--seed", type=int, help="overrides seed")
    p.add_argument("--device", help="overrides device, e.g. cuda:0")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any key, e.g. --set train.epochs=1 model.arch=vgg11_bn")
    return p


def from_args(args):
    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.device is not None:
        overrides.append(f"device={args.device}")
    return load_config(args.config, overrides)
