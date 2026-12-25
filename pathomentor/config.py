import argparse
import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Optional

from .models import MODELS, default_init

BASE_RECIPE = dict(epochs=25, lr=1e-4, patience=8, rlr_patience=4)
BCSS_RECIPE = dict(epochs=99, lr=1e-5, patience=5, rlr_patience=10 ** 6)   # constant learning rate

DEFAULT_CLASS_WEIGHTS = [0.0, 0.636, 0.674, 1.229, 1.461]
PATIENT_REGEX = r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})"


@dataclass
class TrainConfig:
    # what to run
    model: str = "deeplabv3plus"          # deeplabv3plus | fcn8s | segnext_s | convnext_t | vit_s16
    init: Optional[str] = None            # encoder initialisation; default depends on the model
    init_weights: Optional[str] = None    # weights file (required for --init aligned)
    recipe: str = "pathomentor"           # pathomentor | bcss (FCN-8s baseline of Amgad et al.)
    arm: str = "baseline"                 # baseline | mentor
    fov: int = 448                        # tile side in px at 0.5 MPP (448 or 256 in the paper)
    seed: int = 0

    # data
    train_dir: Optional[str] = None       # <dir>/image/*.png + <dir>/mask/*.png
    val_dir: Optional[str] = None
    test_dir: Optional[str] = None
    class_weights: Optional[str] = None   # class_weights.json; auto-detected next to train_dir if omitted
    teacher_cache: Optional[str] = None   # uni2h_native_softmaps_32x32x5.npy (mentor arm only)
    teacher_index: Optional[str] = None   # uni2h_native_index.json (defaults to the cache's folder)
    patient_regex: str = PATIENT_REGEX
    out_dir: str = "runs"
    run_name: Optional[str] = None

    # optimisation (paper values; None = the model's recipe default)
    eff_batch: int = 32
    phys_batch: int = 4
    epochs: Optional[int] = None          # 25 (FCN-8s: 99)
    lr: Optional[float] = None            # 1e-4 (FCN-8s: 1e-5)
    patience: Optional[int] = None        # 8 (FCN-8s: 5)
    rlr_patience: Optional[int] = None    # 4 (FCN-8s: 2)
    rlr_factor: float = 0.7
    min_lr: float = 1e-7
    monitor: str = "val_fwiou"
    ce_weight: float = 0.6
    dice_weight: float = 0.4
    augment: bool = True

    # exponential moving average of the weights, reported beside the raw best checkpoint
    ema: Optional[bool] = None            # default: on for every model except deeplabv3plus
    ema_decay: float = 0.999
    ema_last: int = 8                     # candidate epochs: the last N and the raw-best epoch

    # distillation (mentor arm)
    teach_grid: int = 32
    alpha_peak: float = 0.5
    align_warmup: int = 0
    align_ramp: int = 2
    kd_temp: float = 1.0

    # run hygiene
    max_hours: float = 11.0
    deterministic: bool = True
    max_train_tiles: Optional[int] = None   # debugging / smoke tests only

    @property
    def accum_steps(self):
        return max(1, self.eff_batch // self.phys_batch)

    @property
    def tag(self):
        return self.run_name or f"{self.student}_{self.arm}_fov{self.fov}_seed{self.seed}"

    @property
    def student(self):
        """Model + initialisation / recipe, the unit that statistics are grouped by."""
        name = self.model
        if self.model == "vit_s16":
            name += "-" + (self.init or default_init(self.model))
        if self.recipe != "pathomentor":
            name += "-" + self.recipe
        return name

    def fill_defaults(self):
        if self.model not in MODELS:
            raise ValueError(f"--model must be one of {', '.join(MODELS)}")
        self.init = self.init or default_init(self.model)
        if self.init not in MODELS[self.model][1]:
            raise ValueError(f"--init {self.init} is not available for {self.model} "
                             f"(choose from {', '.join(MODELS[self.model][1])})")
        d = dict(BASE_RECIPE)
        d.update(MODELS[self.model][2])
        if self.recipe == "bcss":
            if self.model != "fcn8s" or self.arm != "baseline":
                raise ValueError("--recipe bcss is the published FCN-8s baseline: use --model fcn8s --arm baseline")
            d.update(BCSS_RECIPE)
        elif self.recipe != "pathomentor":
            raise ValueError("--recipe must be 'pathomentor' or 'bcss'")
        for k, v in d.items():
            if getattr(self, k) is None:
                setattr(self, k, v)
        if self.recipe == "bcss":       # fixed by the recipe: batch 12, gradient from its first 4 tiles
            self.eff_batch = self.phys_batch = 4
        if self.ema is None:
            self.ema = self.model != "deeplabv3plus"
        return self

    def resolve(self):
        self.fill_defaults()
        if self.init == "aligned" and not (self.init_weights and os.path.isfile(self.init_weights)):
            raise FileNotFoundError("--init aligned needs --init-weights (the file written by pathomentor.align)")
        if self.arm not in ("baseline", "mentor"):
            raise ValueError("--arm must be 'baseline' or 'mentor'")
        if self.fov % self.teach_grid != 0 or self.fov % 32 != 0:
            raise ValueError(f"--fov must be a multiple of 32 and of teach_grid ({self.teach_grid}); got {self.fov}")
        for k in ("train_dir", "val_dir", "test_dir"):
            v = getattr(self, k)
            if v is None:
                raise ValueError(f"--{k.replace('_', '-')} is required")
            for sub in ("image", "mask"):
                if not os.path.isdir(os.path.join(v, sub)):
                    raise FileNotFoundError(f"{k}: expected sub-folder '{sub}/' in {v}")
        if self.arm == "mentor":
            if not self.teacher_cache or not os.path.isfile(self.teacher_cache):
                raise FileNotFoundError("--teacher-cache (uni2h_native_softmaps_32x32x5.npy) is required for --arm mentor")
            if not self.teacher_index:
                self.teacher_index = os.path.join(os.path.dirname(self.teacher_cache), "uni2h_native_index.json")
            if not os.path.isfile(self.teacher_index):
                raise FileNotFoundError(f"teacher index not found: {self.teacher_index}")
        if self.class_weights is None:
            for cand in (os.path.join(os.path.dirname(os.path.abspath(self.train_dir)), "class_weights.json"),
                         os.path.join(self.train_dir, "class_weights.json")):
                if os.path.isfile(cand):
                    self.class_weights = cand
                    break
        return self

    def load_class_weights(self):
        import numpy as np

        w = DEFAULT_CLASS_WEIGHTS
        if self.class_weights and os.path.isfile(self.class_weights):
            j = json.load(open(self.class_weights))
            w = j["weights"] if isinstance(j, dict) and "weights" in j else j
        w = np.array(w, np.float32)
        w[0] = 0.0
        return w

    def to_dict(self):
        return dataclasses.asdict(self)


def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y", "on")


def load_yaml(path):
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def build_parser(description="Train one PathoMentor run (one arm x one FOV x one seed)."):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = TrainConfig()
    p.add_argument("--config", help="YAML file with any of the options below (CLI overrides YAML)")
    g = p.add_argument_group("student")
    g.add_argument("--model", choices=list(MODELS), default=None, help=f"default {d.model}")
    g.add_argument("--init", default=None, help="imagenet | imagenet21k | distillpath | aligned | none "
                                                "(default: imagenet; vit_s16: imagenet21k)")
    g.add_argument("--init-weights", default=None, help="weights file (aligned ViT-S encoder)")
    g.add_argument("--recipe", choices=["pathomentor", "bcss"], default=None, help=f"default {d.recipe}")
    g = p.add_argument_group("run")
    g.add_argument("--arm", choices=["baseline", "mentor"], default=None, help=f"default {d.arm}")
    g.add_argument("--fov", type=int, default=None, help=f"tile size in px at 0.5 MPP (paper: 448 or 256); default {d.fov}")
    g.add_argument("--seed", type=int, default=None, help=f"default {d.seed}")
    g.add_argument("--run-name", default=None, help="output tag (default <model>_<arm>_fov<fov>_seed<seed>)")
    g.add_argument("--out-dir", default=None, help=f"default {d.out_dir}")
    g = p.add_argument_group("data")
    g.add_argument("--data-root", default=None, help="folder with train/ val/ test/ (sets the three dirs below)")
    g.add_argument("--train-dir", default=None)
    g.add_argument("--val-dir", default=None)
    g.add_argument("--test-dir", default=None)
    g.add_argument("--class-weights", default=None, help="class_weights.json (auto-detected next to train dir)")
    g.add_argument("--teacher-cache", default=None, help="uni2h_native_softmaps_32x32x5.npy (mentor arm)")
    g.add_argument("--teacher-index", default=None, help="uni2h_native_index.json (default: next to the cache)")
    g.add_argument("--patient-regex", default=None, help="regex extracting the patient id from tile names")
    g.add_argument("--max-train-tiles", type=int, default=None, help="subsample train tiles (debug only)")
    g = p.add_argument_group("optimisation")
    for name, typ in [("eff_batch", int), ("phys_batch", int), ("epochs", int), ("lr", float), ("patience", int),
                      ("rlr_patience", int), ("rlr_factor", float), ("min_lr", float), ("ce_weight", float),
                      ("dice_weight", float)]:
        g.add_argument("--" + name.replace("_", "-"), type=typ, default=None,
                       help=f"default {getattr(d, name) if getattr(d, name) is not None else 'per model'}")
    g.add_argument("--ema", type=_str2bool, default=None, help="default: on except for deeplabv3plus")
    g.add_argument("--ema-decay", type=float, default=None, help=f"default {d.ema_decay}")
    g.add_argument("--monitor", default=None, choices=["val_fwiou", "val_clinical_miou"], help=f"default {d.monitor}")
    g.add_argument("--augment", type=_str2bool, default=None, help=f"default {d.augment}")
    g = p.add_argument_group("distillation (mentor arm)")
    for name, typ in [("teach_grid", int), ("alpha_peak", float), ("align_warmup", int), ("align_ramp", int), ("kd_temp", float)]:
        g.add_argument("--" + name.replace("_", "-"), type=typ, default=None, help=f"default {getattr(d, name)}")
    g = p.add_argument_group("hygiene")
    g.add_argument("--max-hours", type=float, default=None, help=f"time guard; default {d.max_hours}")
    g.add_argument("--deterministic", type=_str2bool, default=None, help=f"default {d.deterministic}")
    return p


def config_from_args(args):
    values = {}
    if getattr(args, "config", None):
        values.update({k.replace("-", "_"): v for k, v in load_yaml(args.config).items()})
    for k, v in vars(args).items():
        if k in ("config", "data_root") or v is None:
            continue
        values[k] = v
    root = values.pop("data_root", None)
    if getattr(args, "data_root", None):
        root = args.data_root
    if root:
        for s in ("train", "val", "test"):
            values.setdefault(f"{s}_dir", os.path.join(root, s))
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return TrainConfig(**values)
