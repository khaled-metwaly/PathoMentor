import argparse
import json
import os
from collections import defaultdict

from .determinism import set_deterministic_env

set_deterministic_env()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from . import NUM_CLASSES  # noqa: E402
from .callbacks import predict_logits  # noqa: E402
from .config import PATIENT_REGEX  # noqa: E402
from .data import build_eval, patient_of  # noqa: E402
from .metrics import boundary_collar, clinical_metrics, confusion  # noqa: E402
from .report import print_summary, summarise, write_per_patient_csv  # noqa: E402,F401


def evaluate_split(model, split_dir, image_size, batch_size=4, patient_regex=PATIENT_REGEX, boundary_ks=(), prep=None):
    # One pass over the split -> pooled confusion, per-patient confusions, optional boundary-tolerant confusions.
    builder = prep.build_eval if prep else build_eval
    ds, paths = builder(split_dir, image_size, batch_size, with_paths=True)
    pooled = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    per_patient = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64))
    bnd = {int(k): np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64) for k in boundary_ks}
    i = 0
    for imgs, masks in ds:
        pr = tf.argmax(predict_logits(model, imgs), -1).numpy()
        gt = tf.cast(tf.squeeze(masks, -1), tf.int32).numpy()
        for j in range(pr.shape[0]):
            cm = confusion(gt[j], pr[j])
            pooled += cm
            per_patient[patient_of(paths[i], patient_regex)] += cm
            for k in bnd:
                bnd[k] += confusion(gt[j], pr[j], valid=~boundary_collar(gt[j], k))
            i += 1
    return pooled, dict(per_patient), bnd


def add_model_args(p):
    p.add_argument("--model", default=None, help="student (read from the run's config.json next to the weights)")


def load_model(a):
    """Rebuild the student for a weights file, using config.json from the run folder when present."""
    from .models import build_model

    cfg_path = os.path.join(os.path.dirname(os.path.abspath(a.weights)), "config.json")
    cfg = json.load(open(cfg_path)) if os.path.isfile(cfg_path) else {}
    name = a.model or cfg.get("model", "deeplabv3plus")
    model = build_model(name, a.fov, init="none")
    model.load_weights(a.weights)
    prep = None
    if cfg.get("recipe") == "bcss":
        from .bcss_recipe import BCSSRecipe

        prep = BCSSRecipe.from_run(os.path.dirname(os.path.abspath(a.weights)))
    return model, prep


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate saved PathoMentor / baseline weights on a test split.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--weights", required=True, help="*.weights.h5 written by pathomentor.train")
    p.add_argument("--fov", type=int, required=True, help="tile size the weights were trained at (448 / 256)")
    add_model_args(p)
    p.add_argument("--test-dir", required=True, help="<dir>/image + <dir>/mask")
    p.add_argument("--out-dir", default="eval")
    p.add_argument("--label", default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--patient-regex", default=PATIENT_REGEX)
    p.add_argument("--boundary-k", type=int, nargs="*", default=[],
                   help="also report boundary-tolerant IoU ignoring a k-px collar around GT borders, e.g. 0 4 8 16")
    a = p.parse_args(argv)

    model, prep = load_model(a)
    label = a.label or os.path.basename(a.weights).replace(".weights.h5", "")
    pooled, per_patient, bnd = evaluate_split(model, a.test_dir, a.fov, a.batch_size, a.patient_regex, a.boundary_k, prep=prep)
    test, pp = summarise(pooled, per_patient)
    print_summary(label, test)
    os.makedirs(a.out_dir, exist_ok=True)
    out = dict(label=label, weights=a.weights, fov=a.fov, test=test)
    if bnd:
        out["boundary"] = {}
        for k, cm in sorted(bnd.items()):
            m = clinical_metrics(cm)
            out["boundary"]["k%d" % k] = dict(macro=m["macro"], weighted=m["weighted"], micro=m["micro"],
                                              per_class_iou=m["iou"], kept_fraction=float(cm.sum() / max(pooled.sum(), 1)))
            print("  boundary k=%2dpx: macro %.2f | FWIoU %.2f | kept %.1f%% of clinical px" % (
                k, m["macro"] * 100, m["weighted"] * 100, 100 * cm.sum() / max(pooled.sum(), 1)))
    json.dump(out, open(os.path.join(a.out_dir, label + "_eval.json"), "w"), indent=2)
    write_per_patient_csv(os.path.join(a.out_dir, label + "_per_patient.csv"), pp, "", a.fov, "")
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
