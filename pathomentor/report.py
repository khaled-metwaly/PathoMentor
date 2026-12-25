"""Pooled / per-patient summaries (NumPy only, shared by the TensorFlow and PyTorch paths)."""
import csv

import numpy as np

from . import NUM_CLASSES
from .metrics import clinical_metrics


def summarise(pooled, per_patient):
    m = clinical_metrics(pooled)
    acc = float(np.trace(pooled) / (pooled.sum() + 1e-6))
    iou_all = [float(pooled[c, c] / (pooled[c, :].sum() + pooled[:, c].sum() - pooled[c, c] + 1e-6)) for c in range(NUM_CLASSES)]
    test = dict(accuracy=acc, macro=m["macro"], weighted=m["weighted"], micro=m["micro"], clinical_miou=m["macro"],
                per_class_iou=m["iou"], gt_clin=m["gt"], present=m["present"], iou_all5=iou_all,
                confusion_matrix=pooled.tolist(), n_test_patients=len(per_patient))
    pp = {p: clinical_metrics(cm) for p, cm in sorted(per_patient.items())}
    return test, pp


def write_per_patient_csv(path, pp, arm, fov, seed):
    def gv(v):
        return ("%.6f" % v) if (isinstance(v, float) and np.isfinite(v)) else ""

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patient", "arm", "fov", "seed", "macro", "weighted", "micro",
                    "iou_tumor", "iou_stroma", "iou_inflam", "iou_necro",
                    "gt_tumor", "gt_stroma", "gt_inflam", "gt_necro", "present"])
        for p, d in pp.items():
            w.writerow([p, arm, fov, seed, gv(d["macro"]), gv(d["weighted"]), gv(d["micro"]),
                        gv(d["iou"]["tumor"]), gv(d["iou"]["stroma"]), gv(d["iou"]["inflam"]), gv(d["iou"]["necro"]),
                        d["gt"]["tumor"], d["gt"]["stroma"], d["gt"]["inflam"], d["gt"]["necro"], "|".join(d["present"])])


def print_summary(label, test):
    print("=== %s (pooled test) ===" % label)
    print("  Acc %.2f | MACRO %.2f | FWIoU %.2f | MICRO %.2f | patients %d" % (
        test["accuracy"] * 100, test["macro"] * 100, test["weighted"] * 100, test["micro"] * 100, test["n_test_patients"]))
    print("  per-class IoU: " + "  ".join("%s=%.1f" % (k, v * 100) for k, v in test["per_class_iou"].items()))
