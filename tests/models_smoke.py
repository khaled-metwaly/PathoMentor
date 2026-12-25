# Every student and recipe end to end on tiny synthetic data (CPU, random initialisation, a few minutes):
#   each --model (baseline and mentor), the FCN-8s BCSS recipe, the alignment step, evaluate and predict.
# It checks that the code paths run; it says nothing about accuracy.
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_test import dummy_teacher, sh, synth_rois  # noqa: E402

STUDENTS = [("deeplabv3plus", None), ("fcn8s", None), ("segnext_s", None), ("convnext_t", None), ("vit_s16", "none")]
FOV = "64"


def main():
    tmp = tempfile.mkdtemp(prefix="pathomentor_models_")
    try:
        synth_rois(os.path.join(tmp, "rois"), n_per_inst=1, size=(128, 192))
        data, runs = os.path.join(tmp, "tiles"), os.path.join(tmp, "runs")
        sh("teacher/make_patches.py", "--src", os.path.join(tmp, "rois"), "--out", data, "--patch-size", FOV,
           "--val-inst", "B6", "--min-valid-frac", "0.0", "--min-tissue-frac", "0.0")
        dummy_teacher(os.path.join(data, "train"), os.path.join(tmp, "teacher"))
        cache = os.path.join(tmp, "teacher", "uni2h_native_softmaps_32x32x5.npy")
        common = ["--fov", FOV, "--data-root", data, "--out-dir", runs, "--epochs", "1", "--phys-batch", "2",
                  "--eff-batch", "4", "--max-train-tiles", "8", "--seed", "0"]
        for model, init in STUDENTS:
            extra = ["--init", init or "none"]
            for arm in ("baseline", "mentor"):
                sh("-m", "pathomentor.train", "--model", model, "--arm", arm, *common, *extra,
                   *(["--teacher-cache", cache] if arm == "mentor" else []))
        sh("-m", "pathomentor.train", "--model", "fcn8s", "--recipe", "bcss", "--init", "none", *common)

        # alignment: fake PCA-256 targets in the format of `align targets`
        targets = os.path.join(tmp, "targets")
        os.makedirs(targets)
        for split in ("train", "val"):
            names = sorted(os.listdir(os.path.join(data, split, "image")))
            np.save(os.path.join(targets, f"targets_{split}.npy"),
                    np.random.RandomState(0).randn(len(names), 32, 32, 256).astype(np.float16))
            json.dump(names, open(os.path.join(targets, f"index_{split}.json"), "w"))
        sh("-m", "pathomentor.align", "train", "--data-root", data, "--targets", targets, "--fov", FOV, "--init", "none",
           "--epochs", "1", "--batch", "4", "--phys-batch", "2", "--max-train-tiles", "8", "--out-dir", os.path.join(tmp, "aligned"))
        sh("-m", "pathomentor.train", "--model", "vit_s16", "--init", "aligned", "--run-name", "aligned_start", *common,
           "--init-weights", os.path.join(tmp, "aligned", f"own_aligned_vits16_{FOV}.weights.h5"))

        sh("-m", "pathomentor.compare", "--runs", runs, "--out-dir", os.path.join(tmp, "compare"), "--no-figures")
        for tag in ("vit_s16-none_mentor_fov64_seed0", "fcn8s-bcss_baseline_fov64_seed0"):
            w = os.path.join(runs, tag, tag + ".weights.h5")
            sh("-m", "pathomentor.evaluate", "--weights", w, "--fov", FOV, "--test-dir", os.path.join(data, "test"),
               "--out-dir", os.path.join(tmp, "eval"))
            sh("-m", "pathomentor.predict", "--weights", w, "--fov", FOV, "--images", os.path.join(data, "test", "image"),
               "--out-dir", os.path.join(tmp, "pred_" + tag))
        print("\nMODELS SMOKE TEST PASSED")
    finally:
        if os.environ.get("KEEP_SMOKE") != "1":
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("kept", tmp)


if __name__ == "__main__":
    main()
