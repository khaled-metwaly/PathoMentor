# PathoMentor

**Distilling a pathology foundation model into compact breast cancer segmentation students**

Khaled Metwaly, Eman M. Abd El-Aziz, Aliaa A. A. Youssif.
Arab Academy for Science, Technology & Maritime Transport. *Manuscript in preparation.*

PathoMentor uses a frozen pathology foundation model (UNI2-h) to teach a much smaller segmentation network.
The foundation model runs **once, offline, on training tiles only**. During training the student is asked to match
its dense soft class-maps; after training only the student is deployed.

![PathoMentor framework: teacher features, encoder alignment, student segmentation](docs/figures/framework.png)

## Highlights

BCSS tissue segmentation (tumour, stroma, inflammatory infiltrate, necrosis) on the site-disjoint test set of
44 patients, five seeds per model, at 448 and 256 px (0.5 µm/px).

- PathoMentor raised the score of **every distilled student** (FCN-8s, DeepLabV3+, SegNeXt-S, ConvNeXt-T and three
  ViT-S/16 starts) at both tile sizes, by 0.83 to 2.01 points of per-patient FWIoU.
- The best student, ViT-S/16 from DistillPath with PathoMentor (28.26 M parameters), reaches **77.16** at 448 px.
- At 448 px the raw ViT-S students are close to a LoRA-tuned UNI2-h used at inference (688 M parameters):
  76.84 (DistillPath start) and 76.68 (aligned start) against 76.85. At 256 px UNI2-h stays 0.6 to 1.3 points ahead.
- Our aligned start (ImageNet-21k ViT-S aligned to UNI2-h on BCSS training tiles) is within 1 point of
  DistillPath at 448 px (non-inferiority at that margin; not shown at 256 px).

## Results

Per-patient FWIoU (%). **Bold** marks the best student in each column.

| Student | Start | 448 baseline | 448 + PathoMentor | 256 baseline | 256 + PathoMentor |
|---|---|---|---|---|---|
| FCN-8s, BCSS authors' recipe ¹ | ImageNet | 72.81 | n.a. | 72.81 | n.a. |
| FCN-8s, our recipe | ImageNet | 72.08 | 73.85 | 72.25 | 73.90 |
| DeepLabV3+ (ResNet-50) | ImageNet | 73.14 | 74.52 | 72.21 | 74.23 |
| SegNeXt-S | ImageNet | 73.88 | 75.10 | 73.28 | 75.18 |
| ConvNeXt-T | ImageNet | 73.70 | 75.36 | 73.39 | 75.01 |
| ViT-S/16 | DistillPath | 76.34 | **77.16** | 74.82 | **76.20** |
| ViT-S/16 | Aligned (ours) | 75.81 | 76.74 | 74.38 | 75.54 |
| ViT-S/16 | ImageNet-21k | 75.28 | 76.34 | 74.09 | 75.84 |

| Reference (foundation model runs at inference) | 448 | 256 |
|---|---|---|
| UNI2-h + LoRA | 76.85 | 76.41 |
| UNI2-h frozen | 75.43 | 75.12 |

> **Read before comparing rows.** CNN students and UNI2-h references use **raw** best-checkpoint weights.
> ViT-S rows use the **exponential moving average (EMA)** of the weights. The UNI2-h training produced no EMA
> model, so compare it with the raw ViT-S numbers
> ([`vit_raw_vs_ema_fwiou.csv`](docs/results/vit_raw_vs_ema_fwiou.csv)).
>
> ¹ A single run of the published configuration; all other rows are five-seed means.

![Per-patient FWIoU of all models at 448 px](docs/figures/ladder.png)

### Distillation gain

![Gain from PathoMentor for ViT-S starts and CNN students](docs/figures/kd_gain.png)

For DeepLabV3+ the gain is +1.38 points at 448 px (95% CI 0.71 to 2.00, resampling patients and seeds) and +2.01
at 256 px (1.28 to 2.88). The error bars in the figure resample patients only and are narrower. No start or tile
size gains detectably more than another under our decision rule (|Δ| ≥ 0.7 point and p < .01).

### Starting weights of the ViT-S/16 student

![Alignment curves and linear probe of frozen encoder features](docs/figures/alignment.png)

With PathoMentor, DistillPath is better than ImageNet-21k at 448 px (+0.82, p = 2.1×10⁻⁴). The other
contrasts between starts are ties under the rule above, including aligned against ImageNet-21k.
Full table: [`vit_contrasts.csv`](docs/results/vit_contrasts.csv).

### Where the errors are

![Main class confusions at both tile sizes](docs/figures/errors.png)

The same confusions dominate every model. PathoMentor reduces several of them for DeepLabV3+ (tumour to stroma
by 11% and 15%, necrosis to stroma by 31% and 33% at 448 and 256 px). Inflammatory infiltrate absorbed into
stroma remains the largest error.

![Qualitative examples](docs/figures/qualitative.png)

Rows 1 and 3 were chosen as the tiles where the aligned start gains most over ImageNet-21k; rows 2 and 4 are
median tiles.

### Tile size

![256 against 448 px for CNN and ViT-S students](docs/figures/fov.png)

For DeepLabV3+, the baseline loses 0.93 points at 256 px; with PathoMentor the 256-px model is within 1 point of
the 448-px one. ViT-S students remain better at 448 px.

### Cost at 448 px

| Model | Parameters (M) | GFLOPs | Latency (ms/tile) |
|---|---|---|---|
| DeepLabV3+ | 11.85 | 62.4 | 40.5 |
| SegNeXt-S | 18.26 | 48.5 | 40.3 |
| ViT-S/16 | 28.26 | 81.3 | 47.8 |
| ConvNeXt-T | 33.38 | 63.4 | 46.2 |
| FCN-8s | 134.29 | 169.8 | 138.8 |
| UNI2-h at inference | 681.4 | 1483.8 | 463.9 |

All tables as CSV: [`docs/results/`](docs/results).

## How it works

1. **Teacher features (once, offline, training tiles).** UNI2-h sees each tile as a 2×2 grid of 224-px windows
   (256-px tiles are up-sampled to 448 first). A small probe turns the 32×32 tokens into a 32×32×5 soft class-map.
2. **Encoder alignment (optional, ViT-S only).** An ImageNet-21k ViT-S/16 is trained to reproduce the PCA-256
   UNI2-h tokens of the training tiles.
3. **Student training.** `L = L_seg + α · L_KD`, with `L_seg = 0.6 · weighted CE + 0.4 · Dice` (label 0 ignored)
   and α rising from 0 to 0.5 over two epochs. The checkpoint is selected on validation FWIoU.
4. **Deployment.** Only the student is loaded.

## What is in this repository

| Available | Not yet released |
|---|---|
| Code (MIT) for all students, teacher cache, alignment, UNI2-h references, statistics | Trained weights (planned, under a non-commercial licence) |
| Site-disjoint split: [`splits/bcss_site_disjoint.csv`](splits/bcss_site_disjoint.csv) | Cached teacher maps (sharing terms to be confirmed with the UNI2-h authors) |
| Per-epoch training histories: [`docs/histories/`](docs/histories) | |
| Result tables: [`docs/results/`](docs/results) | |

### How the numbers were produced

The numbers above come from the **original experiment notebooks** of the paper (Kaggle GPUs). This package is a
cleaned, parameterised re-implementation of them. It has **not** been used to retrain the reported models, and it
is not bit-identical (for example it accumulates gradients as 8 × 4 tiles), so expect small differences.

What was checked: parameter counts of the students match the paper; the ConvNeXt-T, SegNeXt-S, ViT-S and FCN-8s
builders give the same outputs as the notebook builders; every student trains, evaluates and predicts on synthetic
data. **Not yet run from this package:** downloading the real pretrained weights, the alignment `targets` step,
`references/uni2h_reference.py`, and building a teacher cache with real UNI2-h weights.

## Installation

Python ≥ 3.9, TensorFlow ≥ 2.16 (Keras 3); a GPU is strongly recommended.

```bash
git clone https://github.com/khaled-metwaly/PathoMentor.git
cd PathoMentor
pip install -e .                          # training, evaluation, statistics
pip install -r requirements-ports.txt     # PyTorch, timm etc.: pretrained ViT-S / SegNeXt-S and UNI2-h scripts
pip install opencv-python-headless        # only for the FCN-8s BCSS recipe
```

[`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h) is gated: request access on Hugging Face and pass
your token with `--hf-token` or the `HF_TOKEN` environment variable. Do not save it in code or notebooks.

## Data

1. Get [BCSS](https://github.com/PathologyDataScience/BCSS) with ROIs at 0.5 µm/px, arranged as
   `bcss_05mpp/images/*.png` and `bcss_05mpp/masks/*.png` (same names, BCSS label codes).
2. Tile it:

```bash
python teacher/make_patches.py --src bcss_05mpp --out data/bcss_448 --patch-size 448
python teacher/make_patches.py --src bcss_05mpp --out data/bcss_256 --patch-size 256
```

Test institutions are OL, LL, E2, EW, GM and S3 (44 patients); validation is A2 (18 patients).
Labels 1 to 4 are kept and everything else becomes 0 (ignored).

## Teacher cache

Needed for `--arm mentor`, one per tile size.

```bash
python teacher/build_teacher_cache.py --train-dir data/bcss_448/train --out-dir teacher/cache_448
```

## Training

One command is one run. The model is a parameter:

| `--model` | `--init` | Notes |
|---|---|---|
| `deeplabv3plus` (default) | `imagenet` | ResNet-50 |
| `fcn8s` | `imagenet` | VGG-16; `--recipe bcss --arm baseline` gives the published BCSS recipe |
| `segnext_s` | `imagenet` | MSCAN-S |
| `convnext_t` | `imagenet` | |
| `vit_s16` | `imagenet21k` (default), `distillpath`, `aligned` | `aligned` needs `--init-weights` |

`--init none` gives a random start (tests only).

```bash
python -m pathomentor.train --model vit_s16 --init distillpath --arm mentor --fov 448 --seed 0 \
    --data-root data/bcss_448 --teacher-cache teacher/cache_448/uni2h_native_softmaps_32x32x5.npy --out-dir runs

# presets for each row of the results table; command-line flags override them
python -m pathomentor.train --config configs/students/convnext_t.yaml --arm baseline --fov 256 --seed 1 --data-root data/bcss_256
```

All five seeds, both arms (then the statistics):

```bash
STUDENT=segnext_s scripts/run_all_seeds.sh 448 data/bcss_448 teacher/cache_448/uni2h_native_softmaps_32x32x5.npy
```

### Aligned ViT-S start

```bash
python -m pathomentor.align targets --data-root data/bcss_448 --out-dir teacher/align_448
python -m pathomentor.align train   --data-root data/bcss_448 --targets teacher/align_448 --fov 448
python -m pathomentor.train --config configs/students/vit_s16_aligned.yaml --arm mentor --fov 448 --seed 0 \
    --init-weights teacher/aligned/own_aligned_vits16_448.weights.h5 --data-root data/bcss_448 \
    --teacher-cache teacher/cache_448/uni2h_native_softmaps_32x32x5.npy
```

### UNI2-h references

```bash
python references/uni2h_reference.py --mode lora --data-root data/bcss_448 --fov 448 --seed 0
```

A single-GPU re-implementation of the reference design; it does not reproduce the paper's numbers exactly.

### Outputs

Each run writes to `runs/<student>_<arm>_fov<fov>_seed<seed>/`: weights, `*_results.json`, `*_per_patient.csv`,
`*_history.csv`/`.png` and `config.json`. With EMA on (default for every model except DeepLabV3+) it also writes
`*_ema.weights.h5` and `*_per_patient_ema.csv`.

## Evaluation, prediction, statistics

```bash
W=runs/deeplabv3plus_mentor_fov448_seed0/deeplabv3plus_mentor_fov448_seed0.weights.h5
python -m pathomentor.evaluate --weights $W --test-dir data/bcss_448/test --boundary-k 0 4 8 16
python -m pathomentor.predict  --weights $W --images my_tiles/ --out-dir predictions --overlay
python -m pathomentor.compare  --runs runs --out-dir compare
```

`compare` groups runs by student, averages over seeds, pairs the arms per patient and reports Wilcoxon,
bootstrap CIs, effect sizes and per-class differences. By default it uses EMA results for ViT-S and raw results
for CNNs, as the paper does (`--weights-kind raw|ema` to change).

Run `python -m pathomentor.train --help` for every option. Tests on synthetic data, no downloads:
`python tests/smoke_test.py` and `python tests/models_smoke.py`. See also [running on Kaggle](docs/kaggle.md).

## Limitations

- **No external cohort.** All evaluation is on BCSS (TCGA). The split tests unseen institutions within TCGA only.
- Some public starting weights (DistillPath) were pretrained on TCGA slides, which may favour them.
- ViT-S students lose 0.5 to 1.2 points at 256 px.
- Validation is 18 patients from one institution, and inflammatory infiltrate is hard to annotate consistently.
- Confidence intervals that resample patients only do not include seed or training variability.
- 7.2% of tissue labels fall outside the four classes and are ignored.

## Citation

The paper is not published yet; a BibTeX entry will be added. Please also cite
[BCSS](https://doi.org/10.1093/bioinformatics/btz083) and [UNI](https://doi.org/10.1038/s41591-024-02857-3).

## Licence

Code: [MIT](LICENSE). BCSS is released by its authors under CC0 1.0; the images shown here come from it.
UNI2-h (CC-BY-NC-ND 4.0, with additional access terms) and DistillPath (CC-BY-NC) keep their own licences,
which are non-commercial and can also apply to models derived from them. Check them before using the
teacher cache or trained students.
