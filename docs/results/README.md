# Result tables

All scores are per-patient FWIoU (%) on the 44 site-disjoint BCSS test patients unless a file says otherwise.
These numbers come from the original experiment notebooks of the paper (see "How the numbers were produced"
in the main README).

| File | Content |
|---|---|
| `fwiou_all_models.csv` | every student and reference model, 448 and 256 px. `weights`: `raw` = best checkpoint, `ema` = moving average of the weights |
| `cnn_kd_gain.csv` | PathoMentor gain of the CNN students; CI from resampling patients and seeds (two-level) |
| `vit_contrasts.csv` | paired contrasts between ViT-S/16 starts and their distillation gains (EMA) |
| `vit_per_seed_fwiou_ema.csv`, `vit_raw_vs_ema_fwiou.csv`, `vit_per_class_iou_448.csv` | ViT-S/16 detail |
| `cost_448.csv` | parameters, GFLOPs and latency at 448 px |
| `main_results_5seed.csv`, `per_class_5seed.csv`, `per_seed_fwiou_5seed.csv`, `cross_fov_5seed.csv` | DeepLabV3+ detail; CIs here resample patients only (seed-averaged), so they are narrower than the two-level CIs in `cnn_kd_gain.csv` |

Training histories (one CSV per run, `<student>_<arm>_fov<fov>_seed<seed>_history.csv`, plus the two alignment
histories) are in [`../histories`](../histories). Columns differ slightly between model families.
