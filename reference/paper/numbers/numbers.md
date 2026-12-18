# Paper numbers

Source: `cells.csv` (sha256 c490129dc2a7…). R2 needs at least 10 measured images.

- **min_images_r2**: 10
- **negative_r2_all**: 35/64
- **negative_r2_targets**: 34/40
- **undefined_or_guarded**: ['C-M-R-CNN/T-ICSHB (n=2)', 'C-M-R-CNN/T-ICLSB (n=1)']
- **blanks_targets**: 1586/5664
- **blanks_targets_pct**: 28.0
- **blanks_all**: 1586/7506
- **blanks_source**: 0
- **blanks_by_system_targets**: {'CMRCNN': 727, 'G-DINO+SAM~2.1': 5, 'Mask R-CNN': 0, 'RF-DETR-Seg': 571, 'SAM~3': 2, 'YOLO26x-Seg': 281}
- **median_rho_targets**: 0.9
- **median_rho_all**: 0.71
- **leaders_agree**: 6/11
- **leaders_agree_targets**: 3/7
- **r2_positive_2024_splits**: True
- **targets_all_e2e_negative**: ['T-ICSHB', 'T-DSSS400', 'T-DFDW200']
- **target_cells_APm_ge_50**: 6/10 negative
- **tau**: {'Mask R-CNN': 0.03, 'CMRCNN': 0.9, 'YOLO26x-Seg': 0.51, 'RF-DETR-Seg': 0.48, 'SAM~3': 0.75, 'G-DINO+SAM~2.1': 0.45, 'GTbox+SAM~2.1': 0.01}
- **gtbox_bias_targets**: [-7.2, 32.0]
- **gtbox_positive_r2_targets**: {'n': 5, 'bias': [-7.2, 13.3]}
- **blanks_in_caption**: {'G-DINO+SAM~2.1': {'T-ICSHB': 5}, 'GTbox+SAM~2.1': {}, 'Mask R-CNN': {}, 'SAM~3': {'T-ICSHB': 1, 'T-DCSTW': 1}}
- **seeds**: {'Mask R-CNN': {'negative_all_seeds': '6/7', 'sign_stable': '7/7', 'commonaug': {'system': 'M-R-CNN-commonaug-s42', 'beyond_seed_range': '6/7', 'negative': '6/7'}, 'noaug': {'system': 'M-R-CNN-noaug-s42', 'beyond_seed_range': '5/7', 'negative': '6/7'}, 'max_positive_targets_any_run': 1}, 'CMRCNN': {'negative_all_seeds': '4/5', 'sign_stable': '4/5', 'commonaug': {'system': 'C-M-R-CNN-commonaug-s42', 'beyond_seed_range': '4/5', 'negative': '5/7'}, 'noaug': {'system': 'C-M-R-CNN-noaug-s42', 'beyond_seed_range': '4/5', 'negative': '5/7'}, 'max_positive_targets_any_run': 2}, 'YOLO26x-Seg': {'negative_all_seeds': '7/7', 'sign_stable': '7/7', 'commonaug': {'system': 'YOLO26-Seg-commonaug-s0', 'beyond_seed_range': '5/7', 'negative': '7/7'}, 'noaug': {'system': 'YOLO26-Seg-noaug-s0', 'beyond_seed_range': '6/7', 'negative': '6/7'}, 'max_positive_targets_any_run': 1}, 'RF-DETR-Seg': {'negative_all_seeds': '6/7', 'sign_stable': '7/7', 'commonaug': {'system': 'RF-DETR-Seg-xl-commonaug-s1', 'beyond_seed_range': '6/7', 'negative': '6/7'}, 'noaug': {'system': 'RF-DETR-Seg-xl-noaug-s1', 'beyond_seed_range': '4/6', 'negative': '5/6'}, 'max_positive_targets_any_run': 1}, 'SAM~3': {'negative_all_seeds': '5/7', 'sign_stable': '7/7', 'commonaug': {'system': 'SAM3-commonaug-s123', 'beyond_seed_range': '6/7', 'negative': '5/7'}, 'noaug': {'system': 'SAM3-noaug-s123', 'beyond_seed_range': '4/7', 'negative': '5/7'}, 'max_positive_targets_any_run': 2}, 'G-DINO+SAM~2.1': {'negative_all_seeds': '5/7', 'sign_stable': '6/7', 'commonaug': {'system': 'GDINO-commonaug-s42-SAM2.1-commonaug-s123', 'beyond_seed_range': '5/7', 'negative': '6/7'}, 'noaug': {'system': 'GDINO-SAM2.1-noaug-s123', 'beyond_seed_range': '0/7', 'negative': '5/7'}, 'max_positive_targets_any_run': 2}, 'GTbox+SAM~2.1': {'negative_all_seeds': '2/7', 'sign_stable': '7/7', 'commonaug': {'system': 'GTbox-SAM2.1-commonaug-s123', 'beyond_seed_range': '7/7', 'negative': '2/7'}, 'noaug': {'system': 'GTbox-SAM2.1-noaug-s123', 'beyond_seed_range': '7/7', 'negative': '3/7'}, 'max_positive_targets_any_run': 5}}

| dataset | n_systems | rho | AP_leader | R2_leader | R2_of_AP_leader | best_R2 | negative |
|---|---|---|---|---|---|---|---|
| IS-Train | 6 | 0.66 | Mask R-CNN | Mask R-CNN | 0.91 | 0.91 | 0 |
| IS-Valid | 6 | -0.2 | RF-DETR-Seg | Mask R-CNN | 0.64 | 0.7 | 0 |
| IS-Test-2024 | 6 | 0.43 | RF-DETR-Seg | RF-DETR-Seg | 0.76 | 0.76 | 0 |
| IS-Test-2026 | 6 | 0.6 | G-DINO+SAM~2.1 | G-DINO+SAM~2.1 | 0.48 | 0.48 | 1 |
| T-ICSHB | 5 | 0.9 | G-DINO+SAM~2.1 | SAM~3 | -6.36 | -4.82 | 5 |
| T-ICLSB | 5 | 0.9 | SAM~3 | SAM~3 | 0.56 | 0.56 | 3 |
| T-DCSTW | 6 | 1.0 | G-DINO+SAM~2.1 | G-DINO+SAM~2.1 | 0.21 | 0.21 | 5 |
| T-DFDW400 | 6 | 0.14 | G-DINO+SAM~2.1 | CMRCNN | -0.79 | 0.01 | 5 |
| T-ICSHP | 6 | 0.94 | G-DINO+SAM~2.1 | SAM~3 | 0.35 | 0.52 | 4 |
| T-DSSS400 | 6 | 0.71 | CMRCNN | Mask R-CNN | -1.89 | -0.76 | 6 |
| T-DFDW200 | 6 | 0.89 | YOLO26x-Seg | YOLO26x-Seg | -14.2 | -14.2 | 6 |
