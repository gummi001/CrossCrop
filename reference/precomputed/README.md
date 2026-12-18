# Results computed from predictions not in the dataset repository

| File | Paper item | Made from |
|---|---|---|
| `target_finetuning.csv` | Supplement Table S31 (Section S9.7): Mask R-CNN fine-tuned on test-set labels, area R² on T-DFDW200, T-DSSS400 and T-ICSHB, against the maize checkpoint | five-fold fine-tuning on each test set (folds by image; on T-DSSS400 by file-name prefix), scored like the paper |
| `gtbox_bias_vs_size.csv` | Supplement Table S32 and Figure S3 (Section S9.8): Spearman's ρ between median stoma size and GTbox+SAM 2.1 bias, and the 50 px split | 8 framework-native results plus 5 test sets tiled into 1280×1024 frames; `stoma_px` is the median reference box side after SAM 2.1's resize to 1024×1024 |
