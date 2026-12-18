# CrossCrop: Domain Generalization of Stomatal Instance Segmentation for Agricultural Plant Phenotyping

Sainath Reddy Gummi, Hankui K. Zhang, Chulwoo Pack, Shyam Solanki, Young Chang

Code and result tables of the paper: scoring, analyses, inference and training scripts.

| | |
|---|---|
| Paper | AAAI-27, AI for Social Impact track |
| Supplement | [crosscrop_supplement.pdf](crosscrop_supplement.pdf) |
| Dataset | https://huggingface.co/datasets/Sainath001/CrossCrop (DOI [10.57967/hf/12410](https://doi.org/10.57967/hf/12410)) |
| Model weights | https://huggingface.co/Sainath001/crosscrop_aaai27_weights (DOI [10.57967/hf/12407](https://doi.org/10.57967/hf/12407)) |
| Code | https://github.com/gummi001/CrossCrop |

![Reference and SAM 3 outlines on one micrograph per dataset](assets/figure1_overlays.png)

*Figure 1 of the paper: qualitative analysis of SAM 3 on a representative micrograph from each dataset. Solid lines: reference annotations. Dashed lines: SAM 3 predictions (seed 123) at its threshold τ = 0.75. B: SAM 3's area bias on the whole dataset.*

## Discussion

AP ranks systems on a new crop, but it does not validate their measurements. Within a test set, systems with higher AP mostly have higher area R², yet many of them still have negative R² (Figure 2 of the paper). A laboratory that adopts a model trained elsewhere can therefore check the measurement in stages on a few labelled micrographs of its own. It can first count blank micrographs and, if coverage is poor, recalibrate the threshold (Supplement Table S8 and Supplement Table S25). It can then check the signed area bias of matched stomata and test zoom or one size ratio (Supplement Table S24 and Supplement Table S29). Finally, it can test the biological comparison of interest, such as a difference between hybrids (Supplement Table S19). Passing one stage does not replace the next.

## Repository layout

```
crosscrop/                 shared library: paths, datasets and thresholds (config.py), matching, AP, coverage, deployment metrics
scoring/                   score.py and its modules: every system on every dataset, seed and augmentation runs, IS-Test-2026 plants and hybrids
analysis/                  error and box decomposition, density, threshold calibration, scale correction, test-time zoom
paper/                     build_numbers.py: LaTeX tables and counts from scoring/cells.csv
inference/                 infer_*.py and run_*_all.sh: run one fine-tuned system over the datasets and write COCO predictions
training/                  the trainer of the seed and augmentation runs (see training/README.md)
interannotator/            ia_timer.py: logs annotation time from RectLabel's file saves
scripts/                   download.py, check_images.py, run_scoring.sh, run_analysis.sh
reference/                 result tables (CSV and LaTeX) in the layout of outputs/; precomputed/ holds two tables made from predictions not in the dataset repository
tests/                     compare_outputs.py: compare a fresh run with reference/
assets/                    Figure 1
crosscrop_supplement.pdf   the supplement
requirements.txt           packages for scoring and analysis
CITATION.cff               citation
LICENSE                    MIT
```

## Reproduce the results

Scoring reads the released predictions and COCO annotations; it needs no GPU and no images. `reference/` was made with Python 3.9.6 and the versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download.py eval      # annotations, metadata, predictions -> data/
bash scripts/run_scoring.sh          # -> outputs/scoring/, outputs/paper/
bash scripts/run_analysis.sh         # -> outputs/csv/, outputs/analysis/
python tests/compare_outputs.py outputs reference
```

`compare_outputs.py` checks that every CSV, LaTeX table and numbers file in `reference/` has the same rows, columns and values (to 1e-9) in `outputs/`; it skips `reference/precomputed/`. `CROSSCROP_DATA` and `CROSSCROP_OUT` change the data and output folders.

| Step | Script | Output | What it computes |
|---|---|---|---|
| 1 | `scoring/score.py` | `scoring/systems.csv` | Each system's threshold τ on IS-Valid: the lowest value in {0.01, …, 0.99} that maximises F<sub>1</sub> at mask IoU 0.50 with greedy matching |
| 2 | `scoring/score.py` | `scoring/cells.csv` | One row per system and dataset: COCO AP and AR, precision P<sub>t</sub> and coverage C<sub>t</sub> at mask IoU 0.30, 0.50 and 0.70 (Hungarian matching), and area R², signed bias B, MdAPE and blank micrographs at τ |
| 3 | `scoring/score.py` | `scoring/seeds_summary.csv`, `seeds_runs.csv`, `ablations.csv` | The seed runs of each component and the augmentation runs |
| 4 | `scoring/score.py` | `scoring/field_units.csv`, `field_within_hybrid.csv`, `image_pairs.csv` | IS-Test-2026: R² within hybrids and over plant means, and the per-micrograph area pairs |
| 5 | `paper/build_numbers.py` | `paper/generated/*.tex`, `paper/numbers/` | LaTeX tables and counts from `scoring/cells.csv` |
| 6 | `analysis/prepare.py` | `csv/` | Per-dataset COCO AP, deployment metrics at τ with bootstrap intervals, per-micrograph area pairs |
| 7 | `analysis/*.py` | `analysis/` | Error and box decomposition, density and area fraction, threshold calibration and scale correction on held-out test-set micrographs, test-time zoom |

To make the predictions again (CUDA GPU; each framework in its own environment, library versions in Supplement Table S7):

```bash
python scripts/download.py images          # maize images, annotations, metadata -> data/
python scripts/check_images.py --dataset T-ICSHB --source-dir /path/to/download   # each test set, from its source
python scripts/download.py paper-weights   # framework-native checkpoints -> weights/
bash inference/run_detectron2_all.sh       # Mask R-CNN, CMRCNN
bash inference/run_yolo_all.sh             # YOLO26x-Seg
bash inference/run_rfdetr_all.sh           # RF-DETR-Seg, built as RFDETRSegXLarge at resolution 1008
SAM3_BASE_WEIGHTS=/path/sam3.pt SAM3_BPE_PATH=/path/bpe.txt.gz bash inference/run_sam3_all.sh   # SAM 3
SAM2_REPO=/path/sam2 bash inference/run_sam21_all.sh   # G-DINO+SAM 2.1, GTbox+SAM 2.1
python scoring/score.py --predictions outputs/predictions --systems M-R-CNN   # score new predictions
```

New predictions go to `outputs/predictions/rerun/<system>/run/`. `CROSSCROP_DATASETS=IS-Test-2024,T-ICSHB` limits a run to some datasets; `MODELS` picks one system in `run_detectron2_all.sh` and `run_sam21_all.sh`.

## Where each table and figure comes from

Files are in `reference/`; a run of the scripts writes the same files to `outputs/`.

| Paper item | Script | File |
|---|---|---|
| Figure 1: B and τ of SAM 3 | `scoring/score.py` | `scoring/cells.csv` (`bias`), `scoring/systems.csv` (`tau`), system `SAM3` |
| Table 1 (datasets) | `scoring/score.py` | `scoring/cells.csv` (`n_images`, `n_reference`) |
| Table 2 (area R², mean ± SD over the framework-native runs) | `scoring/score.py` | `scoring/cells.csv` (`r2`), runs listed in `scoring/seeds_runs.csv`; zoom of seed 123: `analysis/tta_scale.csv` (`r2_tta`) |
| Figure 2 (mask AP against area R²) | `scoring/score.py` | `scoring/cells.csv` (`AP_m`, `r2`) |
| Figure 3 (F<sub>1</sub> at τ against area R²) | `scoring/score.py` | `scoring/cells.csv` (`TP50`, `FP50`, `FN50`, `r2`) |
| Supplement Table S5 (thresholds) | `scoring/score.py` | `scoring/systems.csv` (`tau`, `f1`) |
| Supplement Tables S8–S14 (R², B, blanks, AP and AR, precision, coverage, MdAPE, measured micrographs, IoU ≥ 0.70) | `scoring/score.py` | `scoring/cells.csv` |
| Supplement Tables S16–S18 (every trained run) | `scoring/score.py` | `scoring/cells.csv`, `seeds_runs.csv`, `ablations.csv`; zoom rows: `analysis/tta_scale.csv` |
| Supplement Table S19 (IS-Test-2026 hybrids and plants) | `scoring/score.py` | `scoring/field_units.csv`, `field_within_hybrid.csv` |
| Supplement Table S21 (error decomposition) | `analysis/error_decomposition.py` | `analysis/error_decomposition.csv` |
| Supplement Table S22 (box decomposition) | `analysis/box_decomposition.py` | `analysis/same_object.csv` |
| Supplement Table S24 (test-time zoom) | `analysis/zoom.py` | `analysis/tta_scale.csv` |
| Supplement Table S25 (threshold calibration) | `analysis/threshold_calibration.py`, `guard_counts.py` | `analysis/heldout_threshold_*.csv`, `cell_medians_guard10.csv`, `guard_counts.csv` |
| Supplement Table S29 (scale correction) | `analysis/scale_correction.py`, `guard_counts.py` | `analysis/e2e_calibration.csv`, `heldout_n.csv`, `guard_counts.csv` |
| Supplement Table S30 (density and area fraction) | `analysis/density.py` | `analysis/area_fraction.csv` |
| Supplement Table S31 (fine-tuning on test-set labels) | precomputed | `precomputed/target_finetuning.csv` |
| Supplement Table S32 and Figure S3 (stoma size and bias) | precomputed | `precomputed/gtbox_bias_vs_size.csv` |
| Supplement Table S33 (single-change augmentation) | `scoring/score.py` | `scoring/cells.csv`, `scoring/systems.csv` (group `other_aug`) |

The remaining supplement items (Supplement Tables S1–S4, S6, S7, S15, S20, S23, S26–S28 and S34, Figures S1 and S2, Section S9.10) are not made from files in this repository.

## Licence

The code is released under the MIT licence (`LICENSE`). The licences of the data and the checkpoints are given in the [dataset](https://huggingface.co/datasets/Sainath001/CrossCrop) and [weights](https://huggingface.co/Sainath001/crosscrop_aaai27_weights) repositories.

## Citation

```bibtex
@inproceedings{gummi2027crosscrop,
  title     = {CrossCrop: Domain Generalization of Stomatal Instance Segmentation for Agricultural Plant Phenotyping},
  author    = {Gummi, Sainath Reddy and Zhang, Hankui K. and Pack, Chulwoo and Solanki, Shyam and Chang, Young},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {41},
  year      = {2027}
}
```

## Acknowledgments

This research was mainly supported by funding from the Hatch (SD00H777-23) and Hatch-Multistate (SD00R730-23) projects through the South Dakota Agricultural Experiment Station at South Dakota State University. It was also supported in part by the high-performance computing resources of South Dakota State University. We thank Prairie Ag Partners, South Dakota, for assistance with image acquisition during the maize agronomy trials, and the laboratories that released the test sets used in this study.
