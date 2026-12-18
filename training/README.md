# Training

`trainer/` is the trainer that ran the 20 seed and augmentation runs of the paper (Supplement Tables S16 to S18; training settings in Supplement Table S6): one run is one component, one recipe and one seed. `replicate/` holds the RF-DETR seed script and training config that `trainer/cr_rfdetr.py` imports. The code and configuration of every released checkpoint, the paper checkpoints included, are in that checkpoint's `training/` folder in the weights repository.

Training is not bit-reproducible across GPUs and library builds: a retrained checkpoint gives numbers within seed variation, not identical numbers.

## Set up

The trainer runs from a folder that also holds the inference scripts, and checks some of them by SHA-256 against the copies that made the paper's predictions (`inference/*.py` here are those copies). A full run also refuses to start unless the trainer files match `FROZEN.sha256`.

```bash
cp -r training/trainer training/replicate inference/
cp inference/trainer/cr_site.example.env inference/trainer/cr_site.env   # then fill in the paths
```

`cr_site.env` points `CROSSCROP_ROOT` at a folder laid out as below, and names the framework code and base weights each trainer needs (SAM 2, SAM 3 and its BPE vocabulary, the Grounding DINO fine-tuning script, the YOLO26 base checkpoint and data file).

```
$CROSSCROP_ROOT/
  datasets/<dataset>/images/                       the micrographs
  datasets/<dataset>/_annotations.coco.checked.json  annotations/<dataset>.coco.json of the dataset repository
  model_weights/<name>/                            the paper checkpoints, named as in the table below
  trained/runs/<run id>/                           written by the trainer: checkpoint, logs, run record
  predictions/<system>/                            written by the trainer's inference step
```

The trainer uses the dataset names of the original runs: `T-DSSB400` is `T-DSSS400` and `IS-Test` is `IS-Test-2024`, and it reads IS-Test-2026 as two folders, `IS-Test-2026` (the 84 images whose names start with `corn_2026_field_`) and `IS-Ext-2026` (the other 39). Every other name is the same.

The trainer opens the paper checkpoints under their original names, so copy each file from the weights repository
(`python scripts/download.py paper-weights`) to the name in the middle column:

| Component | `model_weights/` file | Copy of, in the weights repository |
|---|---|---|
| `M-R-CNN` | `M-R-CNN/config.yaml` | `native_aug/M-R-CNN/seed42/training/run_config/config.yaml` |
| `C-M-R-CNN` | `C-M-RCNN/config.yaml` | `native_aug/C-M-R-CNN/seed42/training/run_config/config.yaml` |
| `YOLO26-Seg` | `YOLO26-Seg/YOLO26-Seg.pt` | `native_aug/YOLO26-Seg/seed0/YOLO26-Seg_seed0.pt` |
| SAM 3 | `SAM3/SAM3.pt`, `SAM3/config.yaml` | `native_aug/SAM3/seed123/SAM3_seed123.pt`, `.../training/run_config/config.yaml` |
| Grounding DINO | `GDINO-SB/` | the Transformers files at the top of `native_aug/GDINO/seed42/` (`config.json`, `model.safetensors`, the tokenizer and processor files) |
| SAM 2.1 | `SAM2.1/SAM2.1.pt` | `native_aug/SAM2.1/seed123/SAM2.1_seed123.pt` |

The RF-DETR-Seg trainer reads no file from `model_weights/`: its paper configuration is `training/replicate/`.

## Run

```bash
python inference/trainer/cr_registry.py list                    # the 20 run ids, with component, recipe and seed
bash inference/trainer/cr_run.sh YOLO26-Seg-commonaug-s0 smoke  # a few steps; writes augmented samples to inspect
bash inference/trainer/cr_run.sh YOLO26-Seg-commonaug-s0        # the full run, then inference on every dataset
```

`cr_run.sh <run id> [full|smoke|check|infer]` activates the run's conda environment (`stomata_d2`, `stomata_yolo`, `rtdetrseg`, `sam3` or `sam21`) and calls its trainer. `cr_job.sbatch` wraps the same call as a Slurm job.

| File | Role |
|---|---|
| `cr_registry.py` | the run list, the naming rules and the site paths |
| `cr_common.py` | modes, guards, run records, weights copy, checks |
| `cr_aug.py` | the common augmentation |
| `cr_d2.py`, `cr_yolo.py`, `cr_rfdetr.py`, `cr_sam3.py`, `cr_gdino.py`, `cr_sam21.py` | one trainer per framework |
| `cr_sam_common.py`, `cr_sam_transforms.py` | SAM 3 and SAM 2.1 helpers; the common augmentation as Hydra transforms |
| `cr_run.sh`, `cr_job.sbatch` | one run in its conda environment; the same as a Slurm job |
| `cr_freeze.py`, `FROZEN.sha256` | a full run refuses to start unless the scripts match `FROZEN.sha256` |
| `cr_site.example.env` | template for the site settings |

## Recipes

| Recipe | What changes |
|---|---|
| `paper` | nothing but the seed: the configuration of the paper checkpoint |
| `commonaug` | each framework's own augmentation replaced by one shared set: horizontal and vertical flips (p = 0.5) and HSV gains (saturation × U(0.3, 1.7), value × U(0.6, 1.4)) |
| `noaug` | no training-time image augmentation; each framework keeps its resize and normalisation |
