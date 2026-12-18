"""The paper's systems, the three seed runs per component and the augmentation pairs."""
from __future__ import annotations

PAPER = ["M-R-CNN", "C-M-R-CNN", "YOLO26-Seg", "RF-DETR-Seg-xl", "SAM3", "GDINO-SAM2.1", "GTbox-SAM2.1"]

SEEDS = {
    "M-R-CNN": {"seeds": [("s42 paper", "M-R-CNN"), ("s1", "M-R-CNN-s1"), ("s2", "M-R-CNN-s2")]},
    "C-M-R-CNN": {"seeds": [("s42 paper", "C-M-R-CNN"), ("s1", "C-M-R-CNN-s1"), ("s2", "C-M-R-CNN-s2")]},
    "YOLO26-Seg": {"seeds": [("s0 paper", "YOLO26-Seg"), ("s1", "YOLO26-Seg-s1"), ("s3", "YOLO26-Seg-s3")],
                   "extra": [("s0 rerun, Ultralytics 8.4.46", "YOLO26-Seg-s0")]},
    "RF-DETR-Seg-xl": {"seeds": [("s1", "RF-DETR-Seg-xl-s1"), ("s2", "RF-DETR-Seg-xl-s2"),
                                 ("s3", "RF-DETR-Seg-xl-s3")]},
    "SAM3": {"seeds": [("s123 paper", "SAM3"), ("s1", "SAM3-s1"), ("s3", "SAM3-s3")]},
    "GDINO-SAM2.1": {"seeds": [("paper", "GDINO-SAM2.1"), ("GDINO s1 + SAM2.1 s1", "GDINO-s1-SAM2.1-s1"),
                               ("GDINO s2 + SAM2.1 s3", "GDINO-s2-SAM2.1-s3")],
                     "extra": [("GDINO s1 + paper SAM2.1", "GDINO-s1-SAM2.1"),
                               ("GDINO s2 + paper SAM2.1", "GDINO-s2-SAM2.1"),
                               ("paper GDINO + SAM2.1 s1", "GDINO-SAM2.1-s1"),
                               ("paper GDINO + SAM2.1 s3", "GDINO-SAM2.1-s3")]},
    "GTbox-SAM2.1": {"seeds": [("s123 paper", "GTbox-SAM2.1"), ("s1", "GTbox-SAM2.1-s1"), ("s3", "GTbox-SAM2.1-s3")]},
}

ABLATIONS = [
    ("M-R-CNN", "commonaug", "system", "M-R-CNN-commonaug-s42", "M-R-CNN"),
    ("M-R-CNN", "noaug", "system", "M-R-CNN-noaug-s42", "M-R-CNN"),
    ("C-M-R-CNN", "commonaug", "system", "C-M-R-CNN-commonaug-s42", "C-M-R-CNN"),
    ("C-M-R-CNN", "noaug", "system", "C-M-R-CNN-noaug-s42", "C-M-R-CNN"),
    ("YOLO26-Seg", "commonaug", "system", "YOLO26-Seg-commonaug-s0", "YOLO26-Seg-s0"),
    ("YOLO26-Seg", "noaug", "system", "YOLO26-Seg-noaug-s0", "YOLO26-Seg-s0"),
    ("RF-DETR-Seg-xl", "commonaug", "system", "RF-DETR-Seg-xl-commonaug-s1", "RF-DETR-Seg-xl-s1"),
    ("RF-DETR-Seg-xl", "noaug", "system", "RF-DETR-Seg-xl-noaug-s1", "RF-DETR-Seg-xl-s1"),
    ("SAM3", "commonaug", "system", "SAM3-commonaug-s123", "SAM3"),
    ("SAM3", "noaug", "system", "SAM3-noaug-s123", "SAM3"),
    ("GDINO-SAM2.1", "commonaug", "system", "GDINO-commonaug-s42-SAM2.1-commonaug-s123", "GDINO-SAM2.1"),
    ("GDINO-SAM2.1", "noaug", "system", "GDINO-SAM2.1-noaug-s123", "GDINO-SAM2.1"),
    ("GDINO-SAM2.1", "commonaug", "detector only", "GDINO-commonaug-s42-SAM2.1", "GDINO-SAM2.1"),
    ("GDINO-SAM2.1", "commonaug", "decoder only", "GDINO-SAM2.1-commonaug-s123", "GDINO-SAM2.1"),
    ("GTbox-SAM2.1", "commonaug", "system", "GTbox-SAM2.1-commonaug-s123", "GTbox-SAM2.1"),
    ("GTbox-SAM2.1", "noaug", "system", "GTbox-SAM2.1-noaug-s123", "GTbox-SAM2.1"),
    ("M-R-CNN", "photometric", "other_aug", "M-R-CNN-photo-s42", "M-R-CNN"),
    ("M-R-CNN", "photometric", "other_aug", "M-R-CNN-photo-s1", "M-R-CNN-s1"),
    ("M-R-CNN", "photometric", "other_aug", "M-R-CNN-photo-s2", "M-R-CNN-s2"),
    ("YOLO26-Seg", "no HSV", "other_aug", "YOLO26-Seg-nohsv-s0", "YOLO26-Seg-s0"),
    ("YOLO26-Seg", "no HSV", "other_aug", "YOLO26-Seg-nohsv-s1", "YOLO26-Seg-s1"),
    ("GDINO-SAM2.1", "no jitter", "other_aug", "GDINO-SAM2.1-nojitter-s123", "GDINO-SAM2.1"),
    ("GTbox-SAM2.1", "no jitter", "other_aug", "GTbox-SAM2.1-nojitter-s123", "GTbox-SAM2.1"),
]


def check(known: set) -> list[str]:
    named = [s for c in SEEDS.values() for k in ("seeds", "extra") for _, s in c.get(k, [])]
    named += PAPER + [a[3] for a in ABLATIONS] + [a[4] for a in ABLATIONS]
    problems = [f"{s}: no predictions folder" for s in sorted(set(named)) if s not in known]
    problems += [f"{c}: {len(v['seeds'])} seed runs" for c, v in SEEDS.items() if len(v["seeds"]) != 3]
    return problems
