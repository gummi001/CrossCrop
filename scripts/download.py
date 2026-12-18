"""Download CrossCrop data or weights from the Hugging Face Hub."""
import argparse
import fnmatch
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config

DATASET = "Sainath001/CrossCrop"
WEIGHTS = "Sainath001/crosscrop_aaai27_weights"
REVISION = {"dataset": "main", "model": "main"}
GROUPS = ["native_aug", "common_aug", "no_aug", "other_aug"]
ROOT_FILES = ["README.md", "weights_index.csv", "LICENSES/*"]
PAPER_WEIGHTS = ["native_aug/M-R-CNN/seed42/*", "native_aug/C-M-R-CNN/seed42/*", "native_aug/YOLO26-Seg/seed0/*",
                 "native_aug/RF-DETR-Seg-xl/seed-unset/*", "native_aug/SAM3/seed123/*", "native_aug/GDINO/seed42/*",
                 "native_aug/SAM2.1/seed123/*"]
PARTS = {
    "eval": (DATASET, "dataset", ["README.md", "LICENSES/*", "annotations/*", "metadata/*", "predictions/*"]),
    "images": (DATASET, "dataset", ["README.md", "LICENSES/*", "annotations/*", "metadata/*", "images/*"]),
    "paper-weights": (WEIGHTS, "model", ROOT_FILES + PAPER_WEIGHTS),
    "weights": (WEIGHTS, "model", None),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Download parts of the CrossCrop dataset and weights repositories.")
    ap.add_argument("part", choices=sorted(PARTS))
    ap.add_argument("--group", choices=GROUPS, help="weights only")
    ap.add_argument("--component", help="weights only, e.g. SAM3 or M-R-CNN_photometric")
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--revision", help="commit or tag (default: the release this code was tested with)")
    a = ap.parse_args()
    repo, kind, allow = PARTS[a.part]
    revision = a.revision or REVISION[kind]
    if a.part == "weights" and (a.group or a.component):
        allow = ROOT_FILES + [f"{a.group or '*'}/{a.component or '*'}/*"]
        names = HfApi().list_repo_files(repo, repo_type=kind, revision=revision)
        if not any(fnmatch.fnmatch(n, allow[-1]) for n in names):
            raise SystemExit(f"no weights match {allow[-1]}")
    if a.dest:
        out = a.dest
    elif kind == "dataset":
        out = config.DATA
    else:
        out = config.env_dir("CROSSCROP_WEIGHTS", "weights")
    snapshot_download(repo_id=repo, repo_type=kind, revision=revision, allow_patterns=allow, local_dir=out)
    print(f"{a.part} ({revision}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
