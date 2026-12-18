"""Box-assisted zoom: each dataset rescaled so its median stoma matches the training size, scored as in the paper."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config
import score_file

SMALL_PX = 50
ZOOM = config.PREDICTION_DIR / "tta" / "zoom"


def stoma_px(gt_file):
    c = json.load(open(gt_file))
    fr = {im["id"]: (im["width"], im["height"]) for im in c["images"]}
    return float(np.median([np.sqrt(a["bbox"][2] * a["bbox"][3]) * 1024 / np.sqrt(np.prod(fr[a["image_id"]]))
                            for a in c["annotations"] if a.get("area", 0) > 0]))


def score(gt, pred, tau, max_det):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        ap = score_file.coco_ap(gt, pred, max_det)
    s = score_file.score_at(score_file.load_entries(gt, pred), tau)
    return {"AP_m": ap["segm"][0], "r2": s["r2"], "mdape": s["mdape"], "bias": s["bias"], "blanks": s["blanks"]}


def main() -> int:
    taus = dict(config.thresholds())
    dep = pd.read_csv(config.CSV_DIR / "deployment.csv").set_index(["split", "model"])
    ap = pd.read_csv(config.CSV_DIR / "coco_ap.csv").set_index(["split", "model"])
    manifest = {m["dataset"]: m for m in json.load(open(ZOOM / "zoom_manifest.json"))}
    zoom_dirs = config.folders("tta/zoom")
    rows = []
    for m in config.ALL_MODELS:
        if config.SYSTEM.get(m, m) not in zoom_dirs:
            continue
        folder = config.PREDICTION_DIR / zoom_dirs[config.SYSTEM.get(m, m)]
        for s in ["IS-Test-2024"] + config.TARGET_SPLITS:
            f = folder / f"{s}.json"
            if not f.exists():
                continue
            px = stoma_px(config.gt_path(s))
            r = score(ZOOM / "references" / f"{s}.json", f, taus[m], config.maxdets(s))
            d = dep.loc[(s, m)]
            use = px < SMALL_PX
            rows.append({"model": m, "split": s, "zoom": manifest[s]["factor"], "paper_px": px,
                         "AP_m_paper": 100 * ap.loc[(s, m)].AP_m, "AP_m_tta": r["AP_m"],
                         "r2_paper": d.r2, "r2_tta": r["r2"], "mdape_paper": d.mdape, "mdape_tta": r["mdape"],
                         "bias_paper": d.bias, "bias_tta": r["bias"], "blanks_paper": int(d.n_images_blank),
                         "blanks_tta": r["blanks"], "adaptive_applies": use,
                         "r2_adaptive": r["r2"] if use else d.r2, "mdape_adaptive": r["mdape"] if use else d.mdape})
            x = rows[-1]
            print(f"{m:13s} {s:10s} zoom {x['zoom']:5.3f}  R2 {x['r2_paper']:7.2f}->{x['r2_tta']:7.2f}  "
                  f"bias {x['bias_paper']:+6.1f}->{x['bias_tta']:+6.1f}", flush=True)
    out = config.OUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tta_scale.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
