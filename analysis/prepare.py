"""Intermediate tables the analyses read: AP per dataset, deployment at the fixed threshold, per-image area pairs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import agreement
import config
import coco_ap
import deployment

if __name__ == "__main__":
    sys.argv = sys.argv[:1]
    coco_ap.main()
    deployment.main()
    pairs = agreement.collect()
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(config.CSV_DIR / "agreement_pairs.csv", index=False)
    print(f"wrote {config.CSV_DIR / 'agreement_pairs.csv'} ({len(pairs):,} rows)")
