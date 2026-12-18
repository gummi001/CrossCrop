"""Annotation timer for the inter-annotator study: logs the moment RectLabel saves each annotation file.

Run it while annotating and stop it with Ctrl-C; each run writes a new timestamped log in --log.
Standard library only, so the system python3 of any Mac runs it.
"""

import argparse
import csv
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path


def snapshot(folder):
    out = {}
    with os.scandir(folder) as it:
        for e in it:
            if e.name.endswith(".xml") and e.is_file():
                st = e.stat()
                out[e.name] = (st.st_mtime_ns, st.st_size)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    a = ap.parse_args()
    if not a.annotations.is_dir():
        sys.exit(f"no folder {a.annotations}")
    a.log.mkdir(parents=True, exist_ok=True)
    path = a.log / f"{a.task}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["epoch", "event", "file"])

    def log(t, event, name=""):
        w.writerow([f"{t:.3f}", event, name])
        f.flush()
        os.fsync(f.fileno())

    seen = snapshot(a.annotations)
    t0 = time.time()
    log(t0, "start")

    def stop(*_):
        log(time.time(), "stop")
        f.close()
        print("\n\nTimer paused. Start it again when you continue.")
        sys.exit(0)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)
    print(f"Timer running for {a.task}. Annotate in RectLabel; close this window or press Ctrl-C to pause.\n")
    saves = 0
    while True:
        time.sleep(0.5)
        now = snapshot(a.annotations)
        for name, (mtime_ns, size) in sorted(now.items()):
            if seen.get(name) != (mtime_ns, size):
                log(mtime_ns / 1e9, "save", name)
                saves += 1
        seen = now
        print(f"\r  {(time.time() - t0) / 60:5.1f} min, {saves} saves", end="", flush=True)


if __name__ == "__main__":
    main()
