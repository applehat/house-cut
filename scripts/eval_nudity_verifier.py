"""Measure the nudity second opinion (nudity.Verifier) on a labelled set of NudeNet boxes.

Usage: python scripts/eval_nudity_verifier.py LABELLED_DIR [--accept 0.2] [--borderline 0.05]

LABELLED_DIR holds labels.jsonl (one box per line: {"frame": file in frames/, "box": [x1, y1, x2, y2]
normalised to the frame, "class", "label": 1 really exposed / 0 false / -1 unsure, "group": boxes of
one detected segment share a group}) and frames/ (decoded, tone-mapped frames). Prints the per-box
AUC, how many false boxes pass at the threshold that keeps 90 % of true boxes, and the verdict per
group (segment) as detect() would decide it. The labelled set used for the defaults is not in the
repository (it is made of film frames); see ROADMAP for how it was built and the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleanfilter import nudity  # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--accept", type=float, default=nudity.VERIFY_ACCEPT)
    ap.add_argument("--borderline", type=float, default=nudity.VERIFY_BORDERLINE)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    import cv2
    d = Path(a.dir)
    rows = [json.loads(line) for line in open(d / "labels.jsonl", encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r.get("label", -1) >= 0]
    v = nudity.Verifier(a.device)
    cache: dict[str, np.ndarray] = {}
    scores = []
    for r in rows:
        if r["frame"] not in cache:
            cache = {r["frame"]: cv2.imread(str(d / "frames" / r["frame"]))}
        scores.append(v.score(cache[r["frame"]], [r["box"] + [r["class"], 1.0]])[0])
    s = np.array(scores)
    y = np.array([r["label"] for r in rows])
    pos, neg = s[y == 1], s[y == 0]
    print(f"{len(rows)} boxes ({len(pos)} true, {len(neg)} false); verifier on {v.device}, "
          f"{v.elapsed / max(1, v.boxes) * 1000:.0f} ms per box")
    print(f"per box: AUC {auc(pos, neg):.3f}")
    if len(pos):
        th = float(np.sort(pos)[int(0.1 * len(pos))])
        print(f"  threshold keeping 90% of true boxes: {th:.3f} -> {(neg >= th).sum()} of {len(neg)} false boxes pass")
        print(f"  at --accept {a.accept}: {(pos >= a.accept).sum()}/{len(pos)} true, {(neg >= a.accept).sum()}/{len(neg)} false pass")
    groups: dict[str, list] = defaultdict(list)
    for r, sc in zip(rows, s):
        groups[r.get("group") or r["frame"]].append((r["t"], r["label"], float(sc)))
    tally = defaultdict(int)
    print("per segment (median over frames of the best box):")
    for g, items in sorted(groups.items(), key=lambda kv: kv[1][0][0]):
        per_t: dict[float, float] = {}
        for t, _, sc in items:
            per_t[t] = max(sc, per_t.get(t, 0.0))
        verdict, info = nudity.verify_verdict(list(per_t.values()), a.accept, a.borderline)
        lab = max(lb for _, lb, _ in items)
        tally[(lab, verdict)] += 1
        print(f"  {g:28s} label {lab}  {verdict:10s} median {info['score']:.3f} max {info['max']:.3f} "
              f"({info['frames']} frames)")
    print("segments by (label, verdict):", dict(tally))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
