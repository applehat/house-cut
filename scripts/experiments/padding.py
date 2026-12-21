"""Mute padding experiment: how much padding makes a mute cover the word? (docs/multipass-report.md)

    python scripts/experiments/padding.py WORKDIR

WORKDIR is a multipass.py work directory with pass-baseline.json and pass-pad-<before>-<after>.json
(produced by `multipass.py WORKDIR VIDEO pad:<before>:<after>`). For every padding tried it prints
  * the listed words Whisper still hears within 1.5 s of a mute ("leaks"), split by where the heard word
    lies relative to the mute: starts before it (start), runs past it (end) or lies inside it,
  * the extra audio silenced and how many neighbouring (non-listed) words the mutes touch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NEAR = 1.5


def main():
    work = Path(sys.argv[1])
    base = json.loads((work / "pass-baseline.json").read_text(encoding="utf-8"))
    hits = base["hits"]
    words = base.get("words") or []
    print(f"{'padding':>12} {'leaks':>6} {'start':>6} {'end':>5} {'inside':>7} {'muted s':>8} {'neighbour words':>16}")
    rows = []
    starts = sorted(w[0] for w in words)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
    from bisect import bisect_left
    from multipass import pad_end
    for p in sorted(work.glob("pass-pad-*.json")) + sorted(work.glob("pass-padg-*.json")) + [work / "pass-muted.json"]:
        if not p.exists():
            continue
        name = p.stem[5:]
        if name == "muted":
            pb, pa = 0.08, 0.12
            label = "0.08/0.12*"
        else:
            kind, a, b = name.split("-")
            pb, pa = float(a), float(b)
            label = f"{pb}/{pa}" + ("g" if kind == "padg" else "")
        if name.startswith("padg"):
            def nxt(h):
                k = bisect_left(starts, h["word_end"] - 1e-6)
                return starts[k] if k < len(starts) else None
            mutes = [(max(0.0, h["word_start"] - pb), pad_end(h["word_end"], pa, nxt(h)), h) for h in hits]
        else:
            mutes = [(max(0.0, h["word_start"] - pb), h["word_end"] + pa, h) for h in hits]
        r = json.loads(p.read_text(encoding="utf-8"))
        leaks = []
        for h in r["hits"]:
            ws, we = h.get("word_start", h["start"]), h.get("word_end", h["end"])
            near = [m for m in mutes if m[0] - NEAR <= we and ws <= m[1] + NEAR]
            if not near:
                continue
            m = min(near, key=lambda m: max(m[0] - we, ws - m[1], 0))
            side = "start" if ws < m[0] else "end" if we > m[1] else "inside"
            leaks.append(side)
        muted = sum(b - a for a, b, _ in mutes)
        neigh = 0
        for a, b, h in mutes:
            for w in words:
                mid = (w[0] + w[1]) / 2
                if a <= mid <= b and not (h["word_start"] - 0.02 <= mid <= h["word_end"] + 0.02):
                    neigh += 1
        rows.append((pb + pa, label, len(leaks), leaks.count("start"), leaks.count("end"), leaks.count("inside"),
                     muted, neigh))
    for _, label, n, s, e, i, muted, neigh in sorted(rows):
        print(f"{label:>12} {n:>6} {s:>6} {e:>5} {i:>7} {muted:>8.0f} {neigh:>16}")


if __name__ == "__main__":
    main()
