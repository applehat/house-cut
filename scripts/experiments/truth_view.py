"""Compact view of a truth_tool report for hand judgement: every span heard or aligned, and the
centre-channel envelope at 40 ms per character (one tick mark per second)."""
import json
import sys
from pathlib import Path

from cleanfilter import align
from cleanfilter.closepass import FilmAudio

rep, mix, fc = sys.argv[1], sys.argv[2], sys.argv[3]
ids = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else None
au = FilmAudio(Path(mix), Path(fc))
for r in json.loads(Path(rep).read_text(encoding="utf-8")):
    if (ids and r["id"] not in ids) or (ids is None and r["auto"]):
        continue
    print(f"#{r['id']} {r['label']!r} | {r['cue']!r} | expect {r['expect']} | cp {r['closepass']}")
    spans = [r["expect"]]
    for x in r["runs"]:
        pv = f"{x['prev'][0]:.2f}/{x['prev'][1]:.2f}" if x["prev"] else "-"
        nx = f"{x['next'][0]:.2f}/{x['next'][1]:.2f}" if x["next"] else "-"
        print(f"   ctc {x['ch']:3s} {x['span'][0]:.2f}-{x['span'][1]:.2f} s{x['score']:.2f} prev {pv} next {nx}")
        spans.append(x["span"])
    for k in ("whisper_centre", "whisper_mix", "whisper_long"):
        v = r["evidence"].get(k)
        if v:
            if isinstance(v[0], (int, float)):
                v = [v]
            print(f"   {k}: " + ", ".join(f"{h[0]:.2f}-{h[1]:.2f}" for h in v))
            spans += [h[:2] for h in v]
    lo = round(min(s[0] for s in spans) - 0.6, 0)
    hi = max(s[1] for s in spans) + 0.6
    hi = min(hi, lo + 9)
    env = align.envelope(au.window(lo, hi, "fc"), 0.04)
    line = ""
    for i, v in enumerate(env):
        if i % 25 == 0:
            line += f"\n     {lo + i * 0.04:8.1f} "
        line += " .:-=+*#%@"[max(0, min(9, int((v + 60) / 5)))]
    print(line)
