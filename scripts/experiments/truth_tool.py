"""Evidence for hand-checking the true interval of a listed word (truth set).

For each chosen target of an evidence file (closepass_eval.py evidence):
  * the aligner (wav2vec2 CTC) on the cue's own text, with three different window offsets, on the
    centre channel and on the full mix: the listed word's span and score;
  * Whisper token times (whisper.cpp, no VAD, -ml 0) on two windows;
  * the energy envelope (centre and mix, 20 ms steps) around the candidate region.
`auto` proposes a truth interval when all aligner runs agree (edges within 60 ms, score >= 0.5):
their union widened on the centre envelope (to where it falls 18 dB below the word's peak).

    python truth_tool.py --evidence ev.json --mix mix.wav --fc fc.wav --ids 0,1,2 -o report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cleanfilter import align, closepass
from cleanfilter.closepass import FilmAudio, _cue_words


def ctc_runs(audio, t):
    cue = t["cue"]
    a, b = cue["start"] + cue["shift"], cue["end"] + cue["shift"]
    words = _cue_words(cue["text"])
    # the target's index inside the cue
    from cleanfilter.wordlist import WordList, normalize
    wl = WordList.load(None, None)
    norm = [normalize(w) for w in words]
    idx, n = None, 1
    i = 0
    k = 0
    while i < len(norm):
        m = wl.match_at(norm, i)
        if m:
            if " ".join(words[i:i + m[0]]) == t["label"] and idx is None:
                idx, n = i, m[0]
            i += m[0]
        else:
            i += 1
    if idx is None:
        return []
    out = []
    for (ma, mb) in ((1.0, 1.0), (2.0, 0.5), (0.5, 2.0)):
        for ch in ("fc", "mix"):
            res = closepass._ctc(audio, a - ma, b + mb, words, ch, None)
            al = closepass._alignment(res, idx, n, ch)
            if al:
                out.append({"win": [round(a - ma, 2), round(b + mb, 2)], "ch": ch, "span": [round(al.start, 3), round(al.end, 3)],
                            "score": round(al.score, 3),
                            "prev": al.prev, "next": al.next})
    return out


def auto_truth(audio, runs):
    good = [r for r in runs if r["score"] >= 0.5]
    if len(good) < len(runs) or len(good) < 4:
        return None
    s0 = [r["span"][0] for r in good]
    s1 = [r["span"][1] for r in good]
    if max(s0) - min(s0) > 0.06 or max(s1) - min(s1) > 0.06:
        return None
    a, b = min(s0), max(s1)
    lo = max([r["prev"][0] for r in good if r["prev"]] or [a - 0.6])
    hi = min([r["next"][0] for r in good if r["next"]] or [b + 0.8])
    return [round(x, 3) for x in closepass._refine(audio, a, b, min(lo, a), max(hi, b))]


def envelope_lines(audio, a, b, step=0.02):
    fc = align.envelope(audio.window(a, b, "fc"), step)
    mx = align.envelope(audio.window(a, b, "mix"), step)
    rows = []
    for i in range(len(fc)):
        rows.append(f"{a + i * step:9.2f} {fc[i]:6.1f} {mx[i]:6.1f} " + "#" * int(max(0.0, fc[i] + 60) / 2.5))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", required=True)
    p.add_argument("--mix", required=True)
    p.add_argument("--fc")
    p.add_argument("--ids", required=True)
    p.add_argument("--env", action="store_true", help="print envelopes for targets without an auto truth")
    p.add_argument("-o", "--output")
    a = p.parse_args()
    ev = json.loads(Path(a.evidence).read_text(encoding="utf-8"))
    audio = FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None)
    want = [int(x) for x in a.ids.split(",")]
    by = {t["id"]: t for t in ev["targets"]}
    out = []
    for i in want:
        t = by[i]
        runs = ctc_runs(audio, t)
        auto = auto_truth(audio, runs)
        row = {"id": i, "label": t["label"], "entry": t["entry"], "cue": t["cue"]["text"], "expect": t["expect"],
               "runs": runs, "auto": auto, "evidence": t["evidence"], "closepass": [t["start"], t["end"], t["timing"]]}
        out.append(row)
        print(f"#{i} {t['label']!r} cue={t['cue']['text']!r} expect={t['expect']} close-pass={row['closepass']}")
        for r in runs:
            print(f"   ctc {r['ch']:3s} win{r['win']} span {r['span']} s{r['score']} prev {r['prev']} next {r['next']}")
        for k in ("whisper_centre", "whisper_mix", "whisper_long"):
            if k in t["evidence"]:
                print(f"   {k}: {t['evidence'][k]}")
        print(f"   AUTO: {auto}")
        if a.env and auto is None:
            spans = [r["span"] for r in runs] or [t["expect"]]
            lo = min(s[0] for s in spans) - 0.5
            hi = max(s[1] for s in spans) + 0.5
            for ln in envelope_lines(audio, lo, hi):
                print("     " + ln)
        sys.stdout.flush()
    if a.output:
        Path(a.output).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
