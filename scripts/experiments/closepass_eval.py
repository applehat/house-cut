"""Close-pass experiments: evidence for a truth set, and old-vs-new metrics against it.

Needs the film's audio decoded once from the start as 16 kHz mono WAVs (mix and front centre):
    ffmpeg -i FILM -filter_complex "[0:a:N]asplit=2[a][b];[a]pan=mono|c0=FC,aresample=16000[fc];
           [b]aresample=16000,aformat=channel_layouts=mono[mx]" -map [fc] fc.wav -map [mx] mix.wav

    python closepass_eval.py evidence --mix mix.wav --fc fc.wav --subs film.srt --long old.profanity.json -o ev.json
    python closepass_eval.py show ev.json [--ids 3,7,12] [--env]
    python closepass_eval.py mutetest --mix mix.wav --truth truth.json --film NAME -o mt.json
    python closepass_eval.py metrics --truth truth.json --film NAME --segments a.json [b.json ...]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from cleanfilter import align, closepass
from cleanfilter.profanity import Word, estimate_sub_offsets, match_words, parse_srt
from cleanfilter.wordlist import WordList


def cache_whisper(path: str | None) -> None:
    """Remember Whisper window results across runs (keyed by window and channel) in a pickle."""
    if not path:
        return
    import pickle
    store = pickle.loads(Path(path).read_bytes()) if Path(path).exists() else {}
    real = closepass.whisper_windows

    def cached(audio, windows, **kw):
        key = lambda w: (round(w[0], 3), round(w[1], 3), w[2], getattr(audio, "tag", ""))
        todo = [w for w in windows if key(w) not in store]
        for i in range(0, len(todo), 60):  # save as it goes
            part = todo[i:i + 60]
            for w, r in zip(part, real(audio, part, **kw)):
                store[key(w)] = r
            Path(path).write_bytes(pickle.dumps(store))
        return [store[key(w)] for w in windows]
    closepass.whisper_windows = cached


def long_words(doc: dict) -> list[Word]:
    from cleanfilter.wordlist import normalize
    ws = [Word(w["start"], w["end"], normalize(w["word"]), w["word"]) for w in doc.get("words", [])]
    return [w for w in ws if w.text]


def long_hits(doc: dict, wl) -> list[dict]:
    """Listed words of the long pass (main + centre pass) with zero padding."""
    from cleanfilter.wordlist import normalize
    hits = match_words(long_words(doc), wl, 0.0, 0.0)
    for h in hits:
        h["source"] = "whisper"
    th = doc.get("thorough") or {}
    cw = [Word(w["start"], w["end"], normalize(w["word"]), w["word"]) for w in th.get("centre_words", [])]
    ch = match_words([w for w in cw if w.text], wl, 0.0, 0.0)
    for h in ch:
        if not any(m["matched"] == h["matched"] and abs(m["start"] - h["start"]) < 1.0 for m in hits):
            h["source"] = "centre"
            hits.append(h)
    return sorted(hits, key=lambda h: h["start"])


def cmd_evidence(a) -> None:
    cache_whisper(a.cache)
    wl = WordList.load(None, None)
    audio = closepass.FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None)
    cues = parse_srt(Path(a.subs).read_text(encoding="utf-8", errors="replace"))
    doc = json.loads(Path(a.long).read_text(encoding="utf-8")) if a.long else {}
    lw = long_words(doc)
    offsets = estimate_sub_offsets(cues, lw) if lw else None
    print("offsets", getattr(offsets, "estimates", None), file=sys.stderr)
    targets = closepass.subtitle_targets(cues, wl, offsets)
    rest = closepass.attach_heard(targets, long_hits(doc, wl)) if lw else []
    targets += closepass.whisper_targets(rest, len(targets))
    t0 = time.time()
    info = closepass.locate(targets, audio, wl, backend=a.backend, model=a.model, cues=cues, offsets=offsets,
                            long_words=lw, device=a.device)
    info["total_s"] = round(time.time() - t0, 1)
    out = {"info": info, "offsets": {str(k): v for k, v in sorted((getattr(offsets, "estimates", None) or {}).items())},
           "targets": [{"id": t.id, "label": t.label, "entry": t.entry, "tier": t.tier, "origin": t.origin,
                        "expect": [round(t.expect[0], 3), round(t.expect[1], 3)],
                        "cue": t.cue, "heard": t.heard, "evidence": t.evidence, "timing": t.timing,
                        "word": t.word, "start": t.start, "end": t.end} for t in targets]}
    Path(a.output).write_text(json.dumps(out, indent=1), encoding="utf-8")
    from collections import Counter
    print(info, Counter(t.timing for t in targets), file=sys.stderr)


def _bar(db: float) -> str:
    return "#" * int(max(0.0, db + 60) / 2.5)


def cmd_show(a) -> None:
    ev = json.loads(Path(a.evidence).read_text(encoding="utf-8"))
    ids = set(int(x) for x in a.ids.split(",")) if a.ids else None
    audio = closepass.FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None) if a.env else None
    for t in ev["targets"]:
        if ids is not None and t["id"] not in ids:
            continue
        if a.timing and t["timing"] != a.timing:
            continue
        cue = t["cue"]["text"] if t["cue"] else ""
        print(f"#{t['id']} {t['label']!r} [{t['origin']}] expect {t['expect']} cue={cue!r}")
        for k, v in t["evidence"].items():
            print(f"     {k}: {v}")
        print(f"   -> {t['timing']} word={t['word']} mute=[{t['start']}, {t['end']}]")
        if audio is not None:
            c = t["word"] or [t["start"], t["end"]]
            lo, hi = c[0] - 0.6, c[1] + 0.6
            fc = align.envelope(audio.window(lo, hi, "fc"), 0.04)
            mx = align.envelope(audio.window(lo, hi, "mix"), 0.04)
            for i in range(len(fc)):
                print(f"      {lo + i * 0.04:9.2f} fc{fc[i]:6.1f} mx{mx[i]:6.1f} {_bar(fc[i])}")


def cmd_mutetest(a) -> None:
    """For each truth word: silence [start, end] in a +-4 s window of the mix (and of the centre) and
    ask Whisper whether the word is still there; also the window unmuted (control)."""
    from cleanfilter.closepass import whisper_windows, related
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    rows = [r for r in truth["words"] if r["film"] == a.film]
    audio = closepass.FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None)
    wl = WordList.load(None, None)

    class Muted:
        def __init__(self, base, cuts):
            self.base, self.cuts = base, cuts
            self.has_centre = base.has_centre
            self.duration = base.duration

        def window(self, s, e, ch="mix"):
            x = self.base.window(s, e, ch).copy()
            for (ma, mb) in self.cuts:
                i0, i1 = int(max(0, (ma - s)) * 16000), int(max(0, (mb - s)) * 16000)
                x[i0:i1] = 0
            return x
    wins, keys = [], []
    for r in rows:
        a0, b0 = r["start"] - 4.0, r["end"] + 4.0
        wins.append((a0, b0, "mix"))
        keys.append((r["id"], "control"))
    res_c = whisper_windows(audio, wins, backend=a.backend, model=a.model)
    out = []
    muted = Muted(audio, [(r["start"], r["end"]) for r in rows])
    res_m = whisper_windows(muted, wins, backend=a.backend, model=a.model)
    for k, r in enumerate(rows):
        def heard(ws):
            return [(round(h["start"], 2), h["label"]) for h in match_words(ws, wl, 0, 0)
                    if h["end"] >= r["start"] - 1.0 and h["start"] <= r["end"] + 1.0
                    and (h["matched"] == r["entry"] or related(h["label"], r["label"]))]
        out.append({"id": r["id"], "label": r["label"], "control": heard(res_c[k]), "muted": heard(res_m[k])})
    Path(a.output).write_text(json.dumps(out, indent=1), encoding="utf-8")
    ctl = sum(1 for o in out if o["control"])
    still = sum(1 for o in out if o["muted"])
    print(f"{len(out)} words: heard in control {ctl}, still heard with the truth interval silenced {still}")
    for o in out:
        if o["muted"]:
            print("  still heard:", o)


def covers(seg_list, a, b):
    return any(float(s["start"]) <= a + 1e-6 and float(s["end"]) >= b - 1e-6 for s in seg_list)


def cmd_metrics(a) -> None:
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    rows = [r for r in truth["words"] if r["film"] == a.film]
    for p in a.segments:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        segs = [s for s in doc.get("segments", []) if s.get("action", "mute") in ("mute", "cut", "skip")
                and s.get("category", "profanity") == "profanity"]
        miss, partial, excess = [], [], []
        for r in rows:
            ov = [s for s in segs if float(s["end"]) > r["start"] and float(s["start"]) < r["end"]]
            if not ov:
                miss.append(r)
                continue
            if not covers(ov, r["start"], r["end"]):
                # a word may be covered by two touching segments
                lo = min(float(s["start"]) for s in ov)
                hi = max(float(s["end"]) for s in ov)
                if not (lo <= r["start"] and hi >= r["end"]):
                    partial.append((r, lo, hi))
                    continue
            lo = min(float(s["start"]) for s in ov)
            hi = max(float(s["end"]) for s in ov)
            excess.append(max(0.0, r["start"] - lo) + max(0.0, hi - r["end"]))
        print(f"{p}: {len(rows)} truth words, no mute {len(miss)}, partly covered {len(partial)}, "
              f"excess median {statistics.median(excess) if excess else 0:.2f}s worst {max(excess) if excess else 0:.2f}s")
        for r in miss:
            print(f"    MISSED #{r['id']} {r['label']} {r['start']}-{r['end']}")
        for r, lo, hi in partial:
            print(f"    PARTIAL #{r['id']} {r['label']} truth {r['start']}-{r['end']} muted {lo:.2f}-{hi:.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("evidence")
    q.add_argument("--mix", required=True)
    q.add_argument("--fc")
    q.add_argument("--subs", required=True)
    q.add_argument("--long")
    q.add_argument("--backend", default="whispercpp")
    q.add_argument("--model", default="large-v3-turbo")
    q.add_argument("--device", default="auto")
    q.add_argument("--cache", help="pickle file caching Whisper window results")
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(func=cmd_evidence)
    q = sp.add_parser("show")
    q.add_argument("evidence")
    q.add_argument("--ids")
    q.add_argument("--timing")
    q.add_argument("--env", action="store_true")
    q.add_argument("--mix")
    q.add_argument("--fc")
    q.set_defaults(func=cmd_show)
    q = sp.add_parser("mutetest")
    q.add_argument("--mix", required=True)
    q.add_argument("--fc")
    q.add_argument("--truth", required=True)
    q.add_argument("--film", required=True)
    q.add_argument("--backend", default="whispercpp")
    q.add_argument("--model", default="large-v3-turbo")
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(func=cmd_mutetest)
    q = sp.add_parser("metrics")
    q.add_argument("--truth", required=True)
    q.add_argument("--film", required=True)
    q.add_argument("--segments", nargs="+", required=True)
    q.set_defaults(func=cmd_metrics)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
