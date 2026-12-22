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


def cmd_redecide(a) -> None:
    """Re-run the close pass's decision on stored evidence with other settings (no Whisper, no aligner),
    and write the resulting segments (merged) for `metrics`."""
    from cleanfilter.closepass import Alignment, Target
    for k in ("AGREE_TOL", "PAD_BEFORE", "PAD_AFTER", "BRACKET_PAD", "CTC_OK", "LINE_MARGIN", "STEADY_PAD"):
        v = getattr(a, k.lower())
        if v is not None:
            setattr(closepass, k, v)
    ev = json.loads(Path(a.evidence).read_text(encoding="utf-8"))
    audio = closepass.FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None)
    targets = []
    for r in ev["targets"]:
        t = Target(id=r["id"], entry=r["entry"], tier=r["tier"], label=r["label"], origin=r["origin"],
                   expect=tuple(r["expect"]), cue=r["cue"], heard=tuple(r["heard"]) if r["heard"] else None)
        e = r["evidence"]
        als = []
        for key, ch in (("ctc_centre", "fc"), ("ctc_mix", "mix")):
            if e.get(key):
                x = e[key]
                als.append(Alignment(ch, x[0], x[1], x[2], tuple(x[3]) if x[3] else None, tuple(x[4]) if x[4] else None))
        wins = [(h[0], h[1]) for key in ("whisper_centre", "whisper_mix") for h in e.get(key, [])]
        t.evidence = e
        closepass._decide(t, als, wins, audio)
        if t.timing == "line" and e.get("steady") and not a.no_steady:
            closepass._make_steady(t, tuple(e["steady"]))
        targets.append(t)
    segs = closepass.segments(targets, audio.duration)
    from collections import Counter
    print(Counter(t.timing for t in targets))
    rec = closepass.reconcile(targets, closepass.merge_segments(sorted(segs, key=lambda s: s["start"])))
    print("subtitle words", rec["subtitle_words"], "unmuted", len(rec["unmuted"]))
    Path(a.output).write_text(json.dumps({"segments": segs, "targets": [
        {"id": t.id, "label": t.label, "timing": t.timing, "word": t.word, "start": t.start, "end": t.end}
        for t in targets]}, indent=1), encoding="utf-8")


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
    """For each truth word (and each alternative interval of an unsure one): silence the interval in a
    window of the mix and count how often Whisper still hears the word inside the word's region
    (default: the interval +-1 s), against the same window unmuted (control). An interval holds the
    word when muting it lowers the count."""
    from cleanfilter.closepass import whisper_windows, related
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    rows = [r for r in truth["words"] if r["film"] == a.film]
    if a.ids:
        keep = {x for x in a.ids.split(",")}
        rows = [r for r in rows if str(r["id"]) in keep]
    audio = closepass.FilmAudio(Path(a.mix), Path(a.fc) if a.fc else None)
    wl = WordList.load(None, None)

    class Muted:
        """Hands out window k with cut k silenced (whisper_windows asks for the windows in order)."""
        def __init__(self, base, cuts):
            self.base, self.cuts, self.k = base, cuts, 0
            self.has_centre = base.has_centre
            self.duration = base.duration

        def window(self, s, e, ch="mix"):
            x = self.base.window(s, e, ch).copy()
            ma, mb = self.cuts[self.k]
            self.k += 1
            i0, i1 = int(max(0.0, ma - s) * 16000), int(max(0.0, mb - s) * 16000)
            x[i0:i1] = 0
            return x

    tests = []  # (row, tag, interval, region)
    for r in rows:
        ivs = [("truth", (r["start"], r["end"]))] if r.get("start") is not None else []
        ivs += [(f"alt{k}", tuple(x)) for k, x in enumerate(r.get("alts", []))]
        allx = [x for _, x in ivs]
        region = tuple(r.get("region") or (min(x[0] for x in allx) - 1.0, max(x[1] for x in allx) + 1.0))
        for tag, iv in ivs:
            tests.append((r, tag, iv, region))
    win = lambda reg: (reg[0] - 3.0, reg[1] + 3.0, a.channel)

    def heard(ws, r, region):
        return [(round(h["start"], 2), h["label"]) for h in match_words(ws, wl, 0, 0)
                if h["end"] >= region[0] and h["start"] <= region[1]
                and (h["matched"] == r["entry"] or related(h["label"], r["label"]))]
    regions = list(dict.fromkeys((str(r["id"]), reg) for r, _, _, reg in tests))
    res_c = whisper_windows(audio, [win(reg) for _, reg in regions], backend=a.backend, model=a.model)
    ctl = {k: res_c[i] for i, k in enumerate(regions)}
    res_m = whisper_windows(Muted(audio, [iv for _, _, iv, _ in tests]), [win(reg) for _, _, _, reg in tests],
                            backend=a.backend, model=a.model)
    out = []
    for (r, tag, iv, reg), wm in zip(tests, res_m):
        c = heard(ctl[(str(r["id"]), reg)], r, reg)
        m = heard(wm, r, reg)
        out.append({"id": r["id"], "label": r["label"], "test": tag, "interval": list(iv), "region": list(reg),
                    "control": c, "muted": m, "holds": len(m) < len(c), "unheard": not c})
        print(f"#{r['id']} {r['label']!r} {tag} {iv[0]:.2f}-{iv[1]:.2f}: control {len(c)} muted {len(m)}"
              f" -> {'HOLDS' if len(m) < len(c) else ('NOT HEARD IN CONTROL' if not c else 'still heard')} {m}")
        sys.stdout.flush()
    Path(a.output).write_text(json.dumps(out, indent=1), encoding="utf-8")
    t = [o for o in out if o["test"] == "truth"]
    print(f"{len(t)} truth intervals: hold {sum(o['holds'] for o in t)}, not heard in control "
          f"{sum(o['unheard'] for o in t)}, still heard {sum(1 for o in t if not o['holds'] and not o['unheard'])}")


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
    q.add_argument("--ids")
    q.add_argument("--channel", default="mix", choices=("mix", "fc"))
    q.add_argument("--backend", default="whispercpp")
    q.add_argument("--model", default="large-v3-turbo")
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(func=cmd_mutetest)
    q = sp.add_parser("redecide")
    q.add_argument("evidence")
    q.add_argument("--mix", required=True)
    q.add_argument("--fc")
    q.add_argument("--no-steady", action="store_true")
    for k in ("agree_tol", "pad_before", "pad_after", "bracket_pad", "ctc_ok", "line_margin", "steady_pad"):
        q.add_argument("--" + k.replace("_", "-"), dest=k, type=float)
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(func=cmd_redecide)

    q = sp.add_parser("metrics")
    q.add_argument("--truth", required=True)
    q.add_argument("--film", required=True)
    q.add_argument("--segments", nargs="+", required=True)
    q.set_defaults(func=cmd_metrics)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
