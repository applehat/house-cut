"""Multi-pass transcription experiments (audio only). See docs/multipass-report.md.

    python scripts/experiments/multipass.py WORKDIR VIDEO [--sub-index N] STEP [STEP...]

Steps (each caches its result as JSON in WORKDIR, so re-running only does what is missing):
  prep       extract audio (full mix, centre channel) and the reference subtitles
  baseline   a. one pass with the default model on the full mix + subtitle cross-check
  muted      b+e. mute the baseline's mute list with ffmpeg and transcribe again: hits far from
             a mute are *new* words (b), hits/words at the edges of a mute are *leaks* (e)
  model:NAME c. a different whisper.cpp model on the original audio (e.g. model:large-v3)
  centre     d. transcribe the centre channel only
  vocals     d. transcribe a separated vocal stem (needs WORKDIR/vocals.wav, see README of report)
  score      compare every pass against the subtitles and write WORKDIR/summary.json

Scoring ground truth: cues of the reference subtitle track whose text contains a listed
word/phrase ("subtitle hits"). A pass "recovers" a baseline miss when it has a hit within 2 s.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from cleanfilter import media, whispercpp  # noqa: E402
from cleanfilter.profanity import match_words, parse_srt, words_from_cues  # noqa: E402
from cleanfilter.segments import clamp, merge  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

PAD_B, PAD_A = 0.08, 0.12
NEAR = 2.0


def sh(cmd):
    subprocess.run(cmd, check=True)


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def jsave(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def transcribe(wav: Path, model: str, vad=True):
    t0 = time.time()
    words, meta = whispercpp.transcribe(wav, model, language="en", vad=vad)
    return words, {"model": model, "device": meta["device"], "elapsed_s": round(time.time() - t0, 1),
                   "transcribe_s": meta["transcribe_s"]}


def pad_end(word_end, pad_after, next_start):
    """Experiment (negative result, see docs/multipass-report.md): stop the end padding where the next
    word starts. It made the leaks much worse, so the product does not do this."""
    end = word_end + pad_after
    if next_start is not None and next_start >= word_end - 1e-6:
        end = min(end, max(word_end + min(pad_after, 0.12), next_start + 0.05))
    return end


def hits_of(words, wl):
    return merge(match_words(words, wl, PAD_B, PAD_A), gap=0.05)


def words_json(words):
    return [[round(w.start, 3), round(w.end, 3), w.raw] for w in words]


def mute_filter(segs, path: Path):
    parts = [f"volume=enable='between(t,{s['start']:.3f},{s['end']:.3f})':volume=0" for s in segs]
    path.write_text(",\n".join(parts), encoding="utf-8")


def run_pass(work: Path, name: str, wav: Path, model: str, wl, dur, vad=True):
    out = work / f"pass-{name}.json"
    if out.exists():
        return jload(out)
    words, info = transcribe(wav, model, vad)
    h = clamp(hits_of(words, wl), dur)
    res = {"info": info, "hits": h, "words": words_json(words), "n_words": len(words)}
    jsave(out, res)
    return res


def main():
    args = sys.argv[1:]
    sub_index = 12
    if "--sub-index" in args:
        i = args.index("--sub-index")
        sub_index = int(args[i + 1])
        del args[i:i + 2]
    work, video, steps = Path(args[0]), Path(args[1]), args[2:]
    work.mkdir(parents=True, exist_ok=True)
    wl = WordList.load()
    dur = media.duration(video)
    full, centre, srt = work / "full.wav", work / "centre.wav", work / "ref.srt"

    for step in steps:
        if step == "prep":
            if not full.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:a:{media.pick_audio_stream(video)}", "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", str(full)])
            if not centre.exists():
                # 7.1 layout: FC is the dialogue channel
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:a:{media.pick_audio_stream(video)}", "-vn",
                    "-af", "pan=mono|c0=FC", "-ar", "16000", "-c:a", "pcm_s16le", str(centre)])
            if not srt.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:{sub_index}",
                    "-c:s", "srt", str(srt)])
        elif step == "baseline":
            r = run_pass(work, "baseline", full, "large-v3-turbo", wl, dur)
            print("baseline hits", len(r["hits"]), r["info"])
        elif step == "muted":
            base = jload(work / "pass-baseline.json")
            cues = parse_srt(srt.read_text(encoding="utf-8", errors="replace"))
            sw = words_from_cues(cues)
            sub_hits = clamp(merge(match_words(sw, wl, PAD_B, PAD_A)), dur)
            mutes = list(base["hits"])
            for h in sub_hits:  # the real pipeline also mutes the subtitle-only suggestions
                if not any(m["start"] - NEAR <= h["end"] and h["start"] <= m["end"] + NEAR for m in base["hits"]):
                    mutes.append(h)
            mutes.sort(key=lambda m: m["start"])
            flt = work / "mute.filter"
            mute_filter(mutes, flt)
            muted = work / "muted.wav"
            if not muted.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(full), "-filter_script:a", str(flt),
                    "-c:a", "pcm_s16le", str(muted)])
            jsave(work / "mutes.json", mutes)
            r = run_pass(work, "muted", muted, "large-v3-turbo", wl, dur)
            print("muted-pass hits", len(r["hits"]), r["info"])
        elif step.startswith("padg:"):
            # padg:0.08:0.4 -- as pad:, but the end padding stops where the next word starts (pad_end)
            pb, pa = (float(x) for x in step.split(":")[1:3])
            base = jload(work / "pass-baseline.json")
            starts = sorted(w[0] for w in base["words"])
            import bisect
            mutes = []
            for h in base["hits"]:
                k = bisect.bisect_left(starts, h["word_end"] - 1e-6)
                nxt = starts[k] if k < len(starts) else None
                mutes.append({"start": max(0.0, h["word_start"] - pb), "end": pad_end(h["word_end"], pa, nxt)})
            name = f"padg-{pb}-{pa}"
            flt = work / f"{name}.filter"
            mute_filter(mutes, flt)
            wav = work / f"{name}.wav"
            if not wav.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(full), "-filter_script:a", str(flt),
                    "-c:a", "pcm_s16le", str(wav)])
            r = run_pass(work, name, wav, "large-v3-turbo", wl, dur)
            leaks = [h for h in r["hits"] if any(h["start"] - 1.5 <= m["end"] and m["start"] <= h["end"] + 1.5
                                                 for m in mutes)]
            print(f"{name}: {len(r['hits'])} hits after muting {len(mutes)} baseline hits; "
                  f"{len(leaks)} within 1.5 s of a mute")
        elif step.startswith("pad:"):
            # pad:0.25:0.3 -- mute only the baseline's own hits with different padding and count what
            # whisper still hears within 1.5 s of those mutes (the leakage rate for that padding)
            pb, pa = (float(x) for x in step.split(":")[1:3])
            base = jload(work / "pass-baseline.json")
            mutes = [{"start": max(0.0, h["word_start"] - pb), "end": h["word_end"] + pa} for h in base["hits"]]
            name = f"pad-{pb}-{pa}"
            flt = work / f"{name}.filter"
            mute_filter(mutes, flt)
            wav = work / f"{name}.wav"
            if not wav.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(full), "-filter_script:a", str(flt),
                    "-c:a", "pcm_s16le", str(wav)])
            r = run_pass(work, name, wav, "large-v3-turbo", wl, dur)
            leaks = [h for h in r["hits"] if any(h["start"] - 1.5 <= m["end"] and m["start"] <= h["end"] + 1.5
                                                 for m in mutes)]
            print(f"{name}: {len(r['hits'])} hits after muting {len(mutes)} baseline hits; "
                  f"{len(leaks)} within 1.5 s of a mute")
        elif step.startswith("iter"):
            # iter2, iter3...: mute (all previous mutes + every hit found in the previous muted pass),
            # transcribe again. Shows whether re-muting what a verification pass still hears converges.
            n = int(step[4:])
            prev = "muted" if n == 2 else f"iter{n - 1}"
            mutes = jload(work / ("mutes.json" if n == 2 else f"mutes-iter{n - 1}.json"))
            hs = jload(work / f"pass-{prev}.json")["hits"]
            mutes = sorted(mutes + hs, key=lambda m: m["start"])
            jsave(work / f"mutes-iter{n}.json", mutes)
            flt = work / f"mute-iter{n}.filter"
            mute_filter(mutes, flt)
            wav = work / f"iter{n}.wav"
            if not wav.exists():
                sh(["ffmpeg", "-v", "error", "-y", "-i", str(full), "-filter_script:a", str(flt),
                    "-c:a", "pcm_s16le", str(wav)])
            r = run_pass(work, f"iter{n}", wav, "large-v3-turbo", wl, dur)
            print(f"iter{n} hits", len(r["hits"]), r["info"])
        elif step.startswith("model:"):
            name = step.split(":", 1)[1]
            r = run_pass(work, f"model-{name}", full, name, wl, dur)
            print(name, "hits", len(r["hits"]), r["info"])
        elif step == "centre":
            r = run_pass(work, "centre", centre, "large-v3-turbo", wl, dur)
            print("centre hits", len(r["hits"]), r["info"])
        elif step == "vocals":
            v = work / "vocals.wav"
            r = run_pass(work, "vocals", v, "large-v3-turbo", wl, dur)
            print("vocals hits", len(r["hits"]), r["info"])
        elif step == "score":
            score(work, srt, wl, dur)
        else:
            raise SystemExit(f"unknown step {step}")


def near(a, b, tol=NEAR):
    return a["start"] - tol <= b["end"] and b["start"] <= a["end"] + tol


def score(work: Path, srt: Path, wl, dur):
    cues = parse_srt(srt.read_text(encoding="utf-8", errors="replace"))
    sub_hits = clamp(merge(match_words(words_from_cues(cues), wl, PAD_B, PAD_A)), dur)
    base = jload(work / "pass-baseline.json")
    bh = base["hits"]
    misses = [s for s in sub_hits if not any(near(s, h) for h in bh)]
    spurious = [h for h in bh if not any(near(h, s, 3.0) for s in sub_hits)]
    summary = {"subtitle_hits": len(sub_hits), "baseline_hits": len(bh), "baseline_info": base["info"],
               "baseline_misses_vs_subs": len(misses), "baseline_not_in_subs": len(spurious),
               "passes": {}}
    for p in sorted(work.glob("pass-*.json")):
        name = p.stem[5:]
        if name == "baseline":
            continue
        r = jload(p)
        hs = r["hits"]
        new = [h for h in hs if not any(near(h, b) for b in bh)]
        new_in_subs = [h for h in new if any(near(h, s, 3.0) for s in sub_hits)]
        recovered = [m for m in misses if any(near(m, h) for h in hs)]
        e = {"hits": len(hs), "info": r["info"], "new_vs_baseline": len(new),
             "new_confirmed_by_subs": len(new_in_subs),
             "new_unconfirmed": [{"start": round(h["start"], 2), "label": h["label"]} for h in new
                                 if h not in new_in_subs],
             "baseline_misses_recovered": len(recovered),
             "lost_vs_baseline": len([b for b in bh if not any(near(b, h) for h in hs)])}
        if name == "muted":
            mutes = jload(work / "mutes.json")
            leak = [h for h in hs if any(h["start"] - 1.5 <= m["end"] and m["start"] <= h["end"] + 1.5 for m in mutes)]
            e["leaks_near_a_mute"] = [{"start": round(h["start"], 2), "label": h["label"]} for h in leak]
            e["new_far_from_mutes"] = e["new_vs_baseline"] - len(leak)
            # any speech left inside / at the edge of a mute (catches partial words the list misses)
            edge = []
            for w in r["words"]:
                for m in mutes:
                    if m["start"] - 0.25 <= w[1] and w[0] <= m["end"] + 0.25:
                        edge.append({"t": w[0], "w": w[2], "mute": [round(m["start"], 2), round(m["end"], 2)]})
                        break
            e["words_at_mutes"] = edge
        summary["passes"][name] = e
    summary["misses"] = [{"start": round(m["start"], 2), "label": m["label"]} for m in misses]
    summary["baseline_not_in_subs_list"] = [{"start": round(h["start"], 2), "label": h["label"],
                                             "conf": h["confidence"]} for h in spurious]
    jsave(work / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("misses", "baseline_not_in_subs_list")},
                     indent=1)[:6000])


if __name__ == "__main__":
    main()
