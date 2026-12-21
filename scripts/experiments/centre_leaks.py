"""Why does centre-aware muting leave more words than full muting? (docs/multipass-report.md)

    python centre_leaks.py VIDEO REVIEW.json VERIFY_ALL.json VERIFY_CENTRE.json OUT.json [--stream N]

Measures the level of the other channels relative to the centre in every mute (centre.plan without the
transcription), saves the per-window levels, and lists for the words that only the centre-aware check
still hears (not in the all-channel check) at what level ratio their mute lies, and how many mutes each
threshold would silence on every channel.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import centre, media  # noqa: E402
from cleanfilter.segments import merge  # noqa: E402

video, review, va, vc, out = sys.argv[1:6]
stream = int(sys.argv[sys.argv.index("--stream") + 1]) if "--stream" in sys.argv else media.pick_audio_stream(video)
doc = json.loads(Path(review).read_text(encoding="utf-8"))
mutes = merge([{"start": s["start"], "end": s["end"], "action": "mute"} for s in doc["segments"] if s["action"] == "mute"], gap=0.0)
pl = centre.plan(Path(video), stream, mutes, transcribe=False)
wins = pl["windows"]
Path(out).write_text(json.dumps(wins), encoding="utf-8")
A, C = (json.loads(Path(p).read_text(encoding="utf-8"))["items"] for p in (va, vc))
near = lambda i, items: any(abs(i["start"] - j["start"]) < 2 for j in items)  # noqa: E731
extra = [i for i in C if not near(i, A)]


def win_of(i):
    best = None
    for w in wins:
        if w["start"] - 1.5 <= i["end"] and i["start"] <= w["end"] + 1.5:
            if best is None or abs(w["start"] - i["start"]) < abs(best["start"] - i["start"]):
                best = w
    return best


print("words only the centre-aware check hears:", len(extra))
for i in extra:
    w = win_of(i)
    print(f"  {i['start']:8.1f} {str(i['word'])[:16]:16s} {i['kind']:5s} ratio {w['ratio_db'] if w else None} dB  centre {w['centre_db'] if w else None}")
ratios = [w["ratio_db"] for w in wins if w["centre_db"] > -70]
for thr in (-12, -15, -18, -20, -24, -30):
    flagged = sum(1 for r in ratios if r > thr)
    caught = sum(1 for i in extra if (win_of(i) or {}).get("ratio_db", -99) > thr)
    print(f"threshold {thr:4d} dB: silences every channel in {flagged}/{len(ratios)} mutes, would catch {caught}/{len(extra)} of those words")
