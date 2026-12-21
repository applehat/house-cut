"""Re-run only the subtitle cross-check on a saved profanity detector JSON (needs its `words`).

    python recheck_subs.py PROFANITY.json SUBTITLES.srt [OUT.json]

Prints the clock offsets found, how many subtitle-only mutes remain and the longest mutes.
With OUT.json writes the profanity JSON with the new cross-check applied.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import profanity as P  # noqa: E402
from cleanfilter.segments import clamp, merge  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cues = P.parse_srt(Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace"))
words = [P.Word(w["start"], w["end"], P.normalize(w["word"]), w["word"]) for w in d["words"]]
wl = WordList.load()
pad = d["padding"]
whisper = [s for s in d["segments"] if not s.get("subtitle_only")]
# the saved whisper segments were built with the older word ends; rebuild them from the words
whisper = clamp(merge(P.match_words(words, wl, pad["before"], pad["after"]), gap=0.05), d["duration"])
off = P.estimate_sub_offsets(cues, words)
print("clock offsets per 300 s block:", dict(sorted(off.estimates.items())))
sw = P.words_from_cues(cues, off, P.SPEECH_CHARS_PER_S if off.estimates else None)
sub_hits = clamp(merge(P.match_words(sw, wl, pad["before"], pad["after"])), d["duration"])
extra = []
for h in sub_hits:
    if not P._heard_nearby(h, whisper):
        h = dict(h); h.pop("cue_span", None); h["confidence"] = 0.4; h["subtitle_only"] = True; extra.append(h)
print(f"whisper hits {len(whisper)}, subtitle hits {len(sub_hits)}, subtitle-only {len(extra)}")
allh = sorted(whisper + extra, key=lambda s: s["start"])
print("mutes over 2 s:", [(round(s['start'], 1), round(s['end'] - s['start'], 1), s['label']) for s in allh if s['end'] - s['start'] > 2])
if len(sys.argv) > 3:
    d["segments"] = allh
    Path(sys.argv[3]).write_text(json.dumps(d, indent=1), encoding="utf-8")
