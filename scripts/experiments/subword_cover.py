"""Old vs new per subtitle word: where the close pass located each subtitle word (the word itself when
it was pinned down, else its line), does a mute of another analysis cover it, partly cover it, or miss it?

    python subword_cover.py new.profanity.json old1.json [old2.json ...]
"""
import json
import sys
from pathlib import Path


def main() -> None:
    new = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rows = new["close_pass"]["reconcile"]["words"]
    for p in sys.argv[1:]:
        segs = [s for s in json.loads(Path(p).read_text(encoding="utf-8"))["segments"]
                if s.get("action", "mute") in ("mute", "cut", "skip")]
        miss, part, ok = [], [], 0
        for r in rows:
            a, b = r["word"] if r.get("word") else r["cue_span"]
            ov = [s for s in segs if float(s["end"]) > a and float(s["start"]) < b]
            if not ov:
                miss.append(r)
            elif r.get("word") and not (min(float(s["start"]) for s in ov) <= a + 1e-3 and max(float(s["end"]) for s in ov) >= b - 1e-3):
                part.append(r)
            else:
                ok += 1
        print(f"{Path(p).name}: {len(rows)} subtitle words ({sum(1 for r in rows if r.get('word'))} located to the word): "
              f"no mute {len(miss)}, word partly uncovered {len(part)}, covered {ok}")
        for r in miss[:8]:
            print(f"    no mute: {r['label']!r} at {(r['word'] or r['cue_span'])[0]:.2f} ({r['timing']})")


if __name__ == "__main__":
    main()
