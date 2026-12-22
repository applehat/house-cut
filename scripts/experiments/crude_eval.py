"""Recall and false mutes of the crude-line pass against hand-made labels.

  python scripts/experiments/crude_eval.py deadpool-2016 "Deadpool.en.sdh.srt" [--local] [--save a.json] [--list]

Uses the language model from Settings or CLEANFILTER_LLM_* (this sends the subtitle text there), or with
--local only the local filter. Labels: tests/fixtures/crude_labels.json (cue numbers only, no dialogue;
counted from 0 over the cues of that exact subtitle file, which is checked by hash). Every cue is one of:
crude (must be muted), borderline (either answer is fine, reported separately), swear-only (has a listed
swear word, which the language pass mutes anyway) or clean.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cleanfilter import crude  # noqa: E402
from cleanfilter.profanity import parse_srt  # noqa: E402
from cleanfilter.wordlist import WordList, normalize  # noqa: E402


def text_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]


def kinds(texts: list[str], label: dict, wl: WordList) -> np.ndarray:
    out = []
    for i, t in enumerate(texts):
        n = [w for w in map(normalize, t.split()) if w]
        out.append("crude" if i in label["crude"] else "borderline" if i in label["borderline"] else
                   "none" if not n else "swear-only" if any(wl.match_at(n, k) for k in range(len(n))) else "clean")
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("film")
    ap.add_argument("subs")
    ap.add_argument("--labels", default=str(ROOT / "tests" / "fixtures" / "crude_labels.json"))
    ap.add_argument("--local", action="store_true", help="only the local filter")
    ap.add_argument("--save", help="write the filter's result (segments and info) to this JSON file")
    ap.add_argument("--list", action="store_true", help="print the missed and the falsely muted lines")
    a = ap.parse_args()
    label = json.loads(Path(a.labels).read_text(encoding="utf-8"))["films"][a.film]
    cues = parse_srt(Path(a.subs).read_text(encoding="utf-8", errors="replace"))
    texts = [crude.clean_line(c[2]) for c in cues]
    if text_hash(texts) != label["text_sha256_16"]:
        sys.exit(f"these are not the labelled subtitles ({len(texts)} cues; labels are for {label['cues']})")
    wl = WordList.load(str(ROOT / "config" / "profanity.txt"))
    kind = kinds(texts, label, wl)
    res = crude.detect(None, cues=[{"start": i, "end": i + 0.9, "text": c[2]} for i, c in enumerate(cues)],
                       use_llm=not a.local, wordlist=str(ROOT / "config" / "profanity.txt"),
                       terms=crude.Terms(ROOT / "config" / "crude-terms.txt"))      # cue number = "time"
    if a.save:
        Path(a.save).write_text(json.dumps(res, indent=1), encoding="utf-8")
    s = np.zeros(len(texts))
    for g in res["segments"]:
        s[int(g["crude"]["cue_span"][0])] = g["crude"]["score"]
    i = res["info"]
    print(f"judge: {i['judge']}, {i['elapsed_s']} s, {(i.get('llm') or {}).get('usage')}")
    if not a.local and i["judge"] == "local filter":
        print(f"NOT THE LANGUAGE MODEL: {i['llm_not_used']}")
    for what, th in (("muted", crude.MUTE_THRESHOLD), ("muted or for review", crude.REVIEW_THRESHOLD)):
        n = {k: (int((s[kind == k] >= th).sum()), int((kind == k).sum()))
             for k in ("crude", "clean", "borderline", "swear-only")}
        print(f"{what:20s} " + "  ".join(f"{k} {x}/{m} ({x / max(m, 1):.1%})" for k, (x, m) in n.items()))
    if a.list:
        for head, sel in (("MISSED", (kind == "crude") & (s < crude.MUTE_THRESHOLD)),
                          ("FALSE", (kind == "clean") & (s >= crude.MUTE_THRESHOLD))):
            print(head)
            for i in np.where(sel)[0]:
                print(f"  {i} {s[i]:.2f} {texts[i]}")


if __name__ == "__main__":
    main()
