"""Recall and false mutes of the crude-line filter against hand-made labels.

  python scripts/experiments/crude_eval.py deadpool-2016 "Deadpool.en.sdh.srt" [--scores s.npz] [--no-terms] [--list]

Labels: tests/fixtures/crude_labels.json (cue numbers only, no dialogue; counted from 0 over the cues of
that exact subtitle file, which is checked by hash). Every cue is one of: crude (must be muted),
borderline (either answer is fine, reported separately), swear-only (has a listed swear word, which the
language pass mutes anyway) or clean. --scores saves the model's answers, so thresholds and the term
list can be tried again without the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cleanfilter import crude  # noqa: E402
from cleanfilter.profanity import parse_srt  # noqa: E402
from cleanfilter.subclean import SubstitutionMap  # noqa: E402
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
    ap.add_argument("--scores", help="npz with the model's answers: read when it exists, else written")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-terms", action="store_true", help="without config/crude-terms.txt")
    ap.add_argument("--list", action="store_true", help="print the missed and the falsely muted lines")
    a = ap.parse_args()
    label = json.loads(Path(a.labels).read_text(encoding="utf-8"))["films"][a.film]
    cues = parse_srt(Path(a.subs).read_text(encoding="utf-8", errors="replace"))
    texts = [crude.clean_line(c[2]) for c in cues]
    if text_hash(texts) != label["text_sha256_16"]:
        sys.exit(f"these are not the labelled subtitles ({len(texts)} cues; labels are for {label['cues']})")
    wl = WordList.load(str(ROOT / "config" / "profanity.txt"))
    kind = kinds(texts, label, wl)
    terms = crude.Terms(ROOT / "config" / "crude-terms.txt")
    tier = [None if a.no_terms else terms.find(t)[0] for t in texts]
    if a.scores and Path(a.scores).exists():
        z = np.load(a.scores)
        toxic, judged = z["toxic"], {q: z[q] for q in z.files if q != "toxic"}
    else:
        from cleanfilter.linejudge import LineJudge
        soft = SubstitutionMap.load(str(ROOT / "config" / "subtitle-substitutions.txt"))
        toxic = np.asarray(crude.Scorer(device="cpu").score([crude.soften(t, wl, soft) for t in texts]))
        t0 = time.time()
        judge = LineJudge(a.device)
        # every line gets every question, so that saved answers fit any term list
        judged = crude.judge_lines(texts, judge, np.ones(len(texts), bool))
        print(f"model: {time.time() - t0:.0f} s on {judge.device}")
        if a.scores:
            np.savez(a.scores, toxic=toxic, **judged)
    prior = np.array([bool(t) for t in tier]) | (toxic >= 0.05)
    asked = (judged["rubric"] >= crude.SKIP_BELOW) | prior      # what the filter itself would have asked
    judged = {q: v if q == "rubric" else np.where(asked, v, np.nan) for q, v in judged.items()}
    s = np.asarray(crude.combine(judged, toxic, tier))
    for name, score in (("classifier only (old)", toxic), ("this filter", s)):
        for what, th in (("muted", crude.MUTE_THRESHOLD), ("muted or for review", crude.REVIEW_THRESHOLD)):
            n = {k: (int((score[kind == k] >= th).sum()), int((kind == k).sum()))
                 for k in ("crude", "clean", "borderline", "swear-only")}
            print(f"{name:22s} {what:20s} " + "  ".join(f"{k} {x}/{m} ({x / max(m, 1):.1%})" for k, (x, m) in n.items()))
    if a.list:
        for head, sel in (("MISSED", (kind == "crude") & (s < crude.MUTE_THRESHOLD)),
                          ("FALSE", (kind == "clean") & (s >= crude.MUTE_THRESHOLD))):
            print(head)
            for i in np.where(sel)[0]:
                print(f"  {i} {s[i]:.2f} {texts[i]}")


if __name__ == "__main__":
    main()
