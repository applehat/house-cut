"""Subtitle handling for rendered editions.

* collect embedded text subtitle streams and sidecar .srt/.vtt files
* clean profane words/phrases as the review says (subclean: *****, clean words, removal)
* drop cues that fall inside cut ranges, clip cues that partly overlap a cut,
  and retime the rest onto the cut timeline
* write SRT (for embedding in the MKV and as sidecars named like the edition)
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from . import media, subclock
from .profanity import TEXT_SUB_CODECS, _ts
from .wordlist import WordList, normalize

SIDE_EXTS = (".srt", ".vtt")


def parse_cues(text: str) -> list[dict]:
    """Parse SRT/VTT into cues keeping line breaks."""
    text = text.replace("\r", "").replace("\ufeff", "")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.split("\n")]
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->", 1)
        body = "\n".join(l for l in lines[idx + 1:]).strip("\n")
        try:
            cues.append({"start": _ts(a), "end": _ts(b), "text": body})
        except ValueError:
            continue
    return cues


def _fmt(t: float) -> str:
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[dict]) -> str:
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{_fmt(c['start'])} --> {_fmt(c['end'])}\n{c['text']}\n")
    return "\n".join(out)


def find_sidecars(video: Path) -> list[tuple[Path, str | None]]:
    """Sidecars belonging to this video: <stem>.srt, <stem>.en.srt, <stem>.eng.forced.srt..."""
    stem = video.stem
    found = []
    for p in sorted(video.parent.iterdir()):
        if p.suffix.lower() not in SIDE_EXTS or not p.is_file():
            continue
        if p.stem == stem:
            found.append((p, None))
        elif p.stem.startswith(stem + "."):
            tag = p.stem[len(stem) + 1:]
            lang = tag.split(".")[0].lower()
            found.append((p, lang))
    return found


def _lang3(lang: str | None) -> str | None:
    if not lang:
        return None
    lang = lang.lower()
    two2three = {"en": "eng", "es": "spa", "fr": "fre", "de": "ger", "it": "ita", "pt": "por",
                 "nl": "dut", "ja": "jpn", "zh": "chi", "ko": "kor", "ru": "rus", "sv": "swe",
                 "no": "nor", "da": "dan", "fi": "fin", "pl": "pol"}
    return two2three.get(lang, lang)


def lang2(lang: str | None) -> str | None:
    """Two-letter code for sidecar names (Plex reads name.en.srt / name.en.forced.srt)."""
    if not lang:
        return None
    lang = lang.lower()
    three2two = {"eng": "en", "spa": "es", "fre": "fr", "fra": "fr", "ger": "de", "deu": "de", "ita": "it",
                 "por": "pt", "dut": "nl", "nld": "nl", "jpn": "ja", "chi": "zh", "zho": "zh", "kor": "ko",
                 "rus": "ru", "swe": "sv", "nor": "no", "dan": "da", "fin": "fi", "pol": "pl"}
    return three2two.get(lang, lang)


def collect_sources(video: Path) -> tuple[list[dict], list[dict]]:
    """Return (text subtitle sources, skipped bitmap/unsupported streams)."""
    sources, skipped = [], []
    for s in media.streams(video, "subtitle"):
        codec = s.get("codec_name")
        tags = s.get("tags", {})
        if codec in TEXT_SUB_CODECS:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "s.srt"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", f"0:{s['index']}",
                                "-c:s", "srt", str(out)], check=True)
                text = out.read_text(encoding="utf-8", errors="replace")
            sources.append({"origin": f"embedded:{s['index']}", "language": tags.get("language"),
                            "title": tags.get("title"), "cues": parse_cues(text),
                            "forced": bool(s.get("disposition", {}).get("forced")),
                            "default": bool(s.get("disposition", {}).get("default"))})
        else:
            skipped.append({"origin": f"embedded:{s['index']}", "codec": codec,
                            "reason": "image-based subtitles cannot be retimed/masked as text"})
    for p, lang in find_sidecars(video):
        sources.append({"origin": f"sidecar:{p.name}", "language": _lang3(lang), "title": None,
                        "cues": parse_cues(p.read_text(encoding="utf-8", errors="replace")),
                        "forced": "forced" in p.name.lower(), "default": False})
    # drop sidecar duplicates of an embedded track (same cue count and same text)
    def sig(src):
        return [c["text"].strip() for c in src["cues"]]
    embedded = [sig(s) for s in sources if s["origin"].startswith("embedded")]
    deduped = []
    for s in sources:
        if s["origin"].startswith("sidecar") and sig(s) in embedded:
            skipped.append({"origin": s["origin"], "reason": "duplicate of an embedded subtitle track"})
            continue
        deduped.append(s)
    return deduped, skipped


# ---------------------------------------------------------------- masking
_TOKEN = re.compile(r"\S+")
_TAG = re.compile(r"<[^>]+>|\{[^}]*\}")


def mask_text(text: str, wl: WordList, mask_char: str = "*") -> tuple[str, int]:
    """Replace listed words/phrases with mask characters, keeping punctuation/tags."""
    count = 0
    out_lines = []
    for line in text.split("\n"):
        spans = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(line)]
        # tokens that are only tags are ignored for matching
        idx = [i for i, (_, _, tok) in enumerate(spans) if normalize(_TAG.sub("", tok))]
        norm = [normalize(_TAG.sub("", spans[i][2])) for i in idx]
        mask_tokens: set[int] = set()
        i = 0
        while i < len(norm):
            m = wl.match_at(norm, i)
            if m:
                n, _e = m
                mask_tokens.update(idx[i:i + n])
                count += 1
                i += n
            else:
                i += 1
        if not mask_tokens:
            out_lines.append(line)
            continue
        chars = list(line)
        for ti in mask_tokens:
            a, b, tok = spans[ti]
            in_tag = False
            for k in range(a, b):
                if chars[k] in "<{":
                    in_tag = True
                if not in_tag and chars[k].isalnum():
                    chars[k] = mask_char
                if chars[k] in ">}":
                    in_tag = False
        out_lines.append("".join(chars))
    return "\n".join(out_lines), count


# ---------------------------------------------------------------- retiming
def removed_before(t: float, cuts: list[dict]) -> float:
    """Net seconds removed before t: cut time minus any time inserted at a cut ("insert", e.g. a
    bridge card), counted once t is at or past the end of that cut."""
    r = 0.0
    for c in cuts:
        if c["start"] >= t:
            break
        r += min(t, c["end"]) - c["start"]
        if t >= c["end"]:
            r -= float(c.get("insert") or 0.0)
    return r


def retime_cues(cues: list[dict], cuts: list[dict], min_dur: float = 0.3) -> tuple[list[dict], dict]:
    cuts = sorted(cuts, key=lambda c: c["start"])
    stats = {"dropped_in_cut": 0, "clipped": 0}
    out = []
    for c in cues:
        a, b = c["start"], c["end"]
        # subtract cuts from [a, b]
        pieces = [(a, b)]
        for cut in cuts:
            new = []
            for x, y in pieces:
                if cut["end"] <= x or cut["start"] >= y:
                    new.append((x, y))
                    continue
                if cut["start"] > x:
                    new.append((x, cut["start"]))
                if cut["end"] < y:
                    new.append((cut["end"], y))
            pieces = new
        if not pieces:
            stats["dropped_in_cut"] += 1
            continue
        if len(pieces) != 1 or pieces[0] != (a, b):
            stats["clipped"] += 1
        # a cue split by a cut keeps its longest remaining piece
        x, y = max(pieces, key=lambda p: p[1] - p[0])
        na, nb = x - removed_before(x, cuts), y - removed_before(y, cuts)
        if nb - na < min_dur:
            if cuts and (b - a) > (y - x):
                stats["dropped_in_cut"] += 1
                continue
            nb = na + min_dur
        d = dict(c)
        d["start"], d["end"] = na, nb
        out.append(d)
    return out, stats


def process_sources(video: Path, cuts: list[dict], wl: WordList | None, mask: bool = True,
                    segments: list[dict] | None = None, style: str = "stars",
                    subs_map=None, sources: tuple | None = None, forced: bool = True,
                    transcript: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Collect text subtitle tracks, clean them as the review says (see subclean), then retime.

    segments are the review segments (including "keep" ones) on the original timeline; cleaning
    happens before retiming so subtitle and segment times are comparable. cuts may carry an
    "insert" (bridge-card seconds added back at that cut, see cutplan.retime_cuts).
    sources: (sources, skipped) from an earlier collect_sources() call, to avoid reading again.
    forced: also add a generated forced track with the cleaned lines that long mutes (runs of
    swearing, whole-line mutes) silence, so the dialogue is still there as text (add_forced_track).
    transcript: the review's saved transcript; every track is first put on the film's clock with it
    (subclock), because the segments are timed on the audio and a subtitle file can drift by seconds.
    """
    from .subclean import Cleaner
    sources, skipped = sources if sources and sources[0] is not None else collect_sources(video)
    cleaner = Cleaner(segments or [], wl, style, subs_map) if mask else None
    sources = [s for s in sources if not s.get("generated")]
    for src in sources:
        src.setdefault("raw_cues", src["cues"])
        if "clock" not in src:
            src["raw_cues"], src["clock"] = subclock.shift_cues(src["raw_cues"], transcript)
        src["cues"] = src["raw_cues"]
        n_in = len(src["cues"])
        clean_stats: dict = {}
        cues = src["cues"]
        if cleaner is not None:
            cues, clean_stats = cleaner.clean(cues)
        cues, st = retime_cues(cues, cuts)
        src["cues"] = cues
        src["stats"] = {"input_cues": n_in, **st, "masked_words": clean_stats.get("masked_words", 0),
                        **{k: v for k, v in clean_stats.items() if k != "masked_words"},
                        **({"clock": src["clock"]} if src["clock"] else {})}
    if forced and mask:
        add_forced_track(sources, segments, cleaner, cuts)
    return sources, skipped


# ---------------------------------------------------------------- forced track for long mutes
FORCED_MIN_MUTE = 1.5   # a language mute at least this long (a run, a whole-line mute) hides real dialogue
FORCED_TITLE = "English (muted lines)"


def long_mutes(segments: list[dict] | None, min_len: float = FORCED_MIN_MUTE) -> list[dict]:
    """Language mutes long enough that the viewer loses dialogue, not only a word."""
    from .subclean import segment_kind
    out = []
    for s in segments or []:
        if s.get("action") != "mute" or segment_kind(s) not in ("word", "manual", "sentence"):
            continue
        if float(s["end"]) - float(s["start"]) >= min_len:
            out.append(s)
    return out


def forced_cues(cues: list[dict], segments: list[dict] | None, min_len: float = FORCED_MIN_MUTE) -> list[dict]:
    """The (already cleaned) cues that a long mute silences: a cue belongs when the mute covers at
    least 0.3 s of it, or half of a shorter cue. Times stay on the timeline the cues are on."""
    mutes = long_mutes(segments, min_len)
    if not mutes:
        return []
    out = []
    for c in cues:
        a, b = float(c["start"]), float(c["end"])
        need = min(0.3, 0.5 * max(0.0, b - a))
        if any(min(b, float(m["end"])) - max(a, float(m["start"])) >= need for m in mutes):
            out.append(dict(c))
    return out


def add_forced_track(sources: list[dict], segments: list[dict] | None, cleaner, cuts: list[dict],
                     language: str | None = "eng", min_len: float = FORCED_MIN_MUTE) -> dict | None:
    """Build the forced track from the main full subtitle source (first non-forced one in `language`,
    else the first non-forced one): its cues cleaned like the full track, kept where a long mute
    hides the dialogue, retimed with the same cuts. Appends it to `sources` and returns it."""
    full = [s for s in sources if not s.get("forced") and s.get("raw_cues")]
    if not full:
        return None
    lang3 = _lang3(language) if language else None
    main = next((s for s in full if (s.get("language") or "").lower() in (lang3 or "", language or "")), full[0])
    cues = main["raw_cues"]
    if cleaner is not None:
        cues, _st = cleaner.clean(cues)
    picked = forced_cues(cues, segments, min_len)
    if not picked:
        return None
    picked, st = retime_cues(picked, cuts)
    if not picked:
        return None
    src = {"origin": f"forced:{main['origin']}", "language": main.get("language") or lang3 or "eng",
           "title": FORCED_TITLE, "cues": picked, "forced": True, "default": True, "generated": True,
           "stats": {"input_cues": len(cues), "forced_cues": len(picked), **st}}
    sources.append(src)
    return src
