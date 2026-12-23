"""Clean subtitle text so it follows the owner's review.

A listed word in a subtitle cue is changed only when the review says to mute it:

* Language segments (profanity, any non-visual category, manual) are matched to subtitle words
  by word and time. Subtitle timing is approximate, so a segment claims matching words inside
  it, or else the nearest matching word within ``MATCH_TOLERANCE`` seconds. Words match when
  they are equal after normalising, one is a prefix of the other ("fuckin'" / "fucking"), or both
  hit the same wordlist entry ("shitswizzler" / "shitswhizzler"). One segment may
  claim several words (a merged "fuck, shit" segment, or one segment covering several cues).
  When several segments claim the same word, the closest one decides; a tie goes to "mute".
  - action "mute": the word is replaced (see styles below);
  - action "keep": the subtitle is left alone.
* A listed word with no segment nearby (the reviewer deleted it, or the analysis never looked
  for it) is still masked by default (``unmatched="mask"``): a child reading along should not
  see a word the analysis would have flagged. Set the segment to "keep" to show a word.
  (Analysis normally adds subtitle-only hits as segments at confidence 0.4, so this is rare.)
* Manual mute segments without a matching label mask the subtitle words spoken inside them
  (by estimated word time).
* "crude sentence" segments set to mute replace every cue they cover with ``[...]``.

Styles (per film in the review JSON ``"subtitles": {"style": ...}``, global default from
``$CLEANFILTER_SUBTITLE_STYLE``, else "stars"):

* ``stars``   - the word becomes ``*****`` (fixed length, punctuation kept)
* ``clean``   - a replacement from the editable substitution map (``subtitle-substitutions.txt``),
  with -s/-es/-ed/-er/-ing/-in' forms derived from the base word; ``*****`` if no entry
* ``playful`` - like clean, but the map's [playful] entries win ("What the french toast?")
* ``remove``  - the word is dropped and spacing/punctuation tidied

A segment's ``subtitle_text`` overrides the replacement for that segment ("" drops the word).
All times here are on the ORIGINAL timeline: clean first, then retime for cuts.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .wordlist import WordList, normalize

STYLES = ("stars", "clean", "playful", "remove")
DEFAULT_STYLE = "stars"
STYLE_ENV = "CLEANFILTER_SUBTITLE_STYLE"
STAR_MASK = "*****"
SENTENCE_MASK = "[...]"
CRUDE_CATEGORY = "crude sentence"
LINE_TOLERANCE = 10.0            # s: how far another subtitle track's clock may be from the judged one
VISUAL_CATEGORIES = {"nudity", "sex scene"}
MATCH_TOLERANCE = 3.5   # s between a segment and a subtitle word it may claim (Deadpool: median 0.8 s, max 3.3 s)
INSIDE_SLACK = 0.25     # s; words this close to a segment are all claimed by it


# ------------------------------------------------------------------ style
def default_style() -> str:
    s = (os.environ.get(STYLE_ENV) or "").strip().lower()
    return s if s in STYLES else DEFAULT_STYLE


def style_for(doc: dict | None, override: str | None = None) -> str:
    """CLI override > the film's review setting > global default."""
    per_film = ((doc or {}).get("subtitles") or {}).get("style")
    for cand in (override, per_film):
        if cand and str(cand).lower() in STYLES:
            return str(cand).lower()
    return default_style()


# ------------------------------------------------------------------ substitution map
def default_map_path() -> Path:
    env = os.environ.get("CLEANFILTER_SUBSTITUTIONS")
    if env:
        return Path(env)
    from .cli import config_dir
    p = config_dir() / "subtitle-substitutions.txt"
    if p.exists():
        return p
    from .wordlist import project_root
    return project_root() / "config" / "subtitle-substitutions.txt"


_VOWELS = set("aeiou")
# suffixes tried shortest first, so the longest stem (most specific entry) wins
_SUFFIXES = ("s", "es", "ed", "er", "in", "ers", "ing")


def _key(text: str) -> tuple[str, ...]:
    return tuple(t for t in (normalize(w) for w in text.split()) if t)


def _cvc(w: str) -> bool:
    """Short consonant-vowel-consonant word whose final consonant doubles (crud -> crudding)."""
    if len(w) < 3 or not w.isalpha():
        return False
    a, b, c = w[-3], w[-2], w[-1]
    groups = len(re.findall(r"[aeiou]+", w))
    return a not in _VOWELS and b in _VOWELS and c not in _VOWELS and c not in "wxy" and groups == 1


def add_suffix(word: str, suf: str) -> str:
    """English spelling for word + suffix, applied to the last word of a phrase."""
    head, _, last = word.rpartition(" ")
    pre = head + " " if head else ""
    if not last:
        return word
    if suf == "ers":
        return pre + add_suffix(last, "er") + "s"
    lw = last.lower()
    if suf in ("s", "es"):
        if re.search(r"(s|sh|ch|x|z)$", lw):
            out = last + "es"
        elif re.search(r"[^aeiou]y$", lw):
            out = last[:-1] + "ies"
        else:
            out = last + "s"
        return pre + out
    # vowel suffixes: ing, in, ed, er
    if lw.endswith("e") and not lw.endswith("ee"):
        out = last[:-1] + suf
    elif re.search(r"[^aeiou]y$", lw) and suf in ("ed", "er"):
        out = last[:-1] + "i" + suf
    elif _cvc(lw):
        out = last + last[-1] + suf
    else:
        out = last + suf
    return pre + out


def match_case(src: str, rep: str) -> str:
    letters = [c for c in src if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return rep.upper()
    if letters and letters[0].isupper():
        return rep[:1].upper() + rep[1:]
    return rep


@dataclass
class SubstitutionMap:
    """Editable 'word or phrase = replacement' map with [clean] and [playful] sections."""
    sections: dict[str, dict[tuple[str, ...], str]] = field(default_factory=lambda: {"clean": {}, "playful": {}})

    @classmethod
    def parse(cls, text: str) -> "SubstitutionMap":
        m = cls()
        sec = "clean"
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            h = re.fullmatch(r"\[([\w-]+)\]", line)
            if h:
                sec = h.group(1).lower()
                m.sections.setdefault(sec, {})
                continue
            if "=" not in line:
                continue
            k, v = (x.strip() for x in line.split("=", 1))
            key = _key(k)
            if key:
                m.sections.setdefault(sec, {})[key] = v
        return m

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SubstitutionMap":
        p = Path(path) if path else default_map_path()
        return cls.parse(p.read_text(encoding="utf-8")) if p.exists() else cls()

    def _order(self, playful: bool) -> list[dict]:
        return [self.sections.get("playful", {}), self.sections.get("clean", {})] if playful \
            else [self.sections.get("clean", {})]

    def phrases(self, playful: bool) -> list[tuple[tuple[str, ...], str]]:
        """Multi-word entries, longest first (playful ones before clean ones of the same length)."""
        seen, out = set(), []
        for sec in self._order(playful):
            for k, v in sec.items():
                if len(k) > 1 and k not in seen:
                    seen.add(k)
                    out.append((k, v))
        return sorted(out, key=lambda kv: -len(kv[0]))

    def word(self, norm: str, playful: bool = False) -> str | None:
        """Replacement for one normalized word: exact entry, else derived from a base entry."""
        for sec in self._order(playful):
            if (norm,) in sec:
                return sec[(norm,)]
            for suf in _SUFFIXES:
                if not norm.endswith(suf) or len(norm) - len(suf) < 3:
                    continue
                stem = norm[: -len(suf)]
                cands = [stem, stem + "e"]
                if len(stem) > 3 and stem[-1] == stem[-2]:
                    cands.append(stem[:-1])            # shitting -> shit
                if stem.endswith("i"):
                    cands.append(stem[:-1] + "y")      # -ies / -ied
                for c in cands:
                    if (c,) in sec:
                        return add_suffix(sec[(c,)], suf)
        return None

    def phrase(self, key: tuple[str, ...], playful: bool = False) -> str | None:
        if len(key) == 1:
            return self.word(key[0], playful)
        for sec in self._order(playful):
            if key in sec:
                return sec[key]
        return None


# ------------------------------------------------------------------ tokens
_TOKEN = re.compile(r"\S+")
_TAG = re.compile(r"<[^>]*>|\{[^}]*\}")
_EDGE = r"(?:<[^>]*>|\{[^}]*\}|[^\w<{])*"
_CORE = re.compile(rf"^({_EDGE})(.*?)({_EDGE})$", re.S)


@dataclass
class Tok:
    a: int      # core char span inside the cue text (tags/punctuation outside)
    b: int
    raw: str    # core text
    norm: str
    t0: float   # estimated time
    t1: float


def tokenize(text: str, start: float, end: float) -> list[Tok]:
    """Word tokens of a cue with estimated times (cue duration split by characters)."""
    raw = []
    for m in _TOKEN.finditer(text):
        cm = _CORE.match(m.group())
        core = cm.group(2)
        n = normalize(_TAG.sub("", core))
        if not n:
            continue
        a = m.start() + cm.start(2)
        raw.append((a, a + len(core), core, n))
    total = sum(len(r[2]) + 1 for r in raw) or 1
    dur = max(0.0, end - start)
    out, pos = [], 0
    for a, b, core, n in raw:
        w = len(core) + 1
        out.append(Tok(a, b, core, n, start + dur * pos / total, start + dur * (pos + w) / total))
        pos += w
    return out


def wordlist_hits(toks: list[Tok], wl: WordList | None) -> list[tuple[int, int]]:
    if wl is None:
        return []
    norm = [t.norm for t in toks]
    out, i = [], 0
    while i < len(norm):
        m = wl.match_at(norm, i)
        if m:
            out.append((i, i + m[0]))
            i += m[0]
        else:
            i += 1
    return out


# ------------------------------------------------------------------ segments
def segment_kind(s: dict) -> str | None:
    """'word' (language, matched by label), 'manual', 'sentence' or None (visual / not relevant)."""
    c = s.get("category") or "manual"
    if c in VISUAL_CATEGORIES:
        return None
    if c == CRUDE_CATEGORY:
        return "sentence"
    if c == "manual":
        return "manual"
    return "word"


def _label_keys(label: str | None) -> list[tuple[str, tuple[str, ...]]]:
    """(joined, tokens) for the whole label and for each comma-separated part: merged segments
    join labels with ', ' ('fuck, shit'), but a single label may contain a comma too ('Oh, God.')."""
    out: list[tuple[str, tuple[str, ...]]] = []
    text = str(label or "")
    for part in [text] + (text.split(",") if "," in text else []):
        toks = _key(part)
        k = "".join(toks)
        if k and k not in [o[0] for o in out]:
            out.append((k, toks))
    return out


def _related(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def _dist(t0: float, t1: float, s: dict) -> float:
    a, b = float(s["start"]), float(s["end"])
    return max(0.0, a - t1, t0 - b)


@dataclass
class _Claim:
    dist: float
    seg: dict


def _decide(claims: list[_Claim]) -> dict:
    best = min(c.dist for c in claims)
    near = [c for c in claims if c.dist <= best + 1e-6]
    mute = [c for c in near if c.seg.get("action") == "mute"]
    return (mute or near)[0].seg


def expand_parts(segments: list[dict]) -> list[dict]:
    """A joined language segment (overlapping word mutes, or a run of dense swearing, see closepass)
    lists its words in "parts"; match subtitle words against each part (its own label and time),
    with the segment's action. A reviewer's custom subtitle text stays on the segment itself."""
    out = []
    for s in segments:
        parts = s.get("parts")
        if not parts or segment_kind(s) != "word" or s.get("subtitle_text") is not None:
            out.append(s)
            continue
        for p in parts:
            d = {k: v for k, v in p.items() if k in ("start", "end", "label", "tier", "matched")}
            d.update({"action": s.get("action"), "category": s.get("category", "profanity"), "id": s.get("id")})
            out.append(d)
    return out


# ------------------------------------------------------------------ cleaning
@dataclass
class Cleaner:
    segments: list[dict]
    wl: WordList | None
    style: str = DEFAULT_STYLE
    subs: SubstitutionMap | None = None
    unmatched: str = "mask"          # "mask" | "keep": listed words with no segment nearby
    tolerance: float = MATCH_TOLERANCE

    def __post_init__(self):
        if self.style not in STYLES:
            raise ValueError(f"unknown subtitle style {self.style!r}; choose from {', '.join(STYLES)}")
        segs = [s for s in expand_parts(self.segments) if s.get("action") in ("mute", "keep") and segment_kind(s)]
        self._words = sorted((s for s in segs if segment_kind(s) in ("word", "manual")), key=lambda s: s["start"])
        self._sents = [s for s in segs if segment_kind(s) == "sentence" and s.get("action") == "mute"]
        self._line_cues: dict[tuple[float, float, str], dict] = {}
        self._line_found: set[int] = set()
        self._starts = [float(s["start"]) for s in self._words]
        self._maxlen = max((float(s["end"]) - float(s["start"]) for s in self._words), default=0.0)
        if self.subs is None and self.style in ("clean", "playful"):
            self.subs = SubstitutionMap.load()

    # -- helpers
    def _near(self, a: float, b: float) -> list[dict]:
        import bisect
        lo = bisect.bisect_left(self._starts, a - self.tolerance - self._maxlen)
        hi = bisect.bisect_right(self._starts, b + self.tolerance)
        return [s for s in self._words[lo:hi] if float(s["end"]) >= a - self.tolerance]

    def match_lines(self, cues: list[dict]) -> None:
        """Pair muted crude lines with the cues that carry them, by text and nearest time. A crude
        segment is timed on the audio while a subtitle file's clock can be seconds off, so overlap
        alone would blank a neighbouring line. Segments whose line is not in this track (another
        track's wording, no subtitle line known) still go by overlap."""
        from .crude import line_key
        self._line_cues, self._line_found = {}, set()
        want = [(s, line_key(s["crude"]["line"]), (s["crude"].get("cue_span") or [s["start"]])[0])
                for s in self._sents if isinstance(s.get("crude"), dict) and s["crude"].get("line")]
        if not want:
            return
        by_key: dict[str, list[dict]] = {}
        for c in cues:
            by_key.setdefault(line_key(c["text"]), []).append(c)
        for s, key, at in want:
            # the line's place in the subtitle file it was read from; a moved cue still knows its own
            away = lambda c: abs(float(c.get("file_start", c["start"])) - float(at))  # noqa: E731
            near = [c for c in by_key.get(key, []) if away(c) <= LINE_TOLERANCE]
            if key and near:
                c = min(near, key=away)
                self._line_cues[(float(c["start"]), float(c["end"]), key)] = s
                self._line_found.add(id(s))

    def _sentence_for(self, start: float, end: float, text: str = "") -> dict | None:
        if self._line_cues:
            from .crude import line_key
            s = self._line_cues.get((start, end, line_key(text)))
            if s is not None:
                return s
        best, ov_best = None, 0.0
        for s in self._sents:
            if id(s) in self._line_found:
                continue
            a, b = float(s["start"]), float(s["end"])
            ov = min(end, b) - max(start, a)
            if ov <= 0:
                continue
            if ov >= 0.5 * min(end - start, b - a) and ov > ov_best:
                best, ov_best = s, ov
        return best

    def _entry(self, norms: list[str] | tuple[str, ...]) -> str | None:
        """The wordlist entry that matches exactly these words, if any."""
        if self.wl is None or not norms:
            return None
        m = self.wl.match_at(list(norms), 0)
        return m[1].text if m and m[0] == len(norms) else None

    def _claims(self, toks: list[Tok], hits: list[tuple[int, int]], cue: dict) -> dict[tuple[int, int], list[_Claim]]:
        claims: dict[tuple[int, int], list[_Claim]] = {}
        hit_set = set(hits)
        for s in self._near(cue["start"], cue["end"]):
            keys = _label_keys(s.get("label"))
            found = False
            for key, key_toks in keys:
                key_entry = None
                spans = []
                for i in range(len(toks)):
                    for n in range(1, 7):
                        if i + n > len(toks):
                            break
                        joined = "".join(t.norm for t in toks[i:i + n])
                        exact = joined == key
                        listed = (i, i + n) in hit_set or any(a <= i and i + n <= b for a, b in hits)
                        same = False
                        if listed and not exact and not _related(joined, key):
                            if key_entry is None:
                                key_entry = self._entry(key_toks) or ""
                            same = bool(key_entry) and self._entry([t.norm for t in toks[i:i + n]]) == key_entry
                        if exact or (listed and (_related(joined, key) or same)):
                            spans.append(((i, i + n), _dist(toks[i].t0, toks[i + n - 1].t1, s)))
                            break
                inside = [sp for sp in spans if sp[1] <= INSIDE_SLACK]
                chosen = inside or ([min(spans, key=lambda x: x[1])] if spans else [])
                for span, d in chosen:
                    if d <= self.tolerance:
                        claims.setdefault(span, []).append(_Claim(d, s))
                        found = True
            if not found and segment_kind(s) == "manual" and s.get("action") == "mute":
                a, b = float(s["start"]), float(s["end"])
                for i, t in enumerate(toks):
                    ov = min(b, t.t1) - max(a, t.t0)
                    if ov > 0 and ov >= 0.5 * (t.t1 - t.t0):
                        claims.setdefault((i, i + 1), []).append(_Claim(0.0, s))
        return claims

    def _replacement(self, text: str, toks: list[Tok], i: int, j: int, seg: dict | None) -> tuple[int, int, str]:
        """(char start, char end, new text) for tokens i..j-1."""
        a, b = toks[i].a, toks[j - 1].b
        src = text[a:b]
        if seg is not None and seg.get("subtitle_text") is not None:
            return a, b, str(seg["subtitle_text"])
        if self.style == "remove":
            return a, b, ""
        if self.style in ("clean", "playful") and self.subs is not None:
            playful = self.style == "playful"
            norms = [t.norm for t in toks]
            # a map phrase that covers the word together with its context ("what the fuck")
            for key, rep in self.subs.phrases(playful):
                n = len(key)
                for k in range(max(0, j - n), min(i, len(norms) - n) + 1):
                    if tuple(norms[k:k + n]) == key and k <= i and k + n >= j:
                        pa, pb = toks[k].a, toks[k + n - 1].b
                        return pa, pb, match_case(text[pa:pb], rep)
            rep = self.subs.phrase(tuple(norms[i:j]), playful)
            if rep is None and j - i > 1:
                parts = [self.subs.word(t.norm, playful) for t in toks[i:j]]
                if all(p is not None for p in parts):
                    rep = " ".join(parts)
            if rep is not None:
                return a, b, match_case(src, rep)
        return a, b, STAR_MASK

    def _line_text(self, text: str, seg: dict) -> str:
        """A muted crude line without text of the reviewer's own: the line as it is spoken, with [...] for the
        crude words, also when the sound had to be muted for the whole line. An adult can follow it, a child
        reading along cannot. [...] alone when the words are not known or are the whole line."""
        crude = seg.get("crude") if isinstance(seg.get("crude"), dict) else {}
        want = [t.norm for t in tokenize(str(crude.get("words") or ""), 0.0, 1.0)]
        toks = tokenize(text, 0.0, 1.0)
        n = len(want)
        if not n or n >= len(toks):
            return SENTENCE_MASK
        at = [i for i in range(len(toks) - n + 1) if [t.norm for t in toks[i:i + n]] == want]
        if not at and n == 1 and len(want[0]) >= 4:
            at = [i for i, t in enumerate(toks) if want[0] in t.norm]
        if not at:
            return SENTENCE_MASK
        last = len(text) + 1
        for i in reversed(at):
            a, b = toks[i].a, toks[i + n - 1].b
            if b <= last:
                text, last = text[:a] + SENTENCE_MASK + text[b:], a
        return text

    def clean_cue(self, cue: dict, stats: dict) -> dict | None:
        """Return the cleaned cue (same timing) or None if nothing is left of it."""
        text = cue["text"]
        sent = self._sentence_for(float(cue["start"]), float(cue["end"]), text)
        if sent is not None:
            stats["sentences_replaced"] += 1
            rep = sent.get("subtitle_text")
            if rep is not None or not text.strip():
                if not str(rep or "").strip():
                    stats["cues_removed"] += 1
                    return None
                return dict(cue, text=str(rep))
            # what is left of the line still goes through the word list below
            text = self._line_text(text, sent)
            cue = dict(cue, text=text)
        toks = tokenize(text, float(cue["start"]), float(cue["end"]))
        if not toks:
            return cue
        hits = wordlist_hits(toks, self.wl)
        claims = self._claims(toks, hits, cue)
        # clusters of overlapping spans (wordlist hits and claimed spans)
        spans = sorted(set(hits) | set(claims), key=lambda x: (x[0], -x[1]))
        clusters: list[list[tuple[int, int]]] = []
        for sp in spans:
            if clusters and sp[0] < max(e for _, e in clusters[-1]):
                clusters[-1].append(sp)
            else:
                clusters.append([sp])
        edits = []
        for cl in clusters:
            i, j = min(a for a, _ in cl), max(b for _, b in cl)
            cs = [c for sp in cl for c in claims.get(sp, [])]
            if cs:
                seg = _decide(cs)
                if seg.get("action") != "mute":
                    stats["kept_words"] += 1
                    continue
            elif any(sp in hits for sp in cl) and self.unmatched == "mask":
                seg = None
                stats["unmatched_masked"] += 1
            else:
                continue
            edits.append(self._replacement(text, toks, i, j, seg))
            stats["masked_words"] += 1
        if not edits:
            return cue
        # apply right to left; phrase replacements may cover several clusters
        edits.sort(key=lambda e: (e[0], -e[1]))
        merged: list[tuple[int, int, str]] = []
        for e in edits:
            if merged and e[0] < merged[-1][1]:
                if e[1] > merged[-1][1]:
                    merged[-1] = (merged[-1][0], e[1], merged[-1][2])
                continue
            merged.append(e)
        for a, b, rep in reversed(merged):
            text = text[:a] + rep + text[b:]
        if self.style == "remove" or any(rep == "" for _, _, rep in merged):
            text = tidy(text)
            if not re.search(r"\w", _TAG.sub("", text)):
                stats["cues_removed"] += 1
                return None
        return dict(cue, text=text)

    def clean(self, cues: list[dict]) -> tuple[list[dict], dict]:
        stats = {"masked_words": 0, "kept_words": 0, "unmatched_masked": 0, "sentences_replaced": 0,
                 "cues_removed": 0, "style": self.style}
        out = []
        self.match_lines(cues)
        for c in cues:
            d = self.clean_cue(c, stats)
            if d is not None:
                out.append(d)
        return out, stats


def tidy(text: str) -> str:
    """Tidy a cue after words were dropped: spaces, orphan punctuation, empty lines."""
    lines = []
    for ln in text.split("\n"):
        ln = re.sub(r"[ \t]{2,}", " ", ln)
        ln = re.sub(r"([.!?,;:])\s+[.!?,;:]+", r"\1", ln)          # "Nine. ." -> "Nine."
        ln = re.sub(r"\s+([,.!?;:])", r"\1", ln)
        ln = re.sub(r"([,;:])(?=[,.!?;:])", "", ln)          # ",?" -> "?"
        ln = re.sub(r"^(\s*(?:<[^>]*>|\{[^}]*\})*)\s*[,;:]+\s*", r"\1", ln)  # leading comma
        ln = re.sub(r"^(\s*(?:<[^>]*>|\{[^}]*\})*)-\s*([,.!?;:]*)\s*$", r"\1", ln)  # "- " alone
        ln = ln.strip()
        # sentence starts stay capitalised after a leading word was dropped ("it. I..." -> "It. I...")
        ln = re.sub(r"^((?:<[^>]*>|\{[^}]*\}|[\"'(\-\s])*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), ln)
        ln = re.sub(r"((?<!\.)[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), ln)
        if re.search(r"\w", _TAG.sub("", ln)):
            lines.append(ln)
    return "\n".join(lines)


def clean_cues(cues: list[dict], segments: list[dict] | None, wl: WordList | None,
               style: str = DEFAULT_STYLE, subs: SubstitutionMap | None = None,
               unmatched: str = "mask") -> tuple[list[dict], dict]:
    return Cleaner(segments or [], wl, style, subs, unmatched).clean(cues)
