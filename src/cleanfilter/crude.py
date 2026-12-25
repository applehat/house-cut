"""Crude-line filter: flag lines that are sexual or crude by meaning, even with no listed word.

Owner preference (ROADMAP): "butt" alone is fine, but a crude or sexual line is as bad as swearing:
mute the whole line and blank its subtitle, and rather mute too much than miss one.

Pipeline:

1. Lines: the cues of the fullest English text subtitle track (speaker labels and [sound tags]
   stripped). Without usable subtitles, the sentences of the Whisper transcript.
2. Judge: the language model set up in Settings (llm.py, crude_llm.py; DeepSeek by default) reads the
   whole script and names the lines, with a confidence and a reason. Without one, a weaker local filter
   scores each line: Detoxify ``unbiased-toxic-roberta``, head ``sexual_explicit``, with listed swear words
   softened ("ass" -> "butt") so that swearing alone is not "sexual". Nothing leaves the machine then.
   Either way, a term from the editable list config/crude-terms.txt flags its line.
3. Lines at or above ``MUTE_THRESHOLD`` become "crude sentence" segments that mute the whole line
   (its subtitle becomes ``[...]``). Lines between ``REVIEW_THRESHOLD`` and it are added review-only:
   ``keep`` with ``confirmed: false``.
4. Timing: flagged lines are found in the film's audio with the close pass's aligner
   (closepass.locate_lines), corrected for the subtitle file's clock. One line is one segment.

The local model downloads on first use into the models dir with sha256 checks.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np

CATEGORY = "crude sentence"
MODEL_NAME = "unbiased-toxic-roberta"
MODEL_REPO = "onnx-community/unbiased-toxic-roberta-ONNX"  # ONNX export of unitary/unbiased-toxic-roberta (Apache-2.0)
MODEL_REVISION = "d1d71b6aa711966a0dba4027b4fcd41c878c8cd5"
MODEL_FILES = {  # local name -> (path in the repo, sha256)
    "model_quantized.onnx": ("onnx/model_quantized.onnx",
                             "b0b5d930d3794c9fc78ffc461e272e12480e060c349ddb5bd2e2faf5d9743ca5"),
    "tokenizer.json": ("tokenizer.json", "2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66"),
    "config.json": ("config.json", "dc2546be1327c9f48a022f2668859263658e5fda0b39f2a163ed05c745d0eeaf"),
}
LABEL = "sexual_explicit"
MUTE_THRESHOLD = 0.5        # the local filter's scale
LLM_MUTE_THRESHOLD = 0.7    # the language model's: below it is mild innuendo, left audible (owner, Dec 23)
REVIEW_THRESHOLD = 0.25
TERM_FLOOR = {"mute": 0.9, "review": 0.3}   # a line with a listed crude term scores at least this
MAX_TOKENS = 128
DOWNLOAD_ENV = "CLEANFILTER_CRUDE_DOWNLOAD"  # 0/false/no/off: never download (offline setups)


# ------------------------------------------------------------------ model
def models_dir() -> Path:
    from .whispercpp import models_dir as _md
    return _md()


def model_dir() -> Path:
    return models_dir() / MODEL_NAME


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(log=sys.stderr) -> Path:
    """Download the model files on first use (temp file, sha256 check, atomic rename)."""
    import urllib.request
    d = model_dir()
    missing = [n for n in MODEL_FILES if not (d / n).is_file()]
    if not missing:
        return d
    if os.environ.get(DOWNLOAD_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        raise RuntimeError(f"crude-sentence model missing in {d} and downloads are disabled ({DOWNLOAD_ENV}=0)")
    d.mkdir(parents=True, exist_ok=True)
    for name in missing:
        remote, sha = MODEL_FILES[name]
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{remote}"
        dst = d / name
        tmp = dst.with_name(dst.name + f".part{os.getpid()}")
        print(f"[crude] downloading model {name} from {url}", file=log, flush=True)
        t0, next_t = time.time(), time.time() + 5
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cleanfilter"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and time.time() >= next_t:
                        next_t = time.time() + 5
                        print(f"[crude] downloading model {name}: {100 * done // total}% "
                              f"({done >> 20}/{total >> 20} MB)", file=log, flush=True)
            got = _sha256(tmp)
            if got != sha:
                raise IOError(f"sha256 mismatch for {name}: got {got}, expected {sha}")
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"[crude] downloaded {name} ({dst.stat().st_size >> 20} MB) in {time.time() - t0:.0f}s",
              file=log, flush=True)
    return d


class Scorer:
    """sexual_explicit probability for a batch of lines (onnxruntime + tokenizers, no torch)."""

    def __init__(self, directory: str | Path | None = None, device: str = "auto", threads: int = 0):
        import json
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = Path(directory) if directory else ensure_model()
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.index = int({v: k for k, v in cfg["id2label"].items()}[LABEL])
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=MAX_TOKENS)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(d / "model_quantized.onnx"), so, providers=prov)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.device = "cuda" if "CUDAExecutionProvider" in self.sess.get_providers() else "cpu"

    def score(self, texts: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for k in range(0, len(texts), batch):
            enc = self.tok.encode_batch([t or " " for t in texts[k:k + batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], np.int64)}
            if "attention_mask" in self.inputs:
                feed["attention_mask"] = np.array([e.attention_mask for e in enc], np.int64)
            out.append(self.sess.run(None, feed)[0][:, self.index])
        if not out:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-np.concatenate(out)))


# ------------------------------------------------------------------ pure logic (unit tested)
_SPEAKER = re.compile(r"^\s*(?:-\s*)?[A-Z][\w .'\-]{0,24}:\s+")
_SOUND = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_TWICE = re.compile(r"\b(\w+)[-\u2010-\u2015]\1\b", re.I)
_TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")
_END = re.compile(r"[.!?]+[\"')\]]*$")


def clean_line(text: str) -> str:
    """Subtitle cue -> plain line: no tags, [sound] tags, speaker labels or line breaks."""
    text = _TAGS.sub("", text)
    parts = []
    for ln in text.split("\n"):
        ln = _SOUND.sub("", ln)
        ln = _SPEAKER.sub("", ln)
        ln = ln.strip(" -\u266a#")
        if ln:
            parts.append(ln)
    return " ".join(" ".join(parts).split())


def soften(text: str, wl, subs) -> str:
    """Replace listed words that have a clean substitution ("ass" -> "butt", also inside
    "ass-kicking"); words without a clean entry ("cock") stay, so their meaning is still scored."""
    from .subclean import match_case
    from .wordlist import normalize
    if wl is None or subs is None:
        return text

    def part(m):
        w = m.group()
        n = normalize(w)
        if not n or not wl.match_at([n], 0):
            return w
        rep = subs.word(n)
        return match_case(w, rep) if rep else w

    return re.sub(r"[A-Za-z']+", part, text)


def sentences_from_words(words: list[dict], max_gap: float = 1.0, max_len: float = 12.0) -> list[dict]:
    """Group Whisper words ({start, end, word}) into sentences at . ? ! or pauses."""
    out, cur = [], []

    def flush():
        if cur:
            out.append({"start": float(cur[0]["start"]), "end": float(cur[-1]["end"]),
                        "text": " ".join(str(w["word"]).strip() for w in cur).strip(), "source": "transcript"})
            cur.clear()

    for w in words:
        if cur and (float(w["start"]) - float(cur[-1]["end"]) > max_gap
                    or float(w["end"]) - float(cur[0]["start"]) > max_len):
            flush()
        cur.append(w)
        if _END.search(str(w["word"]).strip()):
            flush()
    flush()
    return [s for s in out if s["text"]]


def lines_from_cues(cues: list[dict]) -> list[dict]:
    out = []
    for c in cues:
        t = clean_line(c["text"])
        if re.search(r"\w", t):
            out.append({"start": float(c["start"]), "end": float(c["end"]), "text": t, "source": "subtitles"})
    return out


def line_key(text: str) -> str:
    """Letters and digits of a line, to recognise it in another subtitle track or after markup is gone."""
    return re.sub(r"[^a-z0-9]+", "", clean_line(text).lower())


def terms_path() -> Path:
    env = os.environ.get("CLEANFILTER_CRUDE_TERMS")
    if env:
        return Path(env)
    from .cli import config_dir
    from .wordlist import project_root
    for d in (config_dir(), project_root() / "config", project_root() / "config-defaults"):
        if (d / "crude-terms.txt").is_file():
            return d / "crude-terms.txt"
    return project_root() / "config" / "crude-terms.txt"


class Terms:
    """config/crude-terms.txt: tier "mute" and tier "review"."""

    def __init__(self, path: str | Path | None = None):
        from .wordlist import WordList
        p = Path(path) if path else terms_path()
        self.lists = {t: WordList.load(p, [t]) for t in ("mute", "review")}

    def find(self, text: str) -> tuple[str | None, str | None]:
        """(tier, term) of the strongest term in the line, or (None, None). Hyphens also split words
        ("ball-gag"), and hyphenated words are tried joined ("hard-on"), but not a word said
        twice: "boo-boo" is not "boob*"."""
        from .wordlist import normalize
        for tier, wl in self.lists.items():
            for t in (re.sub(r"[-\u2010-\u2015]", " ", text), _TWICE.sub(r"\1 \1", text)):
                words = [w for w in (normalize(x) for x in t.split()) if w]
                for i in range(len(words)):
                    m = wl.match_at(words, i)
                    if m:
                        return tier, m[1].text
        return None, None


def combine(base: np.ndarray, tiers: list[str | None]) -> np.ndarray:
    """One score per line (0..1): the judge's, or higher when the line has a listed crude term."""
    floor = np.array([TERM_FLOOR.get(t or "", 0.0) for t in tiers], dtype=np.float64)
    return np.maximum(np.asarray(base, dtype=np.float64), floor)


def only_listed(text: str, wl) -> bool:
    """True when a line is nothing but listed swear words ("Shit. Fuck!"): the language pass mutes it whole."""
    from .wordlist import normalize
    words = [w for w in (normalize(x) for x in text.split()) if w]
    i = 0
    while i < len(words):
        m = wl.match_at(words, i)
        if not m:
            return False
        i += m[0]
    return bool(words)


MIN_SAVING = 0.5     # s: muting only the crude words must leave at least this much more of the line to hear


def phrase_span(words: list[str], quote: str) -> tuple[int, int] | None:
    """(first, last + 1) of the quoted words among a line's words, or None when they are not there once,
    in order, or are the whole line. Part of a word counts as the word ("motherfu" in "motherfu...")."""
    from .wordlist import normalize
    line = [normalize(w) for w in words]
    want = [w for w in (normalize(x) for x in (quote or "").split()) if w]
    n = len(want)
    if not n or n >= len(line):
        return None
    hits = [i for i in range(len(line) - n + 1) if line[i:i + n] == want]
    if not hits and n == 1 and len(want[0]) >= 4:
        hits = [i for i, w in enumerate(line) if want[0] in w]
    return (hits[0], hits[0] + n) if len(hits) == 1 else None


def selective() -> bool:
    """Mute only the crude words of a line when they can be placed for certain (CLEANFILTER_CRUDE_MUTE=line:
    always the whole line)."""
    return os.environ.get("CLEANFILTER_CRUDE_MUTE", "words").strip().lower() != "line"


def _choose_span(sp, line: tuple[float, float]) -> tuple[float, float, str]:
    """(start, end, "words" or "line"): the crude words alone when they are placed and it is worth it."""
    ph = getattr(sp, "phrase", None)
    if ph and (line[1] - line[0]) - (ph[1] - ph[0]) >= MIN_SAVING:
        return max(ph[0], line[0]), min(ph[1], line[1]), "words"
    return line[0], line[1], "line"


def build_segments(lines: list[dict], scores, spans: dict[int, object] | None = None, notes: list[dict] | None = None,
                   duration: float | None = None, mute_threshold: float = MUTE_THRESHOLD,
                   review_threshold: float = REVIEW_THRESHOLD, pad: float = 0.1) -> list[dict]:
    """Scored lines -> review segments, one per flagged line. spans: {line index: closepass.LineSpan}
    (where the line is in the audio); lines without one keep their own time plus `pad`. notes: per line
    {"why": plain words for the review, "category", "judge"}."""
    segs = []
    for k, (ln, sc) in enumerate(zip(lines, scores)):
        sc = float(sc)
        if sc < review_threshold:
            continue
        sp = (spans or {}).get(k)
        a, b = (sp.start, sp.end) if sp is not None else (ln["start"] - pad, ln["end"] + pad)
        a, b = max(0.0, a), (min(float(duration), b) if duration else b)
        if b <= a:
            continue
        whole = (a, b)
        a, b, muted = _choose_span(sp, whole)
        confirmed = sc >= mute_threshold
        quote = ln["text"] if len(ln["text"]) <= 200 else ln["text"][:197] + "..."
        note = {k2: v for k2, v in (notes[k] if notes else {}).items() if v}
        why = note.get("why", "")
        only = f"; mutes only \"{note.get('words')}\"" if muted == "words" else ""
        segs.append({
            "start": round(a, 3), "end": round(b, 3),
            "action": "mute" if confirmed else "keep",
            "suggested_action": "mute" if confirmed else "keep",
            "category": CATEGORY, "confidence": round(sc, 3),
            "reason": (f"crude line: \"{quote}\" ({why + '; ' if why else ''}score {sc:.2f}; {ln['source']}{only})"
                       + ("" if confirmed else "; below the mute threshold, review only")),
            "label": quote,
            "confirmed": confirmed,
            "crude": {"score": round(sc, 3), "line": ln["text"], "cue_span": [round(ln["start"], 3), round(ln["end"], 3)],
                      "source": ln["source"], "timing": sp.timing if sp is not None else "cue", "muted": muted,
                      "line_span": [round(whole[0], 3), round(whole[1], 3)], **note,
                      **({"align_score": sp.score} if sp is not None else {})},
        })
    segs.sort(key=lambda s: (s["start"], s["end"]))
    return segs


def merge_into_review(doc: dict, segs: list[dict], info: dict | None = None) -> dict:
    """Add the crude lines to a review, replacing those of an earlier run (reviewed ones are kept)."""
    from .scenes import merge_into_review as _merge
    old = [s for s in doc.get("segments", []) if s.get("category") == CATEGORY]
    if old:
        kept = [s for s in old if s.get("reviewed")]
        doc["segments"] = [s for s in doc["segments"] if s.get("category") != CATEGORY or s.get("reviewed")]
        have = {(line_key(s.get("label") or ""), round(float((s.get("crude") or {}).get("cue_span", [s["start"]])[0])))
                for s in kept}
        segs = [s for s in segs if (line_key(s.get("label") or ""), round(float((s.get("crude") or {}).get(
            "cue_span", [s["start"]])[0]))) not in have]
    _merge(doc, segs, None)
    if info is not None:
        doc.setdefault("analysis", {})["crude"] = info
    return doc


def relax(doc: dict) -> dict:
    """Bring a finished review in line with today's rules where that needs no audio: mild innuendo goes back to
    review-only, and a run of swearing whose words are all timed becomes one mute per word. What the
    reviewer marked stays. Changes `doc`; returns the counts."""
    from .closepass import run_is_loose
    from .review import split_run
    out = {"left_audible": 0, "runs_split": 0}
    for s in list(doc.get("segments", [])):
        if s.get("action") != "mute" or s.get("reviewed"):
            continue
        c = s.get("crude") or {}
        if s.get("category") == CATEGORY and c.get("judge") not in (None, "local filter") \
                and float(c.get("score", 1.0)) < LLM_MUTE_THRESHOLD:
            s.update(action="keep", suggested_action="keep", confirmed=False)
            out["left_audible"] += 1
        elif s.get("run") and s.get("subtitle_text") is None and run_is_loose(s.get("parts") or [], s["start"], s["end"]):
            for new in split_run(doc, s["id"]):
                if s.get("mute_all") is not None:
                    new["mute_all"] = s["mute_all"]
            out["runs_split"] += 1
    return out


def narrow(doc: dict, video: str | Path | None, audio=None, log=sys.stderr) -> dict:
    """Time the muted crude lines of a finished review again and mute only their crude words where that is
    certain. The language model is not asked: the words it quoted are in the review. Lines the reviewer
    changed (edges, channels, their own mark) keep what they have. Changes `doc`; returns what was done."""
    relaxed = relax(doc)
    segs = [s for s in doc.get("segments", []) if s.get("category") == CATEGORY and s.get("action") == "mute"
            and (s.get("crude") or {}).get("source") == "subtitles" and not s.get("reviewed")
            and s.get("mute_all") is None]
    out = {"lines": len(segs), "narrowed": 0, "before_s": 0.0, "after_s": 0.0, **relaxed}
    if not segs:
        return out
    from .scenes import _subtitle_sources
    srcs = [x for x in _subtitle_sources(Path(video)) if not x.get("forced")]
    if not srcs:
        raise RuntimeError("no text subtitle track")
    lines = lines_from_cues(max(srcs, key=lambda x: len(x["cues"]))["cues"])
    index = {(round(ln["start"], 2), line_key(ln["text"])): k for k, ln in enumerate(lines)}
    where = {}
    for s in segs:
        k = index.get((round(float(s["crude"]["cue_span"][0]), 2), line_key(s["crude"]["line"])))
        if k is not None:
            where[k] = s
    words = [{"start": t["start"], "end": t["end"], "word": t["text"]} for t in doc.get("transcript") or []]
    close = (((doc.get("analysis") or {}).get("profanity") or {}).get("close_pass") or {})
    spans, _how = _locate(sorted(where), lines, video, audio, close.get("audio_stream"), words, None, log,
                          {k: s["crude"].get("words") for k, s in where.items()})
    for k, s in where.items():
        sp, old = spans.get(k), (float(s["start"]), float(s["end"]))
        if sp is None:
            continue
        a, b, muted = _choose_span(sp, (sp.start, sp.end))
        out["before_s"] += old[1] - old[0]
        out["after_s"] += b - a
        out["narrowed"] += muted == "words"
        s["start"], s["end"] = round(a, 3), round(b, 3)
        s["crude"].update(muted=muted, line_span=[sp.start, sp.end], timing=sp.timing, align_score=sp.score)
        s.pop("mute_auto", None)
    doc["segments"].sort(key=lambda s: (float(s["start"]), float(s["end"])))
    out["before_s"], out["after_s"] = round(out["before_s"], 1), round(out["after_s"], 1)
    return out


# ------------------------------------------------------------------ pipeline
def _pick_lines(words: list[dict] | None, cues: list[dict] | None) -> list[dict]:
    """The lines to judge: the subtitles when they cover the dialogue, else the transcript. Never both:
    the same line would be flagged twice, seconds apart."""
    subs, heard = lines_from_cues(cues or []), sentences_from_words(words or [])
    n_sub, n_heard = (sum(len(x["text"].split()) for x in v) for v in (subs, heard))
    return subs if subs and n_sub >= 0.5 * n_heard else (heard or subs)


def _local_scores(texts: list[str], idx: list[int], wl, substitutions, device: str, scorer, log) -> np.ndarray:
    """The local classifier's score for lines `idx` (0 elsewhere)."""
    from .subclean import SubstitutionMap
    smap = SubstitutionMap.load(substitutions)
    out = np.zeros(len(texts))
    if idx:
        print(f"[crude] scoring {len(idx)} lines with the local filter", file=log, flush=True)
        scorer = scorer or Scorer(device="cuda" if device == "cuda" else "cpu")     # seconds on a CPU
        out[idx] = scorer.score([soften(texts[i], wl, smap) for i in idx])
    return out


def detect(video: str | Path | None = None, words: list[dict] | None = None, cues: list[dict] | None = None,
           wordlist: str | None = None, tiers: list[str] | None = None, substitutions: str | None = None,
           device: str = "auto", duration: float | None = None, scorer=None, client=None,
           use_llm: bool = True, terms: "Terms | None" = None, audio=None, audio_stream: int | None = None,
           clock_offsets: dict | None = None, align: bool = True, words_muted: bool = False,
           muted_spans: list | None = None, audio_dir: str | Path | None = None, known_lines: dict | None = None, log=sys.stderr, **params) -> dict:
    """Find crude lines. Returns {"segments", "info"}.

    cues: subtitle cues (read from the video when None); words: Whisper words, used when there are no
    usable subtitles and to measure the subtitle clock. client: an llm.Client (default: the connection
    from Settings or the environment, unless use_llm is False). audio: a closepass.FilmAudio already
    decoded (else the video's audio is opened when something was flagged: as an earlier step kept it, or
    decoded into audio_dir when it cannot be kept). known_lines: {closepass.line_key: place} of lines timed
    before, which are not timed again; new ones are added to it. clock_offsets: the profanity
    pass's per-block subtitle clock offsets. words_muted: the language pass runs too, so lines that are
    only listed words are left to it. muted_spans: [(start, end)] of the language pass's mutes (film time):
    a line the model flags for its swearing alone is added only where none of them covers it, so the model
    backs up the word list (invented swear words, words the other steps missed) without doubling its mutes."""
    from . import crude_llm, llm
    from .cli import config_dir
    from .wordlist import WordList
    t0 = time.time()
    timings: dict = {}
    origin = "given" if cues else None
    if cues is None and video is not None:
        from .scenes import _subtitle_sources
        print("[crude] reading subtitles", file=log, flush=True)
        srcs = _subtitle_sources(Path(video))
        full = [s for s in srcs if not s.get("forced")] or srcs
        src = max(full, key=lambda s: len(s["cues"])) if full else None
        cues = src["cues"] if src else []
        origin = src["origin"] if src else None
    timings["subtitles_s"] = round(time.time() - t0, 2)
    lines = _pick_lines(words, cues)
    texts = [ln["text"] for ln in lines]
    wl = WordList.load(wordlist, tiers) if (wordlist or tiers) else WordList.load()
    # ---- the language model
    verdict, llm_info, skipped = None, None, "switched off for this run"
    t1 = time.time()
    if use_llm and client is None:
        conn = llm.load(config_dir())
        if conn["configured"]:
            client = llm.Client(conn, say=lambda m: print(f"[crude] language model: {m}", file=log, flush=True))
        else:
            skipped = conn["error"] or "not set up"
    if use_llm and client is not None and texts:
        print(f"[crude] asking {client.model} at {client.host} about {len(texts)} lines", file=log, flush=True)
        try:
            verdict = crude_llm.judge(texts, client, log=log)
        except (llm.LLMError, OSError, ValueError) as e:
            skipped = str(e)
        finally:
            llm.record_usage(config_dir(), client.usage, "crude lines")
            if client.usage["requests"]:
                import json
                print("[llm-usage] " + json.dumps(client.usage), file=log, flush=True)
        llm_info = {"model": client.model, "host": client.host, "usage": dict(client.usage),
                    **({"unread_lines": len(verdict.unread), "refused_lines": len(verdict.refused)} if verdict
                       else {"error": skipped})}
        timings["llm_s"] = round(time.time() - t1, 2)
    if verdict is None and texts:
        if llm_info or skipped not in ("switched off for this run", "not set up"):
            print(f"[crude] WARNING: THE LANGUAGE MODEL COULD NOT BE USED: {skipped}", file=log, flush=True)
            print("[crude] WARNING: the weaker local filter was used instead; it misses most innuendo. Fix the "
                  "connection in Settings and analyze again", file=log, flush=True)
        elif use_llm:
            print("[crude] NOTE: no language model is configured, so the weaker local filter was used; it misses "
                  "most innuendo. Set one up in Settings, \"Language model\"", file=log, flush=True)
    # ---- the local filter: everything without a language model, else only what it did not read
    t2 = time.time()
    todo = sorted(verdict.unread) if verdict else list(range(len(texts)))
    try:
        local, no_local = _local_scores(texts, todo, wl, substitutions, device, scorer, log), None
    except Exception as e:      # not downloaded, offline: what the language model and the term list found still counts
        local, no_local = np.zeros(len(texts)), str(e)[:200]
        print(f"[crude] WARNING: the local filter is not available ({no_local}); {len(todo)} lines were only "
              "checked against the crude-term list", file=log, flush=True)
    timings["classifier_s"] = round(time.time() - t2, 2)
    base = local.copy()
    notes: list[dict] = [{"judge": "local filter", "why": f"the local filter finds it sexual ({x:.0%})"} if x >= 0.25 else {}
                         for x in local]
    if verdict:
        for i in verdict.refused:
            if base[i] < crude_llm.REFUSED_SCORE:
                base[i] = crude_llm.REFUSED_SCORE
                notes[i] = {"judge": client.model, "why": "the language model's provider refused to read this line"}
        for i, f in verdict.flags.items():
            base[i] = f.score
            notes[i] = {"judge": client.model, "category": f.category, "why": f.reason or f.category,
                        "words": f.words}
    terms = terms or Terms()
    found = [terms.find(t) for t in texts]
    if verdict:     # it read the line and let it pass: "virgin olive oil" needs no person to look at it
        found = [(None, None) if tier == "review" and i not in verdict.flags and i not in verdict.unread else (tier, term)
                 for i, (tier, term) in enumerate(found)]
    scores = combine(base, [f[0] for f in found])
    for k, (tier, term) in enumerate(found):
        if tier and scores[k] > base[k]:
            why = f"crude term \"{term}\" from your list"
            notes[k] = {**notes[k], "judge": notes[k].get("judge") or "term list",
                        "why": "; ".join(x for x in (notes[k].get("why"), why) if x)}
    if words_muted:
        for k, t in enumerate(texts):
            if scores[k] > 0 and only_listed(t, wl):
                scores[k] = 0.0
    # ---- swearing the model found: keep only what the language pass has no mute for
    swearing = {"flagged": 0, "already_muted": 0, "added": 0, "unlisted_words": []}
    if verdict:
        from .profanity import offsets_from
        off = offsets_from(clock_offsets) if clock_offsets and lines and lines[0]["source"] != "transcript" else None
        tol = 1.0 if (off or (lines and lines[0]["source"] == "transcript")) else 6.5   # an unmeasured subtitle clock drifts
        unlisted: set[str] = set()
        for i, f in verdict.flags.items():
            if f.category != crude_llm.SWEARING or scores[i] <= 0:
                continue
            swearing["flagged"] += 1
            listed = bool(f.words) and only_listed(f.words, wl)
            sh = off(lines[i]["start"]) if off else 0.0
            a, b = lines[i]["start"] + sh - tol, lines[i]["end"] + sh + tol
            covered = any(float(s) < b and a < float(e) for s, e in (muted_spans or []))
            if covered or (muted_spans is None and words_muted and listed):
                scores[i] = 0.0
                swearing["already_muted"] += 1
                continue
            swearing["added"] += 1
            if f.words and not listed:
                unlisted.add(f.words.lower())
        swearing["unlisted_words"] = sorted(unlisted)[:200]
        if swearing["flagged"]:
            print(f"[crude] swearing found by the language model: {swearing['flagged']} lines, "
                  f"{swearing['already_muted']} already muted, {swearing['added']} added", file=log, flush=True)
    p = {"mute_threshold": LLM_MUTE_THRESHOLD if verdict else MUTE_THRESHOLD, "review_threshold": REVIEW_THRESHOLD} | {
        k: float(v) for k, v in params.items() if k in ("mute_threshold", "review_threshold") and v is not None}
    flagged = [k for k in range(len(lines)) if scores[k] >= p["review_threshold"]]
    # ---- where the flagged lines are in the audio
    spans, aligned = {}, "off"
    if align and flagged and (audio is not None or video is not None):
        t3 = time.time()
        try:
            spans, aligned = _locate(flagged, lines, video, audio, audio_stream, words, clock_offsets, log,
                                     {k: notes[k].get("words") for k in flagged}, audio_dir, known_lines)
        except Exception as e:
            print(f"[crude] WARNING: could not time the lines on the audio ({str(e)[:300]}); using subtitle times",
                  file=log, flush=True)
            aligned = f"failed: {str(e)[:200]}"
        timings["align_s"] = round(time.time() - t3, 2)
    segs = build_segments(lines, scores, spans, notes, duration, **p)
    timings["elapsed_s"] = round(time.time() - t0, 2)
    from collections import Counter
    src = Counter(x["source"] for x in lines)
    info = {"judge": f"{client.model} ({client.host})" if verdict else "local filter",
            **({"llm": llm_info} if llm_info else {}), **({} if verdict else {"llm_not_used": skipped}),
            "classifier": (f"unavailable: {no_local}" if no_local else f"{MODEL_REPO}@{MODEL_REVISION[:7]} (quantized)")
            if todo else None, "thresholds": p,
            "lines": {"transcript": src.get("transcript", 0), "subtitles": src.get("subtitles", 0)},
            "subtitles": origin, "segments": len(segs), "muted": sum(1 for s in segs if s["action"] == "mute"),
            **({"swearing": swearing} if verdict else {}),
            "timing": aligned, "timing_counts": dict(Counter(s["crude"]["timing"] for s in segs)),
            "timings": timings, "elapsed_s": timings["elapsed_s"]}
    return {"segments": segs, "info": info}


def _locate(flagged, lines, video, audio, audio_stream, words, clock_offsets, log, quotes=None,
            audio_dir=None, known=None) -> tuple[dict, str]:
    """closepass.locate_lines for the flagged lines, opening the film's audio when it is not given and some
    line is not in `known`."""
    import dataclasses
    import tempfile
    from . import closepass, media
    from .profanity import Word, estimate_sub_offsets, offsets_from
    from .wordlist import normalize
    cues = [(ln["start"], ln["end"], ln["text"]) for ln in lines]
    known = {} if known is None else known
    with tempfile.TemporaryDirectory(prefix="cleanfilter-crude-", ignore_cleanup_errors=True) as td:
        own = None

        def sound():
            nonlocal own
            if audio is not None:
                return audio
            if own is None:
                stream = audio_stream if audio_stream is not None else media.pick_audio_stream(Path(video), log)
                own = closepass.FilmAudio.decode(Path(video), stream, media.audio_layout(Path(video), stream)["centre"],
                                                 Path(audio_dir or td), log)
            return own
        try:
            if lines[0]["source"] == "transcript":
                offsets, how = None, "transcript"
            elif clock_offsets:
                offsets, how = offsets_from(clock_offsets), "clock from the profanity pass"
            elif words:
                offsets = estimate_sub_offsets(cues, [Word(float(w["start"]), float(w["end"]), normalize(w["word"]),
                                                           str(w["word"]), 1.0) for w in words])
                how = "clock from the transcript"
            else:
                offsets, how = offsets_from(closepass.aligner_offsets(cues, sound(), log=log)), "clock from the aligner"
            at = {k: phrase_span(closepass._cue_words(cues[k][2]), q) for k, q in (quotes or {}).items() if q} \
                if selective() else {}
            at = {k: v for k, v in at.items() if v}
            keys = {k: closepass.line_key(k, cues, offsets(cues[k][0]) if offsets else 0.0, at.get(k)) for k in flagged}
            spans = {}
            for k in flagged:
                old = known.get(keys[k])
                if old:
                    spans[k] = closepass.LineSpan(**{**old, "phrase": tuple(old["phrase"]) if old.get("phrase") else None})
            todo = [k for k in flagged if k not in spans]
            print(f"[crude] timing {len(todo)} lines on the audio"
                  + (f", {len(spans)} keep their timing from the saved analysis" if spans else ""), file=log, flush=True)
            if todo:
                new = closepass.locate_lines(todo, cues, sound(), offsets, log, at)
                known.update({keys[k]: dataclasses.asdict(sp) for k, sp in new.items()})
                spans.update(new)
            return spans, how
        finally:
            if own is not None:
                own.close()
