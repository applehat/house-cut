"""Bridge-card summaries: one or two family-safe sentences about what a skipped scene contained
for the story, written by a small local language model from the dialogue inside the cut.

* Runtime: onnxruntime (already a dependency) + the ``tokenizers`` package (already pulled in by
  faster-whisper) running a 4-bit ONNX export of a small instruction model, greedy decoding with a
  KV cache. No extra binaries, works in both Docker images; CUDA is used when onnxruntime-gpu is
  installed and a GPU is present.
* Weights are downloaded on first use into the models dir (``/config/models`` in Docker), pinned to
  a revision and checked against sha256. ``CLEANFILTER_SUMMARY_DOWNLOAD=0`` disables downloads.
* Safety: dialogue is cleaned before it reaches the model (sound tags such as "(Moaning)" and
  listed profanity are removed), and the answer is rejected if it contains a listed word or any
  sexual/nudity term; the card then falls back to the plain text ("Scene removed.").
* With no dialogue, no model, or a rejected answer, the plain fallback is used.

See ROADMAP.md ("Bridge cards") for the benchmark that picked the default model.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

DOWNLOAD_ENV = "CLEANFILTER_SUMMARY_DOWNLOAD"
MODEL_ENV = "CLEANFILTER_SUMMARY_MODEL"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    template: str          # chatml | qwen3 | phi | gemma
    licence: str
    files: tuple           # ((local name, path in repo, sha256 or "", size MB), ...)

    @property
    def size_mb(self) -> int:
        return sum(f[3] for f in self.files)


MODELS: dict[str, ModelSpec] = {m.key: m for m in (
    # Default: best cards in the benchmark (ROADMAP.md, "Bridge cards"). ~4 GB, ~10 s per card on CPU.
    ModelSpec("qwen3-4b", "onnx-community/Qwen3-4B-Instruct-2507-ONNX", "2bdfea4417ee390519508a6bc7dfbc36f3572981",
              "chatml", "Apache-2.0", (
                  ("model_q4.onnx", "onnx/model_q4.onnx",
                   "bd0b111dd18c881a220d146e5491a1111d46438a11b5087354667bf16a83207c", 1),
                  ("model_q4.onnx_data", "onnx/model_q4.onnx_data",
                   "21e214a9c87271f4cfe5828794f9af288a3d856482ef99881bd54f6d4dfbb83a", 2086),
                  ("model_q4.onnx_data_1", "onnx/model_q4.onnx_data_1",
                   "3f9ffba3de283d1740cb4153ec6fd4104f2444a91036cbdca1dafa1ea4a3ba9f", 1876),
                  ("config.json", "config.json", "42558142027cd0ce5dca24b1f09883add6c55b1f80dcba2ee046af80ee96e912", 0),
                  ("generation_config.json", "generation_config.json",
                   "f7d05af39b85275fb5390f14715092795e19ffce8823f87e3296f33eff3af82b", 0),
                  ("tokenizer.json", "tokenizer.json", "e7a95fce95bf5b0946d0ddb3f9d7caa030b7e850bbe92b0edb26bcf563e9f3d5", 9),
                  ("tokenizer_config.json", "tokenizer_config.json",
                   "15cd319f80abfb15ebac3ee9a8c403f676b3d9a8bb44104556a207d6c67fd3dd", 0))),
    ModelSpec("phi4-mini", "onnx-community/Phi-4-mini-instruct-ONNX", "e61f45fc5fabba2aee31ff85ba4cf99219b4bf28",
              "phi", "MIT", (
                  ("model_q4.onnx", "onnx/model_q4.onnx",
                   "6bf600a41ee8503ee1a7ed572ba72888067eeaee6bd2200ae42d484fd86eedcb", 52),
                  ("model_q4.onnx_data", "onnx/model_q4.onnx_data",
                   "205a7f6a8a254ab8bf1bc1698fe740ec797e2ec64e5a792c650fe717b7554968", 2087),
                  ("model_q4.onnx_data_1", "onnx/model_q4.onnx_data_1",
                   "4e83ac7f6aa03d7d92c1785e92c3c62e9419ec5d740a7f411608d48ecdf00ecf", 678),
                  ("config.json", "config.json", "13f196a6d99bfe053c183adf47a8ff772b1d70802a1927206a705d3fd99b132f", 0),
                  ("generation_config.json", "generation_config.json",
                   "4d8c499900ee9a4c4b1bca1887bc5a5c5ac9b01a57a364f30c583cdd1019cc72", 0),
                  ("tokenizer.json", "tokenizer.json", "9ca5aa723a31a7a122497e059bd48dd67a5bd03ad16b3ffcf16093fd3021c1eb", 13),
                  ("tokenizer_config.json", "tokenizer_config.json",
                   "e263ca0b737a5e1ffc6bcb8ca1b0c85ae7febc90ecbf1aac968170f0f79b4feb", 0))),
    # Small and fast, but often wrong about who does what (see the benchmark).
    ModelSpec("qwen2.5-1.5b", "onnx-community/Qwen2.5-1.5B-Instruct", "d54957e3af1be04546436e874a60fe386041b244",
              "chatml", "Apache-2.0", (
                  ("model_q4.onnx", "onnx/model_q4.onnx",
                   "70c24509f760fed9a8f50391165c46a87660197028a42c4547763f1c173ddea6", 1788),
                  ("config.json", "config.json", "215eb99c4955b0c42ea9f6e0980d922c228950c5dbc09bde6dc451fbba4d21f3", 0),
                  ("generation_config.json", "generation_config.json",
                   "f7e7ce458658b2d40d9eb213b91b77a8bf698845ab89360976722d7ac46928a3", 0),
                  ("tokenizer.json", "tokenizer.json", "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf", 7),
                  ("tokenizer_config.json", "tokenizer_config.json",
                   "6a14243f0ae04884e597b3f032c05e15de9f417318fdcac24ab4e2680e691430", 0))),
)}
DEFAULT_MODEL = "qwen3-4b"

SYSTEM_PROMPT = (
    "You write the short card shown on a family TV when a scene is skipped from a film. "
    "From the dialogue of the skipped part, tell the viewer in one or two short, plain sentences "
    "what they missed for the story: who is involved, what changes between them, time passing, "
    "decisions, or where they go next. Use the character names you are given when it is clear who "
    "is involved. The card must suit young children: never mention or hint at sex, bed, nudity, "
    "bodies, undressing, strip clubs, drugs or swearing, and do not quote the dialogue. "
    "Write in the present tense. Reply with the sentences only."
)

# Words that must never appear on a card (in addition to the profanity list).
UNSAFE = re.compile(
    r"\b(sex\w*|naked|nud\w*|nipple\w*|breast\w*|boob\w*|topless|strip\w*|undress\w*|moan\w*|"
    r"orgasm\w*|intercourse|erotic\w*|porn\w*|seduc\w*|make love|making love|lovemaking|"
    r"bed(room)?s?|sleep(s|ing)? (with|together)|hook(s|ing)? up|intimate\w*|intimacy|passion\w*|"
    r"aroused|horny|lust\w*|kink\w*|fetish\w*|bdsm|whip\w*|lap ?dance\w*|thong|lingerie|"
    r"underwear|panties|condom\w*|prostitut\w*|escort\w*|hooker\w*|dancer|pole)\b", re.I)


def models_dir() -> Path:
    from .whispercpp import models_dir as _md
    return _md() / "summary"


def model_path(key: str) -> Path:
    return models_dir() / key


def download_enabled() -> bool:
    return os.environ.get(DOWNLOAD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def chosen_model() -> str:
    k = (os.environ.get(MODEL_ENV) or DEFAULT_MODEL).strip()
    return k if k in MODELS else DEFAULT_MODEL


def is_installed(key: str | None = None) -> bool:
    spec = MODELS[key or chosen_model()]
    d = model_path(spec.key)
    return all((d / f[0]).is_file() for f in spec.files)


def status() -> dict:
    key = chosen_model()
    spec = MODELS[key]
    return {"model": key, "repo": spec.repo, "licence": spec.licence, "size_mb": spec.size_mb,
            "installed": is_installed(key), "download_enabled": download_enabled(),
            "path": str(model_path(key))}


def ensure_model(key: str | None = None, log=sys.stderr) -> Path:
    """Download the model files on first use (temp file, sha256 check when known, atomic rename)."""
    from .nudity import _fetch, _sha256
    spec = MODELS[key or chosen_model()]
    d = model_path(spec.key)
    if is_installed(spec.key):
        return d
    if not download_enabled():
        raise RuntimeError(f"summary model {spec.key} is not installed and downloads are disabled ({DOWNLOAD_ENV}=0)")
    d.mkdir(parents=True, exist_ok=True)
    print(f"[summary-download] {spec.key} ({spec.repo}, {spec.licence}, ~{spec.size_mb} MB) -> {d}",
          file=log, flush=True)
    for local, remote, sha, _mb in spec.files:
        dst = d / local
        if dst.is_file():
            continue
        tmp = dst.with_name(dst.name + f".part{os.getpid()}")
        url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{remote}"
        try:
            _fetch(url, tmp, log, label=f"summary {local}")
            if sha:
                got = _sha256(tmp)
                if got != sha:
                    raise IOError(f"sha256 mismatch for {local}: got {got}, expected {sha}")
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
    return d


# ------------------------------------------------------------------ generation
class OnnxLM:
    """Greedy decoder for transformers.js-style ONNX exports (input_ids, attention_mask,
    [position_ids], past_key_values.N.key/value -> logits, present.N.key/value)."""

    def __init__(self, directory: Path, template: str, device: str = "auto", threads: int = 0):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np = np
        self.dir = Path(directory)
        self.template = template
        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        provs = ["CPUExecutionProvider"]
        if device in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            provs = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(self.dir / "model_q4.onnx"), so, providers=provs)
        self.device = "cuda" if self.sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        self.inputs = {i.name: i for i in self.sess.get_inputs()}
        self.layers = sum(1 for n in self.inputs if n.startswith("past_key_values.") and n.endswith(".key"))
        k0 = self.inputs["past_key_values.0.key"].shape
        self.kv_heads, self.head_dim = int(k0[1]), int(k0[3])
        eos = []
        for src in (cfg, self._json("generation_config.json")):
            e = src.get("eos_token_id")
            eos += e if isinstance(e, list) else [e] if e is not None else []
        for t in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>", "<|end|>"):
            i = self.tok.token_to_id(t)
            if i is not None:
                eos.append(i)
        self.eos = set(eos)

    def _json(self, name: str) -> dict:
        p = self.dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def prompt(self, system: str, user: str) -> str:
        if self.template == "gemma":
            return f"<bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"
        if self.template == "phi":
            return f"<|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>"
        p = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
             f"<|im_start|>assistant\n")
        if self.template == "qwen3":
            p += "<think>\n\n</think>\n\n"
        return p

    def generate(self, system: str, user: str, max_new_tokens: int = 70) -> tuple[str, dict]:
        np = self.np
        ids = self.tok.encode(self.prompt(system, user), add_special_tokens=False).ids
        past = {f"past_key_values.{i}.{kv}": np.zeros((1, self.kv_heads, 0, self.head_dim), np.float32)
                for i in range(self.layers) for kv in ("key", "value")}
        out_ids: list[int] = []
        cur = ids
        total = 0
        t0 = time.time()
        t_first = None
        for _ in range(max_new_tokens):
            feed = {"input_ids": np.array([cur], np.int64),
                    "attention_mask": np.ones((1, total + len(cur)), np.int64), **past}
            if "position_ids" in self.inputs:
                feed["position_ids"] = np.arange(total, total + len(cur), dtype=np.int64)[None]
            res = self.sess.run(None, feed)
            names = [o.name for o in self.sess.get_outputs()]
            logits = res[0][0, -1]
            for n, v in zip(names[1:], res[1:]):
                past[n.replace("present.", "past_key_values.")] = v
            total += len(cur)
            if t_first is None:
                t_first = time.time() - t0
            nxt = int(np.argmax(logits))
            if nxt in self.eos:
                break
            out_ids.append(nxt)
            cur = [nxt]
            text = self.tok.decode(out_ids)
            if text.count(".") + text.count("!") >= 3 or "\n\n" in text.strip():
                break
        el = time.time() - t0
        gen = len(out_ids)
        return self.tok.decode(out_ids), {
            "prompt_tokens": len(ids), "new_tokens": gen, "prompt_s": round(t_first or 0, 2),
            "total_s": round(el, 2),
            "tokens_per_s": round(gen / max(1e-6, el - (t_first or 0)), 1) if gen else 0.0}


_LM_CACHE: dict[str, OnnxLM] = {}


def load_model(key: str | None = None, device: str = "auto", log=sys.stderr) -> OnnxLM:
    key = key or chosen_model()
    if key not in _LM_CACHE:
        d = ensure_model(key, log)
        _LM_CACHE[key] = OnnxLM(d, MODELS[key].template, device)
    return _LM_CACHE[key]


# ------------------------------------------------------------------ dialogue + prompt
_TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")
_SOUND = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_SPEAKER = re.compile(r"^\s*-\s*|^\s*([A-Z][A-Za-z.' ]{1,20}):\s*", re.M)
_COMMON = set("""I I'm I'll I've I'd A An The And But Or So Oh Ah Uh Um Hey Yeah Yes No Okay Ok Well What Who Why
How Where When Is Are Was Were Do Does Did Don't Can Could Would Should Will It It's That This There
Here Then Now Just Please Thanks Thank You Your We Our They He She His Her My Me Mr Mrs Ms Miss Sir
Happy Day Year New Not Let Come Go Look Wait Stop Sorry Good God Lord Man Woman Boy Girl Baby
Christmas Easter Halloween Thanksgiving Valentine Valentine's Lent Hanukkah Monday Tuesday Wednesday
Thursday Friday Saturday Sunday January February March April May June July August September October
November December""".split())
_ROLES = {"man", "woman", "men", "women", "boy", "girl", "all", "both", "crowd", "announcer", "narrator",
          "reporter", "voice", "driver", "guard", "dj", "waitress", "waiter", "bartender", "doctor", "nurse"}


def _uncontract(t: str) -> str:
    """Curly apostrophes -> straight, and "he'll" -> "he will": the word list normalises "he'll" to
    "hell" (a known false positive), which would drop good dialogue and reject good cards."""
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\b(\w+)'ll\b", r"\1 will", t)


def clean_line(text: str, wl=None) -> str:
    """Subtitle/transcript text -> plain dialogue: no tags, no sound cues, no listed words."""
    t = _TAGS.sub("", text)
    t = _SOUND.sub(" ", t)
    t = _SPEAKER.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" -")
    if wl is not None and t:
        from .subtitles import mask_text
        t, _ = mask_text(_uncontract(t), wl, "\x00")
        t = re.sub(r"\S*\x00+\S*", "", t)
        t = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s+", " ", t)).strip(" ,")
    return t if re.search(r"[A-Za-z]", t) else ""


def dialogue_in(cues: list[dict], start: float, end: float, wl=None) -> list[str]:
    """Cleaned, de-duplicated lines of the cues that overlap [start, end] (mostly inside)."""
    out: list[str] = []
    for c in sorted(cues, key=lambda c: float(c["start"])):
        a, b = float(c["start"]), float(c["end"])
        if b <= start or a >= end:
            continue
        if (min(b, end) - max(a, start)) < 0.5 * (b - a):   # mostly outside the span
            continue
        line = clean_line(str(c.get("text", "")), wl)
        if line and (not out or out[-1].lower() != line.lower()):
            out.append(line)
    return out


def names_near(cues: list[dict], start: float, end: float, window: float = 300.0, limit: int = 6) -> list[str]:
    """Character names heard around a span: SDH speaker labels ("Vanessa: ...") and capitalised
    words that are not at the start of a sentence, seen at least twice within `window` seconds."""
    from collections import Counter
    cnt: Counter = Counter()
    for c in cues:
        a, b = float(c["start"]), float(c["end"])
        if b < start - window or a > end + window / 3:
            continue
        near = 3 if (b > start - 90 and a < end + 30) else 1   # names close to the span count more
        text = _TAGS.sub("", str(c.get("text", "")))
        for m in _SPEAKER.finditer(text):
            if m.group(1) and m.group(1).strip().lower() not in _ROLES:
                cnt[m.group(1).strip()] += 2 * near
        body = _SOUND.sub(" ", _SPEAKER.sub("", text))
        for m in re.finditer(r"(?<![.!?:\n]\s)(?<!^)\b([A-Z][a-z]{2,})\b", body):
            w = m.group(1)
            if w not in _COMMON and w.lower() not in _ROLES:
                cnt[w] += near
    return [w for w, n in cnt.most_common(limit * 2) if n >= 2][:limit]


def film_title(video_name: str | None) -> str:
    """'Deadpool (2016) Remux-2160p Proper.mkv' -> 'Deadpool (2016)'."""
    if not video_name:
        return ""
    stem = Path(video_name).stem
    stem = re.sub(r"\s*\{edition-[^}]*\}", "", stem)
    m = re.match(r"^(.*?\(\d{4}\))", stem)
    return (m.group(1) if m else stem).replace(".", " ").strip()


def build_user_prompt(title: str, seconds: float, before: list[str], inside: list[str], after: list[str],
                      names: list[str] | None = None) -> str:
    from .cutplan import fmt_skipped
    parts = []
    if title:
        parts.append(f"Film: {title}")
    if names:
        parts.append("Character names heard around this part: " + ", ".join(names))
    parts.append(f"Length of the skipped part: {fmt_skipped(seconds)}")
    if before:
        parts.append("Dialogue just before (not skipped):\n" + "\n".join(f"- {x}" for x in before))
    parts.append("Dialogue in the skipped part:\n" + "\n".join(f"- {x}" for x in inside))
    if after:
        parts.append("Dialogue just after (not skipped):\n" + "\n".join(f"- {x}" for x in after))
    parts.append("Write the card text now: one or two short sentences about what happens in the skipped part.")
    return "\n\n".join(parts)


def tidy(text: str, max_sentences: int = 2, max_chars: int = 170) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = t.strip().split("\n\n")[0]
    t = re.sub(r"^\s*(card( text)?|summary|answer)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip().replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[\"\u201c\u201d]", "", t).strip("' ")
    sents = re.findall(r"[^.!?]+[.!?]+", t) or ([t] if t else [])
    out = ""
    for s in sents[:max_sentences]:
        s = s.strip()
        if out and len(out) + 1 + len(s) > max_chars:
            break
        out = f"{out} {s}".strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return out


def is_safe(text: str, wl=None) -> tuple[bool, str]:
    m = UNSAFE.search(text)
    if m:
        return False, f"unsafe word {m.group(0)!r}"
    if wl is not None:
        from .subtitles import mask_text
        _, n = mask_text(_uncontract(text), wl)
        if n:
            return False, "listed word"
    return True, ""


def summarize(cues: list[dict], start: float, end: float, video_name: str | None = None, wl=None,
              model: str | None = None, device: str = "auto", context_s: float = 20.0,
              allow_download: bool = True, log=sys.stderr) -> dict:
    """Card text for the span [start, end] from dialogue cues (subtitle cues or transcript
    segments: dicts with start, end, text). Returns {"text", "source", ...}; source is "model" or
    "fallback" (text is then "" and the renderer prints the plain card)."""
    from .cutplan import FALLBACK_TEXT
    inside = dialogue_in(cues, start, end, wl)
    res: dict = {"text": "", "source": "fallback", "fallback": FALLBACK_TEXT, "dialogue_lines": len(inside)}
    if not inside:
        res["reason"] = "no dialogue in the skipped part"
        return res
    key = model or chosen_model()
    if not is_installed(key) and not (allow_download and download_enabled()):
        res["reason"] = f"summary model {key} not installed"
        return res
    before = dialogue_in(cues, max(0.0, start - context_s), start, wl)[-4:]
    after = dialogue_in(cues, end, end + context_s, wl)[:3]
    user = build_user_prompt(film_title(video_name), end - start, before, inside, after,
                             names_near(cues, start, end))
    try:
        lm = load_model(key, device, log)
        raw, stats = lm.generate(SYSTEM_PROMPT, user)
    except Exception as e:  # missing weights, offline, bad export... never block the review
        res["reason"] = f"summary model unavailable: {e}"
        return res
    text = tidy(raw)
    ok, why = is_safe(text, wl)
    res.update(model=key, device=lm.device, raw=raw.strip(), stats=stats)
    if not text or not ok:
        res["reason"] = f"model answer rejected ({why or 'empty'})"
        return res
    res.update(text=text, source="model")
    return res


# ------------------------------------------------------------------ dialogue sources + review docs
def dialogue_cues(video: Path | None, doc: dict | None) -> tuple[list[dict], str]:
    """Dialogue for summaries: the fullest non-forced English text subtitle track of the video
    (SDH speaker labels give names), else the Whisper transcript saved in the review file."""
    if video is not None and Path(video).exists():
        try:
            from .scenes import _subtitle_sources
            subs = _subtitle_sources(Path(video))
        except Exception:
            subs = []
        full = [s for s in subs if not s.get("forced")] or subs
        if full:
            best = max(full, key=lambda s: len(s["cues"]))
            if best["cues"]:
                return best["cues"], best["origin"]
    tr = (doc or {}).get("transcript") or []
    if tr:
        return [{"start": float(t["start"]), "end": float(t["end"]), "text": str(t.get("text", ""))} for t in tr], "transcript"
    return [], "none"


def summarize_segment(seg: dict, cues: list[dict], video_name: str | None, wl=None, **kw) -> dict:
    return summarize(cues, float(seg["start"]), float(seg["end"]), video_name, wl, **kw)


def fill_review(doc: dict, video: Path | None, wl=None, overwrite: bool = False, log=sys.stderr, **kw) -> list[dict]:
    """Write card_text for every bridge cut in a review doc that has none (or all, with overwrite).
    Returns per-segment results. The doc is changed in place."""
    from .cutplan import treatment_of
    todo = [s for s in doc.get("segments", []) if s.get("action") == "cut" and treatment_of(s) in ("bridge", "obscure")
            and (overwrite or not (s.get("card_text") or "").strip())]
    if not todo:
        return []
    cues, src = dialogue_cues(video, doc)
    name = (doc.get("video") or {}).get("name") or (Path(video).name if video else None)
    out = []
    for s in todo:
        r = summarize_segment(s, cues, name, wl, log=log, **kw)
        r["id"], r["dialogue_source"] = s.get("id"), src
        if r["source"] == "model":
            s["card_text"] = r["text"]
            s["card_source"] = f"model:{r.get('model')}"
        print(f"[summary] {s.get('id')} {s['start']:.1f}-{s['end']:.1f}: "
              + (repr(r['text']) if r["text"] else f"fallback ({r.get('reason')})"), file=log, flush=True)
        out.append(r)
    return out
