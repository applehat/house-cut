"""Rebuild a review with `analyze --thorough`, reusing saved work for everything but the new pass.

    python thorough_saved.py SAVED_DIR -- analyze VIDEO [analyze options...]

SAVED_DIR holds the earlier run's profanity (with `words`), nudity and scenes JSON. The first
transcription is replayed from the saved words; the centre-channel pass is real (it is what is new);
nudity and scenes results are replayed. Everything else (subtitle cross-check, review building) is
the normal code path.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import cli, nudity, profanity, scenes, whispercpp  # noqa: E402
from cleanfilter.wordlist import normalize  # noqa: E402

saved = Path(sys.argv[1])
load = lambda suffix: json.loads(next(saved.glob(f"*.{suffix}.json")).read_text(encoding="utf-8"))  # noqa: E731
prof, nud, sc = load("profanity"), load("nudity"), load("scenes")

real = whispercpp.transcribe


def transcribe(video, model, **kw):
    if kw.get("channel") is not None:
        return real(video, model, **kw)
    words = [profanity.Word(w["start"], w["end"], normalize(w["word"]), w["word"]) for w in prof["words"]]
    meta = {"backend": "whisper.cpp", "model": prof.get("model"), "device": prof.get("device", "cuda"),
            "transcript": prof.get("transcript", []), "transcribe_s": prof["whisper"].get("transcribe_s", 0)}
    return words, meta


whispercpp.transcribe = transcribe
nudity.detect = lambda *a, **k: nud
scenes.detect = lambda *a, **k: sc
t0 = time.time()
rc = cli.main(sys.argv[3:])
print(f"[thorough_saved] total {time.time() - t0:.0f}s (real work: the centre pass; the rest replayed)", file=sys.stderr)
raise SystemExit(rc)
