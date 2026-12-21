"""Rebuild a review with `analyze --thorough`, reusing saved work.

    python thorough_saved.py SAVED_DIR [--replay-centre] -- analyze VIDEO [analyze options...]

SAVED_DIR is either
  * an earlier `analyze` run's detector JSON (*.profanity.json with `words`, *.nudity.json, *.scenes.json), or
  * a multipass.py work directory (pass-baseline.json, pass-centre.json), which has no nudity or scenes
    (run `analyze --no-nudity` then).
The first transcription is replayed from the saved words. The centre-channel pass is real unless
--replay-centre is given (then pass-centre.json of the work directory is replayed). Nudity and scenes
results are replayed. Everything else (subtitle cross-check, review building) is the normal code path.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import cli, nudity, profanity, scenes, whispercpp  # noqa: E402
from cleanfilter.wordlist import normalize  # noqa: E402

args = sys.argv[1:]
sep = args.index("--")
opts, rest = args[:sep], args[sep + 1:]
saved = Path(opts[0])
replay_centre = "--replay-centre" in opts


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def words_of(rows):
    return [profanity.Word(r[0], r[1], normalize(r[2]), r[2]) for r in rows]


if (saved / "pass-baseline.json").exists():
    base = jload(saved / "pass-baseline.json")
    first = words_of(base["words"])
    first_meta = {"backend": "whisper.cpp", "model": base["info"]["model"], "device": base["info"]["device"],
                  "transcript": [], "transcribe_s": base["info"]["transcribe_s"]}
    nud = sc = None
else:
    load = lambda suffix: jload(next(saved.glob(f"*.{suffix}.json")))  # noqa: E731
    prof, nud, sc = load("profanity"), load("nudity"), load("scenes")
    first = words_of([[w["start"], w["end"], w["word"]] for w in prof["words"]])
    first_meta = {"backend": "whisper.cpp", "model": prof.get("model"), "device": prof.get("device", "cuda"),
                  "transcript": prof.get("transcript", []), "transcribe_s": prof["whisper"].get("transcribe_s", 0)}

real = whispercpp.transcribe


def transcribe(video, model, **kw):
    if kw.get("channel") is not None:
        if replay_centre:
            c = jload(saved / "pass-centre.json")
            return words_of(c["words"]), {"device": c["info"]["device"]}
        return real(video, model, **kw)
    return first, dict(first_meta)


whispercpp.transcribe = transcribe
if nud is not None:
    nudity.detect = lambda *a, **k: nud
if sc is not None:
    scenes.detect = lambda *a, **k: sc
t0 = time.time()
rc = cli.main(rest)
print(f"[thorough_saved] total {time.time() - t0:.0f}s", file=sys.stderr)
raise SystemExit(rc)
