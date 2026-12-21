"""Run `analyze` with the profanity stage replaced by a saved profanity JSON (skips re-transcribing).

    python reanalyze_with_saved_profanity.py PROFANITY.json -- analyze VIDEO [analyze options...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import cli, profanity  # noqa: E402

saved = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
profanity.detect = lambda *a, **k: saved
raise SystemExit(cli.main(sys.argv[3:]))
