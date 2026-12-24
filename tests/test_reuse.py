"""A re-analysis of an unchanged film times nothing and opens no audio; a changed word list costs only that word's
places; and the result is the one a fresh analysis gives."""
import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import align, audiocache, centre, cli, closepass, crude, media, muteplan, profanity as P  # noqa: E402
from cleanfilter.wordlist import WordList, normalize  # noqa: E402

LIST = "[tier:strong]\nshit*\nbitch*\n[tier:moderate]\ncrap\n[tier:blasphemy]\njesus\n"
CLOCK = 1.2345          # the subtitle file is this much early
LINES = ["Well this is a shit day for all of us", "Take the bag and leave right now", "You heard shit and shit again today",
         "That bitch took my favourite yellow umbrella", "Nothing happened here this whole evening",
         "Some more crap from the old basement", "Oh jesus please open that heavy door", "A dirty joke about the farmer"]


def spoken():
    """(start, end, word) of everything said, at times that do not round nicely; and the subtitle cues."""
    out, cues = [], []
    for k in range(40):
        text, t = LINES[k % len(LINES)], 5.0123456 + k * 7.0077
        ws = text.split()
        out += [(t + i * 0.3217, t + i * 0.3217 + 0.2513, w) for i, w in enumerate(ws)]
        cues.append((t - CLOCK, out[-1][1] - CLOCK, text))
    return out, cues


SAID, CUES = spoken()


def srt(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class ReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.film = Path(cls.td.name) / "Film.mkv"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=2:d=290",
                        "-f", "lavfi", "-i", "aevalsrc='0.01*random(1)|0.01*random(2)|0.1*random(3)|0|0|0':c=5.1:s=16000:d=290",
                        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "flac", str(cls.film)], check=True)
        cls.film.with_suffix(".en.srt").write_text("".join(
            f"{i}\n{srt(a)} --> {srt(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(CUES, 1)))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.words = self.dir / "words.txt"
        self.words.write_text(LIST)
        self.timed, self.lines, self.opened, self.transcribed, self.listened = [], [], 0, 0, 0
        real_open, real_locate, real_lines = audiocache.open_tracks, closepass.locate, closepass.locate_lines

        def open_tracks(*a, **k):
            self.opened += 1
            return real_open(*a, **k)

        def locate(targets, *a, **k):
            self.timed += [t.label for t in targets]
            return real_locate(targets, *a, **k)

        def locate_lines(idx, *a, **k):
            self.lines += list(idx)
            return real_lines(idx, *a, **k)

        def transcribe(video, model, channel=None, **kw):
            self.transcribed += 1
            ws = [P.Word(a, b, normalize(w), w, 0.8) for a, b, w in SAID]
            for w in ws:
                if channel is None and w.text == "bitch":     # the long pass hears it far too early: a second place
                    w.start, w.end = w.start - 3.1, w.end - 3.1
            return sorted(ws, key=lambda w: w.start), {"device": "cuda", "model": model, "transcript": [
                {"start": round(w.start, 3), "end": round(w.end, 3), "text": w.raw} for w in ws]}

        def windows(audio, wins, **kw):
            audio.window(0, 1)
            return [[P.Word(a, b, normalize(w), w) for a, b, w in SAID if x <= a and b <= y and w != "bitch"]
                    for x, y, _c in wins]

        def ctc(audio, a, b, words, ch, log):
            """Finds the words in order; is unsure of the lines with "crap", which are then muted whole."""
            audio.window(a, b, ch)
            out, pos = [], a
            for k, w in enumerate(words):
                hit = next((s for s in SAID if s[0] >= pos and s[1] <= b and normalize(s[2]) == normalize(w)), None)
                if hit:
                    pos = hit[1]
                    sure = 0.05 if int((hit[0] - 5) // 7.0077) % len(LINES) == 5 else 0.9
                    out.append(align.AlignedWord(k, w, hit[0], hit[1] + (0.4 if ch == "fc" and sure < 0.5 else 0), sure))
            return out

        def heard(video, stream, mutes, *a, **k):
            self.listened += len(mutes)
            return {id(m) for m in mutes if int(float(m["start"])) % 2}

        class Scorer:
            def score(self, texts):
                return [0.9 if "dirty" in t else 0.0 for t in texts]
        env = {"CLEANFILTER_AUDIO_CACHE_GB": "0", "CLEANFILTER_LOUD_DB": "0", "CLEANFILTER_CONFIG": str(self.dir)}
        real_detect = crude.detect
        for p in (mock.patch.dict(os.environ, env),
                  mock.patch.object(audiocache, "open_tracks", open_tracks),
                  mock.patch.object(closepass, "locate", locate), mock.patch.object(closepass, "locate_lines", locate_lines),
                  mock.patch.object(closepass, "whisper_windows", windows), mock.patch.object(closepass, "_ctc", ctc),
                  mock.patch.object(P, "choose_backend", return_value={"backend": "whispercpp", "requested": "auto", "reason": "t"}),
                  mock.patch("cleanfilter.whispercpp.transcribe", transcribe),
                  mock.patch.object(centre, "_heard_in_others", heard),
                  mock.patch.object(crude, "detect", lambda *a, **k: real_detect(*a, **{**k, "scorer": Scorer()}))):
            p.start()
            self.addCleanup(p.stop)

    def analyze(self, where="r", *flags):
        self.timed, self.lines, self.opened, self.transcribed, self.listened = [], [], 0, 0, 0
        a = cli.build_parser().parse_args(["analyze", str(self.film), "--no-nudity", "--no-scenes", "--no-llm", "--overwrite",
                                           "--wordlist", str(self.words), "--review-dir", str(self.dir / where),
                                           "--work-dir", str(self.dir / where), *flags])
        with contextlib.redirect_stderr(io.StringIO()):
            return json.loads(cli.analyze_one(self.film, a).read_text())

    def test_nothing_changed(self):
        fresh = self.analyze()
        n, plans = len(self.timed), self.listened
        self.assertGreater(min(n, plans, len(self.lines)), 4)
        self.assertTrue({"pinned", "line"} <= {s.get("timing") for s in fresh["segments"]})
        self.assertTrue(any(s["category"] == crude.CATEGORY for s in fresh["segments"]))
        for _ in range(2):          # a reused analysis can itself be reused
            again = self.analyze()
            self.assertEqual((self.timed, self.lines, self.opened, self.transcribed, self.listened), ([], [], 0, 0, 0))
            self.assertEqual(again["segments"], fresh["segments"])
            self.assertEqual(again["mute_plan"], fresh["mute_plan"])

    def test_one_word_more_and_one_less(self):
        self.analyze()
        self.words.write_text(LIST.replace("crap\n", "crap\numbrella\n"))
        more = self.analyze()
        self.assertEqual(sorted(set(self.timed)), ["umbrella"])
        self.assertEqual((len(self.timed), self.transcribed), (5, 0))
        self.assertEqual(more["segments"], self.analyze("fresh1")["segments"])
        self.words.write_text(LIST.replace("jesus\n", ""))
        less = self.analyze()
        self.assertEqual((self.timed, self.opened), ([], 0))
        self.assertEqual(less["segments"], self.analyze("fresh2")["segments"])

    def test_transcribe_again_and_another_track(self):
        self.analyze()
        n = len(self.timed)
        self.analyze("r", "--transcribe-again")
        self.assertEqual((len(self.timed), self.transcribed), (n, 2))
        lang = cli.load_language(next((self.dir / "r").glob("*.language.json")), self.film, mock.Mock(transcribe_again=False))
        lang["close_pass"]["audio_stream"] = 3
        with mock.patch.object(P, "detect_close", wraps=P.detect_close):
            self.transcribed = 0
            P.detect(self.film, model="m", wordlist=str(self.words), audio_stream=0, reuse=lang, log=io.StringIO())
        self.assertGreater(self.transcribed, 0)

    def test_a_file_saved_by_the_previous_version(self):
        """No line, no word number, no dropped places, no crude lines: the words of a line still keep their own place."""
        fresh = self.analyze()
        f = next((self.dir / "r").glob("*.language.json"))
        d = json.loads(f.read_text())
        rows = [{k: v for k, v in t.items() if k not in ("cue_word", "line", "heard", "note")}
                for t in d["close_pass"]["targets"] if "note" not in t]
        dropped = len(d["close_pass"]["targets"]) - len(rows)
        self.assertGreater(dropped, 0)
        for k in ("crude_lines", "mute_plan"):
            d.pop(k)
        d["close_pass"] = {"targets": rows}
        f.write_text(json.dumps(d))
        again = self.analyze()
        self.assertEqual(len(self.timed), dropped)       # only what was never saved, and only this once
        self.assertEqual(again["segments"], fresh["segments"])
        self.analyze()
        self.assertEqual((self.timed, self.opened), ([], 0))


class RestoreTests(unittest.TestCase):
    def test_a_word_twice_in_a_line_and_rounded_places(self):
        import tempfile as t_
        with t_.TemporaryDirectory() as td:
            (Path(td) / "w").write_text(LIST)
            wl = WordList.load(Path(td) / "w", ["all"])
        cues = [(12.3449996, 14.0, "shit and shit")]
        ts = closepass.subtitle_targets(cues, wl, None)
        for t, a in zip(ts, (12.4, 13.5)):
            t.timing, t.reason, t.start, t.end, t.word = "pinned", "r", a, a + .3, (a, a + .3)
        rows = json.loads(json.dumps([closepass.target_row(t) for t in ts]))
        for saved in (rows, [{k: v for k, v in r.items() if k not in ("cue_word", "line")} for r in rows]):
            new = closepass.subtitle_targets(cues, wl, None)
            self.assertEqual(closepass.restore(new, copy.deepcopy(saved)), [])
            self.assertEqual([t.start for t in new], [12.4, 13.5])
        moved = closepass.subtitle_targets([(12.5, 14.1, "shit and shit")], wl, None)
        self.assertEqual(len(closepass.restore(moved, rows)), 2)


if __name__ == "__main__":
    unittest.main()
