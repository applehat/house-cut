"""A repaired review stays repaired: checked again by a recogniser that hears the same, it reports 0 and changes
nothing; and what a repair saved is not lost to the review page, nor the other way round."""
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import centre, closepass, media, muteplan, profanity as P, verify  # noqa: E402
from cleanfilter.wordlist import normalize  # noqa: E402

R = verify.RATE


def W(a, b, raw):
    return P.Word(a, b, normalize(raw), raw)


def seg(i, a, b, action="mute", **kw):
    return {"id": f"s{i:04d}", "start": a, "end": b, "action": action, "suggested_action": action,
            "category": "profanity", "confidence": 0.9, "reason": "x", "label": "shit", **kw}


class Ears:
    """Hears each (start, end, word) of the film where the clean audio still sounds during it. `dreams` are
    words it reports whenever it listens to the whole film, whatever is there."""

    def __init__(self, words, dreams=()):
        self.words, self.dreams, self.before = words, dreams, None

    def audible(self, x, a, b):
        y = x[int(a * R):int(b * R)]
        return len(y) > 0 and np.mean(np.abs(y) > 1000) > 0.15

    def listen(self, samples, folder, windows, *a):
        if self.before:
            self.before()
        x = np.asarray(samples, np.int32)
        out = [W(*w) for w in self.words if self.audible(x, w[0], w[1])
               and (windows is None or any(p <= w[0] < q for p, q in windows))]
        out += [W(*d) for d in self.dreams] if windows is None else []
        return sorted(out, key=lambda w: w.start), {"backend": "x", "model": "m", "device": "cuda", "transcribe_s": 0.0}

    def close(self, audio, windows, **kw):
        return [[W(*w) for w in self.words if a <= w[0] and w[1] <= b
                 and np.mean(np.abs(audio.window(w[0], w[1])) > 0.03) > 0.15] for a, b, _c in windows]


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class RepairCase(unittest.TestCase):
    # what is said: (start, end, word); the third is also in the other speakers
    SAID = [(5.0, 5.4, "shit"), (12.0, 12.6, "bitch"), (20.0, 20.4, "shit"), (30.0, 30.3, "shit"), (30.8, 31.1, "shit")]

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        env = mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_DIR": str(self.dir / "kept"), "CLEANFILTER_LOUD_DB": "0"})
        env.start()
        self.addCleanup(env.stop)
        x = np.zeros((40 * 16000, 6), np.int16)
        rng = np.random.default_rng(0)
        for a, b, _w in self.SAID:
            i, j = int(a * 16000), int(b * 16000)
            x[i:j, 2] = rng.integers(-12000, 12000, j - i)
        x[20 * 16000:int(20.4 * 16000), 0] = x[20 * 16000:int(20.4 * 16000), 2]
        self.film = self.dir / "film.wav"
        with wave.open(str(self.film), "wb") as w:
            w.setnchannels(6)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(x.tobytes())
        self.review = self.dir / "film.cleanfilter.json"
        self.ears = Ears(self.SAID)
        real = media.probe

        def probe(p, *a, **k):
            info = copy.deepcopy(real(p, *a, **k))
            for s in info["streams"]:
                s["channel_layout"] = "5.1"
            return info
        for p in (mock.patch.object(verify, "_listen", lambda *a: self.ears.listen(*a)),
                  mock.patch.object(closepass, "whisper_windows", lambda *a, **k: self.ears.close(*a, **k)),
                  mock.patch.object(P, "choose_backend", return_value={"backend": "whispercpp", "device": "cuda"}),
                  mock.patch.object(centre, "_heard_in_others", return_value=set()),
                  mock.patch.object(media, "probe", probe)):
            p.start()
            self.addCleanup(p.stop)

    def write(self, *segs):
        self.review.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved",
                                           "video": {"duration": 40.0}, "segments": list(segs)}))

    def saved(self):
        return json.loads(self.review.read_text())

    def repair(self, mode="centre", **kw):
        return verify.run(self.film, self.review, fix=True, mute_mode=mode, log=io.StringIO(), **kw)


class StableTests(RepairCase):
    def check_twice(self, mode):
        self.write(seg(1, 5.1, 5.6), seg(2, 12.0, 12.3), seg(3, 19.9, 20.5))
        first = self.repair(mode)
        self.assertGreaterEqual(first["initial_count"], 3)
        self.assertEqual((first["remaining"], first["unverified_changes"]), (0, 0))
        before = self.review.read_bytes()
        for _ in range(2):
            again = self.repair(mode)
            self.assertEqual((again["initial_count"], again["remaining"], again["changes"]), (0, 0, []))
            self.assertEqual(len(again["rounds"]), 1)
            self.assertEqual(self.review.read_bytes(), before)

    def test_a_repaired_review_checked_again_is_left_alone(self):
        self.check_twice("centre")

    def test_the_same_when_every_channel_is_muted(self):
        self.check_twice("all")

    def test_a_word_heard_where_nothing_sounds_is_not_repaired_every_time(self):
        """The whole-film pass reports a word inside a mute that is already silent: there is nothing to widen.
        The repair used to count it, "widen" the mute to what it was, and find it again in the next run."""
        self.write(seg(1, 4.9, 5.6, mute_all=True), seg(2, 11.9, 12.8), seg(3, 19.9, 20.5, mute_all=True), seg(4, 29.9, 31.3))
        self.ears.dreams = [(5.1, 5.3, "shit")]
        before = self.saved()["segments"]
        r = self.repair("all")
        self.assertEqual((r["initial_count"], r["remaining"], r["changes"]), (0, 0, []))
        self.assertEqual([(g["word"], g["segment_id"]) for g in r["guessed"]], [("shit", "s0001")])
        self.assertIn("silent", verify.summary_line(r))
        self.assertEqual(self.saved()["segments"], before)

    def test_a_word_timed_into_a_silent_mute_is_looked_for_around_it(self):
        """Whole-film word times drift by seconds: the word reported inside the silent mute is the one after it."""
        self.write(seg(1, 9.0, 11.0), *[seg(k + 2, a - .1, b + .1) for k, (a, b, _w) in enumerate(self.SAID) if k != 1])
        listen = self.ears.listen

        def drifting(samples, folder, windows, *a):
            words, info = listen(samples, folder, windows, *a)
            if windows is None:
                for w in words:
                    w.start, w.end = w.start - 2, w.end - 2
            return words, info
        self.ears.listen = drifting
        r = self.repair("all")
        self.assertEqual((r["initial_count"], r["remaining"], r["guessed"]), (1, 0, []))
        self.assertTrue(any(s["start"] <= 12.0 and s["end"] >= 12.6 for s in self.saved()["segments"]))

    def test_the_same_word_twice_within_a_second_gets_two_mutes(self):
        self.write(*[seg(k + 1, a - .1, b + .1, mute_all=True) for k, (a, b, _w) in enumerate(self.SAID[:3])])
        r = self.repair("all", rounds=1)
        self.assertEqual(r["initial_count"], 2)
        self.assertEqual([c["change"] for c in r["changes"]], ["added", "added"])

    def test_a_close_check_that_failed_is_reported(self):
        self.write(seg(1, 4.9, 5.6))
        with mock.patch.object(closepass, "whisper_windows", side_effect=RuntimeError("out of memory")):
            r = verify.run(self.film, self.review, mute_mode="all", log=io.StringIO())
        self.assertIn("out of memory", r["rounds"][0]["close_check_error"])
        self.assertIn("close check", verify.summary_line(r))


class SharedFileTests(RepairCase):
    """The review page saves the whole list of segments, the repair works for minutes on its own copy."""

    def test_edits_made_during_the_repair_are_kept(self):
        self.write(seg(1, 5.1, 5.6), seg(2, 12.0, 12.7), seg(3, 19.9, 20.5), seg(4, 29.9, 31.3))

        def edit():
            self.ears.before = None
            d = self.saved()
            d["segments"][1]["action"] = "keep"
            d["segments"].append(seg(5, 35.0, 36.0, category="manual", label="mine"))
            d["subtitles"] = {"style": "clean"}
            self.review.write_text(json.dumps(d))
        self.ears.before = edit
        r = self.repair("all")
        d = self.saved()
        by = {s["id"]: s for s in d["segments"]}
        self.assertEqual((by["s0002"]["action"], by["s0005"]["label"], d["subtitles"]), ("keep", "mine", {"style": "clean"}))
        self.assertLess(by["s0001"]["start"], 5.0)
        self.assertEqual(r["remaining"], 0)

    def test_an_id_taken_meanwhile(self):
        self.write(seg(1, 4.9, 5.6), seg(3, 19.9, 20.5), seg(4, 29.9, 31.3))

        def edit():
            self.ears.before = None
            d = self.saved()
            d["segments"].append(seg(5, 35.0, 36.0, category="manual", label="mine"))
            self.review.write_text(json.dumps(d))
        self.ears.before = edit
        r = self.repair("all")
        segs = {s["id"]: s for s in self.saved()["segments"]}
        self.assertEqual((len(segs), segs["s0005"]["label"]), (5, "mine"))
        self.assertEqual(segs[r["changes"][0]["segment_id"]]["source"], "verify")

    def test_a_page_opened_before_the_repair_does_not_undo_it(self):
        self.write(seg(1, 5.1, 5.6), seg(3, 19.9, 20.5), seg(4, 29.9, 31.3))
        page = self.saved()
        self.repair("all")
        fixed = self.saved()
        mine = copy.deepcopy(page["segments"])
        mine[1]["reviewed"] = True
        self.assertTrue(verify.keep_repairs(fixed, mine, None))
        got = {s["id"]: (s["start"], s["end"]) for s in mine}
        self.assertEqual(got, {s["id"]: (s["start"], s["end"]) for s in fixed["segments"]})
        self.assertTrue(next(s for s in mine if s["id"] == "s0003")["reviewed"])

    def test_a_page_that_has_seen_the_repair_may_change_it(self):
        self.write(seg(1, 5.1, 5.6), seg(3, 19.9, 20.5), seg(4, 29.9, 31.3))
        self.repair("all")
        doc = self.saved()
        mine = [s for s in copy.deepcopy(doc["segments"]) if s.get("source") != "verify"]
        mine[0]["start"] = 5.05
        want = copy.deepcopy(mine)
        self.assertFalse(verify.keep_repairs(doc, mine, doc["repairs"][-1]["n"]))
        self.assertEqual(mine, want)

    def test_a_word_the_reviewer_keeps_stays_kept(self):
        self.write(seg(1, 5.1, 5.6), seg(3, 19.9, 20.5), seg(4, 29.9, 31.3))
        mine = self.saved()["segments"]
        self.repair("all")
        mine[0]["action"] = "keep"
        verify.keep_repairs(self.saved(), mine, None)
        self.assertEqual((mine[0]["action"], mine[0]["start"]), ("keep", 5.1))


if __name__ == "__main__":
    unittest.main()
