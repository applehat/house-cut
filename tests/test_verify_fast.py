"""The mute check decodes each audio track once and works from that: the muted audio is built in memory and
later rounds listen only around what the last fix changed."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cleanfilter import verify
from cleanfilter.profanity import Word


def W(a, b, t):
    return Word(a, b, t, t)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class FastVerifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        d = Path(cls.td.name)
        cls.video = d / "v.mkv"
        # 5.1: a 1 kHz "voice" in the centre, a 300 Hz bed in the other channels
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=5:d=20",
                        "-f", "lavfi", "-i", "sine=frequency=1000:duration=20", "-f", "lavfi", "-i",
                        "sine=frequency=300:duration=20", "-filter_complex",
                        "[1:a]volume=0.1[c];[2:a]volume=0.02,asplit=5[a][b][l][x][y];"
                        "[a][b][c][l][x][y]join=inputs=6:channel_layout=5.1:map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR[o]",
                        "-map", "0:v", "-map", "[o]", "-c:v", "libx264", "-c:a", "flac", str(cls.video)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def doc(self, *segs):
        return {"schema": "cleanfilter-review", "version": 1, "status": "pending_review", "video": {},
                "segments": [{"id": f"s{i:04d}", "start": a, "end": b, "action": "mute", "category": "profanity"}
                             for i, (a, b) in enumerate(segs, 1)]}

    def rms(self, x, a, b):
        y = x[int(a * verify.RATE):int(b * verify.RATE)].astype(np.float64) / 32768
        return float(np.sqrt(np.mean(y * y)))

    def test_one_decode_feeds_levels_and_the_muted_audio(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict("os.environ", {"CLEANFILTER_LOUD_DB": "0"}):
            cache = verify.AudioCache(self.video, [0], Path(td), io.StringIO())
            try:
                self.assertEqual(cache.data[0].shape[1], 6)
                self.assertAlmostEqual(cache.data[0].shape[0] / verify.RATE, 20.0, delta=0.2)
                with mock.patch("cleanfilter.centre.read_window", side_effect=AssertionError("no per-mute ffmpeg")), \
                        mock.patch("cleanfilter.centre._heard_in_others", return_value=set()):
                    centre_only, notes = verify.clean_mono(cache, self.doc((5.0, 7.0)), 0, "centre", log=io.StringIO())
                    everything, _ = verify.clean_mono(cache, self.doc((5.0, 7.0)), 0, "all", log=io.StringIO())
                self.assertEqual(notes["mute_mode"], "centre-aware")
                loud, bed = self.rms(centre_only, 1, 4), self.rms(centre_only, 5.2, 6.8)
                self.assertLess(bed, loud * 0.8)     # the voice is gone from the mute
                self.assertGreater(bed, 0.002)        # the bed plays on
                self.assertEqual(self.rms(everything, 5.2, 6.8), 0.0)
                self.assertAlmostEqual(self.rms(everything, 1, 4), loud, delta=loud * 0.05)
            finally:
                cache.close()

    def test_later_rounds_listen_only_around_the_fix(self):
        review = Path(self.td.name) / "r.cleanfilter.json"
        review.write_text(json.dumps(self.doc((5.0, 5.5))))
        lengths = []

        def fake(wav, model, language, device, backend, log):
            import wave
            with wave.open(str(wav)) as w:
                lengths.append(w.getnframes() / w.getframerate())
            words = [W(15.0, 15.4, "shit")] if len(lengths) == 1 else []
            return words, {"backend": "x", "model": "m", "device": "cpu", "transcribe_s": 0.1}

        with mock.patch.object(verify, "_transcribe", fake):
            r = verify.run(self.video, review, fix=True, mute_mode="all", log=io.StringIO())
        self.assertEqual((r["initial_count"], r["remaining"], len(r["rounds"])), (1, 0, 3))
        self.assertGreater(lengths[0], 19)                      # round 1: the whole film
        self.assertLess(lengths[1], 2 * verify.WINDOW_PAD + 3)   # round 2: one window around the new mute
        self.assertEqual(r["rounds"][1]["scope"], "around the last fix")

    def check(self, review, hear, **kw):
        """verify.run where the n-th listening (from 1) hears hear.get(n) of the whole film's words, seconds
        listened to in self.lengths; a word in a window is not modelled (the windows hear nothing)."""
        import wave
        self.lengths = []

        def fake(wav, model, language, device, backend, log):
            with wave.open(str(wav)) as w:
                self.lengths.append(w.getnframes() / w.getframerate())
            return hear.get(len(self.lengths), []), {"backend": "x", "model": "m", "device": "cpu", "transcribe_s": 0.1}

        self.log = io.StringIO()
        with mock.patch.object(verify, "_transcribe", fake):
            return verify.run(self.video, review, mute_mode="all", log=self.log, **kw)

    def fresh(self, name, *segs):
        review = Path(self.td.name) / f"{name}.cleanfilter.json"
        review.write_text(json.dumps(self.doc(*segs)))
        verify.verify_path_for(review).unlink(missing_ok=True)
        return review

    def edit(self, review, f):
        d = json.loads(review.read_text())
        f(d["segments"])
        review.write_text(json.dumps(d))

    def test_the_whole_film_again_until_a_pass_hears_nothing(self):
        review = self.fresh("until", (5.0, 5.5))
        r = self.check(review, {1: [W(15.0, 15.4, "shit")], 3: [W(10.0, 10.4, "bitch")]}, fix=True)
        self.assertEqual([x["scope"] for x in r["rounds"]],
                         ["whole film", "around the last fix", "whole film", "around the last fix", "whole film"])
        self.assertEqual((r["passes"], r["settled"], r["remaining"], len(r["changes"])), (3, True, 0, 2))
        self.assertIn("listening to the whole film again (pass 3)", self.log.getvalue())

    def test_it_stops_and_says_so_when_every_pass_finds_something(self):
        review = self.fresh("cap", (5.0, 5.5))
        r = self.check(review, {1: [W(15.0, 15.4, "shit")], 3: [W(10.0, 10.4, "bitch")]}, fix=True, passes=2)
        self.assertEqual((r["passes"], r["settled"], r["remaining"], r["unverified_changes"]), (2, False, 0, 0))
        self.assertIn("there may be more", verify.summary_line(r))

    def test_a_word_no_fix_reaches_does_not_go_on_for_ever(self):
        review = self.fresh("stuck", (5.0, 5.5))
        with mock.patch.object(verify, "apply_fix", return_value=[]):
            r = self.check(review, {n: [W(19.0, 19.3, "shit")] for n in range(1, 99)}, fix=True)
        self.assertEqual((len(r["rounds"]), r["remaining"]), (1, 1))
        # and the next render looks there again
        self.check(review, {}, fix=True, changed_only=True)
        self.assertEqual(len(self.lengths), 1)
        self.assertLess(self.lengths[0], 13)

    def test_other_places_still_get_their_passes_when_one_is_stuck(self):
        review = self.fresh("stuck2", (5.0, 5.5))
        real = verify.apply_fix
        with mock.patch.object(verify, "apply_fix", lambda d, items, c, n: real(
                d, [i for i in items if i["matched"] != "shit"], c, n)):
            r = self.check(review, {1: [W(15.0, 15.4, "shit"), W(1.0, 1.4, "bitch")], 2: [W(3.0, 3.1, "x")]}, fix=True)
        self.assertEqual((r["passes"], r["settled"], len(r["changes"])), (2, True, 1))

    def test_only_the_track_that_is_written_is_heard(self):
        review = self.fresh("tracks", (5.0, 5.5))
        with mock.patch("cleanfilter.media.plan_audio_tracks", return_value={"keep": [0, 0]}):
            self.check(review, {}, main_only=True)
            one = len(self.lengths)
            self.check(review, {})
        self.assertEqual((one, len(self.lengths)), (1, 2))

    def test_a_render_after_a_small_change_listens_only_there(self):
        review = self.fresh("small", (2.0, 2.5), (17.0, 17.5))
        self.check(review, {}, fix=True, changed_only=True)
        self.assertGreater(self.lengths[0], 19)         # never checked: the whole film
        self.check(review, {}, fix=True, changed_only=True)
        self.assertEqual(self.lengths, [])              # nothing changed
        self.assertIn("nothing changed", self.log.getvalue())
        self.edit(review, lambda s: s[1].update(end=17.8))
        r = self.check(review, {1: [W(1.0, 1.4, "shit")]}, fix=True, changed_only=True)
        self.assertLess(self.lengths[0], 10)            # one window at the end of the film
        self.assertEqual(r["rounds"][0]["scope"], "around what changed since the last check")
        self.assertEqual(r["passes"], 0)
        self.assertIsNone(r["settled"])
        self.check(review, {}, fix=True, changed_only=True)
        self.assertEqual(self.lengths, [])              # that was the last thing to hear
        self.check(review, {}, fix=True)
        self.assertGreater(self.lengths[0], 19)         # the Check mutes button: always everything

    def test_a_removed_or_kept_mute_is_a_change_too(self):
        for name, f in {"removed": lambda s: s.pop(1), "kept": lambda s: s[1].update(action="keep")}.items():
            with self.subTest(name):
                review = self.fresh(name, (2.0, 2.5), (17.0, 17.5))
                self.check(review, {}, fix=True)
                self.edit(review, f)
                self.check(review, {}, fix=True, changed_only=True)
                self.assertEqual(len(self.lengths), 1)
                self.assertLess(self.lengths[0], 10)

    def test_another_word_list_or_an_unrepaired_find_means_the_whole_film(self):
        review = self.fresh("words", (2.0, 2.5))
        self.check(review, {}, fix=True)
        words = Path(self.td.name) / "w.txt"
        words.write_text("[tier:strong]\nzounds\n[tier:moderate]\ndrat\n[tier:blasphemy]\negad\n")
        self.check(review, {}, fix=True, changed_only=True, wordlist=str(words))
        self.assertGreater(self.lengths[0], 19)
        self.check(review, {1: [W(15.0, 15.4, "shit")]})     # only reports it
        self.check(review, {}, fix=True, changed_only=True)
        self.assertGreater(self.lengths[0], 19)

    def test_an_edit_saved_while_the_repair_listens_is_listened_to(self):
        review = self.fresh("meanwhile", (2.0, 2.5))
        real = verify.save_fixes

        def save(path, doc, ch):
            if not getattr(self, "edited", False):
                self.edited = True
                self.edit(review, lambda s: s.append({"id": "s0050", "start": 8.0, "end": 8.4, "action": "mute",
                                                      "category": "profanity"}))
            real(path, doc, ch)

        with mock.patch.object(verify, "save_fixes", save):
            self.check(review, {1: [W(18.0, 18.4, "shit")]}, fix=True, passes=1)
        self.assertGreater(self.lengths[1], 15)     # two windows: the new mute and the reviewer's own

    def test_window_words_are_mapped_back_to_film_time(self):
        samples = np.zeros(verify.RATE * 100, np.int16)

        def fake(wav, model, language, device, backend, log):
            # two windows of 10 s with a 1 s gap: a word 2 s into the second window
            return [W(13.0, 13.4, "shit")], {}

        with tempfile.TemporaryDirectory() as td, mock.patch.object(verify, "_transcribe", fake):
            words, _ = verify._listen(samples, Path(td), [(20.0, 30.0), (60.0, 70.0)], None, "en", "auto", None, None)
        self.assertAlmostEqual(words[0].start, 62.0, places=3)
        self.assertEqual(verify._windows_around([{"to": [10, 11]}, {"to": [14, 15]}, {"to": [90, 91]}], 93.0),
                         [(5.0, 20.0), (85.0, 93.0)])


if __name__ == "__main__":
    unittest.main()
