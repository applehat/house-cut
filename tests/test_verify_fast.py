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
        self.assertEqual((r["initial_count"], r["remaining"], len(r["rounds"])), (1, 0, 2))
        self.assertGreater(lengths[0], 19)                      # round 1: the whole film
        self.assertLess(lengths[1], 2 * verify.WINDOW_PAD + 3)   # round 2: one window around the new mute
        self.assertEqual(r["rounds"][1]["scope"], "around the last fix")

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
