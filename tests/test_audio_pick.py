import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import media  # noqa: E402


def a(codec, ch, br=0, **tags):
    d = {"codec_name": codec, "channels": ch, "bit_rate": str(br), "tags": tags, "disposition": {}}
    return d


class PickAudioTests(unittest.TestCase):
    def pick(self, streams):
        with mock.patch.object(media, "streams", return_value=streams):
            return media.pick_audio_stream("x.mkv", detect=False)

    def test_single_or_first(self):
        self.assertEqual(self.pick([a("ac3", 6)]), 0)
        self.assertEqual(self.pick([a("truehd", 8, language="eng"), a("ac3", 6, language="eng")]), 0)

    def test_prefers_main_mix_over_odd_first_track(self):
        # Deadpool & Wolverine remux: 5.1 AC3 384k first, TrueHD 7.1 second, AC3 640k third
        self.assertEqual(self.pick([a("ac3", 6, 384000), a("truehd", 8), a("ac3", 6, 640000)]), 1)

    def test_skips_commentary_and_foreign(self):
        s = [a("ac3", 2, language="eng", title="Director's Commentary"), a("dts", 6, language="fre"),
             a("ac3", 6, language="eng")]
        self.assertEqual(self.pick(s), 2)

    def test_detected_language_beats_channel_guess(self):
        # untagged Russian dub first; detection says stream 0 is Russian, 1 and 2 English
        s = [a("truehd", 8), a("ac3", 6, 640000), a("ac3", 2, 192000)]
        det = {0: "ru", 1: "en", 2: "en"}

        def fake(path, i, dur, log):
            return det[i], 0.95, {det[i]: 1}
        with mock.patch.object(media, "streams", return_value=s), \
                mock.patch.object(media, "duration", return_value=7000.0), \
                mock.patch.object(media, "_cache_file", return_value=Path(self._tmp) / "c.json"), \
                mock.patch.object(media, "detect_language_of", side_effect=fake) as d:
            self.assertEqual(media.pick_audio_stream(self._vid, language="en"), 1)
            self.assertEqual(d.call_count, 3)
            # cached: no second detection
            self.assertEqual(media.pick_audio_stream(self._vid, language="en"), 1)
            self.assertEqual(d.call_count, 3)
            self.assertEqual(media.pick_audio_stream(self._vid, language="ru"), 0)

    def _samples(self, dur, answers):
        """Run detect_language_of on a film of `dur` s; returns (result, the sample start times it used)."""
        starts, it = [], iter(answers)

        def fake_run(cmd, **k):
            starts.append(float(cmd[cmd.index("-ss") + 1]))
            Path(cmd[-1]).write_bytes(b"x" * 40000)
            return mock.Mock(returncode=0)
        with mock.patch.object(media.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(media, "_whisper_language", side_effect=lambda w, log: next(it)):
            return media.detect_language_of(self._vid, 0, dur), starts

    def test_language_samples_of_a_film(self):
        # two sure samples that agree are enough; otherwise all seven are taken
        res, starts = self._samples(7000.0, [("en", 0.95)] * 7)
        self.assertEqual((res[0], starts), ("en", [3485.0, 1735.0]))
        for dur in (100.0, 7000.0):
            res, starts = self._samples(dur, [("en", 0.95), ("ru", 0.95)] + [("ru", 0.95)] * 5)
            self.assertEqual((res[0], len(starts)), ("ru", 7))

    def test_a_short_clip_is_not_sampled_seven_times_over(self):
        res, starts = self._samples(30.0, [("en", 0.4)] * 7)
        self.assertEqual((res[0], starts), ("en", [0.0, 10.5]))
        res, starts = self._samples(60.0, [("en", 0.4)] * 7)
        self.assertEqual(starts, [15.0, 0.0, 30.0])

    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self._tmp = self._td.name
        self._vid = str(Path(self._tmp) / "x.mkv")
        Path(self._vid).write_bytes(b"x")
        self.addCleanup(self._td.cleanup)

    def test_lang_code(self):
        self.assertEqual(media.lang_code("eng"), "en")
        self.assertEqual(media.lang_code("rus"), "ru")
        self.assertEqual(media.lang_code("en"), "en")
        self.assertIsNone(media.lang_code(None))
        self.assertIsNone(media.lang_code("und"))


if __name__ == "__main__":
    unittest.main()
