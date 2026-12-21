import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import media, profanity as P  # noqa: E402
from cleanfilter.wordlist import WordList, normalize  # noqa: E402


def W(start, end, raw):
    return P.Word(start, end, normalize(raw), raw)


def stream(ch, layout):
    return {"codec_name": "truehd", "channels": ch, "channel_layout": layout}


class AudioLayoutTests(unittest.TestCase):
    def lay(self, ch, layout):
        with mock.patch.object(media, "streams", return_value=[stream(ch, layout)]):
            return media.audio_layout("x.mkv", 0)

    def test_surround_layouts_have_a_centre(self):
        for ch, name in ((6, "5.1"), (6, "5.1(side)"), (8, "7.1"), (6, "5.0"), (3, "3.0")):
            self.assertEqual(self.lay(ch, name)["centre"], 2, name)

    def test_stereo_mono_and_centreless_layouts_have_none(self):
        for ch, name in ((2, "stereo"), (1, "mono"), (4, "quad"), (3, "2.1"), (4, "4.0"),
                         (3, "3.0(back)"), (6, "6.0(front)")):
            self.assertIsNone(self.lay(ch, name)["centre"], name)

    def test_unnamed_surround_is_assumed_5_1_or_7_1(self):
        self.assertEqual(self.lay(6, "")["centre"], 2)
        self.assertEqual(self.lay(8, "unknown")["centre"], 2)
        self.assertIsNone(self.lay(2, "")["centre"])


class UnionTests(unittest.TestCase):
    def test_only_new_words_are_added_and_marked(self):
        prim = [{"start": 10.0, "end": 10.6, "matched": "shit"}]
        cent = [{"start": 10.3, "end": 10.9, "matched": "shit"},      # same word, same time: duplicate
                {"start": 50.0, "end": 50.6, "matched": "shit"},      # new place
                {"start": 10.5, "end": 11.0, "matched": "damn"}]      # other word at the same time: new
        new = P.union_centre_hits(prim, cent)
        self.assertEqual([h["matched"] for h in new], ["shit", "damn"])
        self.assertTrue(all(h["source"] == "centre" for h in new))
        self.assertNotIn("source", cent[0])

    def test_same_word_far_away_in_time_is_new(self):
        prim = [{"start": 10.0, "end": 10.6, "matched": "shit"}]
        new = P.union_centre_hits(prim, [{"start": 13.0, "end": 13.5, "matched": "shit"}])
        self.assertEqual(len(new), 1)


class ThoroughPassTests(unittest.TestCase):
    def run_pass(self, ch, layout):
        log = io.StringIO()
        with mock.patch.object(media, "streams", return_value=[stream(ch, layout)]), \
                mock.patch("cleanfilter.whispercpp.transcribe", return_value=([W(1, 2, "shit")], {})) as t:
            words, info = P.thorough_pass(Path("x.mkv"), 0, "m", "en", 0, True, "auto", "whispercpp",
                                          None, 0.08, 0.12, 100.0, log)
        return words, info, t, log.getvalue()

    def test_stereo_is_skipped_with_a_log_line(self):
        words, info, t, log = self.run_pass(2, "stereo")
        self.assertIsNone(words)
        self.assertEqual(info["skipped"], "no centre channel")
        t.assert_not_called()
        self.assertIn("skipping", log)

    def test_surround_transcribes_the_centre_channel(self):
        words, info, t, log = self.run_pass(8, "7.1")
        self.assertEqual(len(words), 1)
        self.assertEqual(t.call_args.kwargs["channel"], 2)


class DetectThoroughTests(unittest.TestCase):
    """detect() end to end with a fake transcriber: primary pass misses a word the centre pass hears."""

    def detect(self, thorough, device="cuda", layout=(8, "7.1")):
        primary = [W(5.0, 5.4, "well"), W(5.5, 6.0, "shit")]
        centre = [W(5.0, 5.4, "well"), W(5.5, 6.0, "shit"), W(30.0, 30.6, "bitch")]

        def fake(video, model, **kw):
            return (centre if kw.get("channel") is not None else primary), {"device": device, "transcript": ""}

        with mock.patch.object(media, "streams", return_value=[stream(*layout)]), \
                mock.patch.object(media, "duration", return_value=100.0), \
                mock.patch.object(media, "pick_audio_stream", return_value=0), \
                mock.patch.object(P, "choose_backend", return_value={"backend": "whispercpp", "requested": "auto",
                                                                      "reason": "t"}), \
                mock.patch("cleanfilter.whispercpp.transcribe", side_effect=fake):
            return P.detect(Path("x.mkv"), source="whisper", model="m", thorough=thorough, log=io.StringIO())

    def test_on_adds_the_centre_only_word_and_marks_sources(self):
        r = self.detect(True)
        by = {s["matched"]: s["source"] for s in r["segments"]}
        self.assertEqual(by, {"shit": "whisper", "bitch": "centre"})
        self.assertEqual(r["thorough"]["added"], 1)

    def test_off_is_the_old_behaviour(self):
        r = self.detect(False)
        self.assertEqual([s["matched"] for s in r["segments"]], ["shit"])
        self.assertNotIn("thorough", r)

    def test_automatic_follows_the_device(self):
        self.assertEqual(len(self.detect(None, "cuda")["segments"]), 2)
        self.assertEqual(len(self.detect(None, "cpu")["segments"]), 1)

    def test_stereo_track_skips_cleanly(self):
        r = self.detect(True, layout=(2, "stereo"))
        self.assertEqual(len(r["segments"]), 1)
        self.assertEqual(r["thorough"]["skipped"], "no centre channel")



class CliFlagTests(unittest.TestCase):
    def parse(self, *argv):
        from cleanfilter import cli
        return cli.build_parser().parse_args(list(argv))

    def test_thorough_is_tristate(self):
        self.assertIsNone(self.parse("analyze", "v.mkv").thorough)
        self.assertTrue(self.parse("analyze", "v.mkv", "--thorough").thorough)
        self.assertFalse(self.parse("analyze", "v.mkv", "--no-thorough").thorough)
        self.assertIsNone(self.parse("detect-profanity", "v.mkv").thorough)

    def test_render_and_verify_flags(self):
        a = self.parse("render", "v.mkv", "--verify-fix", "--mute-mode", "centre", "--centre-threshold", "-9")
        self.assertEqual((a.verify_fix, a.mute_mode, a.centre_threshold, a.verify_rounds), (True, "centre", -9.0, 3))
        b = self.parse("verify", "v.mkv", "--fix", "--verify-rounds", "2")
        self.assertEqual((b.fix, b.verify_rounds), (True, 2))



class PaddingDefaultTests(unittest.TestCase):
    def test_end_padding_default_is_0_4(self):
        import inspect
        from cleanfilter import cli
        sig = inspect.signature(P.detect)
        self.assertEqual((sig.parameters["pad_before"].default, sig.parameters["pad_after"].default), (0.08, 0.40))
        a = cli.build_parser().parse_args(["analyze", "v.mkv"])
        self.assertEqual((a.pad_before, a.pad_after), (0.08, 0.40))


if __name__ == "__main__":
    unittest.main()
