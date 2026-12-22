import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import centre, media, render  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def stream(ch, layout):
    return {"codec_name": "truehd", "channels": ch, "channel_layout": layout}


class LayoutTests(unittest.TestCase):
    def test_named_surround_layouts_can_be_split(self):
        for ch, name in ((8, "7.1"), (6, "5.1"), (6, "5.1(side)"), (6, "5.0(side)")):
            li = media.layout_of(stream(ch, name))
            self.assertEqual((li["centre"], li["ffmpeg_layout"]), (2, name))

    def test_unnamed_surround_falls_back_to_5_1_or_7_1(self):
        self.assertEqual(media.layout_of(stream(6, ""))["ffmpeg_layout"], "5.1")
        self.assertEqual(media.layout_of(stream(8, "unknown"))["ffmpeg_layout"], "7.1")

    def test_stereo_and_centreless_have_nothing_to_split(self):
        for ch, name in ((2, "stereo"), (1, "mono"), (4, "quad"), (6, "6.0(front)")):
            li = media.layout_of(stream(ch, name))
            self.assertIsNone(li["centre"])
            self.assertIsNone(li["ffmpeg_layout"])


class MuteGraphTests(unittest.TestCase):
    def test_full_mute_is_a_single_volume_filter(self):
        g = render.mute_graph("[0:a:0]", "[am0]", "between(t,1,2)")
        self.assertEqual(g, ["[0:a:0]volume=enable='between(t,1,2)':volume=0[am0]"])

    def test_stereo_ignores_centre_mode(self):
        lay = media.layout_of(stream(2, "stereo"))
        self.assertEqual(len(render.mute_graph("[a]", "[b]", "1", lay, "1")), 1)

    def test_centre_aware_touches_only_the_centre_unless_others_are_given(self):
        lay = media.layout_of(stream(8, "7.1"))
        from unittest import mock
        with mock.patch.dict("os.environ", {"CLEANFILTER_DUCK_DB": "0"}):
            g = "\n".join(render.mute_graph("[a]", "[b]", "between(t,1,2)", lay, None, "x"))
            self.assertEqual(g.count("volume=enable"), 1)
            self.assertIn("[xk2]volume=enable='between(t,1,2)':volume=0[xm2]", g)
            both = "\n".join(render.mute_graph("[a]", "[b]", "between(t,1,2)", lay, "between(t,1,2)", "x"))
            self.assertEqual(both.count("volume=enable"), 8)

    def test_other_channels_are_turned_down_during_a_centre_mute(self):
        from unittest import mock
        lay = media.layout_of(stream(8, "7.1"))
        with mock.patch.dict("os.environ", {"CLEANFILTER_DUCK_DB": "20"}):
            g = "\n".join(render.mute_graph("[a]", "[b]", "between(t,1,2)", lay, None, "x"))
        self.assertEqual(g.count("volume=0.1000"), 7)      # every channel but the centre, by 20 dB
        self.assertIn("[xk2]volume=enable='between(t,1,2)':volume=0[xm2]", g)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not installed")
class EndToEndTests(unittest.TestCase):
    """A synthetic 7.1 file: a 1 kHz 'voice' in the centre and a 300 Hz 'music' bed in the other channels."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.td.name)
        cls.log = open(cls.dir / "log.txt", "w")
        cls.src = cls.dir / "film.mkv"
        pan = "pan=7.1|" + "|".join(f"c{k}={'c0' if k == 2 else '0.5*c1'}" for k in range(8))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=6",
                        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=6",
                        "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
                        "-filter_complex", f"[1:a][2:a]amerge=inputs=2,{pan}[a]", "-map", "0:v", "-map", "[a]",
                        "-c:v", "libx264", "-c:a", "flac", str(cls.src)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.log.close()
        cls.td.cleanup()

    def review(self, **seg):
        doc = {"schema": "cleanfilter-review", "version": 1, "status": "approved",
               "video": {"path": str(self.src), "duration": 6.0},
               "segments": [dict({"id": "s0001", "start": 2.0, "end": 3.0, "action": "mute", "suggested_action": "mute",
                                  "category": "profanity", "confidence": 0.9, "reason": "x"}, **seg)]}
        p = self.dir / "r.json"
        p.write_text(json.dumps(doc))
        return p

    def levels(self, out, a, b):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", str(out), "-map", "0:a:0",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).reshape(-1, 8)
        return [float(np.sqrt(np.mean(x[:, k] ** 2))) for k in range(8)]

    def run_render(self, mode, **seg):
        out = self.dir / f"out-{mode}.mkv"
        out.unlink(missing_ok=True)
        render.render(self.src, self.review(**seg), out=out, mute_mode=mode, force=True, subtitles=False,
                      sidecar=False, log=self.log)
        return out

    def test_all_mode_silences_every_channel(self):
        lv = self.levels(self.run_render("all"), 2.2, 2.8)
        self.assertTrue(all(v < 0.01 for v in lv), lv)

    def test_centre_mode_silences_the_centre_and_keeps_the_bed(self):
        out = self.dir / "out-centre.mkv"
        render.render(self.src, self.review(), out=out, mute_mode="centre", centre_threshold_db=20.0, force=True,
                      subtitles=False, sidecar=False, log=self.log)
        lv = self.levels(out, 2.2, 2.8)
        self.assertLess(lv[2], 0.01)                       # centre silent
        self.assertGreater(min(lv[k] for k in (0, 1, 4, 5, 6, 7)), 0.02)  # the bed plays on
        lv_out = self.levels(out, 4.0, 5.0)
        self.assertGreater(lv_out[2], 0.05)                 # centre back outside the mute

    def test_loud_music_under_a_word_plays_on(self):
        out = self.run_render("centre")                    # bed only -6 dB below the centre: above -12 dB
        lv = self.levels(out, 2.2, 2.8)
        self.assertLess(lv[2], 0.01)
        self.assertGreater(min(lv[k] for k in (0, 1, 4, 5, 6, 7)), 0.02)

    def test_the_render_follows_and_completes_the_stored_plan(self):
        out = self.dir / "out-plan.mkv"
        rv = self.review(mute_auto={"all": True, "why": "heard", "music": False, "listened": True, "at": [2.0, 3.0]})
        doc = json.loads(rv.read_text())
        doc["mute_plan"] = {"stream": 0, "layout": "7.1", "centre": True}
        rv.write_text(json.dumps(doc))
        render.render(self.src, rv, out=out, mute_mode="centre", force=True, subtitles=False, sidecar=False, log=self.log)
        self.assertTrue(all(v < 0.01 for v in self.levels(out, 2.2, 2.8)))
        # a review without decisions gets them from the render
        rv = self.review()
        render.render(self.src, rv, out=out, mute_mode="centre", force=True, subtitles=False, sidecar=False, log=self.log)
        doc = json.loads(rv.read_text())
        self.assertTrue(doc["mute_plan"]["centre"])
        self.assertTrue(doc["segments"][0]["mute_auto"]["music"])
        self.assertFalse(doc["segments"][0]["mute_auto"]["all"])

    def test_segment_marked_mute_all_silences_everything(self):
        out = self.dir / "out-force.mkv"
        render.render(self.src, self.review(mute_all=True), out=out, mute_mode="centre", centre_threshold_db=20.0,
                      force=True, subtitles=False, sidecar=False, log=self.log)
        lv = self.levels(out, 2.2, 2.8)
        self.assertTrue(all(v < 0.01 for v in lv), lv)

    def test_plan_flags_a_word_heard_in_the_other_channels(self):
        from unittest import mock
        from cleanfilter import profanity, whispercpp
        # the window is 1.0-4.0 s of the film (the mute 2.0-3.0 with 1 s of context); the word is at 1.2-1.6 s into it
        words = [profanity.Word(1.2, 1.6, "shit", "shit")]
        with mock.patch.object(whispercpp, "transcribe", return_value=(words, {})):
            pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], threshold_db=20.0, log=self.log)
        self.assertEqual(pl["heard"], 1)
        self.assertIn("listed word", pl["others"][0]["why"])
        # a word heard far from the mute (another window position) does not count
        far = [profanity.Word(2.9, 3.2, "shit", "shit")]
        with mock.patch.object(whispercpp, "transcribe", return_value=(far, {})):
            pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], threshold_db=20.0, log=self.log)
        self.assertEqual(pl["heard"], 0)

    def test_plan_without_a_speech_model_leaves_spoken_words(self):
        from unittest import mock
        from cleanfilter import whispercpp
        with mock.patch.object(whispercpp, "transcribe", side_effect=RuntimeError("no whisper")):
            pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], threshold_db=20.0, log=self.log)
        self.assertEqual((pl["others"], pl["transcribed"]), ([], False))

    def test_plan_memo_skips_known_windows(self):
        from unittest import mock
        memo = {}
        with mock.patch.object(centre, "loud_db", return_value=-60.0):
            centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], transcribe=False, memo=memo)
        self.assertEqual(len(memo), 1)
        with mock_read() as rw:
            pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], transcribe=False, memo=memo)
        rw.assert_not_called()
        self.assertEqual(len(pl["others"]), 1)

    def test_plan_tags_loud_music(self):
        pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], transcribe=False, threshold_db=-12.0)
        self.assertEqual((pl["music"], pl["others"]), (1, []))
        self.assertTrue(pl["windows"][0]["music"])
        pl = centre.plan(self.src, 0, [{"start": 2.0, "end": 3.0}], transcribe=False, threshold_db=0.0)
        self.assertEqual(pl["music"], 0)



def mock_read():
    from unittest import mock
    return mock.patch.object(centre, "read_window")


if __name__ == "__main__":
    unittest.main()
