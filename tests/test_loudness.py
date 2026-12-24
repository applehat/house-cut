"""The loudness settings (loudness.py): levels, muted words stay muted, no delay, every sound profile, and the excerpts."""
import copy
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cleanfilter import cli, loudness, media, render
from test_reuse_picture import BLANK, MUTE, MUTE2, Clip, packets

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
R = 48000
ON = loudness.LOUDNESS[1:]
SIX = {"channels": 6, "channel_layout": "5.1(side)", "codec_name": "ac3"}
TWO = {"channels": 2, "channel_layout": "stereo", "codec_name": "aac"}


def outputs(st, sound, setting, label="[am0]", container=".mkv"):
    return render.sound_outputs(0, label, "[0:a:0]", st, sound, container, "sp0", setting)


def run(x, layout, graph, maps):
    """Samples (n, channels) through a filter graph that reads [0:a] -> one array per map label."""
    with tempfile.TemporaryDirectory() as td:
        args = []
        for k, (lab, _ch) in enumerate(maps):
            args += ["-map", lab, "-f", "f32le", "-c:a", "pcm_f32le", f"{td}/{k}"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(R), "-ac", str(x.shape[1]), "-channel_layout",
                        layout, "-i", "-", "-filter_complex", graph, *args], input=x.astype("<f4").tobytes(), check=True, timeout=60)
        return [np.fromfile(f"{td}/{k}", "<f4").reshape(-1, ch) for k, (_l, ch) in enumerate(maps)]


def loud_quiet(ch, seconds=8):
    """Noise that jumps between quiet and nearly full scale every 0.5 s, different in every channel."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, (seconds * R, ch))
    return x * np.where((np.arange(len(x)) // (R // 2)) % 2, 0.9, 0.01)[:, None]


class GraphTests(unittest.TestCase):
    def test_off_is_what_it_was(self):
        for st in (SIX, TWO):
            for sound in ("both", "stereo", "5.1"):
                self.assertEqual(outputs(st, sound, "off"), render.sound_outputs(0, "[am0]", "[0:a:0]", st, sound, ".mkv", "sp0"))

    def test_speech_boost_is_in_the_surround_track_only(self):
        for s in ON:
            stmts, outs = outputs(SIX, "both", s)
            self.assertEqual([(o["title"], o["codec"]) for o in outs], [("Stereo", ["aac", "192k"]), ("5.1", ["ac3", "640k"])])
            g = ";".join(stmts)
            self.assertIn("pan=stereo|c0=c0|c1=c0", g)                       # full level, as in STEREO_MIX, and no more
            self.assertEqual(g.count("1.41254*c0"), 1)
            self.assertEqual(g.count("acompressor"), 2)                      # one set of levels for both tracks

    def test_every_track_is_encoded_again(self):
        for st in (SIX, TWO, {"channels": 1, "codec_name": "aac"}, {"channels": 8, "channel_layout": "7.1", "codec_name": "truehd"},
                   {"channels": 4, "channel_layout": "quad", "codec_name": "flac"}):
            for sound in render.SOUNDS:
                for cont in (".mkv", ".mp4"):
                    _s, outs = outputs(st, sound, "clearer", None, cont)
                    self.assertTrue(outs)
                    self.assertTrue(all(o["codec"][0] in ("aac", "ac3") and o["codec"][1] for o in outs), (st, sound, outs))

    def test_default_comes_from_the_environment(self):
        for v, want in ((None, "off"), ("night", "night"), (" Clearer ", "clearer"), ("loud", "off")):
            with mock.patch.dict(os.environ, {} if v is None else {"CLEANFILTER_LOUDNESS": v}):
                if v is None:
                    os.environ.pop("CLEANFILTER_LOUDNESS", None)
                self.assertEqual(loudness.default_loudness(), want)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class SoundTests(unittest.TestCase):
    MUTES = [{"start": 1.4, "end": 1.9}, {"start": 3.05, "end": 3.35}, {"start": 5.2, "end": 5.21}]

    def chain(self, x, layout, st, sound, setting, mutes=(), centre=False, others=None):
        """-> (the track after the mutes, [the output tracks])"""
        lay = media.layout_of(st) if centre else None
        g = (render.mute_graph("[0:a]", "[m]", render._mute_expr(mutes), lay, others) if mutes else ["[0:a]anull[m]"])
        stmts, outs = outputs(st, sound, setting, "[m2]")
        ch = [2 if o["title"] == "Stereo" else st["channels"] for o in outs]
        got = run(x, layout, ";".join(g + ["[m]asplit=2[m1][m2]"] + stmts), [("[m1]", st["channels"])] + [(o["map"], c) for o, c in zip(outs, ch)])
        return got[0], got[1:]

    def test_muted_everywhere_stays_digital_silence_up_to_the_edges(self):
        for layout, st, sound in (("5.1(side)", SIX, "both"), ("stereo", TWO, "both"),
                                  ("7.1", {"channels": 8, "channel_layout": "7.1", "codec_name": "dts"}, "original")):
            x = loud_quiet(st["channels"])
            for s in ON:
                with self.subTest(layout=layout, setting=s):
                    before, tracks = self.chain(x, layout, st, sound, s, self.MUTES)
                    silent = ~before.any(axis=1)
                    self.assertGreater(silent.sum(), 0.7 * R)
                    for y in tracks:
                        self.assertEqual(len(y), len(before))
                        self.assertEqual(np.abs(y[silent]).max(), 0.0)         # every muted sample, first to last
                        self.assertGreater(np.abs(y[~silent]).mean(), 0.01)

    def test_a_dialogue_mute_keeps_the_centre_silent_and_the_others_as_they_were(self):
        x = loud_quiet(6) * 0.1                                                # low: the limiter has nothing to do
        for s in ON:
            with self.subTest(setting=s):
                before, (st_on, su_on) = self.chain(x, "5.1(side)", SIX, "both", s, self.MUTES, centre=True)
                silent = before[:, 2] == 0
                self.assertGreater(silent.sum(), 0.7 * R)
                self.assertEqual(np.abs(su_on[silent, 2]).max(), 0.0)
                _b, (_s, su_off) = self.chain(x, "5.1(side)", SIX, "both", s)
                rest = [0, 1, 3, 4, 5]
                # the gain of the other channels does not come up when the speech is gone
                np.testing.assert_allclose(su_on[:, rest], su_off[:, rest], atol=1e-6)
                # nothing of the centre is in the stereo mix: the same as when the film has no word there at all
                y = x.copy()
                y[silent, 2] = 0
                _b, (st_clean, _u) = self.chain(y, "5.1(side)", SIX, "both", s)
                np.testing.assert_allclose(st_on, st_clean, atol=1e-6)

    def test_no_delay_and_the_same_length(self):
        rng = np.random.default_rng(5)
        for layout, st in (("5.1(side)", SIX), ("stereo", TWO)):
            x = np.zeros((4 * R + 123, st["channels"]))
            x[R:3 * R] = rng.uniform(-0.05, 0.05, (2 * R, 1))
            for s in ON:
                _b, tracks = self.chain(x, layout, st, "both", s)
                for y in tracks:
                    self.assertEqual(len(y), len(x))
                    on = np.flatnonzero(np.abs(y).max(axis=1) > 0)
                    self.assertEqual((on[0], on[-1]), (R, 3 * R - 1))
                    a, b = x[R:R + 8192, 0], y[R - 480:R + 8192 + 480].sum(axis=1)
                    lag = int(np.argmax([np.dot(a, b[k:k + 8192]) for k in range(961)])) - 480
                    self.assertEqual(lag, 0)

    def test_never_above_the_ceiling(self):
        for layout, st in (("5.1(side)", SIX), ("stereo", TWO)):
            x = np.sign(loud_quiet(st["channels"], 4)) * np.where((np.arange(4 * R) // R) % 2, 1.0, 0.005)[:, None]
            for s in ON:
                for y in self.chain(x, layout, st, "both", s)[1]:
                    self.assertLessEqual(np.abs(y).max(), 10 ** (loudness.CEILING_DB / 20) + 1e-4)

    def test_quiet_speech_comes_up_and_loud_scenes_come_down(self):
        t = np.arange(12 * R) / R
        tone = np.sin(2 * np.pi * 700 * t) * (np.sin(2 * np.pi * 3 * t) > 0)
        rng = np.random.default_rng(1)
        x = np.zeros((len(t), 6))
        x[:6 * R, 2] = tone[:6 * R] * 0.03                                     # speech, quiet
        x[6 * R:, :2] = rng.uniform(-0.8, 0.8, (6 * R, 1))                     # an action scene
        part = lambda y, a, b: 20 * np.log10(np.sqrt(np.mean(y[a * R:b * R] ** 2)))
        gap = {}
        for s in loudness.LOUDNESS:
            for y, name in zip(self.chain(x, "5.1(side)", SIX, "both", s)[1], ("stereo", "5.1")):
                gap[s, name] = part(y, 8, 12) - part(y, 1, 6)
                if s != "off":
                    self.assertGreater(part(y, 1, 6), was[name] + 4)
            if s == "off":
                was = {n: part(y, 1, 6) for y, n in zip(self.chain(x, "5.1(side)", SIX, "both", s)[1], ("stereo", "5.1"))}
        for name in ("stereo", "5.1"):
            self.assertGreater(gap["off", name], gap["clearer", name] + 6)
            self.assertGreater(gap["clearer", name], gap["night", name] + 2)


def decoded(path, stream, ch):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:a:{stream}", "-f", "f32le", "-ac", str(ch), "-"],
                         capture_output=True, check=True, timeout=60).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, ch)


# classes run at the same time (hc-test), so the slow ones are apart
@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class PictureTests(Clip):
    def test_another_loudness_copies_the_picture(self):
        out, res, _ = self.render("loud", [MUTE, BLANK])
        self.assertEqual((res["picture_reused"], res["loudness"]), (False, "off"))
        before = packets(out)
        for s in ("clearer", "night", "off"):
            out, res, log = self.render("loud", [MUTE, BLANK], loudness=s)
            self.assertTrue(res["picture_reused"], log)
            self.assertEqual("loudness: " in log, s != "off")
            after = packets(out)
            self.assertEqual([p["data_hash"] for p in before[0]], [p["data_hash"] for p in after[0]])
            same = [p["data_hash"] for p in before[1]] == [p["data_hash"] for p in after[1]]
            self.assertEqual(same, s == "off")
        full, _, _ = self.render("loud-full", [MUTE, BLANK], loudness="night")
        out, res, _ = self.render("loud", [MUTE, BLANK], loudness="night")
        self.assertTrue(res["picture_reused"])
        self.assertSameFile(out, full)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class RenderTests(Clip):
    def test_the_original_layout_is_encoded_again_and_says_so(self):
        out, _, log = self.render("orig", [], sound="original")
        self.assertNotIn("cannot be copied", log)
        copied = [p["data_hash"] for p in packets(out)[1]]
        out, res, log = self.render("orig", [], sound="original", loudness="clearer")
        self.assertIn("The original soundtrack cannot be copied with this on", log)
        self.assertEqual((res["notes"]["audio"], res["notes"]["loudness"]), ("re-encode", "clearer"))
        a = [s for s in media.probe(out)["streams"] if s["codec_type"] == "audio"]
        self.assertEqual([(s["codec_name"], s["channels"]) for s in a], [("ac3", 6)])
        self.assertNotEqual([p["data_hash"] for p in packets(out)[1]], copied)

    def test_the_finished_file_is_as_silent_in_a_mute_as_without_it(self):
        """After AAC and AC-3, which spread a little sound into the first and last frame of a mute."""
        level = {}
        for s in loudness.LOUDNESS:
            out, _, _ = self.render("mute-" + s, [{**MUTE, "mute_all": True}, MUTE2], loudness=s)
            for k, ch in ((0, 2), (1, 6)):
                y = decoded(out, k, ch)
                a, b = int((MUTE["start"] + 0.06) * R), int((MUTE["end"] - 0.06) * R)
                level[s, k] = np.abs(y[a:b]).max()
                self.assertGreater(np.abs(y[4 * R + R // 2:6 * R]).max(), 0.05)
        for key, v in level.items():
            self.assertLess(v, 1e-3, key)

    def test_unknown_setting(self):
        with self.assertRaises(SystemExit):
            self.render("bad", [MUTE], loudness="max")

    def test_the_command_line_and_the_environment(self):
        rv = self.d / "cli.cleanfilter.json"
        rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved", "video": {},
                                  "segments": [copy.deepcopy(MUTE)]}))
        for env, extra, want in (({}, [], "off"), ({"CLEANFILTER_LOUDNESS": "night"}, [], "night"),
                                 ({"CLEANFILTER_LOUDNESS": "night"}, ["--loudness", "clearer"], "clearer")):
            with mock.patch.dict(os.environ, env), mock.patch.object(render, "render", side_effect=RuntimeError) as r:
                with self.assertRaises(RuntimeError):
                    cli.main(["render", str(self.src), "--edl", str(rv), *extra])
            self.assertEqual(r.call_args.kwargs["loudness"], want)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class ExcerptTests(Clip):
    def test_excerpts_in_every_setting(self):
        rv = self.d / "s.json"
        rv.write_text(json.dumps({"segments": [{**MUTE, "start": 5.0, "end": 6.0}, {**BLANK, "start": 7.0, "end": 8.0}]}))
        before = sorted(self.d.iterdir())
        said = io.StringIO()
        with mock.patch("sys.stdout", said):
            self.assertEqual(cli.main(["loudness-samples", str(self.src), "--at", "0:04", "--seconds", "5", "--sound", "both",
                                       "--review", str(rv)]), 0)
        folder = self.d / "cfg" / "loudness-samples"                           # not next to the film
        self.assertEqual([p for p in sorted(self.d.iterdir()) if p not in before and p.name != "cfg"], [])
        files = sorted(p.name for p in folder.iterdir())
        self.assertEqual(files, [f"film at 0h00m04s - {x}.mkv" for x in ("1 off", "2 clearer speech", "3 night", "all settings")])
        self.assertEqual(len(re.findall(r"LUFS", said.getvalue())), 3)
        for name, tracks in zip(files, (2, 2, 2, 6)):
            st = media.probe(folder / name)["streams"]
            self.assertEqual([s["codec_type"] for s in st], ["video"] + ["audio"] * tracks)
            self.assertAlmostEqual(media.duration(folder / name), 5.0, delta=0.15)
            y = decoded(folder / name, 0, 2)
            mid = lambda a, b: np.abs(y[int(a * R):int(b * R)]).max()
            self.assertGreater(mid(0.2, 0.8), 0.01)
            self.assertLess(mid(1.1, 1.9), 1e-3)                               # the mute, moved into the excerpt
            self.assertLess(mid(3.1, 3.9), 1e-3)                               # the cut scene

    def test_an_excerpt_mutes_everything_unless_the_review_decided_for_this_track(self):
        seg = {**MUTE, "start": 2.0, "end": 3.0, "mute_auto": {"all": False, "why": "spoken", "listened": True, "at": [2.0, 3.0]}}
        rv = self.d / "auto.json"
        for k, (plan, heard) in enumerate((({"stream": 0}, True), ({"stream": 1}, False), (None, False))):
            rv.write_text(json.dumps({"segments": [seg], "mute_plan": plan}))
            res = loudness.samples(self.src, self.d / f"auto{k}", 1.0, 3.0, "5.1", rv, io.StringIO())
            for r in res:
                y = np.abs(decoded(r["path"], 0, 6)[int(1.1 * R):int(1.9 * R)]).max(axis=0)
                self.assertLess(y[2], 1e-3)                                    # the dialogue channel, always
                self.assertEqual(bool(y[0] > 0.01), heard, (plan, r["setting"]))


class TimeTests(unittest.TestCase):
    def test_times(self):
        self.assertEqual([loudness.parse_time(x) for x in ("1:02:03", "62:03", "3723")], [3723.0] * 3)
        for bad in ("x", "", "-5", "nan", "1::2"):
            with self.assertRaises(SystemExit):
                loudness.parse_time(bad)


if __name__ == "__main__":
    unittest.main()
