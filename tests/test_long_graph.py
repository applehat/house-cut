"""A film with hundreds of mutes makes a filter graph too long for a command line (Windows: about 32,000
characters). The graph must then go through a file."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cleanfilter import media, render

HAVE_FFMPEG = bool(shutil.which("ffmpeg"))


class LongGraphTests(unittest.TestCase):
    def test_short_graph_stays_on_the_command_line(self):
        self.assertEqual(media.filter_complex_args("[0:a]anull[o]"), ["-filter_complex", "[0:a]anull[o]"])

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not installed")
    def test_300_mutes_on_a_surround_track_run(self):
        mutes = [{"start": 0.01 * i, "end": 0.01 * i + 0.005} for i in range(300)]
        lay = media.layout_of({"channels": 8, "channel_layout": "7.1"})
        expr = render._mute_expr(mutes)
        graph = ";".join(render.mute_graph("[0:a:0]", "[o]", expr, lay, expr, "t"))
        self.assertGreater(len(graph), 40000)
        args = media.filter_complex_args(graph)
        self.assertNotEqual(args[0], "-filter_complex")
        self.assertEqual(Path(args[1]).read_text(encoding="utf-8"), graph)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                                "sine=frequency=440:duration=4,pan=7.1|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0|c6=c0|c7=c0",
                                *args, "-map", "[o]", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertGreater(out.stat().st_size, 1000)

    def _silence(self, expr, dur, rate=8000):
        args = media.filter_complex_args(f"[0:a]volume=enable='{expr}':volume=0[o]")
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                            f"aevalsrc=1:s={rate}:d={dur}:n=50", *args, "-map", "[o]", "-f", "f32le", "-"],
                           capture_output=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        return np.frombuffer(r.stdout, np.float32)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not installed")
    def test_many_mutes_silence_exactly_their_own_spans(self):
        # newer ffmpeg builds limit how deep an expression may nest: 110 terms joined by + failed there
        for n in (1, 3, 300, 2000):
            with self.subTest(mutes=n):
                mutes = [{"start": 0.05 * i + 0.011, "end": 0.05 * i + 0.031} for i in range(n)]
                got = self._silence(render._mute_expr(mutes), 0.05 * n)
                # ffmpeg decides per audio frame (50 samples, 6.25 ms) by the frame's start time; no span edge falls on one
                t = np.arange(0, len(got), 50) / 8000
                want = np.ones(len(t), bool)
                for m in mutes:
                    want &= ~((t >= round(m["start"], 3) - 1e-9) & (t <= round(m["end"], 3) + 1e-9))
                self.assertEqual(int((got[::50] != want).sum()), 0)
                self.assertTrue(0 < want.sum() < len(want))

    def test_expression_is_shallow_and_keeps_every_span(self):
        for n in (0, 1, 2, 5, 2000):
            e = render._mute_expr([{"start": i, "end": i + 0.5} for i in range(n)])
            depth = deepest = 0
            for ch in e:
                depth += (ch == "(") - (ch == ")")
                deepest = max(deepest, depth)
            self.assertEqual((depth, e.count("between(")), (0, n))
            self.assertLessEqual(deepest, 13)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not installed")
    def test_300_blanked_scenes_and_300_blurs_build_a_graph_ffmpeg_accepts(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "s.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=24:d=1",
                            "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True, timeout=60)
            e = render._mute_expr([{"start": 0.003 * i, "end": 0.003 * i + 0.001} for i in range(300)])
            for f in (f"[0:v]drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{e}'[o]",
                      f"[0:v]split[a][b];[a][b]overlay=enable='{e}'[o]"):
                r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(src), *media.filter_complex_args(f),
                                    "-map", "[o]", "-f", "null", "-"], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr[-400:])


if __name__ == "__main__":
    unittest.main()
