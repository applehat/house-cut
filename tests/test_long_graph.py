"""A film with hundreds of mutes makes a filter graph too long for a command line (Windows: about 32,000
characters). The graph must then go through a file."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
