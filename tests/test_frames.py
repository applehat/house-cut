"""frames.py: correct frames at a given time (pre-roll seek, corrupt-frame guard, command building)."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleanfilter import frames  # noqa: E402
from cleanfilter.frames import VideoInfo, looks_corrupt  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def natural(h=72, w=128, seed=0):
    """A frame with texture and colour (gradient + noise), like a decoded film frame."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(x * 2) % 256, (y * 3) % 256, ((x + y) * 1.5) % 256], axis=2).astype(np.float32)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class LooksCorruptTests(unittest.TestCase):
    def test_concealed_grey_frame_is_corrupt(self):
        img = np.full((72, 128, 3), 128, np.uint8)
        img[8:24, 16:48] = natural(16, 32)  # a few decoded blocks in a sea of grey
        self.assertTrue(looks_corrupt(img))

    def test_natural_frame_is_not_corrupt(self):
        self.assertFalse(looks_corrupt(natural()))

    def test_black_and_dark_frames_are_not_corrupt(self):
        self.assertFalse(looks_corrupt(np.zeros((72, 128, 3), np.uint8)))
        # a dark, low-contrast night scene: large flat near-neutral areas, but dark
        self.assertFalse(looks_corrupt(np.full((72, 128, 3), 35, np.uint8)))

    def test_letterbox_bars_are_ignored(self):
        img = natural()
        img[:12] = 0
        img[-12:] = 0
        self.assertFalse(looks_corrupt(img))

    def test_coloured_flat_area_is_not_corrupt(self):
        img = natural()
        img[:, :96] = (200, 120, 40)  # a flat blue sky (BGR), not grey
        self.assertFalse(looks_corrupt(img))

    def test_empty_is_corrupt(self):
        self.assertTrue(looks_corrupt(np.zeros((0, 0, 3), np.uint8)))


def info(fmt="mpegts", transfer=None, pix_fmt="yuv420p", start=600.0):
    return VideoInfo(width=3840, height=2160, codec="hevc", transfer=transfer, format_name=fmt,
                     start_time=start, duration=7000.0, pix_fmt=pix_fmt)


class CommandTests(unittest.TestCase):
    def test_preroll_only_for_unindexed_containers(self):
        self.assertEqual(info("mpegts").preroll, frames.PREROLL_UNINDEXED)
        self.assertFalse(info("mpegts").indexed)
        self.assertEqual(info("matroska,webm").preroll, 0.0)
        self.assertEqual(info("mov,mp4,m4a,3gp,3g2,mj2").preroll, 0.0)

    def test_single_frame_seeks_back_and_trims_to_t(self):
        cmd = frames._window_cmd(Path("x.m2ts"), info(), 100.0, None, None, 320, True, 3.0, "cpu", 1)
        self.assertEqual(cmd[cmd.index("-ss") + 1], "97.000")
        self.assertLess(cmd.index("-ss"), cmd.index("-i"))  # input seek
        vf = cmd[cmd.index("-vf") + 1]
        self.assertTrue(vf.startswith("trim=start=3.0000,setpts=PTS-STARTPTS,"))
        self.assertIn("scale='min(320,iw)':-2", vf)
        self.assertNotIn("tonemap", vf)  # SDR source
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], "1")
        self.assertEqual(cmd[cmd.index("-fps_mode") + 1], "passthrough")
        self.assertIn("0:v:0", cmd)

    def test_window_uses_fps_grid_from_start_and_window_length(self):
        cmd = frames._window_cmd(Path("x.m2ts"), info(), 100.0, 2.5, 12.0, 640, True, 3.0, "cpu")
        vf = cmd[cmd.index("-vf") + 1]
        self.assertTrue(vf.startswith("fps=12.0:start_time=3.0000,setpts=PTS-STARTPTS"))
        self.assertEqual(cmd[cmd.index("-t") + 1], "2.500")

    def test_no_seek_at_film_start(self):
        cmd = frames._window_cmd(Path("x.mkv"), info("matroska,webm"), 0.0, None, 2.0, 640, True, 0.0, "cpu",
                                 skip_nonref=True)
        self.assertNotIn("-ss", cmd)
        self.assertNotIn("setpts", cmd[cmd.index("-vf") + 1])
        self.assertEqual(cmd[cmd.index("-skip_frame") + 1], "noref")

    def test_hdr_is_tone_mapped_after_scaling(self):
        cmd = frames._window_cmd(Path("x.mkv"), info("matroska", "smpte2084"), 5.0, None, None, 320, True, 0.0, "cpu", 1)
        vf = cmd[cmd.index("-vf") + 1]
        self.assertLess(vf.index("scale="), vf.index("tonemap"))
        cmd = frames._window_cmd(Path("x.mkv"), info("matroska", "smpte2084"), 5.0, None, None, 320, False, 0.0, "cpu", 1)
        self.assertNotIn("tonemap", cmd[cmd.index("-vf") + 1])

    def test_gpu_scaling_mode(self):
        cmd = frames._window_cmd(Path("x.m2ts"), info(transfer="smpte2084", pix_fmt="yuv420p10le"),
                                 50.0, 1.0, 12.0, 640, True, 3.0, "cuda-scale")
        self.assertEqual(cmd[cmd.index("-hwaccel_output_format") + 1], "cuda")
        vf = cmd[cmd.index("-vf") + 1]
        # frames are dropped on the GPU before scaling; only the small picture is downloaded
        self.assertLess(vf.index("fps="), vf.index("scale_cuda"))
        self.assertIn("hwdownload,format=p010le", vf)
        self.assertLess(vf.index("hwdownload"), vf.index("tonemap"))
        cmd = frames._window_cmd(Path("x.m2ts"), info(), 50.0, None, None, 640, True, 3.0, "cuda-scale", 1)
        self.assertIn("format=nv12", cmd[cmd.index("-vf") + 1])

    def test_hw_chain(self):
        self.assertEqual(frames.hw_chain(False), ["cpu"])
        self.assertEqual(frames.hw_chain(True)[-2:], ["cuda", "cpu"])

    def test_run_modes_falls_back(self):
        calls = []

        def fake_run(cmd, w, h):
            calls.append(cmd)
            return ([np.zeros((h, w, 3), np.uint8)] if cmd == "cpu" else []), 0, ""
        orig = frames._run_raw
        frames._run_raw = fake_run
        try:
            fr, rc, err, modes = frames._run_modes(lambda m: m, ["cuda-scale", "cuda", "cpu"], 4, 2)
        finally:
            frames._run_raw = orig
        self.assertEqual(calls, ["cuda-scale", "cuda", "cpu"])
        self.assertEqual(modes, ["cpu"])
        self.assertEqual(len(fr), 1)


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg/ffprobe")
class SyntheticStreamTests(unittest.TestCase):
    """A lossless MPEG-TS whose start time is not 0 and whose brightness encodes the frame number,
    so the frame returned for a time can be identified exactly."""

    FPS = 24

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ts = Path(cls.tmp) / "count.ts"
        src = f"color=c=black:s=128x72:r={cls.FPS}:d=4,format=yuv420p,geq=lum='16+N*2':cb=128:cr=128"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-c:v", "libx264", "-qp", "0",
                        "-g", "48", "-bf", "2", "-output_ts_offset", "10", "-f", "mpegts", str(cls.ts)], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def frame_no(self, img):
        y = float(img.astype(np.float32).mean())  # full-range RGB of a grey limited-range Y
        lum = y * 219 / 255 + 16
        return int(round((lum - 16) / 2))

    def test_probe_sees_start_time_and_no_index(self):
        i = frames.probe(self.ts)
        self.assertGreater(i.start_time, 9.0)
        self.assertFalse(i.indexed)
        self.assertEqual((i.width, i.height), (128, 72))

    def test_frame_at_returns_the_frame_shown_at_t(self):
        for t in (0.0, 1.0, 2.5, 3.0):
            img = frames.frame_at(self.ts, t, None)
            self.assertIsNotNone(img)
            self.assertEqual(self.frame_no(img), round(t * self.FPS), f"t={t}")

    def test_window_frames_and_times(self):
        got = list(frames.iter_window(self.ts, 1.5, 1.0, 12, None))
        self.assertEqual(len(got), 12)
        for t, img in got:
            self.assertAlmostEqual(self.frame_no(img), t * self.FPS, delta=1.01)
        self.assertAlmostEqual(got[0][0], 1.5)

    def test_frames_at_keeps_order(self):
        imgs = frames.frames_at(self.ts, [3.0, 0.5, 2.0], None)
        self.assertEqual([self.frame_no(i) for i in imgs], [72, 12, 48])

    def test_write_jpeg_and_past_the_end(self):
        out = Path(self.tmp) / "a.jpg"
        self.assertTrue(frames.write_jpeg(self.ts, 1.0, out, width=64))
        self.assertGreater(out.stat().st_size, 100)
        out2 = Path(self.tmp) / "b.jpg"
        self.assertTrue(frames.write_jpeg(self.ts, 500.0, out2, width=64))  # last frame instead
        self.assertGreater(out2.stat().st_size, 100)

    def test_write_jpeg_without_opencv(self):
        out = Path(self.tmp) / "c.jpg"
        self.assertTrue(frames._write_jpeg_ffmpeg(self.ts, 1.0, out, 64, 4, True))
        self.assertGreater(out.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
