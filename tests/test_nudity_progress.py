"""Nudity stage label / frame progress, and NVDEC decoder choice with CPU fallback."""
import os
import sys
import subprocess
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cleanfilter import nudity
from cleanfilter.jobs import Job, JobQueue

ROOT = Path(__file__).resolve().parent.parent
SYNTH = ROOT / "tests" / "media" / "Synth Test (2026).mkv"


class NudityStageTests(unittest.TestCase):
    def test_nudity_has_own_stage_and_frame_progress(self):
        import threading
        q = JobQueue.__new__(JobQueue)
        q._lock = threading.Lock()
        job = Job(id="x", kind="analyze", video_id="v", video_path="v", video_name="v", cmd=[])
        job.status = "running"
        q._update_progress(job, "[profanity] v: 3 mute segments via whisper in 12s")
        before = job.progress
        q._update_progress(job, "[nudity-start] scanning v at 2.0 fps (~13440 frames, 1:52:00)")
        self.assertEqual(job.stage, "Look for nudity")
        q._update_progress(job, "[nudity-decoder] decoder=nvdec (codec h264 supported by NVDEC)")
        q._update_progress(job, "[nudity-progress] 3360/13440 frames 28:00 / 1:52:00 (1680.0/6720.0s)")
        self.assertEqual(job.stage, "Look for nudity: 28:00 / 1:52:00")
        quarter = job.progress
        self.assertGreater(quarter, before)
        q._update_progress(job, "[nudity-progress] 100/13440 frames 1:00 / 1:52:00 (60.0/6720.0s)")
        self.assertEqual(job.progress, quarter)  # never goes backwards
        q._update_progress(job, "[nudity] v: 2 segments from 13440 frames in 300s (decoder nvdec)")
        self.assertEqual(job.stage, "Look for sex scenes")
        self.assertGreater(job.progress, quarter)


class HwDecodeTests(unittest.TestCase):
    def test_choice(self):
        with mock.patch.object(nudity, "_video_codec", return_value="h264"), \
                mock.patch("cleanfilter.devices.cuda_available", return_value=True):
            self.assertTrue(nudity.choose_hwdecode(SYNTH, "auto")[0])
            self.assertFalse(nudity.choose_hwdecode(SYNTH, "cpu")[0])
        with mock.patch.object(nudity, "_video_codec", return_value="hevc"), \
                mock.patch("cleanfilter.devices.cuda_available", return_value=True), \
                mock.patch("cleanfilter.devices.compute_capability", return_value=(5, 2)):
            self.assertFalse(nudity.choose_hwdecode(SYNTH, "auto")[0])  # Maxwell: no HEVC decode
            self.assertTrue(nudity.choose_hwdecode(SYNTH, "cuda")[0])
        with mock.patch.object(nudity, "_video_codec", return_value="hevc"), \
                mock.patch("cleanfilter.devices.cuda_available", return_value=True), \
                mock.patch("cleanfilter.devices.compute_capability", return_value=(8, 6)):
            self.assertTrue(nudity.choose_hwdecode(SYNTH, "auto")[0])  # Ampere decodes HEVC 10-bit
        with mock.patch.object(nudity, "_video_codec", return_value="h264"), \
                mock.patch("cleanfilter.devices.cuda_available", return_value=False):
            self.assertFalse(nudity.choose_hwdecode(SYNTH, "auto")[0])

    @unittest.skipUnless(SYNTH.exists(), "synth clip missing")
    def test_cuda_failure_falls_back_to_cpu(self):
        cpu = list(nudity.sample_frames(SYNTH, 2.0, hwdecode="cpu"))
        self.assertGreater(len(cpu), 10)
        st: dict = {}
        # Force the CUDA path; on a machine without a usable GPU ffmpeg fails to set up CUDA.
        with mock.patch.object(nudity, "choose_hwdecode", return_value=(True, "forced")):
            cuda_try = list(nudity.sample_frames(SYNTH, 2.0, stats=st))
        self.assertEqual(len(cuda_try), len(cpu))
        self.assertEqual([round(t, 3) for t, _ in cuda_try], [round(t, 3) for t, _ in cpu])
        self.assertIn(st["decoder"], ("cpu", "nvdec"))
        print("decoder:", st)


if __name__ == "__main__":
    unittest.main()
