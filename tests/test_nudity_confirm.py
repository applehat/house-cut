"""Temporal confirmation of nudity hits, box expansion, letterbox crop geometry (no model or video)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cleanfilter import nudity, review  # noqa: E402
from cleanfilter.nudity import (EXPLICIT, confirm_segment, confirm_window, expand_samples,  # noqa: E402
                                input_geometry, merge_confirmed, picture_rows)

FB = "FEMALE_BREAST_EXPOSED"
BE = "BUTTOCKS_EXPOSED"
MG = "MALE_GENITALIA_EXPOSED"
BOX = [0.40, 0.40, 0.50, 0.55]


def seq(pattern: str, cls=FB, box=BOX, score=0.6, fps=12.0, t0=100.0, jitter=0.0):
    """'#' = detection in that dense frame, '.' = none."""
    out = []
    for i, c in enumerate(pattern):
        dets = []
        if c == "#":
            dx = jitter * i
            dets.append([box[0] + dx, box[1], box[2] + dx, box[3], cls, score])
        out.append({"t": round(t0 + i / fps, 3), "dets": dets})
    return out


class ConfirmTests(unittest.TestCase):
    def test_single_frame_blip_is_unconfirmed(self):
        c = confirm_window(seq("........#........."), EXPLICIT, 0.45)
        self.assertFalse(c["confirmed"])
        self.assertEqual(c["hit_frames"], 1)
        self.assertEqual(c["frames"], 18)
        self.assertEqual(c["best_track"]["hits"], 1)
        self.assertIsNone(c["start"])

    def test_short_run_below_min_frames_is_unconfirmed(self):
        self.assertFalse(confirm_window(seq("......####........"), EXPLICIT, 0.45, min_frames=5)["confirmed"])

    def test_consistent_run_confirms_with_extent(self):
        c = confirm_window(seq("....#########....."), EXPLICIT, 0.45)
        self.assertTrue(c["confirmed"])
        self.assertAlmostEqual(c["start"], 100 + 4 / 12, places=3)
        self.assertAlmostEqual(c["end"], 100 + 12 / 12, places=3)
        self.assertEqual(c["tracks"][0]["hits"], 9)
        self.assertEqual(len(c["samples"]), 9)
        self.assertEqual(c["samples"][0]["boxes"][0][4], FB)

    def test_flickering_run_within_max_gap_confirms(self):
        # motion blur: hits with 1-2 missed frames between them (like the real strip-club dancer)
        self.assertTrue(confirm_window(seq(".........#.###..####...."), EXPLICIT, 0.45, max_gap=2)["confirmed"])
        # three missed frames break the track
        self.assertFalse(confirm_window(seq("#...#...#...#...#"), EXPLICIT, 0.45, max_gap=2)["confirmed"])

    def test_class_flicker_is_unconfirmed(self):
        frames = seq("#...#...#...#...#...#")
        for k, f in enumerate(x for x in frames if x["dets"]):
            f["dets"][0][4] = (FB, BE, MG)[k % 3]
        self.assertFalse(confirm_window(frames, EXPLICIT, 0.45)["confirmed"])
        # every-frame detections whose class alternates: each class only shows in every other frame,
        # and within max_gap; it still needs min_frames hits of one class
        frames = seq("##########")
        for k, f in enumerate(frames):
            f["dets"][0][4] = FB if k % 2 else BE
        c = confirm_window(frames, EXPLICIT, 0.45, min_frames=6)
        self.assertFalse(c["confirmed"])

    def test_box_jumping_around_is_unconfirmed(self):
        frames = seq("############")
        spots = [[0.05, 0.05, 0.15, 0.15], [0.80, 0.70, 0.90, 0.85], [0.40, 0.05, 0.50, 0.20],
                 [0.05, 0.70, 0.15, 0.85]]
        for k, f in enumerate(frames):
            f["dets"][0][:4] = spots[k % 4]
        c = confirm_window(frames, EXPLICIT, 0.45)
        self.assertFalse(c["confirmed"])
        self.assertEqual(c["hit_frames"], 12)

    def test_slowly_moving_box_still_confirms(self):
        self.assertTrue(confirm_window(seq("##########", jitter=0.01), EXPLICIT, 0.45)["confirmed"])

    def test_per_class_threshold(self):
        th = {"default": 0.45, MG: 0.55}
        self.assertFalse(confirm_window(seq("##########", cls=MG, score=0.5), EXPLICIT, th)["confirmed"])
        self.assertTrue(confirm_window(seq("##########", cls=FB, score=0.5), EXPLICIT, th)["confirmed"])
        self.assertTrue(confirm_window(seq("##########", cls=MG, score=0.6), EXPLICIT, th)["confirmed"])

    def test_non_explicit_classes_ignored_but_counted_as_person(self):
        frames = seq("##########", cls="FACE_FEMALE")
        c = confirm_window(frames, EXPLICIT, 0.45)
        self.assertFalse(c["confirmed"])
        self.assertEqual(c["person_frames"], 10)

    def test_two_nearby_confirmed_runs_merge(self):
        def seg(a, b):
            c = confirm_window(seq("########", t0=a), EXPLICIT, 0.45)
            return {"start": c["start"] - 0.5, "end": c["end"] + 0.5, "label": FB, "score": 0.6, "hits": 1,
                    "samples": c["samples"], "confirm": {"frames": 8}, "confirmed": True}
        merged = merge_confirmed([seg(100, 0), seg(102.5, 0), seg(120, 0)], gap=1.5)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0]["start"], 99.5, places=3)
        self.assertAlmostEqual(merged[0]["end"], 102.5 + 7 / 12 + 0.5, places=3)
        self.assertEqual(len(merged[0]["samples"]), 16)
        self.assertEqual(merged[0]["hits"], 2)


class ConfirmSegmentTests(unittest.TestCase):
    @staticmethod
    def provider(on_from, on_to, fps=12.0):
        calls = []

        def dense(a, b):
            calls.append((round(a, 3), round(b, 3)))
            n = int(round((b - a) * fps))
            out = []
            for i in range(n):
                t = round(a + i / fps, 3)
                dets = [[0.4, 0.4, 0.5, 0.5, FB, 0.6]] if on_from <= t <= on_to else []
                out.append({"t": t, "dets": dets})
            return out
        return dense, calls

    def coarse(self, t):
        return {"start": t - 0.75, "end": t + 0.75, "action": "skip", "label": FB, "score": 0.6, "hits": 1,
                "samples": [{"t": t, "boxes": [[0.4, 0.4, 0.5, 0.5, FB, 0.6]]}]}

    def test_long_exposure_extends_window_to_real_extent(self):
        dense, calls = self.provider(98.0, 104.0)
        seg, ok, n = confirm_segment(self.coarse(100.0), dense, 200.0, EXPLICIT, 0.45)
        self.assertTrue(ok)
        self.assertAlmostEqual(seg["start"], 98.0 - 1 / 24 - 0.5, places=2)
        self.assertAlmostEqual(seg["end"], 104.0 + 1 / 24 + 0.5, places=2)
        self.assertGreater(len(calls), 3)  # grew on both sides
        self.assertTrue(seg["confirmed"])

    def test_extension_is_bounded(self):
        dense, _ = self.provider(0.0, 500.0)
        seg, ok, _ = confirm_segment(self.coarse(100.0), dense, 1000.0, EXPLICIT, 0.45, extend=3.0)
        self.assertTrue(ok)
        self.assertLessEqual(seg["confirm"]["window"][1] - seg["confirm"]["window"][0], 1.5 + 2 * 3.0 + 1e-6)

    def test_unconfirmed_keeps_coarse_extent(self):
        dense, _ = self.provider(100.0, 100.0)
        seg, ok, n = confirm_segment(self.coarse(100.0), dense, 200.0, EXPLICIT, 0.45)
        self.assertFalse(ok)
        self.assertEqual((seg["start"], seg["end"], seg["action"]), (99.25, 100.75, "keep"))
        self.assertEqual(n, 18)
        self.assertIn("seen in only 1 of 18 nearby frames", seg["policy_reason"])


class BoxTests(unittest.TestCase):
    def test_expand_unions_over_time_and_grows(self):
        smp = [{"t": 0.0, "boxes": [[0.40, 0.40, 0.50, 0.50, FB, 0.6]]},
               {"t": 0.1, "boxes": [[0.45, 0.40, 0.55, 0.50, FB, 0.6]]},
               {"t": 1.0, "boxes": [[0.90, 0.90, 1.00, 1.00, FB, 0.6]]}]
        out = expand_samples(smp, margin=0.25, hold=0.25)
        b = out[0]["boxes"][0]
        # union 0.40..0.55 x 0.40..0.50, grown by 25% of (0.15, 0.10) on each side
        self.assertAlmostEqual(b[0], 0.40 - 0.0375, places=4)
        self.assertAlmostEqual(b[2], 0.55 + 0.0375, places=4)
        self.assertAlmostEqual(b[1], 0.40 - 0.025, places=4)
        self.assertEqual(b[4:], [FB, 0.6])
        self.assertEqual(out[2]["boxes"][0][2], 1.0)  # clipped to the frame
        self.assertEqual(len(out), 3)


class LetterboxTests(unittest.TestCase):
    def test_picture_rows_ignores_flat_and_full_height_outliers(self):
        bars = np.zeros((180, 320, 3), np.uint8)
        bars[22:158] = np.random.RandomState(0).randint(60, 200, (136, 320, 3))
        full = np.random.RandomState(1).randint(60, 200, (180, 320, 3)).astype(np.uint8)
        grey = np.full((180, 320, 3), 128, np.uint8)  # decoder placeholder, no information
        frames = [bars] * 7 + [full, full, grey]
        top, bottom = picture_rows(frames)
        self.assertAlmostEqual(top, 22 / 180 - 0.01, delta=0.02)
        self.assertAlmostEqual(bottom, 158 / 180 + 0.01, delta=0.02)

    def test_picture_rows(self):
        f = np.zeros((180, 320, 3), np.uint8)
        f[23:157] = 90
        top, bottom = picture_rows([f, np.zeros_like(f)])
        self.assertAlmostEqual(top, 23 / 180 - 0.01, places=3)
        self.assertAlmostEqual(bottom, 157 / 180 + 0.01, places=3)
        self.assertIsNone(picture_rows([np.full((180, 320, 3), 90, np.uint8)]))  # no bars
        self.assertIsNone(picture_rows([np.zeros((180, 320, 3), np.uint8)]))  # all black

    def test_input_geometry(self):
        self.assertEqual(input_geometry(320, None, 3840, 2160), (320, 320))
        self.assertEqual(input_geometry(320, (0.128, 0.872), 3840, 2160), (768, 320))
        self.assertEqual(input_geometry(448, (0.128, 0.872), 3840, 2160), (1056, 448))
        self.assertEqual(input_geometry(320, (0.0, 1.0), 1440, 1080), (416, 320))
        self.assertEqual(input_geometry(320, (0.0, 1.0), 1080, 1440), (320, 320))  # never narrower than tall

    def test_postprocess_maps_crop_back_to_full_frame(self):
        # one anchor: class FEMALE_BREAST_EXPOSED (index 3) centred at (100, 50) in model px, 20x10
        raw = np.zeros((22, 4), np.float32)
        raw[:4, 0] = [100, 50, 20, 10]
        raw[4 + 3, 0] = 0.9
        dets = nudity._postprocess(raw, s=2.0, y0=100, fw=1000, fh=600, w=1000, h=400)
        self.assertEqual(len(dets), 1)
        x1, y1, x2, y2, cls, score = dets[0]
        self.assertEqual(cls, FB)
        self.assertAlmostEqual(x1, 180 / 1000, places=3)
        self.assertAlmostEqual(y1, (90 + 100) / 600, places=3)
        self.assertAlmostEqual(x2, 220 / 1000, places=3)
        self.assertAlmostEqual(y2, (110 + 100) / 600, places=3)
        self.assertAlmostEqual(score, 0.9, places=3)


class DetectPipelineTests(unittest.TestCase):
    """detect() with the decoder and the model mocked: blip -> keep, persistent hit -> confirmed."""

    def run_detect(self, **kw):
        def scripted(t):
            # real exposure 50.0-51.0 s, one-frame false positive at 20.0 s only
            if 50.0 - 1e-6 <= t <= 51.0 + 1e-6:
                return [[0.4, 0.4, 0.5, 0.5, FB, 0.62]]
            if abs(t - 20.0) < 1e-6:
                return [[0.1, 0.1, 0.3, 0.3, MG, 0.6]]
            return []

        def fake_frames(video, fps, width=640, hwdecode=None, stats=None, start=0.0, duration=None, tonemap=True):
            if stats is not None:
                stats.update(decoder="cpu", reason="test")
            end = 100.0 if duration is None else start + duration
            n = int(round((end - start) * fps))
            for i in range(n):
                t = round(start + i / fps, 6)
                img = np.zeros((36, 64, 3), np.uint8)
                img[0, 0, 0] = 1  # unused; frames are tagged by time below
                yield t, img

        class FakeNet:
            dev = "cpu"

            def __init__(self, *a, **k):
                pass

        times: list[float] = []

        def fake_sample(*a, **k):
            for t, img in fake_frames(*a, **k):
                times.append(t)
                yield t, img

        def fake_detect(self, imgs, in_w, in_h, crop=None, batch=8):
            out = [scripted(t) for t in times[:len(imgs)]]
            del times[:len(imgs)]
            return out

        FakeNet.detect = fake_detect
        probe = mock.Mock(stdout="1920,1080\n")
        with mock.patch.object(nudity, "sample_frames", side_effect=fake_sample), \
                mock.patch.object(nudity, "NudeNetModel", FakeNet), \
                mock.patch.object(nudity, "resolve_model", return_value=("320n", Path("x.onnx"))), \
                mock.patch.object(nudity.media, "duration", return_value=100.0), \
                mock.patch.object(nudity.subprocess, "run", return_value=probe), \
                mock.patch("cleanfilter.devices.pick", return_value="cpu"):
            kw.setdefault("verify", False)
            kw.setdefault("shot_coverage", False)
            return nudity.detect("movie.mkv", fps=2.0, letterbox_crop=False, log=__import__("io").StringIO(), **kw)

    def test_blip_kept_unconfirmed_and_real_hit_confirmed(self):
        res = self.run_detect()
        segs = res["segments"]
        self.assertEqual(len(segs), 2)
        blip, real = segs
        self.assertFalse(blip["confirmed"])
        self.assertEqual(blip["action"], "keep")
        self.assertIn("seen in only 1 of", blip["policy_reason"])
        self.assertTrue(real["confirmed"])
        self.assertEqual(real["action"], "blur")
        # extent comes from the dense hits (50.0-51.0) + half a dense frame + 0.5 s pad
        self.assertAlmostEqual(real["start"], 50.0 - 1 / 24 - 0.5, places=2)
        self.assertAlmostEqual(real["end"], 51.0 + 1 / 24 + 0.5, places=2)
        self.assertGreater(len(real["samples"]), 10)
        self.assertEqual(res["confirm"]["confirmed"], 1)
        self.assertEqual(res["confirm"]["unconfirmed"], 1)
        doc = review.build(Path(__file__), None, res)
        acts = [(s["action"], s.get("confirmed")) for s in doc["segments"]]
        self.assertEqual(acts, [("keep", False), ("blur", True)])
        self.assertIn("unconfirmed", doc["segments"][0]["reason"])
        self.assertEqual(review.validate(doc), [])

    def test_shot_coverage_blurs_the_whole_shot(self):
        # shots 40-49.5, 49.5-52 (holds the hit at 50-51), 52-70: the blur covers 49.5-52 exactly
        from cleanfilter import cutplan, frames
        info = mock.Mock(transfer=None)
        with mock.patch.object(cutplan, "probe_shot_bounds", return_value=[40.0, 49.5, 52.0, 70.0]) as pb, \
                mock.patch.object(frames, "probe", return_value=info):
            res = self.run_detect(shot_coverage=True)
        real = [s for s in res["segments"] if s.get("confirmed")]
        self.assertEqual(len(real), 1)
        self.assertEqual((round(real[0]["start"], 3), round(real[0]["end"], 3)), (49.4, 52.1))
        self.assertEqual(real[0]["action"], "blur")
        self.assertEqual(real[0]["coverage"]["shots"], [[49.5, 52.0, "tracked"]])
        self.assertEqual(real[0]["samples"][0]["t"], 49.501)
        self.assertTrue(real[0]["samples"][0]["boxes"])  # held back to the shot's first frame
        self.assertEqual(res["coverage"]["shots"], 1)
        pb.assert_called_once()

    def test_confirmation_off_keeps_old_behaviour(self):
        res = self.run_detect(confirm_fps=0)
        self.assertEqual([s["action"] for s in res["segments"]], ["skip", "blur"])
        self.assertTrue(all("confirmed" not in s for s in res["segments"]))


class JobStageTests(unittest.TestCase):
    def test_confirm_lines_set_stage(self):
        import threading
        from cleanfilter.jobs import Job, JobQueue
        q = JobQueue.__new__(JobQueue)
        q._lock = threading.Lock()
        job = Job(id="x", kind="analyze", video_id="v", video_path="v", video_name="v", cmd=[])
        job.status = "running"
        q._update_progress(job, "[nudity-confirm] 3/41 1:11:13 confirmed (14/36 frames)")
        self.assertEqual(job.stage, "Look closer at each find: 3 of 41")
        q._update_progress(job, "[nudity] v: 41 segments from 12972 frames in 300s (decoder cpu; 4 confirmed, "
                                "37 unconfirmed kept for review)")
        step = next(x for x in job.summary()["steps"] if x["id"] == "confirm")
        self.assertEqual((step["state"], step["result"]), ("done", "41 finds"))


if __name__ == "__main__":
    unittest.main()
