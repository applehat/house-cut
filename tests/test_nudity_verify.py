"""Second opinion on NudeNet boxes: crops, verdicts, and the effect on detect() (models mocked)."""
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleanfilter import nudity, review  # noqa: E402
from cleanfilter.nudity import (apply_verdict, context_crop, segment_verify_scores,  # noqa: E402
                                verify_verdict)

FB, MG = "FEMALE_BREAST_EXPOSED", "MALE_GENITALIA_EXPOSED"


class ContextCropTests(unittest.TestCase):
    def test_crop_is_centred_and_includes_context(self):
        img = np.zeros((100, 200, 3), np.uint8)
        img[40:60, 90:110] = 255  # the "box" content, 20x20 px, centred at (100, 50)
        out = context_crop(img, [90 / 200, 40 / 100, 110 / 200, 60 / 100], 4.0, size=80)
        self.assertEqual(out.shape, (80, 80, 3))
        # 4x context: the white box is the middle quarter of the crop
        white = np.argwhere(out[..., 0] > 128)
        self.assertAlmostEqual(white[:, 0].mean(), 40, delta=2)
        self.assertAlmostEqual(white[:, 1].mean(), 40, delta=2)
        self.assertAlmostEqual(len(white) / out[..., 0].size, 1 / 16, delta=0.02)

    def test_crop_leaving_the_frame_is_padded_black(self):
        img = np.full((100, 100, 3), 200, np.uint8)
        out = context_crop(img, [0.0, 0.0, 0.2, 0.2], 6.0, size=60)
        self.assertEqual(out.shape, (60, 60, 3))
        self.assertEqual(int(out[0, 0, 0]), 0)        # outside the frame
        self.assertEqual(int(out[-1, -1, 0]), 200)    # inside the frame


class VerdictTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(verify_verdict([0.9, 0.8, 0.3])[0], "accept")
        self.assertEqual(verify_verdict([0.1, 0.08, 0.12])[0], "borderline")
        self.assertEqual(verify_verdict([0.0, 0.01, 0.6])[0], "borderline")  # one strong frame
        self.assertEqual(verify_verdict([0.0, 0.01, 0.02])[0], "reject")
        self.assertEqual(verify_verdict([])[0], "unverified")
        v, info = verify_verdict([0.3, 0.1, 0.5])
        self.assertEqual(info, {"score": 0.3, "max": 0.5, "frames": 3})

    def test_segment_scores_use_best_box_per_frame(self):
        seg = {"samples": [{"t": 1.0, "boxes": [[0, 0, 1, 1, FB, 0.6], [0, 0, 1, 1, MG, 0.5]]},
                           {"t": 1.5, "boxes": [[0, 0, 1, 1, FB, 0.6]]},
                           {"t": 2.0, "boxes": [[0, 0, 1, 1, FB, 0.6]]}]}
        cache = {(1.0, FB): 0.1, (1.0, MG): 0.7, (1.5, FB): 0.3}
        self.assertEqual(segment_verify_scores(seg, cache), [0.7, 0.3])  # 2.0 never verified

    def test_apply_verdict(self):
        conf = {"start": 1, "end": 2, "label": FB, "confirmed": True, "confirm": {"frames": 10}}
        unconf = {"start": 1, "end": 2, "label": FB, "confirmed": False, "action": "keep", "policy_reason": "x"}
        info = {"score": 0.5, "max": 0.9, "frames": 4}
        self.assertTrue(apply_verdict(conf, "accept", info)["confirmed"])
        self.assertEqual(apply_verdict(conf, "accept", info)["confirm"]["verify"]["verdict"], "accept")
        b = apply_verdict(conf, "borderline", dict(info, score=0.1))
        self.assertFalse(b["confirmed"])
        self.assertEqual(b["action"], "keep")
        self.assertIn("second opinion unsure", b["policy_reason"])
        self.assertIsNone(apply_verdict(conf, "reject", info))
        self.assertIsNone(apply_verdict(unconf, "borderline", info))
        self.assertIn("second opinion says nude", apply_verdict(unconf, "accept", info)["policy_reason"])
        self.assertEqual(apply_verdict(conf, "unverified", {"frames": 0}), conf)


class FakeVerifier:
    """Scores every box by a function of time."""
    device = "cpu"
    context = (4.0, 6.0)

    def __init__(self, fn):
        self.fn, self.boxes, self.elapsed, self.calls = fn, 0, 0.0, []

    def score(self, img, boxes):
        t = float(img[0, 0, 1]) + float(img[0, 1, 1]) / 100  # time stamped into the frame
        self.calls.append(t)
        self.boxes += len(boxes)
        return [self.fn(t)] * len(boxes)


class DetectWithVerifierTests(unittest.TestCase):
    """detect() with decoder, NudeNet and the verifier mocked (see test_nudity_confirm for the base)."""

    def run_detect(self, verify_fn, **kw):
        def scripted(t):
            if 50.0 - 1e-6 <= t <= 51.0 + 1e-6:      # persistent: temporally confirmed
                return [[0.4, 0.4, 0.5, 0.5, FB, 0.62]]
            if abs(t - 20.0) < 1e-6:                  # one frame only: unconfirmed
                return [[0.1, 0.1, 0.3, 0.3, MG, 0.6]]
            return []

        times = []

        def fake_sample(video, fps, width=640, hwdecode=None, stats=None, start=0.0, duration=None, tonemap=True):
            if stats is not None:
                stats.update(decoder="cpu", reason="test")
            end = 100.0 if duration is None else start + duration
            for i in range(int(round((end - start) * fps))):
                t = round(start + i / fps, 6)
                img = np.zeros((36, 64, 3), np.uint8)
                img[0, 0, 1] = int(t)
                img[0, 1, 1] = int(round((t - int(t)) * 100))
                times.append(t)
                yield t, img

        class FakeNet:
            dev = "cpu"

            def __init__(self, *a, **k):
                pass

            def detect(self, imgs, in_w, in_h, crop=None, batch=8):
                out = [scripted(t) for t in times[:len(imgs)]]
                del times[:len(imgs)]
                return out

        probe = mock.Mock(stdout="1920,1080\n")
        v = FakeVerifier(verify_fn)
        with mock.patch.object(nudity, "sample_frames", side_effect=fake_sample), \
                mock.patch.object(nudity, "NudeNetModel", FakeNet), \
                mock.patch.object(nudity, "resolve_model", return_value=("320n", Path("x.onnx"))), \
                mock.patch.object(nudity.media, "duration", return_value=100.0), \
                mock.patch.object(nudity.subprocess, "run", return_value=probe), \
                mock.patch("cleanfilter.devices.pick", return_value="cpu"):
            kw.setdefault("shot_coverage", False)
            res = nudity.detect("movie.mkv", fps=2.0, letterbox_crop=False, log=io.StringIO(), verify=v, **kw)
        return res, v

    def test_verifier_accepts_real_and_drops_blip(self):
        # nude-looking at 50-51 s; the one-frame blip at 20 s looks like an object
        res, v = self.run_detect(lambda t: 0.9 if t >= 49 else 0.0)
        self.assertEqual([(s["action"], s.get("confirmed")) for s in res["segments"]], [("blur", True)])
        self.assertEqual(res["segments"][0]["confirm"]["verify"]["verdict"], "accept")
        self.assertEqual(len(res["rejected"]), 1)
        self.assertEqual(res["rejected"][0]["temporal"], "unconfirmed")
        self.assertEqual(res["verify"]["accept"], 1)
        self.assertEqual(res["verify"]["reject"], 1)
        self.assertGreater(v.boxes, 10)  # coarse and dense boxes were verified
        doc = review.build(Path(__file__), None, res)
        self.assertEqual([s["action"] for s in doc["segments"]], ["blur"])
        self.assertEqual(review.validate(doc), [])

    def test_costume_rejected_even_when_temporally_confirmed(self):
        res, _ = self.run_detect(lambda t: 0.01)
        self.assertEqual(res["segments"], [])
        self.assertEqual(sorted(r["temporal"] for r in res["rejected"]), ["confirmed", "unconfirmed"])

    def test_borderline_confirmed_becomes_review_only(self):
        res, _ = self.run_detect(lambda t: 0.1)
        segs = res["segments"]
        self.assertEqual([(s["action"], s["confirmed"]) for s in segs], [("keep", False)])
        self.assertIn("second opinion unsure", segs[0]["policy_reason"])
        self.assertAlmostEqual(segs[0]["start"], 50.0 - 1 / 24 - 0.5, places=2)  # dense extent kept

    def test_unconfirmed_but_nude_stays_for_review(self):
        res, _ = self.run_detect(lambda t: 0.9)
        acts = [(round(s["start"]), s["action"], s.get("confirmed")) for s in res["segments"]]
        self.assertEqual(acts, [(19, "keep", False), (49, "blur", True)])


if __name__ == "__main__":
    unittest.main()
