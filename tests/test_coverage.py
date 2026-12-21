"""Whole-shot blur coverage (coverage.py) on synthetic shots and detections."""
import unittest

from cleanfilter import coverage
from cleanfilter.coverage import CoverageParams, plan, shots_around, track_shot, union_clusters

FB = "FEMALE_BREAST_EXPOSED"
CLASSES = [FB]


def dense_from(fn, fps=6.0):
    """dense(a, b) -> frames at fps; fn(t) gives the detections at t."""
    calls = []

    def dense(a, b):
        calls.append((a, b))
        n = int(round((b - a) * fps))
        return [{"t": round(a + i / fps, 3), "dets": fn(a + i / fps)} for i in range(n)]
    dense.calls = calls
    return dense


def box(x, y=0.4, w=0.1, h=0.1, score=0.7):
    return [x, y, x + w, y + h, FB, score]


def seg(start, end, ts, confirmed=True, **kw):
    s = {"start": start, "end": end, "reason": "nudity", "label": FB, "score": 0.7, "hits": len(ts),
         "samples": [{"t": t, "boxes": [box(0.4)]} for t in ts], **kw}
    if confirmed is not None:
        s["confirmed"] = confirmed
    return s


def covered_at(samples, t):
    """Boxes the renderer would use at t: the last sample at or before t (samples are dense)."""
    best = None
    for sm in samples:
        if sm["t"] <= t + 1e-9:
            best = sm
    return best["boxes"] if best else []


def span(s):
    return (round(s["start"], 3), round(s["end"], 3))


def inside(b, region):
    return b[0] <= region[0] and b[1] <= region[1] and b[2] >= region[2] and b[3] >= region[3]


class HelperTests(unittest.TestCase):
    def test_shots_around(self):
        self.assertEqual(shots_around([10, 20, 30], 12, 22, 0, 40), [(10, 20), (20, 30)])
        self.assertEqual(shots_around([], 12, 13, 5, 25), [(5, 25)])
        self.assertEqual(shots_around([10, 20], 20, 21, 0, 40), [(20, 40)])

    def test_union_clusters_keeps_separate_people_apart(self):
        out = union_clusters([[0.1, 0.1, 0.2, 0.2], [0.15, 0.15, 0.25, 0.25], [0.7, 0.7, 0.8, 0.8]])
        self.assertEqual(sorted(out), [[0.1, 0.1, 0.25, 0.25], [0.7, 0.7, 0.8, 0.8]])


class TrackShotTests(unittest.TestCase):
    p = CoverageParams()

    def frames(self, fn, s, e):
        return dense_from(fn)(s, e)

    def test_holds_to_shot_edges_and_across_misses(self):
        # shot 10-14; hits only 11.0-11.5 and 12.5-13.0 (detector misses the rest)
        def fn(t):
            return [box(0.40)] if 11.0 <= t <= 11.5 else [box(0.45)] if 12.5 <= t <= 13.0 else []
        r = track_shot(self.frames(fn, 10, 14), 10, 14, CLASSES, 0.45, self.p)
        self.assertFalse(r["full_frame"], r)
        smp = r["samples"]
        self.assertAlmostEqual(smp[0]["t"], 10.001)
        self.assertAlmostEqual(smp[-1]["t"], 13.999)
        # every moment of the shot, including before the first and after the last hit, is covered,
        # and the boxes cover the region seen at the time
        t = 10.002
        while t < 14.0:
            boxes = covered_at(smp, t)
            self.assertTrue(boxes, t)
            t += 0.05
        mid = covered_at(smp, 12.0)  # inside the 1 s miss: both sides united
        self.assertTrue(any(inside(b, [0.40, 0.4, 0.55, 0.5]) for b in mid), mid)
        self.assertTrue(all(b[4] == "COVER" for sm in smp for b in sm["boxes"]))

    def test_grows_boxes(self):
        r = track_shot(self.frames(lambda t: [box(0.4)], 0, 2), 0, 2, CLASSES, 0.45, self.p)
        b = r["samples"][3]["boxes"][0]
        self.assertAlmostEqual(b[0], 0.4 - 0.025)
        self.assertAlmostEqual(b[2], 0.5 + 0.025)

    def test_uncertain_tracking_blurs_whole_frame(self):
        few = track_shot(self.frames(lambda t: [box(0.4)] if t < 0.5 else [], 0, 5), 0, 5, CLASSES, 0.45, self.p)
        self.assertTrue(few["full_frame"])
        self.assertIn("hit in only", few["reason"])
        big = track_shot(self.frames(lambda t: [box(0.1, 0.1, 0.6, 0.6)], 0, 2), 0, 2, CLASSES, 0.45, self.p)
        self.assertTrue(big["full_frame"])
        self.assertIn("area", big["reason"])
        fast = track_shot(self.frames(lambda t: [box(0.05 + 0.8 * t)], 0, 1), 0, 1, CLASSES, 0.45, self.p)
        self.assertTrue(fast["full_frame"])
        self.assertEqual(fast["reason"], "fast motion")
        none = track_shot(self.frames(lambda t: [], 0, 2), 0, 2, CLASSES, 0.45, self.p)
        self.assertTrue(none["full_frame"])

    def test_below_threshold_ignored(self):
        r = track_shot(self.frames(lambda t: [box(0.4, score=0.2)], 0, 2), 0, 2, CLASSES, 0.45, self.p)
        self.assertTrue(r["full_frame"])
        self.assertEqual(r["hit_rate"], 0.0)
        # a weaker second person in an accepted shot is covered down to 0.6 x threshold
        r = track_shot(self.frames(lambda t: [box(0.1), box(0.7, score=0.3)], 0, 2), 0, 2, CLASSES, 0.45, self.p)
        self.assertEqual(len(r["samples"][3]["boxes"]), 2)
        r = track_shot(self.frames(lambda t: [box(0.1), box(0.7, score=0.3)], 0, 2), 0, 2, CLASSES,
                       {"default": 0.45}, self.p)
        self.assertEqual(len(r["samples"][3]["boxes"]), 2)


class PlanTests(unittest.TestCase):
    def test_extends_to_the_whole_shot(self):
        # cuts at 100 and 108; the detection says 103-104 only (covered runs get 0.1 s slack at each end)
        dense = dense_from(lambda t: [box(0.4)] if 102 <= t <= 106 else [])
        out, st = plan([seg(102.5, 104.5, [103.0, 104.0])], lambda lo, hi: [100.0, 108.0], dense, CLASSES, 0.45, 1000)
        self.assertEqual(len(out), 1)
        self.assertEqual(span(out[0]), (99.9, 108.1))
        self.assertEqual(out[0]["coverage"]["shots"], [[100.0, 108.0, "tracked"]])
        self.assertEqual(dense.calls, [(100.0, 108.0)])
        self.assertTrue(out[0]["confirmed"])
        self.assertEqual(st["segments_out"], 1)

    def test_short_cutaway_is_bridged(self):
        # shot A 100-106 nude, cutaway 106-108 (2 s, nothing found), shot B 108-115 nude
        dense = dense_from(lambda t: [box(0.4)] if not 106 <= t < 108 else [])
        segs = [seg(102, 103, [102.5]), seg(110, 111, [110.5])]
        out, st = plan(segs, lambda lo, hi: [100.0, 106.0, 108.0, 115.0], dense, CLASSES, 0.45, 1000)
        self.assertEqual(len(out), 1)
        self.assertEqual(span(out[0]), (99.9, 115.1))
        self.assertEqual([s[2] for s in out[0]["coverage"]["shots"]], ["tracked", "bridge", "tracked"])
        self.assertEqual(st["bridged"], 1)
        self.assertEqual(covered_at(out[0]["samples"], 107.0)[0][:4], coverage.FULL)

    def test_longer_cutaway_bridged_only_while_nudity_is_the_majority(self):
        dense = dense_from(lambda t: [box(0.4)])
        bounds = [100.0, 110.0, 116.0, 126.0]
        segs = [seg(104, 105, [104.5]), seg(120, 121, [120.5])]
        out, _ = plan(segs, lambda lo, hi: bounds, dense, CLASSES, 0.45, 1000)
        self.assertEqual([span(s) for s in out], [(99.9, 126.1)])  # 20 of 26 s covered
        bounds = [100.0, 102.0, 112.0, 114.0]
        segs = [seg(100.5, 101.5, [101.0]), seg(112.5, 113.5, [113.0])]
        out, _ = plan(segs, lambda lo, hi: bounds, dense, CLASSES, 0.45, 1000)
        self.assertEqual([span(s) for s in out], [(99.9, 102.1), (111.9, 114.1)])  # 4 of 14 s

    def test_unconfirmed_untouched_and_nothing_to_do(self):
        u = seg(50, 51, [50.5], confirmed=False, action="keep")
        out, st = plan([u], lambda lo, hi: self.fail("no probing"), lambda a, b: self.fail("no decoding"),
                       CLASSES, 0.45, 1000)
        self.assertEqual(out, [u])
        self.assertEqual(st["shots"], 0)
        dense = dense_from(lambda t: [box(0.4)])
        out, _ = plan([u, seg(80, 81, [80.5])], lambda lo, hi: [79.0, 83.0], dense, CLASSES, 0.45, 1000)
        self.assertEqual(out[0], u)
        self.assertEqual(span(out[1]), (78.9, 83.1))

    def test_long_shot_whole_frame_without_decoding(self):
        out, _ = plan([seg(150, 151, [150.5])], lambda lo, hi: [], lambda a, b: self.fail("no decoding"),
                      CLASSES, 0.45, 1000)
        self.assertEqual(span(out[0]), (130.4, 170.6))  # the search window
        self.assertEqual(out[0]["coverage"]["whole_frame_shots"], 1)

    def test_hit_at_a_cut_does_not_pull_in_the_neighbour(self):
        dense = dense_from(lambda t: [box(0.4)] if t >= 110 else [])
        out, _ = plan([seg(109.5, 112, [109.96, 110.5, 111.0])], lambda lo, hi: [100.0, 110.0, 113.0],
                      dense, CLASSES, 0.45, 1000)
        self.assertEqual([span(s) for s in out], [(109.9, 113.1)])

    def test_overlapping_search_windows_probe_once(self):
        calls = []

        def bounds(lo, hi):
            calls.append((lo, hi))
            return [100.0, 105.0, 130.0, 135.0]
        dense = dense_from(lambda t: [box(0.4)])
        out, _ = plan([seg(101, 102, [101.5]), seg(131, 132, [131.5])], bounds, dense, CLASSES, 0.45, 1000)
        self.assertEqual(len(calls), 1)
        self.assertEqual([span(s) for s in out], [(99.9, 105.1), (129.9, 135.1)])

    def test_no_flicker_inside_a_shot(self):
        # detector fires on 1 frame in 2 (alternating): the plan covers every rendered frame of the shot
        dense = dense_from(lambda t: [box(0.4)] if int(round(t * 6)) % 2 == 0 else [])
        out, _ = plan([seg(201, 203, [201.0, 202.0])], lambda lo, hi: [200.0, 206.0], dense, CLASSES, 0.45, 1000)
        smp = out[0]["samples"]
        for k in range(int(6 * 24)):  # every frame at 24 fps
            t = 200.0 + k / 24 + 0.01
            self.assertTrue(covered_at(smp, t), t)


if __name__ == "__main__":
    unittest.main()
