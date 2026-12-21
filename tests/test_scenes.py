"""Pure-logic tests for sex-scene detection (no model, no video)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cleanfilter import scenes


class TestKeyframeCuts(unittest.TestCase):
    def test_inserted_keyframes_are_cuts(self):
        # regular 1.001 s cadence, encoder inserted I-frames at 3.5 and 7.2 (cadence restarts there)
        kf = [0.0, 1.001, 2.002, 3.003, 3.5, 4.501, 5.502, 6.503, 7.2, 8.201, 9.202, 10.203]
        cuts = scenes.cuts_from_keyframes(np.array(kf))
        self.assertEqual([round(c, 3) for c in cuts], [3.5, 7.2])

    def test_no_cadence_returns_nothing(self):
        kf = np.cumsum([0.3, 1.7, 0.9, 2.4, 0.5, 1.1, 3.0, 0.7, 1.9, 0.2])
        self.assertEqual(len(scenes.cuts_from_keyframes(kf)), 0)

    def test_visual_cuts(self):
        t = np.array([0.0, 1.0, 2.0, 3.0])
        e = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        self.assertEqual(list(scenes.visual_cuts(t, e)), [2.0])


class TestShots(unittest.TestCase):
    def test_build_shots_merges_tiny(self):
        shots = scenes.build_shots([5.0, 5.1, 10.0, 19.95], 20.0)
        self.assertEqual(shots, [(0.0, 5.0), (5.0, 10.0), (10.0, 20.0)])

    def test_shot_scores_top_k_and_nan(self):
        shots = [(0.0, 5.0), (5.0, 10.0), (10.0, 12.0)]
        t = np.array([0.5, 1.5, 2.5, 6.0])
        s = np.array([0.1, 0.9, 0.7, 0.3])
        ss = scenes.shot_scores(shots, t, s, top_k=2)
        self.assertAlmostEqual(ss[0], 0.8)
        self.assertAlmostEqual(ss[1], 0.3)
        self.assertTrue(np.isnan(ss[2]))


class TestHysteresis(unittest.TestCase):
    def setUp(self):
        self.shots = [(float(i), float(i + 1)) for i in range(30)]

    def test_single_block_grows_over_low(self):
        s = np.zeros(30)
        s[10:15] = [0.3, 0.7, 0.25, 0.8, 0.3]
        self.assertEqual(scenes.hysteresis_blocks(self.shots, s, high=0.5, low=0.2, bridge=0), [(10, 14)])

    def test_no_seed_no_block(self):
        s = np.full(30, 0.4)
        self.assertEqual(scenes.hysteresis_blocks(self.shots, s, high=0.5, low=0.2), [])

    def test_bridge_joins_close_blocks(self):
        s = np.zeros(30)
        s[5] = 0.9
        s[9] = 0.9  # 3 s gap of zeros between shot 5 and 9
        s[25] = 0.9
        self.assertEqual(scenes.hysteresis_blocks(self.shots, s, high=0.5, low=0.2, bridge=4.0),
                         [(5, 9), (25, 25)])
        self.assertEqual(scenes.hysteresis_blocks(self.shots, s, high=0.5, low=0.2, bridge=2.0),
                         [(5, 5), (9, 9), (25, 25)])

    def test_nan_passable_inside_trimmed_at_edges(self):
        s = np.zeros(30)
        s[10], s[11], s[12], s[13] = 0.9, np.nan, 0.6, np.nan
        self.assertEqual(scenes.hysteresis_blocks(self.shots, s, high=0.5, low=0.2, bridge=0), [(10, 12)])


class TestScoring(unittest.TestCase):
    def _blk(self, seeds, pos, frames=60, peak=0.9, strong=None):
        b = scenes.Block(0, 0, 0.0, 60.0)
        b.seeds, b.pos_frames, b.frames, b.peak = seeds, pos, frames, peak
        b.strong = seeds if strong is None else strong
        return b

    def test_score_block_counts(self):
        shots = [(0.0, 30.0), (30.0, 60.0)]
        t = np.arange(0, 60, 1.0)
        s = np.zeros(60)
        s[3:6] = 0.9
        s[40] = 0.7
        ss = scenes.shot_scores(shots, t, s)
        b = scenes.score_block(0, 1, shots, ss, t, s, 0.5, strong=0.8)
        self.assertEqual((b.seeds, b.pos_frames, b.frames), (2, 4, 60))
        self.assertEqual((b.strong, b.strong_frames), (1, 3))
        self.assertAlmostEqual(b.peak, 0.9)

    def test_cut_needs_two_strong_shots_and_high_peak(self):
        cut = scenes.DEFAULTS["cut_threshold"]
        # Deadpool true scenes (CPU and server): montage 10 strong shots / peak 0.98, strip 4 / 0.99
        self.assertEqual(scenes.block_confidence(self._blk(14, 30, peak=0.98, strong=10)), 1.0)
        self.assertEqual(scenes.block_confidence(self._blk(5, 9, peak=0.99, strong=4)), 1.0)
        # even losing two strong shots to jitter the strip club stays a cut
        self.assertGreaterEqual(scenes.block_confidence(self._blk(5, 9, peak=0.99, strong=2)), 0.9)
        # server false cut at 67:23: 3 weak shots, peak 0.59, no strong shot -> review only
        self.assertLess(scenes.block_confidence(self._blk(3, 3, frames=28, peak=0.59, strong=0)), cut)
        # 25:58 on the server: 2 weak shots, peak 0.60
        self.assertLess(scenes.block_confidence(self._blk(2, 3, frames=26, peak=0.60, strong=0)), cut)
        # one strong shot with a high peak (couple in bed, 35:25): review only
        self.assertLess(scenes.block_confidence(self._blk(1, 17, peak=0.89, strong=1)), cut)
        # two strong shots but peak below 0.9: review only
        self.assertLess(scenes.block_confidence(self._blk(2, 2, peak=0.85, strong=2)), cut)
        self.assertFalse(scenes.cut_eligible(self._blk(2, 2, peak=0.85, strong=2)))
        self.assertTrue(scenes.cut_eligible(self._blk(2, 2, peak=0.9, strong=2)))

    def test_cues_cannot_lift_weak_block_to_cut(self):
        weak = self._blk(4, 6, peak=0.7, strong=0)
        c = scenes.block_confidence(weak, nudenet_hits=2, sound_tags=2)
        self.assertEqual(c, scenes.REVIEW_CAP)
        self.assertLess(c, scenes.DEFAULTS["cut_threshold"])

    def test_review_score_grows_with_weak_evidence(self):
        c = [scenes.block_confidence(self._blk(n, n, peak=0.6, strong=0)) for n in (1, 2, 3)]
        self.assertEqual(c, sorted(c))
        self.assertLessEqual(c[-1], scenes.REVIEW_CAP)

    def test_cues_add_but_bounded(self):
        base = scenes.block_confidence(self._blk(2, 3, peak=0.95, strong=2))
        more = scenes.block_confidence(self._blk(2, 3, peak=0.95, strong=2), nudenet_hits=1, sound_tags=1)
        self.assertAlmostEqual(more - base, 0.1, places=3)  # 0.9 -> 1.0 (capped)
        self.assertLessEqual(scenes.block_confidence(self._blk(10, 50), nudenet_hits=9, sound_tags=9), 1.0)

    def test_pad_edges(self):
        bounds = [0.0, 9.5, 10.0, 20.0, 21.0, 25.0]
        self.assertEqual(scenes.pad_edges(10.0, 20.0, bounds, pad=2.0), (9.5, 21.0))
        self.assertEqual(scenes.pad_edges(10.0, 20.0, bounds, pad=0.3), (10.0, 20.0))

    def test_frame_scores_softmax_mass(self):
        img = np.array([[1.0, 0.0], [0.0, 1.0]])
        txt = np.array([[1.0, 0.0], [0.0, 1.0]])  # prompt 0 positive, prompt 1 neutral
        s = scenes.frame_scores(img, txt, n_pos=1, scale=10.0)
        self.assertGreater(s[0], 0.99)
        self.assertLess(s[1], 0.01)


class TestFindBlocks(unittest.TestCase):
    def test_end_to_end_synthetic(self):
        # 10-minute film, a shot every 4 s, a frame every second.
        dur = 600.0
        cuts = np.arange(4.0, dur, 4.0)
        t = np.arange(0.0, dur, 1.0)
        s = np.zeros_like(t)
        s[(t >= 200) & (t < 260) & (t % 4 < 2)] = 0.9  # a 60-s scene, half the frames positive
        s[400] = 0.8  # one-frame fluke
        speech = [(198.5, 201.0), (259.0, 262.5)]  # dialogue straddles both edges
        nud = [{"start": 210.0, "end": 211.0, "label": "FEMALE_BREAST_EXPOSED"},
               {"start": 401.0, "end": 401.5, "label": "BUTTOCKS_EXPOSED", "confirmed": False}]
        blocks, stats = scenes.find_blocks(t, s, cuts, dur, speech=speech,
                                           sound_cues=[(230.0, "(Moaning)")], nudity=nud, pad=0.0)
        self.assertEqual(stats["blocks"], 2)
        scene, fluke = blocks
        # start moves out to the gap before the line (1.5 s); the end's gap is 2.5 s away, too far,
        # and snapping never shrinks the block, so the end stays on its shot boundary
        self.assertEqual((scene["start"], scene["end"]), (198.5, 260.0))
        self.assertEqual((scene["positive_shots"], scene["strong_shots"], scene["cut_eligible"]), (15, 15, True))
        self.assertEqual((scene["nudenet_hits"], scene["sound_cues"]), (1, 1))
        self.assertIn("(Moaning)", scene["reason"])
        self.assertGreater(scene["confidence"], 0.9)
        self.assertLess(fluke["confidence"], 0.55)
        self.assertFalse(fluke["cut_eligible"])
        self.assertIn("offered for review only", fluke["reason"])
        self.assertEqual(fluke["nudenet_hits"], 0)
        self.assertIn("unconfirmed", fluke["reason"])
        segs = scenes.to_segments(blocks)
        self.assertEqual([x["action"] for x in segs], ["cut", "keep"])


class TestSnapping(unittest.TestCase):
    def test_outside_speech_unchanged(self):
        self.assertEqual(scenes.snap_time(10.0, [8.0, 10.0, 12.0], [(3.0, 5.0)]), 10.0)

    def test_moves_to_shot_boundary_outside_speech(self):
        # boundary 10.0 cuts a line 9.0-11.0; shot boundaries at 8.8 and 11.2 are both 1.2 s away;
        # a start may only move earlier and an end only later (the cut grows)
        self.assertEqual(scenes.snap_time(10.0, [8.8, 10.0, 11.2], [(9.0, 11.0)], prefer="earlier"), 8.8)
        self.assertEqual(scenes.snap_time(10.0, [8.8, 10.0, 11.2], [(9.0, 11.0)], prefer="later"), 11.2)

    def test_falls_back_to_speech_edge(self):
        self.assertEqual(scenes.snap_time(10.0, [10.0], [(9.5, 10.6)], prefer="later"), 10.6)
        self.assertEqual(scenes.snap_time(10.0, [10.0], [(9.5, 10.6)], prefer="earlier"), 9.5)

    def test_never_shrinks(self):
        # the only clear boundary is inside the block, so the edge stays
        self.assertEqual(scenes.snap_time(10.0, [10.0, 11.0], [(8.0, 10.5)], prefer="earlier"), 10.0)

    def test_too_far_keeps(self):
        self.assertEqual(scenes.snap_time(10.0, [10.0], [(5.0, 15.0)]), 10.0)

    def test_speech_intervals_merge(self):
        iv = scenes.speech_intervals(words=[{"start": 1.0, "end": 1.4}, {"start": 1.5, "end": 2.0}],
                                     cues=[(5.0, 6.0)])
        self.assertEqual(iv, [(1.0, 2.0), (5.0, 6.0)])


class TestSubtitleCues(unittest.TestCase):
    def test_speech_from_fullest_track_and_sound_tags(self):
        sources = [
            {"origin": "embedded:11", "forced": True, "cues": [{"start": 1.0, "end": 2.0, "text": "Forced"}]},
            {"origin": "embedded:12", "forced": False, "cues": [
                {"start": 5.0, "end": 6.0, "text": "Hello."},
                {"start": 7.0, "end": 8.0, "text": "Bye."}]},
            {"origin": "embedded:13", "forced": False, "cues": [
                {"start": 5.0, "end": 6.0, "text": "Hello."},
                {"start": 9.0, "end": 10.0, "text": "(Moaning)"},
                {"start": 11.0, "end": 12.0, "text": "(Grunts)"},
                {"start": 13.0, "end": 14.0, "text": "[continues moaning] Wow."},
                {"start": 15.0, "end": 16.0, "text": "Hi."}]},
        ]
        speech, tags = scenes.subtitle_cues(sources)
        # fullest track is the SDH one; a cue that is only a sound tag is not dialogue
        self.assertEqual(speech, [(5.0, 6.0), (13.0, 14.0), (15.0, 16.0)])
        self.assertEqual(tags, [(9.0, "(Moaning)"), (13.0, "[continues moaning]")])


class TestLetterbox(unittest.TestCase):
    def test_rows(self):
        f = np.zeros((5, 100, 40, 1), np.uint8)
        f[:, 12:88] = 120
        top, bot = scenes.letterbox_rows(f)
        self.assertAlmostEqual(top, 0.12)
        self.assertAlmostEqual(bot, 0.12)


class TestPrompts(unittest.TestCase):
    def test_parse_defaults(self):
        pr = scenes.parse_prompts(scenes.DEFAULT_PROMPTS)
        self.assertIn("people having sex", pr["positive"])
        self.assertIn("a fight scene", pr["neutral"])
        self.assertFalse(set(pr["positive"]) & set(pr["neutral"]))

    def test_shipped_config_matches_builtin(self):
        shipped = Path(__file__).resolve().parents[1] / "config" / "scene-prompts.txt"
        self.assertEqual(scenes.parse_prompts(shipped.read_text(encoding="utf-8")),
                         scenes.parse_prompts(scenes.DEFAULT_PROMPTS))

    def test_load_seeds_missing_file(self):
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": td}):
                pr, src = scenes.load_prompts()
            self.assertEqual(src, str(Path(td) / "scene-prompts.txt"))
            self.assertTrue((Path(td) / "scene-prompts.txt").exists())
            self.assertEqual(pr, scenes.parse_prompts(scenes.DEFAULT_PROMPTS))

    def test_load_reads_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "scene-prompts.txt"
            p.write_text("[positive]\nfoo\n[neutral]\nbar\nbaz # comment\n", encoding="utf-8")
            pr, src = scenes.load_prompts(p)
            self.assertEqual(pr, {"positive": ["foo"], "neutral": ["bar", "baz"]})
            self.assertEqual(src, str(p))

    def test_tokenizer_metaspace_viterbi(self):
        with tempfile.TemporaryDirectory() as td:
            vocab = [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581ab", -1.5],
                     ["b", -2.0], ["\u2581", -3.0], ["c", -2.0]]
            p = Path(td) / "tokenizer.json"
            p.write_text(json.dumps({"model": {"type": "Unigram", "unk_id": 2, "vocab": vocab}}), encoding="utf-8")
            tok = scenes.UnigramTokenizer(p)
            ids = tok.encode("AB, c!", length=8)
            # "▁ab" (one piece beats ▁a + b), then "▁" + "c", then </s> padding
            self.assertEqual(ids, [4, 6, 7, 1, 1, 1, 1, 1])


class TestSegments(unittest.TestCase):
    def test_emit_segments(self):
        blocks = [
            {"start": 100.0, "end": 180.0, "confidence": 0.9, "reason": "r1",
             "samples": [{"t": 120.0, "score": 0.95}]},
            {"start": 500.0, "end": 510.0, "confidence": 0.4, "reason": "r2", "samples": []},
            {"start": 900.0, "end": 905.0, "confidence": 0.1, "reason": "r3", "samples": []},
        ]
        segs = scenes.to_segments(blocks, cut_threshold=0.6, review_threshold=0.3)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["category"], "sex scene")
        self.assertEqual((segs[0]["action"], segs[0]["suggested_action"]), ("cut", "cut"))
        self.assertEqual((segs[1]["action"], segs[1]["suggested_action"], segs[1]["confirmed"]),
                         ("keep", "keep", False))
        self.assertEqual(segs[0]["samples"][0]["t"], 120.0)

    def test_merge_into_review_renumbers(self):
        doc = {"segments": [{"id": "s0001", "start": 5.0, "end": 6.0, "action": "mute", "category": "profanity"},
                            {"id": "s0002", "start": 200.0, "end": 201.0, "action": "mute", "category": "profanity"}]}
        segs = scenes.to_segments([{"start": 100.0, "end": 180.0, "confidence": 0.9, "reason": "r", "samples": []}])
        scenes.merge_into_review(doc, segs, {"model": "x"})
        self.assertEqual([s["id"] for s in doc["segments"]], ["s0001", "s0002", "s0003"])
        self.assertEqual([s["category"] for s in doc["segments"]], ["profanity", "sex scene", "profanity"])
        self.assertEqual(doc["analysis"]["scenes"], {"model": "x"})


class TestJobProgress(unittest.TestCase):
    def test_scenes_stage_and_progress_after_nudity(self):
        import threading
        from cleanfilter.jobs import Job, JobQueue, SCENES_BAND
        q = JobQueue.__new__(JobQueue)
        q._lock = threading.Lock()
        job = Job(id="x", kind="analyze", video_id="v", video_path="v", video_name="v", cmd=[])
        job.progress = 60.0
        q._update_progress(job, "[nudity] v: 2 segments from 13440 frames in 300s (decoder cpu)")
        self.assertEqual(job.progress, 92.0)
        q._update_progress(job, "[scenes] loading model")
        self.assertEqual((job.stage, job.progress), ("sex scenes (loading model)", SCENES_BAND[0]))
        q._update_progress(job, "[scenes] downloading model vision_model.onnx: 40% (148/354 MB)")
        self.assertEqual(job.stage, "sex scenes (downloading model 40%)")
        q._update_progress(job, "[scenes] decoding keyframes of 1:48:06")
        self.assertEqual(job.stage, "sex scenes (decoding keyframes)")
        q._update_progress(job, scenes.progress_line(1234, 7690, 3243.0, 6486.0))
        self.assertEqual(job.stage, "sex scenes (scoring 1234/7690 frames)")
        lo, hi = SCENES_BAND
        self.assertAlmostEqual(job.progress, lo + (hi - lo) * 0.95 * 0.5, places=3)
        mid = job.progress
        q._update_progress(job, scenes.progress_line(100, 7690, 60.0, 6486.0))
        self.assertEqual(job.progress, mid)  # never goes backwards
        # a block reason mentioning NudeNet must not be taken for the nudity stage
        q._update_progress(job, "[scenes] 1 NudeNet hit(s): FEMALE_BREAST_EXPOSED")
        self.assertEqual(job.stage, "sex scenes (scoring 100/7690 frames)")
        q._update_progress(job, "[scenes] reading subtitles")
        self.assertEqual(job.stage, "sex scenes (reading subtitles)")
        q._update_progress(job, "[scenes] v.mkv: 7 segments (2 suggested cuts) in 689.1s")
        self.assertEqual((job.stage, job.progress), ("sex scenes done", hi))
        q._update_progress(job, "[analyze] v.mkv: 160 segments, status=pending_review")
        self.assertEqual(job.progress, 98.0)

    def test_progress_line_total_never_below_n(self):
        self.assertTrue(scenes.progress_line(50, 40, 10.0, 100.0).startswith("[scenes-progress] 50/50 frames"))


if __name__ == "__main__":
    unittest.main()
