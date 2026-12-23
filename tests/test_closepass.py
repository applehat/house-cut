"""Close pass (subtitles first): decision rules, fail-safe, runs, merging, reconciliation, timing maths."""
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import align, closepass as C, review, subclean, subtitles  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

SR = 16000


def write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.clip(x * 32768, -32768, 32767).astype(np.int16).tobytes())


class FakeAudio:
    """Silence with tone bursts ("words") at given intervals."""

    def __init__(self, bursts, dur=60.0):
        self.x = np.zeros(int(dur * SR), dtype=np.float32)
        t = np.arange(len(self.x)) / SR
        for a, b in bursts:
            m = (t >= a) & (t < b)
            self.x[m] = 0.3 * np.sin(2 * np.pi * 220 * t[m])
        self.has_centre = True
        self.duration = dur

    def window(self, a, b, ch="mix"):
        return self.x[int(a * SR):int(b * SR)]


def T(expect=(10.0, 12.0), cue=True, heard=None, label="fuck"):
    return C.Target(0, "fuck*", "strong", label, "subtitles", expect, 1,
                    {"start": expect[0], "end": expect[1], "text": f"oh {label} it", "shift": 0.0} if cue else None,
                    1 if cue else None, heard=heard)


def AL(a, b, score, prev=None, nxt=None, ch="fc"):
    return C.Alignment(ch, a, b, score, prev, nxt)


class DecideTests(unittest.TestCase):
    def test_pinned_needs_aligner_and_whisper_agreement(self):
        audio = FakeAudio([(10.9, 11.3)])
        t = T()
        C._decide(t, [AL(11.0, 11.2, 0.9, (10.6, 1.0), (11.6, 1.0))], [(10.8, 11.3)], audio)
        self.assertEqual(t.timing, "pinned")
        # the envelope widens the edges to the burst, then padding
        self.assertLessEqual(t.word[0], 10.91)
        self.assertGreaterEqual(t.word[1], 11.29)
        self.assertAlmostEqual(t.start, t.word[0] - C.PAD_BEFORE, places=3)
        self.assertAlmostEqual(t.end, t.word[1] + C.PAD_AFTER, places=3)

    def test_whisper_elsewhere_does_not_pin(self):
        audio = FakeAudio([(10.9, 11.3)])
        t = T()
        C._decide(t, [AL(11.0, 11.2, 0.9)], [(13.0, 13.4)], audio)
        self.assertNotEqual(t.timing, "pinned")

    def test_bracketed_mutes_everything_between_the_anchors(self):
        audio = FakeAudio([])
        t = T()
        # word itself scored 0 (the model does not know it) but sits between two sure words
        C._decide(t, [AL(11.0, 11.05, 0.0, (10.6, 0.99), (11.7, 0.98)),
                      AL(11.0, 11.05, 0.0, (10.6, 0.99), (11.7, 0.97), ch="mix")], [], audio)
        self.assertEqual(t.timing, "bracketed")
        self.assertLessEqual(t.start, 10.6 - C.BRACKET_PAD + 1e-6)
        self.assertGreaterEqual(t.end, 11.7 + C.BRACKET_PAD - 1e-6)

    def test_too_wide_bracket_falls_back_to_the_line(self):
        audio = FakeAudio([])
        t = T(expect=(10.0, 16.0))
        C._decide(t, [AL(11.0, 11.05, 0.0, (10.2, 0.99), (10.2 + C.MAX_BRACKET + 1.0, 0.98))], [], audio)
        self.assertEqual(t.timing, "line")

    def test_fail_safe_covers_the_cue_and_every_estimate(self):
        audio = FakeAudio([])
        t = T(expect=(10.0, 12.0), heard=(13.0, 13.3))
        C._decide(t, [AL(11.0, 11.1, 0.1)], [(12.5, 12.9)], audio)
        self.assertEqual(t.timing, "line")
        self.assertEqual(t.reason, "could not pin down the word; muting the line")
        self.assertLessEqual(t.start, 10.0 - C.LINE_MARGIN)
        self.assertGreaterEqual(t.end, 13.3 + 0.5 - 1e-6)
        self.assertIsNone(t.word)

    def test_fail_safe_trims_only_at_anchors_every_channel_agrees_on(self):
        audio = FakeAudio([])
        t = T(expect=(10.0, 14.0))
        both = [AL(12.0, 12.1, 0.1, (11.5, 0.95), None), AL(12.0, 12.1, 0.1, (11.5, 0.97), None, ch="mix")]
        C._decide(t, both, [], audio)
        self.assertAlmostEqual(t.start, 11.5 - C.BRACKET_PAD, places=3)
        t2 = T(expect=(10.0, 14.0))
        one = [AL(12.0, 12.1, 0.1, (11.5, 0.95), None), AL(12.0, 12.1, 0.1, None, None, ch="mix")]
        C._decide(t2, one, [], audio)
        self.assertAlmostEqual(t2.start, 10.0 - C.LINE_MARGIN, places=3)

    def test_trim_never_drops_where_whisper_heard_it(self):
        audio = FakeAudio([])
        t = T(expect=(10.0, 14.0))
        als = [AL(12.0, 12.1, 0.1, (11.5, 0.95), None)]
        C._decide(t, als, [(10.5, 10.9)], audio)
        self.assertLessEqual(t.start, 10.2)

    def test_whisper_only_word_not_confirmed(self):
        audio = FakeAudio([])
        t = T(cue=False, heard=(20.0, 20.3))
        t.expect = (20.0, 20.3)
        C._decide(t, [], [], audio)
        self.assertEqual(t.timing, "unconfirmed")
        self.assertLessEqual(t.start, 19.5)
        self.assertGreaterEqual(t.end, 20.8)


class SteadyTests(unittest.TestCase):
    """The steadiness check: the target's cue aligned in three differently cut windows per channel."""

    def run_steady(self, spans):
        calls = iter(spans)

        def fake_ctc(audio, a, b, words, ch, log):
            s, e, sc = next(calls)
            return [align.AlignedWord(0, "oh", s - 0.4, s - 0.2, 0.99), align.AlignedWord(1, "fuck", s, e, sc),
                    align.AlignedWord(2, "it", e + 0.1, e + 0.3, 0.99)]
        old = C._ctc
        C._ctc = fake_ctc
        try:
            return C._steady(T(), FakeAudio([]), None)
        finally:
            C._ctc = old

    def test_runs_that_agree_make_a_steady_word(self):
        st = self.run_steady([(11.00, 11.30, 0.2), (11.02, 11.31, 0.05), (11.01, 11.30, 0.1),
                              (11.00, 11.29, 0.3), (11.03, 11.32, 0.2), (12.5, 12.8, 0.4)])
        self.assertIsNotNone(st)
        a, b, n, score = st
        self.assertEqual(n, 5)
        self.assertAlmostEqual(a, 11.00)
        self.assertAlmostEqual(b, 11.32)
        t = T()
        C._make_steady(t, st)
        self.assertEqual(t.timing, "steady")
        self.assertAlmostEqual(t.start, 11.00 - C.STEADY_PAD, places=3)
        self.assertAlmostEqual(t.end, 11.32 + C.STEADY_PAD, places=3)

    def test_runs_that_wander_are_not_steady(self):
        self.assertIsNone(self.run_steady([(11.0, 11.3, 0.5), (11.2, 11.5, 0.5), (10.6, 10.9, 0.5),
                                           (11.0, 11.3, 0.5), (11.4, 11.6, 0.5), (11.0, 11.3, 0.5)]))

    def test_agreeing_runs_with_no_score_are_not_trusted(self):
        # a one-word cue aligned with near-zero scores lands somewhere consistently, but not on the word
        self.assertIsNone(self.run_steady([(11.0, 11.3, 0.01)] * 6))


class DuplicateTests(unittest.TestCase):
    def test_mistimed_long_pass_word_next_to_its_subtitle_word_is_dropped(self):
        sub = T(expect=(127.0, 130.0), label="Motherfucker!")
        sub.timing, sub.word = "pinned", (127.86, 129.66)
        dup = T(cue=False, heard=(125.5, 127.1), label="Motherfucker!")
        dup.id, dup.expect, dup.timing = 1, (125.5, 127.1), "approximate"
        sure = T(cue=False, heard=(125.0, 125.4), label="fuck")
        sure.id, sure.expect, sure.timing = 2, (125.0, 125.4), "pinned"
        far = T(cue=False, heard=(140.0, 140.5), label="Motherfucker")
        far.id, far.expect, far.timing = 3, (140.0, 140.5), "unconfirmed"
        keep, drop = C.drop_duplicates([sub, dup, sure, far])
        self.assertEqual([t.id for t in drop], [1])
        self.assertIn("mistimed", drop[0].reason)
        self.assertEqual({t.id for t in keep}, {0, 2, 3})

    def test_subtitle_word_only_at_line_level_keeps_the_whisper_word(self):
        sub = T(expect=(110.0, 118.0), label="Damn")
        sub.timing, sub.word = "line", None
        w = T(cue=False, heard=(112.8, 117.8), label="Damn")
        w.id, w.expect, w.timing = 1, (112.8, 117.8), "approximate"
        keep, drop = C.drop_duplicates([sub, w])
        self.assertEqual(drop, [])


class AlignmentTests(unittest.TestCase):
    def test_anchors_are_nearest_confident_neighbours_within_reach(self):
        res = [align.AlignedWord(0, "far", 1.0, 1.2, 0.99), align.AlignedWord(1, "near", 3.0, 3.2, 0.95),
               align.AlignedWord(2, "weak", 3.3, 3.4, 0.2), align.AlignedWord(3, "fuck", 3.5, 3.6, 0.0),
               align.AlignedWord(4, "after", 3.9, 4.1, 0.9), align.AlignedWord(5, "later", 9.0, 9.1, 1.0)]
        al = C._alignment(res, 3, 1, "fc")
        self.assertEqual(al.prev, (3.2, 0.95))
        self.assertEqual(al.next, (3.9, 0.9))
        self.assertEqual(al.bracket(), (3.2, 3.9))
        far = C._alignment([res[0], res[3]], 1, 1, "fc")
        self.assertIsNone(far)  # word index 1 is not in that list

    def test_viterbi_finds_a_word_in_synthetic_emissions(self):
        # frames: blank x5, H, E, L, L(blank between), L, blank x5
        V = align._IDX
        seq = [0] * 5 + [V["H"], V["E"], V["L"], 0, V["L"]] + [0] * 5
        em = np.full((len(seq), len(align.VOCAB)), -20.0, dtype=np.float32)
        for i, k in enumerate(seq):
            em[i, k] = 0.0
        out = align.align(em, ["hell"])
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0].start, align.frame_time(5) - 0.01, places=3)
        self.assertAlmostEqual(out[0].end, align.frame_time(9) + 0.01, places=3)
        self.assertGreater(out[0].score, 0.9)

    def test_spoken_chars(self):
        self.assertEqual(align.spoken_chars("Fuckin'"), "FUCKIN")
        self.assertEqual(align.spoken_chars("ain't"), "AIN'T")
        self.assertEqual(align.spoken_chars("42"), "FORTY|TWO")
        self.assertEqual(align.spoken_chars("--"), "")

    def test_refine_edges_widens_to_the_sound_never_shrinks(self):
        x = FakeAudio([(1.0, 1.6)], dur=3.0).window(0, 3.0)
        env = align.envelope(x)
        a, b = align.refine_edges(env, 1.2, 1.3, 0.0, 3.0)
        self.assertAlmostEqual(a, 1.05, delta=0.06)  # max_ext before is 0.15 s
        self.assertAlmostEqual(b, 1.6, delta=0.02)
        a2, b2 = align.refine_edges(env, 1.2, 1.3, 1.25, 1.35)  # neighbours bound it
        self.assertEqual((a2, b2), (1.2, 1.35))


class WavTests(unittest.TestCase):
    def test_film_audio_reads_samples_at_exact_times(self):
        with tempfile.TemporaryDirectory() as td:
            x = np.zeros(SR * 3, dtype=np.float32)
            x[SR * 2:SR * 2 + 10] = 0.5
            write_wav(Path(td) / "m.wav", x)
            fa = C.FilmAudio(Path(td) / "m.wav")
            w = fa.window(1.5, 2.5)
            self.assertEqual(len(w), SR)
            self.assertEqual(int(np.argmax(w)), SR // 2)
            self.assertAlmostEqual(fa.duration, 3.0)
            self.assertFalse(fa.has_centre)
            del fa, w

    def test_closed_audio_files_can_be_deleted(self):
        # Windows refuses to delete a memory-mapped file: the analysis lost a finished result to this
        td = tempfile.mkdtemp()
        write_wav(Path(td) / "m.wav", np.zeros(SR, dtype=np.float32))
        write_wav(Path(td) / "c.wav", np.zeros(SR, dtype=np.float32))
        fa = C.FilmAudio(Path(td) / "m.wav", Path(td) / "c.wav")
        fa.window(0.1, 0.5, "fc")
        fa.close()
        (Path(td) / "m.wav").unlink()
        (Path(td) / "c.wav").unlink()
        Path(td).rmdir()


class TargetTests(unittest.TestCase):
    def test_subtitle_targets_and_attach(self):
        wl = WordList.load(None, None)
        cues = [(100.0, 102.0, "Oh, my God, what the fuck?"), (200.0, 201.0, "Nice day.")]
        ts = C.subtitle_targets(cues, wl, lambda t: 2.0)
        self.assertEqual([t.entry for t in ts], ["oh my god", "fuck"])
        self.assertEqual(ts[0].expect, (102.0, 104.0))
        self.assertEqual(ts[1].cue_word, 5)
        hits = [{"start": 103.1, "end": 103.4, "word_start": 103.1, "word_end": 103.4, "matched": "fuck",
                 "label": "fuck", "confidence": 0.9}, {"start": 150.0, "end": 150.3, "matched": "shit",
                                                       "label": "shit"}]
        rest = C.attach_heard(ts, hits)
        self.assertEqual(ts[1].heard, (103.1, 103.4))
        self.assertEqual([h["label"] for h in rest], ["shit"])

    def test_related(self):
        self.assertTrue(C.related("fuckin'", "fucking"))
        self.assertTrue(C.related("Motherfucker!", "fucker"))
        self.assertFalse(C.related("hell", "shit"))


def seg(a, b, label="fuck", cue=None, timing="pinned", conf=0.95):
    s = {"start": a, "end": b, "action": "mute", "label": label, "tier": "strong", "matched": "fuck*",
         "confidence": conf, "timing": timing, "source": "subtitles"}
    if cue:
        s["cue_span"] = list(cue)
        s["line_text"] = "Fuck! Fuck. Fuck you!"
    return s


class RunTests(unittest.TestCase):
    def test_three_close_words_become_one_run_over_the_line(self):
        cue = (10.0, 13.0)
        segs = [seg(10.2, 10.6, cue=cue), seg(11.0, 11.4, cue=cue, timing="line"), seg(12.0, 12.4, "Fuck you!", cue=cue),
                seg(30.0, 30.4)]
        out, info = C.find_runs(segs)
        self.assertEqual(info["runs"], 1)
        run = [s for s in out if s.get("run")][0]
        self.assertEqual((run["start"], run["end"]), (10.0, 13.0))
        self.assertEqual(len(run["parts"]), 3)
        self.assertIn("Fuck! Fuck.", run["label"])
        self.assertEqual(len(out), 2)

    def test_timed_words_with_speech_between_them_are_no_run(self):
        cue = (10.0, 13.0)
        out, info = C.find_runs([seg(10.2, 10.6, cue=cue), seg(11.0, 11.4, cue=cue), seg(12.0, 12.4, cue=cue)])
        self.assertEqual((info["runs"], [(s["start"], s["end"]) for s in out]), (0, [(10.2, 10.6), (11.0, 11.4), (12.0, 12.4)]))

    def test_two_words_in_a_mostly_muted_line_are_a_run(self):
        cue = (10.0, 11.5)
        out, info = C.find_runs([seg(10.0, 10.7, cue=cue), seg(10.8, 11.4, cue=cue)])
        self.assertEqual(info["runs"], 1)

    def test_sparse_words_stay_separate(self):
        out, info = C.find_runs([seg(10.0, 10.4, cue=(9.0, 14.0)), seg(20.0, 20.4, cue=(19.0, 24.0)),
                                 seg(30.0, 30.4, cue=(29.0, 34.0))])
        self.assertEqual(info["runs"], 0)
        self.assertEqual(len(out), 3)

    def test_merge_keeps_parts_and_worst_timing(self):
        m = C.merge_segments([seg(1.0, 1.5, "fuck"), seg(1.4, 2.0, "shit", timing="line", conf=0.6)])
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0]["timing"], "line")
        self.assertEqual([p["label"] for p in m[0]["parts"]], ["fuck", "shit"])
        self.assertEqual(m[0]["confidence"], 0.6)
        self.assertEqual((m[0]["start"], m[0]["end"]), (1.0, 2.0))


class ReconcileTests(unittest.TestCase):
    def test_every_subtitle_word_is_covered_and_gaps_are_reported(self):
        t1, t2 = T(expect=(10, 12)), T(expect=(20, 22))
        t1.id, t2.id = 0, 1
        t1.word, t1.start, t1.end, t1.timing = (10.5, 10.8), 10.4, 10.95, "pinned"
        t2.word, t2.start, t2.end, t2.timing = (20.5, 20.8), 20.4, 20.95, "pinned"
        segs = C.merge_segments(C.segments([t1, t2]))
        r = C.reconcile([t1, t2], segs)
        self.assertEqual(r["unmuted"], [])
        self.assertEqual(r["pinned"], 2)
        r2 = C.reconcile([t1, t2], segs[:1])
        self.assertEqual([u["target"] for u in r2["unmuted"]], [1])


class ForcedTrackTests(unittest.TestCase):
    def test_forced_cues_are_the_lines_long_mutes_silence(self):
        cues = [{"start": 10.0, "end": 13.0, "text": "*** you, ***!"}, {"start": 20.0, "end": 21.0, "text": "Hi."},
                {"start": 30.0, "end": 31.0, "text": "What the ***?"}]
        segs = [{"start": 10.0, "end": 13.0, "action": "mute", "category": "profanity", "label": "x", "run": True},
                {"start": 30.2, "end": 30.6, "action": "mute", "category": "profanity", "label": "fuck"},
                {"start": 20.0, "end": 22.0, "action": "keep", "category": "profanity", "label": "damn"}]
        f = subtitles.forced_cues(cues, segs)
        self.assertEqual([c["text"] for c in f], ["*** you, ***!"])

    def test_add_forced_track_cleans_and_retimes(self):
        wl = WordList.load(None, None)
        raw = [{"start": 10.0, "end": 13.0, "text": "Fuck you, asshole!"}, {"start": 50.0, "end": 51.0, "text": "Hi."}]
        segs = [{"start": 10.0, "end": 13.0, "action": "mute", "category": "profanity", "label": "x", "run": True,
                 "parts": [{"start": 10.1, "end": 10.5, "label": "Fuck"}, {"start": 11.5, "end": 12.4, "label": "asshole!"}]}]
        sources = [{"origin": "sidecar:x.en.srt", "language": "eng", "cues": raw, "forced": False}]
        out, _sk = subtitles.process_sources(Path("x.mkv"), [{"start": 2.0, "end": 4.0}], wl, True, segs,
                                             "stars", sources=(sources, []))
        forced = [s for s in out if s.get("generated")]
        self.assertEqual(len(forced), 1)
        f = forced[0]
        self.assertTrue(f["forced"])
        self.assertEqual(f["language"], "eng")
        self.assertEqual(len(f["cues"]), 1)
        self.assertNotIn("Fuck", f["cues"][0]["text"])
        self.assertAlmostEqual(f["cues"][0]["start"], 8.0)  # 2 s cut before it
        # running again does not stack a second forced track
        out2, _ = subtitles.process_sources(Path("x.mkv"), [], wl, True, segs, "stars", sources=(out, []))
        self.assertEqual(sum(1 for s in out2 if s.get("generated")), 1)

    def test_sidecar_language_code(self):
        self.assertEqual(subtitles.lang2("eng"), "en")
        self.assertEqual(subtitles.lang2(None), None)


class SubcleanPartsTests(unittest.TestCase):
    def test_run_parts_clean_each_word(self):
        wl = WordList.load(None, None)
        run = {"start": 10.0, "end": 13.0, "action": "mute", "category": "profanity", "label": "\u201cline\u201d",
               "parts": [{"start": 10.1, "end": 10.5, "label": "Fuck"}, {"start": 11.5, "end": 12.4, "label": "shit"}]}
        cues, st = subclean.clean_cues([{"start": 10.0, "end": 13.0, "text": "Fuck this shit."}], [run], wl, "stars")
        self.assertNotIn("Fuck", cues[0]["text"])
        self.assertNotIn("shit", cues[0]["text"])
        kept = dict(run, action="keep")
        cues2, _ = subclean.clean_cues([{"start": 10.0, "end": 13.0, "text": "Fuck this shit."}], [kept], wl, "stars")
        self.assertEqual(cues2[0]["text"], "Fuck this shit.")


class SplitRunTests(unittest.TestCase):
    def test_split_restores_individual_words(self):
        doc = {"segments": [{"id": "s0001", "start": 10.0, "end": 13.0, "action": "keep", "category": "profanity",
                             "label": "\u201cline\u201d", "run": True, "line_text": "Fuck! Shit.",
                             "parts": [{"start": 10.1, "end": 10.5, "label": "Fuck", "timing": "pinned"},
                                       {"start": 11.5, "end": 12.4, "label": "Shit", "timing": "line"}]},
                            {"id": "s0002", "start": 20.0, "end": 21.0, "action": "mute", "category": "profanity"}]}
        new = review.split_run(doc, "s0001")
        self.assertEqual([s["label"] for s in new], ["Fuck", "Shit"])
        self.assertEqual({s["action"] for s in new}, {"keep"})
        self.assertEqual([s["id"] for s in new], ["s0003", "s0004"])
        self.assertEqual(len(doc["segments"]), 3)
        self.assertEqual(review.validate({**doc, "schema": review.SCHEMA, "status": "pending_review"}), [])
        with self.assertRaises(KeyError):
            review.split_run(doc, "s0099")

    def test_build_keeps_close_pass_fields(self):
        prof = {"duration": 100.0, "source": "whisper", "segments": [
            {"start": 1.0, "end": 2.0, "label": "fuck", "tier": "strong", "confidence": 0.6, "timing": "line",
             "timing_note": "could not pin down the word; muting the line", "line_mute": True, "source": "subtitles"}]}
        doc = review.build(Path("x.mkv"), prof, None) if False else None
        # build() stats the video file; check the reason/field mapping on a stub instead
        import os
        with tempfile.TemporaryDirectory() as td:
            v = Path(td) / "x.mkv"
            v.write_bytes(b"0")
            doc = review.build(v, prof, None)
        s = doc["segments"][0]
        self.assertEqual(s["timing"], "line")
        self.assertTrue(s["line_mute"])
        self.assertIn("could not pin down the word; muting the line", s["reason"])
        del os


if __name__ == "__main__":
    unittest.main()
