"""Gentle cuts / bridge cards: timing maths, subtitle retiming with cards, summary fallback,
and (when ffmpeg is available) a small real render checked for duration and sync."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleanfilter import cutplan, summary  # noqa: E402
from cleanfilter.subtitles import retime_cues  # noqa: E402
from cleanfilter.wordlist import WordList, DEFAULT_TIERS  # noqa: E402

FPS = 24000 / 1001


class TestTreatment(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(cutplan.default_treatment({"start": 0, "end": 2, "category": "sex scene"}), "bridge")
        self.assertEqual(cutplan.default_treatment({"start": 0, "end": 2, "category": "nudity"}), "plain")
        self.assertEqual(cutplan.default_treatment({"start": 0, "end": 6, "category": "nudity"}), "bridge")
        self.assertEqual(cutplan.treatment_of({"start": 0, "end": 60, "category": "sex scene",
                                               "treatment": "plain"}), "plain")
        self.assertEqual(cutplan.treatment_of({"start": 0, "end": 1, "treatment": "bogus"}), "plain")

    def test_card_text_and_length(self):
        self.assertEqual(cutplan.fmt_skipped(79.2), "1:19")
        self.assertEqual(cutplan.fmt_skipped(23.7), "0:24")
        self.assertEqual(cutplan.fmt_skipped(3725), "1:02:05")
        self.assertEqual(cutplan.card_body(""), cutplan.FALLBACK_TEXT)
        short = cutplan.card_seconds("Skipped 0:24", "Scene removed.")
        long_ = cutplan.card_seconds("Skipped 1:19", "word " * 60)
        self.assertGreaterEqual(short, cutplan.CARD_MIN_S)
        self.assertEqual(long_, cutplan.CARD_MAX_S)
        mid = cutplan.card_seconds("Skipped 1:19", "Wade and Vanessa spend a year together, celebrating every holiday.")
        self.assertTrue(short < mid < long_)


class TestSnap(unittest.TestCase):
    def test_shot_boundary_outward_only(self):
        # start edge: boundary 0.6 s earlier is taken; one 0.4 s later (inside the cut) is not
        t, why = cutplan.snap_edge(10.0, "start", [9.4, 10.4], [])
        self.assertAlmostEqual(t, 9.4)
        self.assertEqual(why, "shot boundary")
        t, _ = cutplan.snap_edge(20.0, "end", [19.5, 20.7, 22.0], [])
        self.assertAlmostEqual(t, 20.7)
        # nothing within the window: unchanged
        self.assertEqual(cutplan.snap_edge(10.0, "start", [8.0], [])[0], 10.0)

    def test_on_boundary_stays(self):
        t, why = cutplan.snap_edge(10.0, "start", [9.98, 9.3], [])
        self.assertEqual(t, 10.0)
        self.assertEqual(why, "on shot boundary")

    def test_dialogue(self):
        speech = [(9.2, 10.5)]
        # the boundary at 9.5 is inside the line; no clear boundary -> speech start
        t, why = cutplan.snap_edge(10.0, "start", [9.5], speech)
        self.assertAlmostEqual(t, 9.16)
        self.assertEqual(why, "dialogue gap")
        # end edge inside a line that ends 0.8 s later -> just after it
        t, _ = cutplan.snap_edge(30.0, "end", [], [(29.0, 30.8)])
        self.assertAlmostEqual(t, 30.84)
        # line too long to escape within the window -> unchanged
        t, why = cutplan.snap_edge(30.0, "end", [], [(25.0, 35.0)])
        self.assertEqual(t, 30.0)
        self.assertIn("inside dialogue", why)

    def test_speech_from_cues_ignores_sound_tags(self):
        cues = [{"start": 1, "end": 2, "text": "(Moaning)"}, {"start": 3, "end": 4, "text": "Hello"},
                {"start": 4.05, "end": 5, "text": "[music] there"}]
        self.assertEqual(cutplan.speech_from_cues(cues), [(3.0, 5.0)])


class TestPlan(unittest.TestCase):
    def test_merge_slivers_and_treatment(self):
        segs = [{"id": "a", "start": 10, "end": 12, "category": "nudity"},
                {"id": "b", "start": 12.8, "end": 40, "category": "sex scene", "card_text": "They talk."},
                {"id": "c", "start": 100, "end": 101, "category": "nudity"}]
        cuts = cutplan.plan(segs, 200, snap=False)
        self.assertEqual(len(cuts), 2)
        self.assertEqual((cuts[0].start, cuts[0].end), (10, 40))
        self.assertEqual(cuts[0].treatment, "bridge")
        self.assertEqual(cuts[0].ids, ["a", "b"])
        self.assertEqual(cuts[0].text, "They talk.")
        self.assertEqual(cuts[1].treatment, "plain")

    def test_edges_of_film(self):
        cuts = cutplan.plan([{"start": 0.8, "end": 5}, {"start": 98.9, "end": 99.5}], 100, snap=False)
        self.assertEqual(cuts[0].start, 0.0)
        self.assertEqual(cuts[-1].end, 100.0)

    def test_snap_grows_cut(self):
        cuts = cutplan.plan([{"start": 10, "end": 20}], 100, shot_bounds=[9.5, 20.4], speech=[])
        self.assertEqual((cuts[0].start, cuts[0].end), (9.5, 20.4))
        self.assertIn("start", cuts[0].snapped)

    def test_quantize(self):
        cuts = cutplan.quantize(cutplan.plan([{"start": 10.01, "end": 20.0, "category": "sex scene"}], 100,
                                             snap=False), FPS, 100)
        c = cuts[0]
        self.assertLessEqual(c.start, 10.01)
        self.assertGreaterEqual(c.end, 20.0)
        for t in (c.start, c.end, c.card_s):
            self.assertAlmostEqual(t * FPS, round(t * FPS), places=6)
        self.assertEqual(c.card_frames, round(c.card_s * FPS))


class TestTimeline(unittest.TestCase):
    def setUp(self):
        segs = [{"start": 20, "end": 100, "category": "sex scene", "card_text": "Wade and Vanessa spend a year together."},
                {"start": 150, "end": 152, "category": "nudity"}]
        self.cuts = cutplan.quantize(cutplan.plan(segs, 300, snap=False), FPS, 300)
        self.items = cutplan.timeline(self.cuts, 300)

    def test_structure(self):
        kinds = [i.kind for i in self.items]
        self.assertEqual(kinds, ["piece", "card", "piece", "piece"])
        p0, card, p1, p2 = self.items
        self.assertEqual(p0.fade_out, cutplan.FADE_S)
        self.assertEqual(p0.afade_out, cutplan.FADE_S)
        self.assertEqual(p1.fade_in, cutplan.FADE_S)
        self.assertEqual(p1.fade_out, cutplan.DIP_S)       # plain dip into the short cut
        self.assertEqual(p2.fade_in, cutplan.DIP_S)
        self.assertAlmostEqual(p1.xfade_next, cutplan.XFADE_S)
        self.assertAlmostEqual(p1.a_ext_end, cutplan.XFADE_S / 2)
        self.assertAlmostEqual(p2.a_ext_start, cutplan.XFADE_S / 2)
        self.assertGreater(card.card_s, 0)

    def test_durations(self):
        removed = sum(c.length for c in self.cuts)
        cards = sum(c.card_s for c in self.cuts)
        self.assertAlmostEqual(cutplan.output_duration(self.items), 300 - removed + cards, places=6)
        # audio of every piece, joined with crossfades, has the video length exactly
        audio = 0.0
        for i, it in enumerate(self.items):
            if it.kind == "card":
                audio += it.card_s
                continue
            audio += it.length + it.a_ext_start + it.a_ext_end
            audio -= it.xfade_next
        self.assertAlmostEqual(audio, cutplan.output_duration(self.items), places=6)

    def test_map_time(self):
        c0, c1 = self.cuts
        self.assertEqual(cutplan.map_time(10, self.cuts), 10)
        self.assertIsNone(cutplan.map_time(50, self.cuts))
        self.assertAlmostEqual(cutplan.map_time(c0.end, self.cuts), c0.start + c0.card_s)
        self.assertAlmostEqual(cutplan.map_time(200, self.cuts),
                               200 - c0.length + c0.card_s - c1.length)
        m = cutplan.map_ranges([{"start": 95, "end": 105}], self.cuts)
        self.assertEqual(len(m), 1)
        self.assertAlmostEqual(m[0]["start"], c0.start + c0.card_s)
        self.assertAlmostEqual(m[0]["end"], cutplan.map_time(105, self.cuts), places=4)

    def test_cut_at_start(self):
        cuts = cutplan.plan([{"start": 0, "end": 3, "category": "nudity"}], 50, snap=False)
        items = cutplan.timeline(cuts, 50)
        self.assertEqual(items[0].kind, "piece")
        self.assertEqual(items[0].fade_in, cutplan.DIP_S)
        self.assertEqual(items[0].afade_in, cutplan.DIP_S)

    def test_whole_video(self):
        with self.assertRaises(ValueError):
            cutplan.timeline(cutplan.plan([{"start": 0, "end": 50}], 50, snap=False), 50)


class TestSubtitleRetimeWithCards(unittest.TestCase):
    def test_insert(self):
        cues = [{"start": 1, "end": 2, "text": "before"}, {"start": 30, "end": 32, "text": "inside"},
                {"start": 100, "end": 102, "text": "right after"}, {"start": 151, "end": 153, "text": "clipped"},
                {"start": 200, "end": 201, "text": "later"}]
        cuts = [{"start": 20, "end": 100, "insert": 6.0}, {"start": 150, "end": 152, "insert": 0.0}]
        out, st = retime_cues(cues, cuts)
        txt = {c["text"]: c for c in out}
        self.assertNotIn("inside", txt)
        self.assertAlmostEqual(txt["before"]["start"], 1)
        self.assertAlmostEqual(txt["right after"]["start"], 26.0)      # 100 - 80 + 6: after the card
        self.assertAlmostEqual(txt["clipped"]["start"], 152 - 82 + 6)   # clipped to the cut end
        self.assertAlmostEqual(txt["later"]["start"], 200 - 82 + 6)
        self.assertEqual(st["dropped_in_cut"], 1)

    def test_matches_map_time(self):
        segs = [{"start": 20, "end": 100, "category": "sex scene"}]
        cuts = cutplan.quantize(cutplan.plan(segs, 300, snap=False), FPS, 300)
        out, _ = retime_cues([{"start": 120, "end": 121, "text": "x"}], cutplan.retime_cuts(cuts))
        self.assertAlmostEqual(out[0]["start"], cutplan.map_time(120, cuts), places=6)

    def test_old_style_cuts_unchanged(self):
        out, _ = retime_cues([{"start": 12, "end": 13, "text": "after"}], [{"start": 4, "end": 7}])
        self.assertAlmostEqual(out[0]["start"], 9.0)



class TestCleanThenRetime(unittest.TestCase):
    """Subtitle cleaning runs on the original timeline (it matches review segment times), and only
    then are cues retimed for cuts and bridge-card time."""

    def test_masked_word_and_crude_line_after_card(self):
        from cleanfilter import subtitles
        wl = WordList.load(None, DEFAULT_TIERS)
        cues = [{"start": 10, "end": 12, "text": "Before the scene."},
                {"start": 40, "end": 42, "text": "Inside the scene."},
                {"start": 120, "end": 122, "text": "Oh shit, that is cold."},      # kept by the reviewer
                {"start": 130, "end": 132, "text": "What the fuck, Wade?"},        # muted
                {"start": 140, "end": 143, "text": "A crude line with no listed word."},
                {"start": 150, "end": 151, "text": "He'll be fine."}]
        segs = [{"start": 20, "end": 100, "action": "cut", "category": "sex scene"},
                {"start": 120.4, "end": 120.8, "action": "keep", "category": "profanity", "label": "shit,"},
                {"start": 130.5, "end": 130.9, "action": "mute", "category": "profanity", "label": "fuck,"},
                {"start": 140.0, "end": 143.0, "action": "mute", "category": "crude sentence",
                 "label": "A crude line with no listed word."}]
        cuts = cutplan.quantize(cutplan.plan(segs[:1], 300, snap=False), FPS, 300)
        self.assertTrue(cuts[0].bridge and cuts[0].card_s > 3)
        src = {"origin": "test.srt", "cues": [dict(c) for c in cues]}
        sources, _ = subtitles.process_sources(Path("unused.mkv"), cutplan.retime_cuts(cuts), wl, True,
                                               segments=segs, style="stars", sources=([src], []))
        out = {c["text"]: c for c in sources[0]["cues"]}
        self.assertNotIn("Inside the scene.", out)
        # the "keep" segment only matches on the original timeline: retiming first would mask it
        self.assertIn("Oh shit, that is cold.", out)
        self.assertIn("What the *****, Wade?", out)
        self.assertIn("[...]", out)
        self.assertIn("He'll be fine.", out)   # not "hell"
        for orig, text in ((120, "Oh shit, that is cold."), (130, "What the *****, Wade?"), (140, "[...]")):
            self.assertAlmostEqual(out[text]["start"], cutplan.map_time(orig, cuts), places=3)
        # after the card: 80 s removed, card time added back
        self.assertAlmostEqual(out["What the *****, Wade?"]["start"], 130 - cuts[0].length + cuts[0].card_s, places=3)
        self.assertEqual(sources[0]["stats"]["sentences_replaced"], 1)


class TestContractions(unittest.TestCase):
    def test_ll_is_not_hell(self):
        from cleanfilter.subtitles import mask_text
        from cleanfilter.wordlist import normalize
        wl = WordList.load(None, DEFAULT_TIERS)
        self.assertEqual(normalize("He'll"), "he")
        self.assertEqual(normalize("she\u2019ll"), "she")
        self.assertEqual(normalize("hell"), "hell")
        self.assertEqual(mask_text("He'll go. Go to hell.", wl), ("He'll go. Go to ****.", 1))
        # the summary filter agrees with subtitle masking
        self.assertEqual(summary.clean_line("He'll go to hell.", wl), "He will go to")


CUES = [
    {"start": 95, "end": 97, "text": "Weasel: Hey Wade, over here."},
    {"start": 99, "end": 100, "text": "Cuddle?"},
    {"start": 102, "end": 104, "text": "(Moaning)"},
    {"start": 106, "end": 108, "text": "How long can you keep this up?"},
    {"start": 110, "end": 111, "text": "<i>Happy Valentine's day.</i>"},
    {"start": 112, "end": 113, "text": "What the fuck, Vanessa?"},
    {"start": 120, "end": 121, "text": "Vanessa: I love you."},
    {"start": 135, "end": 136, "text": "Good night, Wade."},
    {"start": 140, "end": 141, "text": "That sweater is terrible."},
]


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.wl = WordList.load(ROOT / "config" / "profanity.txt", DEFAULT_TIERS)

    def test_dialogue_cleaning(self):
        lines = summary.dialogue_in(CUES, 101, 130, self.wl)
        self.assertEqual(lines, ["How long can you keep this up?", "Happy Valentine's day.", "What the Vanessa?",
                                 "I love you."])
        self.assertFalse(any("Moan" in x for x in lines))

    def test_names(self):
        names = summary.names_near(CUES, 101, 130)
        self.assertIn("Vanessa", names)
        self.assertIn("Weasel", names)
        self.assertNotIn("Valentine", names)

    def test_title(self):
        self.assertEqual(summary.film_title("Deadpool (2016) Remux-2160p Proper.mkv"), "Deadpool (2016)")
        self.assertEqual(summary.film_title("Some Film {edition-Clean}.mkv"), "Some Film")

    def test_safety_and_tidy(self):
        self.assertFalse(summary.is_safe("They undress and go to bed.")[0])
        self.assertFalse(summary.is_safe("Wade visits a strip club.")[0])
        self.assertFalse(summary.is_safe("This shit is great.", self.wl)[0])
        self.assertTrue(summary.is_safe("Wade and Vanessa spend a year together.", self.wl)[0])
        # "he'll" normalises to "hell" in the word list; it must not reject a card
        self.assertTrue(summary.is_safe("Wade says he\u2019ll keep the fun going.", self.wl)[0])
        self.assertTrue(summary.is_safe("Wade says he'll keep the fun going.", self.wl)[0])
        self.assertFalse(summary.is_safe("Wade says go to hell.", self.wl)[0])
        t = summary.tidy('Card: "Wade and Vanessa spend a year together." They celebrate holidays. They laugh.')
        self.assertEqual(t, "Wade and Vanessa spend a year together. They celebrate holidays.")

    def test_fallback_no_dialogue(self):
        r = summary.summarize([{"start": 1, "end": 2, "text": "(Moaning)"}], 0, 10, "X (2020).mkv", self.wl)
        self.assertEqual(r["source"], "fallback")
        self.assertEqual(r["text"], "")
        self.assertIn("no dialogue", r["reason"])

    def test_fallback_no_model(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {
                "CLEANFILTER_MODELS_DIR": td, summary.DOWNLOAD_ENV: "0"}):
            r = summary.summarize(CUES, 101, 130, "Deadpool (2016).mkv", self.wl)
        self.assertEqual(r["source"], "fallback")
        self.assertIn("not installed", r["reason"])
        self.assertEqual(r["fallback"], "Scene removed.")

    def test_rejected_answer_falls_back(self):
        class FakeLM:
            device = "cpu"

            def generate(self, system, user, max_new_tokens=70):
                assert "Moaning" not in user and "fuck" not in user.lower()
                return "They go to the bedroom together.", {}
        with mock.patch.object(summary, "is_installed", return_value=True), \
                mock.patch.object(summary, "load_model", return_value=FakeLM()):
            r = summary.summarize(CUES, 101, 130, "Deadpool (2016).mkv", self.wl)
        self.assertEqual(r["source"], "fallback")
        self.assertIn("rejected", r["reason"])

    def test_good_answer(self):
        class FakeLM:
            device = "cpu"

            def generate(self, system, user, max_new_tokens=70):
                return "Wade and Vanessa spend a year together, celebrating every holiday.", {"new_tokens": 12}
        with mock.patch.object(summary, "is_installed", return_value=True), \
                mock.patch.object(summary, "load_model", return_value=FakeLM()):
            r = summary.summarize(CUES, 101, 130, "Deadpool (2016).mkv", self.wl)
        self.assertEqual(r["source"], "model")
        self.assertEqual(r["text"], "Wade and Vanessa spend a year together, celebrating every holiday.")

    def test_fill_review(self):
        doc = {"video": {"name": "Deadpool (2016).mkv"}, "transcript": CUES, "segments": [
            {"id": "s1", "start": 101, "end": 130, "action": "cut", "category": "sex scene"},
            {"id": "s2", "start": 140, "end": 141, "action": "cut", "category": "nudity"},
            {"id": "s3", "start": 150, "end": 170, "action": "cut", "category": "nudity", "treatment": "bridge",
             "card_text": "Kept."}]}

        class FakeLM:
            device = "cpu"

            def generate(self, system, user, max_new_tokens=70):
                return "Wade and Vanessa spend a year together.", {}
        with mock.patch.object(summary, "is_installed", return_value=True), \
                mock.patch.object(summary, "load_model", return_value=FakeLM()):
            res = summary.fill_review(doc, None, self.wl, log=open(os.devnull, "w"))
        self.assertEqual([r["id"] for r in res], ["s1"])     # plain cut and filled card skipped
        self.assertEqual(doc["segments"][0]["card_text"], "Wade and Vanessa spend a year together.")
        self.assertEqual(doc["segments"][2]["card_text"], "Kept.")

    def test_names_need_two_mentions(self):
        cues = [{"start": 10, "end": 11, "text": "Sex object peddled by Hollywood."},
                {"start": 12, "end": 13, "text": "Merchandise? Hands off the merchandise, Wade."},
                {"start": 14, "end": 15, "text": "Huh. Huh."},
                {"start": 16, "end": 17, "text": "I love you, Wade."},
                {"start": 18, "end": 19, "text": "Francis: Hello."}]
        self.assertEqual(summary.names_in([c["text"] for c in cues]), ["Wade", "Francis"])

    def test_grounding(self):
        src = ["Wade. Vanessa.", "Vanessa: Balls in holes.", "Happy Valentine's day.", "Happy Halloween.",
               "Or as I like to call her, irony.", "Sex object peddled by Hollywood.", "I love you, Wade."]
        inside = ["Happy Valentine's day.", "Happy Halloween.", "Or as I like to call her, irony."]
        names = summary.names_in(src)
        self.assertEqual(sorted(names), ["Vanessa", "Wade"])
        ok = lambda t: summary.grounded(t, src, names, inside)[0]
        self.assertTrue(ok("A montage of Wade and Vanessa celebrating holidays together over a year."))
        self.assertTrue(ok("Wade and Vanessa celebrate Valentine's Day and Halloween together."))
        self.assertFalse(ok("Vanessa and Hollywood celebrate many holidays together."))     # said once, before
        self.assertFalse(ok("Wade spots a quick-witted girl named Irony."))                 # a word, not a name
        self.assertFalse(ok("Wade and Vanessa are at a party."))                              # invented place
        self.assertFalse(ok("Wade and Vanessa adopt three puppies and repaint the kitchen.")) # invented events

    def test_retry_bans_bad_words(self):
        answers = ["Wade and Hollywood spend a year together.", "Wade and Vanessa spend a year together."]
        seen = []

        class FakeLM:
            device = "cpu"

            def generate(self, system, user, max_new_tokens=70):
                seen.append(user)
                return answers[len(seen) - 1], {}
        with mock.patch.object(summary, "is_installed", return_value=True), \
                mock.patch.object(summary, "load_model", return_value=FakeLM()):
            r = summary.summarize(CUES, 101, 130, "Deadpool (2016).mkv", self.wl)
        self.assertEqual(r["text"], "Wade and Vanessa spend a year together.")
        self.assertIn("Do not use these words: Hollywood", seen[1])
        self.assertIn("=== DIALOGUE INSIDE THE SKIPPED PART", seen[0])
        self.assertIn("Names you may use: ", seen[0])
        self.assertEqual(len(r["attempts"]), 2)

    def test_sparse_span_is_called_a_montage(self):
        p = summary.build_user_prompt("X", 78, ["Hi."], ["Happy Halloween.", "I love you."], [], ["Wade"])
        self.assertIn("mostly music", p)
        p = summary.build_user_prompt("X", 10, [], ["We need to talk about what happened at the lake last summer, "
                                                    "because I still do not understand why you left."], [], [])
        self.assertNotIn("mostly music", p)
        self.assertIn("none (do not name anyone)", p)

    def test_registry(self):
        self.assertIn(summary.DEFAULT_MODEL, summary.MODELS)
        for m in summary.MODELS.values():
            self.assertEqual(len(m.revision), 40)
            for local, remote, sha, _ in m.files:
                self.assertEqual(len(sha), 64, f"{m.key}/{local} needs a sha256")


def _ffmpeg_ok() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


@unittest.skipUnless(_ffmpeg_ok(), "ffmpeg not installed")
class TestRenderSynthetic(unittest.TestCase):
    """Real render of a 30-s clip: a click every second + a frame counter. After a bridge card and
    a plain cut, every click must sit where map_time() says, and the streams must end together."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        d = Path(cls.td.name)
        cls.video = d / "synth.mkv"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24000/1001:d=30",
             "-f", "lavfi", "-i", "aevalsrc='if(lt(mod(t,1),0.02),sin(2*PI*1000*t),0)':s=48000:d=30",
             "-filter_complex", "[1:a]asplit[x][y];[x]aformat=channel_layouts=stereo[a1];"
                                "[y]aformat=channel_layouts=5.1(side)[a2]",
             "-map", "0:v", "-map", "[a1]", "-map", "[a2]", "-c:v", "libx264", "-preset", "ultrafast",
             # tagged: with untagged tracks the render runs Whisper's language detection on clicks, which
             # took 85 of this class's 90 seconds (the detection has its own tests in test_audio_pick)
             "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=eng",
             "-pix_fmt", "yuv420p", "-c:a", "ac3", str(cls.video)], check=True)
        (d / "synth.srt").write_text("1\n00:00:02,000 --> 00:00:03,000\nbefore\n\n"
                                     "2\n00:00:21,000 --> 00:00:22,000\nafter\n\n"
                                     "3\n00:00:23,000 --> 00:00:24,000\nWhat the fuck?\n\n"
                                     "4\n00:00:25,000 --> 00:00:26,500\nA crude line.\n", encoding="utf-8")
        cls.review = d / "synth.cleanfilter.json"
        cls.review.write_text(json.dumps({
            "schema": "cleanfilter-review", "version": 1, "status": "approved", "video": {"name": "synth.mkv"},
            "segments": [{"id": "s1", "start": 6.0, "end": 15.0, "action": "cut", "category": "sex scene",
                          "card_text": "They talk."},
                         {"id": "s2", "start": 19.0, "end": 20.5, "action": "cut", "category": "nudity"},
                         {"id": "s3", "start": 23.3, "end": 23.6, "action": "mute", "category": "profanity",
                          "label": "fuck?"},
                         {"id": "s4", "start": 25.0, "end": 26.5, "action": "mute", "category": "crude sentence",
                          "label": "A crude line."}]}),
            encoding="utf-8")
        from cleanfilter.render import render
        cls.out = d / "out.mkv"
        cls.res = render(cls.video, cls.review, out=cls.out, encoder="software", force=True,
                         log=open(os.devnull, "w"))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_plan_and_duration(self):
        cuts = self.res["cuts"]
        self.assertEqual([c["treatment"] for c in cuts], ["bridge", "plain"])
        self.assertEqual(cuts[0]["card_text"], "They talk.")
        expected = self.res["notes"]["expected_duration"]
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:stream_tags=DURATION",
                                          "-of", "json", str(self.out)], capture_output=True, text=True).stdout)
        durs = {}
        for s in info["streams"]:
            h, m, sec = s.get("tags", {}).get("DURATION", "0:0:0").split(":")
            durs.setdefault(s["codec_type"], []).append(int(h) * 3600 + int(m) * 60 + float(sec))
        self.assertAlmostEqual(durs["video"][0], expected, delta=0.06)
        for a in durs["audio"]:
            self.assertAlmostEqual(a, expected, delta=0.06)

    def test_clicks_in_sync(self):
        import numpy as np
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.out), "-map", "0:a:0", "-ac", "1", "-ar", "48000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.float32)
        on = np.flatnonzero((np.abs(a[1:]) > 0.2) & (np.abs(a[:-1]) <= 0.2)) / 48000.0
        # (a click just inside a plain cut can show up faintly: the crossfade takes XFADE_S / 2 of
        # audio from each side of the join)
        clicks = [t for i, t in enumerate(on) if i == 0 or t - on[i - 1] > 0.3]
        cuts = [cutplan.Cut(c["start"], c["end"], c["treatment"], c.get("card_text", "")) for c in self.res["cuts"]]
        for c, rc in zip(cuts, self.res["cuts"]):
            c.frame = 1 / FPS
        muted = [(23.3, 23.6), (25.0, 26.5)]  # the mute segments in the review silence these clicks
        expected = [cutplan.map_time(float(t), cuts) for t in range(30) if not any(a <= t <= b for a, b in muted)]
        expected = [e for e in expected if e is not None]
        # every expected click (away from fades) is found within 25 ms
        for e in expected:
            if any(abs(e - x) < 1.0 for x in (cuts[0].start, cuts[0].start + cuts[0].card_s)):
                continue  # inside the fade-out / fade-in around the card
            self.assertTrue(any(abs(e - t) < 0.025 for t in clicks), f"no click near {e:.3f}: {clicks}")

    def test_subtitles_after_card(self):
        # subtitles are embedded (no sidecar by default): read the full clean track back
        srt = subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.out), "-map", "0:s:0", "-f", "srt", "-"],
                             capture_output=True, text=True, check=True).stdout.replace("\r", "")
        cuts = self.res["cuts"]
        shift = (cuts[0]["end"] - cuts[0]["start"]) - cuts[0]["card_s"] + (cuts[1]["end"] - cuts[1]["start"])
        for orig, text in ((21.0, "after"), (23.0, "What the *****?"), (25.0, "[...]")):
            t = orig - shift
            stamp = f"{int(t // 60):02d}:{t % 60:06.3f}".replace(".", ",")
            self.assertRegex(srt, re.escape(stamp) + r" --> [0-9:,]+\n" + re.escape(text) + "\n")
        self.assertNotIn("fuck", srt)

    def test_stream_flags(self):
        # one MKV: the main audio is the default audio track; the full clean subtitles are tagged and
        # not default; a generated forced track (lines long mutes silence) is forced + default
        st = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type:stream_disposition=default,forced:stream_tags=language,title", "-of", "json",
             str(self.out)], capture_output=True, text=True, check=True).stdout)["streams"]
        auds = [x for x in st if x["codec_type"] == "audio"]
        self.assertEqual(sum(x["disposition"]["default"] for x in auds), 1)
        subs = [x for x in st if x["codec_type"] == "subtitle"]
        self.assertTrue(subs)
        full = subs[0]
        self.assertEqual(full["disposition"]["default"], 0)
        self.assertEqual(full["disposition"]["forced"], 0)
        self.assertEqual((full.get("tags") or {}).get("title"), "Clean")  # synth.srt: no language to tag
        for x in subs[1:]:
            if (x.get("tags") or {}).get("title") == "English (muted lines)":
                self.assertEqual((x["disposition"]["default"], x["disposition"]["forced"]), (1, 1))



def _x265_ok() -> bool:
    if not _ffmpeg_ok():
        return False
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return "libx265" in r.stdout


@unittest.skipUnless(_x265_ok(), "ffmpeg with libx265 not available")
class TestBlurKeepsHdr(unittest.TestCase):
    """The blur route must keep bit depth, colour tags and HDR side data like the cut-only route."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        d = Path(cls.td.name)
        cls.video = d / "hdr.mkv"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24000/1001:d=6",
             "-f", "lavfi", "-i", "sine=d=6", "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast",
             "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
                             "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):"
                             "max-cll=1000,400",
             "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
             "-c:a", "aac", str(cls.video)], check=True)
        from cleanfilter.render import render
        segs = [{"id": "c", "start": 1.0, "end": 2.0, "action": "cut", "category": "nudity"}]
        blur = {"id": "b", "start": 3.0, "end": 5.0, "action": "blur", "category": "nudity",
                "samples": [{"t": 3.0, "boxes": [[0.3, 0.3, 0.7, 0.7, "X", 0.9]]}]}
        cls.out, cls.res = {}, {}
        for name, ss in (("cut", segs), ("blur", segs + [blur])):
            rv = d / f"{name}.cleanfilter.json"
            rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved",
                                      "video": {"name": "hdr.mkv"}, "segments": ss}), encoding="utf-8")
            cls.out[name] = d / f"out_{name}.mkv"
            cls.res[name] = render(cls.video, rv, out=cls.out[name], encoder="software", force=True,
                                   subtitles=False, log=open(os.devnull, "w"))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _info(self, path):
        st = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=pix_fmt,color_primaries,color_transfer,color_space,color_range", "-of", "json", str(path)],
            capture_output=True, text=True).stdout)["streams"][0]
        fr = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
             "-show_entries", "frame=pix_fmt:frame_side_data", "-of", "json", str(path)],
            capture_output=True, text=True).stdout)["frames"][0]
        side = {sd.get("side_data_type"): {k: v for k, v in sd.items() if k != "side_data_type"}
                for sd in fr.get("side_data_list", []) if "SEI" not in sd.get("side_data_type", "")}
        return st, side

    def _y(self, path, n):
        import numpy as np
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
                              f"select=eq(n\\,{n}),extractplanes=y", "-frames:v", "1", "-pix_fmt", "gray10le",
                              "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint16).reshape(360, 640).astype(float)

    def test_same_signalling_as_cut_route(self):
        cut_st, cut_side = self._info(self.out["cut"])
        blur_st, blur_side = self._info(self.out["blur"])
        self.assertEqual(blur_st["pix_fmt"], "yuv420p10le")
        self.assertEqual(blur_st, cut_st)
        self.assertEqual(blur_side, cut_side)
        src_st, src_side = self._info(self.video)
        self.assertEqual({k: blur_st.get(k) for k in ("color_primaries", "color_transfer", "color_space")},
                         {k: src_st.get(k) for k in ("color_primaries", "color_transfer", "color_space")})

    def test_blur_only_where_asked(self):
        import numpy as np
        fps = 24000 / 1001
        # both renders have the same cuts; they may differ only by the blur (source 3-5 s)
        cuts = [cutplan.Cut(c["start"], c["end"], c["treatment"]) for c in self.res["blur"]["cuts"]]
        self.assertEqual([c.as_dict()["start"] for c in cuts], [c["start"] for c in self.res["cut"]["cuts"]])
        for c in cuts:
            c.frame = 1 / fps
        centre, corner = (slice(130, 230), slice(250, 390)), (slice(300, 350), slice(10, 90))  # corner: flat red bar
        n_clear = int(cutplan.map_time(5.6, cuts) * fps)
        a, b = self._y(self.out["cut"], n_clear), self._y(self.out["blur"], n_clear)
        # (not bit-identical: the encoder references nearby blurred frames; 10-bit code values)
        self.assertLess(np.abs(a - b).mean(), 5.0)
        n_blur = int(cutplan.map_time(4.0, cuts) * fps)
        a, b = self._y(self.out["cut"], n_blur), self._y(self.out["blur"], n_blur)
        self.assertGreater(np.abs(a[centre] - b[centre]).mean(), 20.0)
        self.assertLess(np.abs(a[corner] - b[corner]).mean(), 5.0)
        self.assertGreater(b.max(), 255)  # still 10-bit code values


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available")
class TestBlurAfterThePicture(unittest.TestCase):
    """With a picture profile the frames are made smaller and converted first, then blurred: the blur has to land in
    the same place, only there, and the colours have to be those of a film without a blur."""

    def render(self, d, src, name, segs):
        from cleanfilter.render import render
        rv = d / f"{name}.cleanfilter.json"
        rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved",
                                  "video": {"name": src.name}, "segments": segs}), encoding="utf-8")
        out = d / f"{name}.mkv"
        res = render(src, rv, out=out, encoder="software", force=True, subtitles=False, picture="1080p-sdr",
                     cuts_default="blank", log=open(os.devnull, "w"))
        return out, res

    def frame(self, path, t):
        import numpy as np
        st = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height,pix_fmt,color_transfer", "-of", "json", str(path)],
                                       capture_output=True, text=True).stdout)["streams"][0]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ss", str(t), "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return st, np.frombuffer(raw, np.uint8).reshape(st["height"], st["width"], 3).astype(float)

    def check(self, size, extra):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "f.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=12:d=4", "-f", "lavfi",
                            "-i", "sine=d=4", *extra, "-c:a", "aac", str(src)], check=True)
            black = {"id": "c", "start": 3.0, "end": 3.5, "action": "cut", "category": "nudity"}
            blur = {"id": "b", "start": 1.0, "end": 2.0, "action": "blur", "category": "nudity",
                    "samples": [{"t": 1.0, "boxes": [[0.6, 0.55, 0.8, 0.85, "X", 0.9]]}]}
            a, _ = self.render(d, src, "plain", [black])
            b, res = self.render(d, src, "blur", [black, blur])
            self.assertEqual(res["blurs"], 1)
            (sa, x), (sb, y) = self.frame(a, 1.5), self.frame(b, 1.5)
            self.assertEqual(sa, sb)
            h, w = x.shape[:2]
            diff = np.abs(x - y).mean(axis=2)
            self.assertGreater(diff[int(.65 * h):int(.75 * h), int(.65 * w):int(.75 * w)].mean(), 15.0)
            self.assertLess(diff[:, :int(.5 * w)].mean(), 3.0)       # the rest of the picture is the same
            self.assertLess(diff[:int(.4 * h)].mean(), 3.0)
            (_, x), (_, y) = self.frame(a, 2.6), self.frame(b, 2.6)
            self.assertLess(np.abs(x - y).mean(), 3.0)
            return sb

    def test_hdr_film(self):
        st = self.check("640x360", ["-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                                    "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
                                    "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc"])
        self.assertEqual((st["pix_fmt"], st["color_transfer"]), ("yuv420p", "bt709"))

    def test_large_film(self):
        st = self.check("2560x1440", ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast"])
        self.assertEqual((st["width"], st["height"]), (1920, 1080))


class TestBlurMask(unittest.TestCase):
    def test_mask_and_filter(self):
        from cleanfilter import blur
        plan = blur.BlurPlan([{"start": 1, "end": 2, "samples": [{"t": 1, "boxes": [[0.25, 0.25, 0.75, 0.75, "X", 1]]}]},
                              {"start": 5, "end": 6}], margin=0)
        mw, mh = blur.mask_size(3840, 2160)
        self.assertEqual((mw, mh), (480, 270))
        self.assertIsNone(blur.mask_frame(plan, 0.5, mw, mh))
        m = blur.mask_frame(plan, 1.5, mw, mh)
        self.assertEqual(m[mh // 2, mw // 2], 255)
        self.assertEqual(m[2, 2], 0)
        self.assertTrue((blur.mask_frame(plan, 5.5, mw, mh) == 255).all())
        f = blur.segment_filter(plan.segs[0], 3840, 2160, "gaussian", 1.0, 0)
        self.assertIn("gblur=sigma=", f)
        self.assertIn("between(t,1.000,2.000)", f)
        self.assertIn("pixelize", blur.segment_filter(plan.segs[0], 3840, 2160, "pixelate", 1.0, 0))
        self.assertIn("boxblur", blur.segment_filter(plan.segs[1], 3840, 2160, "box", 1.0, 0))


if __name__ == "__main__":
    unittest.main()
