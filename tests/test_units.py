"""Unit tests: python3 -m unittest discover -s tests -v   (run from project root with PYTHONPATH=src)"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleanfilter.wordlist import WordList, normalize  # noqa: E402
from cleanfilter.profanity import Word, match_words, parse_srt, words_from_cues  # noqa: E402
from cleanfilter.subtitles import mask_text, retime_cues, parse_cues, write_srt  # noqa: E402
from cleanfilter.blur import BlurPlan  # noqa: E402
from cleanfilter.nudity import apply_policy  # noqa: E402
from cleanfilter import review  # noqa: E402
from cleanfilter.render import edition_output_path, kept_ranges  # noqa: E402
from cleanfilter.edl import read_edl, write_edl  # noqa: E402


def words(seq):
    return [Word(i * 0.5, i * 0.5 + 0.4, normalize(w), w) for i, w in enumerate(seq)]


class TestWordlist(unittest.TestCase):
    def setUp(self):
        self.wl = WordList.load(ROOT / "config" / "profanity.txt")

    def labels(self, seq):
        return [h["label"] for h in match_words(words(seq), self.wl, 0, 0)]

    def test_basic(self):
        self.assertEqual(self.labels(["this", "is", "shit."]), ["shit."])

    def test_prefix(self):
        self.assertEqual(self.labels(["motherfucker"]), ["motherfucker"])

    def test_phrase_lord(self):
        self.assertEqual(self.labels(["Oh", "my", "God!"]), ["Oh my God!"])
        self.assertEqual(self.labels(["for", "God's", "sake"]), ["for God's sake"])

    def test_bare_god_not_matched(self):
        self.assertEqual(self.labels(["God", "bless", "you"]), [])

    def test_mild_off_by_default(self):
        self.assertEqual(self.labels(["jerk"]), [])
        wl = WordList.load(ROOT / "config" / "profanity.txt", ["mild"])
        self.assertEqual([h["label"] for h in match_words(words(["jerk"]), wl, 0, 0)], ["jerk"])


class TestSubtitles(unittest.TestCase):
    def test_mask(self):
        wl = WordList.load(ROOT / "config" / "profanity.txt")
        out, n = mask_text("<i>Oh my God</i>, this shit!", wl)
        self.assertEqual(out, "<i>** ** ***</i>, this ****!")
        self.assertEqual(n, 2)
        out, n = mask_text("God bless us", wl)
        self.assertEqual(out, "God bless us")

    def test_retime(self):
        cues = [{"start": 1, "end": 2, "text": "a"}, {"start": 5, "end": 6, "text": "inside"},
                {"start": 6.5, "end": 9, "text": "overlap"}, {"start": 12, "end": 13, "text": "after"}]
        cuts = [{"start": 4, "end": 7}]
        out, st = retime_cues(cues, cuts)
        self.assertEqual([c["text"] for c in out], ["a", "overlap", "after"])
        self.assertEqual(st["dropped_in_cut"], 1)
        self.assertAlmostEqual(out[1]["start"], 4.0)   # 7 - 3s removed
        self.assertAlmostEqual(out[1]["end"], 6.0)     # 9 - 3
        self.assertAlmostEqual(out[2]["start"], 9.0)

    def test_roundtrip(self):
        txt = "1\n00:00:01,000 --> 00:00:02,000\nHello\nworld\n"
        cues = parse_cues(txt)
        self.assertEqual(cues[0]["text"], "Hello\nworld")
        self.assertIn("00:00:01,000 --> 00:00:02,000", write_srt(cues))
        self.assertEqual(len(parse_srt(txt)), 1)


class TestBlurPolicy(unittest.TestCase):
    def test_interpolation(self):
        seg = {"start": 0, "end": 10, "samples": [
            {"t": 0, "boxes": [[0.0, 0.0, 0.2, 0.2, "X", 0.9]]},
            {"t": 2, "boxes": [[0.4, 0.4, 0.6, 0.6, "X", 0.9]]}]}
        p = BlurPlan([seg], mode="interpolate", margin=0)
        b = p.boxes_at(1.0)[0]
        self.assertAlmostEqual(b[0], 0.2)
        h = BlurPlan([seg], mode="hold", margin=0).boxes_at(1.0)[0]
        self.assertAlmostEqual(h[0], 0.0)
        self.assertEqual(p.boxes_at(11.0), [])

    def test_policy(self):
        segs = [{"start": 0, "end": 2, "label": "FEMALE_BREAST_EXPOSED"},
                {"start": 0, "end": 2, "label": "MALE_GENITALIA_EXPOSED"},
                {"start": 0, "end": 20, "label": "BUTTOCKS_EXPOSED"}]
        apply_policy(segs, "auto", 10)
        self.assertEqual([s["action"] for s in segs], ["blur", "skip", "skip"])
        apply_policy(segs, "blur", 10)
        self.assertEqual([s["action"] for s in segs], ["blur"] * 3)


class TestReview(unittest.TestCase):
    def test_schema_and_actions(self):
        doc = review.build(ROOT / "config" / "profanity.txt", {"duration": 10, "source": "whisper", "segments": [
            {"start": 1, "end": 2, "label": "shit", "tier": "strong", "confidence": 0.9}]},
            {"duration": 10, "segments": [{"start": 4, "end": 5, "action": "blur", "label": "X", "score": 0.5}]})
        self.assertEqual(doc["status"], "pending_review")
        self.assertEqual(review.validate(doc), [])
        doc["segments"][0]["action"] = "keep"
        rs = review.to_render_segments(doc)
        self.assertEqual([s["action"] for s in rs], ["blur"])
        doc["segments"][1]["action"] = "cut"
        self.assertEqual(review.to_render_segments(doc)[0]["action"], "skip")
        doc["segments"][1]["action"] = "explode"
        self.assertTrue(review.validate(doc))


class TestNaming(unittest.TestCase):
    def test_edition_name(self):
        self.assertEqual(edition_output_path(Path("/m/Movie (2010).mkv")).name, "Movie (2010) {edition-Clean}.mkv")
        self.assertEqual(edition_output_path(Path("/m/Movie (2010) {edition-Extended}.mp4")).name,
                         "Movie (2010) {edition-Clean}.mkv")

    def test_kept(self):
        self.assertEqual(kept_ranges([{"start": 2, "end": 3}], 10), [(0.0, 2), (3, 10)])

    def test_edl_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.edl"
            write_edl(p, {"segments": [{"start": 1, "end": 2, "action": "mute"}, {"start": 3, "end": 4, "action": "skip"},
                                       {"start": 5, "end": 6, "action": "blur"}]})
            self.assertEqual([s["action"] for s in read_edl(p)], ["mute", "skip", "blur"])


if __name__ == "__main__":
    unittest.main()
