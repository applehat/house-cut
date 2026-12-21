"""Crude-sentence filter: line extraction, softening, segment building, model download (no model needed)."""
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleanfilter import crude, review  # noqa: E402
from cleanfilter.jobs import Job, JobQueue  # noqa: E402
from cleanfilter.subclean import SubstitutionMap  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

WL = WordList.load(ROOT / "config" / "profanity.txt")
MAP = SubstitutionMap.load(ROOT / "config" / "subtitle-substitutions.txt")


class FakeScorer:
    """Scores lines by keyword so tests do not need the model."""
    device = "cpu"

    def __init__(self):
        self.seen = []

    def score(self, texts):
        self.seen.append(list(texts))
        out = []
        for t in texts:
            low = t.lower()
            out.append(0.95 if "blow job" in low else 0.9 if "ass" in low else 0.3 if "porn" in low else 0.01)
        return np.array(out)


class TestLines(unittest.TestCase):
    def test_clean_line(self):
        self.assertEqual(crude.clean_line("<i>Wade: I'd love\na blow job.</i>"), "I'd love a blow job.")
        self.assertEqual(crude.clean_line("[moaning]\n- Pro: They pull down ass."), "They pull down ass.")
        self.assertEqual(crude.clean_line("\u266a la la \u266a"), "la la")
        self.assertEqual(crude.clean_line("(door slams)"), "")

    def test_soften(self):
        self.assertEqual(crude.soften("Took his ass out!", WL, MAP), "Took his butt out!")
        self.assertEqual(crude.soften("the one-legged man in the ass-kicking contest", WL, MAP),
                         "the one-legged man in the butt-kicking contest")
        self.assertEqual(crude.soften("Suck a cock.", WL, MAP), "Stink a cock.")  # cock: no clean entry, kept
        self.assertEqual(crude.soften("What the FUCK", WL, MAP), "What the HECK")
        self.assertEqual(crude.soften("butt", None, MAP), "butt")

    def test_sentences_from_words(self):
        w = [{"start": 0.0, "end": 0.3, "word": "Hello"}, {"start": 0.3, "end": 0.6, "word": "there."},
             {"start": 0.7, "end": 1.0, "word": "Nice"}, {"start": 1.0, "end": 1.2, "word": "day"},
             {"start": 3.0, "end": 3.3, "word": "Later"}]
        s = crude.sentences_from_words(w)
        self.assertEqual([x["text"] for x in s], ["Hello there.", "Nice day", "Later"])
        self.assertEqual((s[0]["start"], s[0]["end"]), (0.0, 0.6))
        self.assertTrue(all(x["source"] == "transcript" for x in s))

    def test_lines_from_cues(self):
        cues = [{"start": 1, "end": 2, "text": "[sighs]"}, {"start": 3, "end": 4, "text": "Bob: Hi"}]
        self.assertEqual(crude.lines_from_cues(cues), [{"start": 3.0, "end": 4.0, "text": "Hi", "source": "subtitles"}])


class TestSegments(unittest.TestCase):
    def test_thresholds_and_fields(self):
        lines = [{"start": 10, "end": 12, "text": "I'd love a blow job.", "source": "subtitles"},
                 {"start": 20, "end": 22, "text": "Clown porn.", "source": "subtitles"},
                 {"start": 30, "end": 32, "text": "Nice hat.", "source": "subtitles"}]
        segs = crude.build_segments(lines, [0.93, 0.3, 0.05])
        self.assertEqual(len(segs), 2)
        a, b = segs
        self.assertEqual((a["action"], a["suggested_action"], a["confirmed"], a["category"]),
                         ("mute", "mute", True, "crude sentence"))
        self.assertEqual(a["label"], "I'd love a blow job.")
        self.assertIn('"I\'d love a blow job."', a["reason"])
        self.assertEqual((a["start"], a["end"]), (9.9, 12.1))
        # below the mute threshold: review-only keep, hidden as unconfirmed in the UI
        self.assertEqual((b["action"], b["confirmed"]), ("keep", False))
        self.assertIn("review only", b["reason"])

    def test_transcript_and_subtitle_merge(self):
        lines = [{"start": 50.2, "end": 52.0, "text": "you need a blow job", "source": "transcript"},
                 {"start": 49.8, "end": 52.6, "text": "You need a blow job.", "source": "subtitles"},
                 {"start": 80.0, "end": 81.0, "text": "only in subtitles", "source": "subtitles"}]
        segs = crude.build_segments(lines, [0.6, 0.9, 0.7], duration=81.05)
        self.assertEqual(len(segs), 2)
        s = segs[0]
        self.assertEqual((s["start"], s["end"]), (50.1, 52.1))  # transcript timing (audio) wins
        self.assertEqual(s["confidence"], 0.9)                 # best line's score
        self.assertEqual(s["label"], "You need a blow job.")
        self.assertEqual(s["crude"]["sources"], ["subtitles", "transcript"])
        self.assertEqual(segs[1]["end"], 81.05)                # clamped to the duration

    def test_merge_into_review(self):
        doc = {"segments": [{"id": "s0001", "start": 5.0, "end": 6.0, "action": "mute", "category": "profanity"}]}
        segs = crude.build_segments([{"start": 1, "end": 2, "text": "x", "source": "subtitles"}], [0.99])
        crude.merge_into_review(doc, segs, {"model": "m"})
        self.assertEqual([s["id"] for s in doc["segments"]], ["s0001", "s0002"])
        self.assertEqual(doc["segments"][0]["category"], "crude sentence")
        self.assertEqual(doc["analysis"]["crude"], {"model": "m"})
        self.assertEqual(review.validate(dict(doc, schema=review.SCHEMA, status="pending_review")), [])

    def test_detect_with_fake_scorer(self):
        cues = [{"start": 1, "end": 2, "text": "Took his ass out!"}, {"start": 3, "end": 4, "text": "Blow job, please."},
                {"start": 5, "end": 6, "text": "Hello."}]
        sc = FakeScorer()
        res = crude.detect(None, cues=cues, wordlist=str(ROOT / "config" / "profanity.txt"),
                           substitutions=str(ROOT / "config" / "subtitle-substitutions.txt"),
                           scorer=sc, duration=10.0, log=io.StringIO())
        # the softened line ("butt") is what decides; the raw score is kept for reference
        self.assertEqual(sc.seen[0][0], "Took his butt out!")
        self.assertEqual([s["label"] for s in res["segments"]], ["Blow job, please."])
        self.assertEqual(res["info"]["lines"], {"transcript": 0, "subtitles": 3})
        self.assertEqual(res["info"]["muted"], 1)


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_crude_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_disabled(self):
        with mock.patch.dict(os.environ, {"CLEANFILTER_MODELS_DIR": str(self.tmp), crude.DOWNLOAD_ENV: "0"}):
            with self.assertRaises(RuntimeError):
                crude.ensure_model(log=io.StringIO())

    def test_sha_mismatch_leaves_nothing(self):
        class Resp(io.BytesIO):
            headers = {"Content-Length": "3"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with mock.patch.dict(os.environ, {"CLEANFILTER_MODELS_DIR": str(self.tmp), crude.DOWNLOAD_ENV: "1"}), \
                mock.patch("urllib.request.urlopen", return_value=Resp(b"bad")):
            with self.assertRaises(IOError):
                crude.ensure_model(log=io.StringIO())
        d = self.tmp / crude.MODEL_NAME
        self.assertEqual([p.name for p in d.iterdir()] if d.exists() else [], [])

    def test_present_files_skip_download(self):
        d = self.tmp / crude.MODEL_NAME
        d.mkdir(parents=True)
        for n in crude.MODEL_FILES:
            (d / n).write_bytes(b"x")
        with mock.patch.dict(os.environ, {"CLEANFILTER_MODELS_DIR": str(self.tmp)}), \
                mock.patch("urllib.request.urlopen", side_effect=AssertionError("no download")):
            self.assertEqual(crude.ensure_model(log=io.StringIO()), d)


class TestJobsAndCli(unittest.TestCase):
    def test_job_stage(self):
        job = Job(id="j", kind="analyze", video_id="v", video_name="n", video_path=Path("x"), cmd=[])
        q = JobQueue.__new__(JobQueue)
        q._crude_progress(job, "[crude] downloading model model_quantized.onnx: 40% (50/119 MB)")
        self.assertEqual(job.stage, "crude sentences (downloading model 40%)")
        q._crude_progress(job, "[crude] scoring 1548 lines")
        self.assertEqual(job.stage, "crude sentences (scoring 1548 lines)")
        q._crude_progress(job, "[crude] x.mkv: 3 crude-sentence segments (2 muted, rest review-only)")
        self.assertEqual(job.stage, "crude sentences done")

    def test_cli_flags(self):
        from cleanfilter.cli import build_parser
        a = build_parser().parse_args(["analyze", "x.mkv"])
        self.assertFalse(a.crude)  # off by default until measured on more films
        a = build_parser().parse_args(["analyze", "x.mkv", "--crude"])
        self.assertTrue(a.crude)
        a = build_parser().parse_args(["render", "x.mkv", "--subtitle-style", "playful"])
        self.assertEqual((a.subtitle_style, a.tiers), ("playful", "default"))
        a = build_parser().parse_args(["detect-crude", "x.srt"])
        self.assertEqual((a.mute_threshold, a.review_threshold), (0.5, 0.25))


@unittest.skipUnless(crude.model_dir().joinpath("model_quantized.onnx").is_file(), "crude model not downloaded")
class TestRealModel(unittest.TestCase):
    def test_scores(self):
        s = crude.Scorer(crude.model_dir())
        sc = s.score(["I'd love a blow job.", "Pass me the salt, please."])
        self.assertGreater(sc[0], 0.5)
        self.assertLess(sc[1], 0.1)


if __name__ == "__main__":
    unittest.main()
