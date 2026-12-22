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


class FakeModel:
    """Stands in for linejudge.LineModel: 'crude' when the text holds the word NAUGHTY after the last 'line:'."""
    device = "cpu"

    def __init__(self):
        self.asked = []

    def ids(self, text):
        return {"Yes": [0], "yes": [1], "No": [2], "no": [3], "A": [4], "B": [5], "C": [6], "D": [7],
                "E": [8]}.get(text, [text])

    def feed(self, ids, at):
        text = str(ids[0])
        self.asked.append(text)
        line = text.rsplit("Marked line:\n", 1)[-1] if "Marked line:" in text else text.split("Line:\n", 1)[-1]
        bad = "NAUGHTY" in line.split("\n\n", 1)[0]
        return np.array([14.0 if (k in (0, 1, 5, 6, 7, 8)) == bad else -14.0 for k in range(9)])


class TestTerms(unittest.TestCase):
    def setUp(self):
        self.t = crude.Terms(ROOT / "config" / "crude-terms.txt")

    def test_find(self):
        self.assertEqual(self.t.find("Nice ball-gag, sir."), ("mute", "ball gag*"))
        self.assertEqual(self.t.find("He has a hard-on."), ("mute", "hardon*"))
        self.assertEqual(self.t.find("It is really hard on your knees."), (None, None))
        self.assertEqual(self.t.find("Lungs, prostate and brain.")[0], "review")
        self.assertEqual(self.t.find("Good morning."), (None, None))

    def test_line_key(self):
        self.assertEqual(crude.line_key("<i>- Hello,\nthere!</i>"), crude.line_key("Hello there"))


class TestCombine(unittest.TestCase):
    def test_signals(self):
        j = {q: np.array([28.0, -20.0, -20.0, np.nan]) for q in crude.W_JUDGE}
        s = crude.combine(j, np.array([0.0, 0.0, 0.0, 0.8]), [None, None, "mute", None])
        self.assertGreater(s[0], crude.MUTE_THRESHOLD)       # the model alone mutes
        self.assertLess(s[1], crude.REVIEW_THRESHOLD)
        self.assertGreater(s[2], crude.MUTE_THRESHOLD)       # a listed term, whatever the model says
        self.assertAlmostEqual(s[3], 0.8)                    # the classifier; an unanswered question is "no"
        # without the model: classifier and terms only; an ambiguous term is review-only
        s = crude.combine(None, np.array([0.0, 0.6]), ["review", None])
        self.assertTrue(crude.REVIEW_THRESHOLD <= s[0] < crude.MUTE_THRESHOLD)
        self.assertAlmostEqual(s[1], 0.6)


class TestJudge(unittest.TestCase):
    def test_ask_and_dedupe(self):
        from cleanfilter.linejudge import QUESTIONS, LineJudge
        m = FakeModel()
        texts = ["Hello.", "A NAUGHTY line.", "Bye.", "la la", "la la", "la la", "la la", "la la", "la la", "la la"]
        out = crude.judge_lines(texts, LineJudge(model=m), np.zeros(len(texts), bool), io.StringIO())
        self.assertEqual(set(out), set(QUESTIONS))
        self.assertEqual([v[1] > 0 for v in out.values()], [True] * 3)
        self.assertEqual([v[2] > 0 for v in out.values()], [False] * 3)   # a crude neighbour is not this line
        self.assertEqual(out["rubric"][9], out["rubric"][8])
        self.assertLess(sum("Marked line:\nla la\n\nDialogue after" in a for a in m.asked), 7 * 2)

    def test_context(self):
        from cleanfilter.linejudge import context
        self.assertEqual(context(["a", "", "b", "c", "d", "e"], 3), (["a", "b"], ["d"]))
        self.assertEqual(context(["a"], 0), ([], []))

    def test_download_log(self):
        from cleanfilter.linejudge import _DownloadLog
        buf = io.StringIO()
        print("[nudity-download] summary model_q4f16.onnx_data: 40% (1/2 MB, 9 MB/s)", file=_DownloadLog(buf), flush=True)
        self.assertEqual(buf.getvalue(), "[crude] downloading model model_q4f16.onnx_data: 40% (1/2 MB, 9 MB/s)\n")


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
        self.assertEqual(a["crude"]["cue_span"], [10, 12])
        # below the mute threshold: review-only keep, hidden as unconfirmed in the UI
        self.assertEqual((b["action"], b["confirmed"]), ("keep", False))
        self.assertIn("review only", b["reason"])

    def test_audio_timing(self):
        from cleanfilter.closepass import LineSpan
        lines = [{"start": 10, "end": 12, "text": "x", "source": "subtitles"},
                 {"start": 12, "end": 13, "text": "y", "source": "subtitles"}]
        segs = crude.build_segments(lines, [0.9, 0.9], {0: LineSpan(15.2, 17.0, "aligned", 0.8, 1),
                                                       1: LineSpan(17.1, 18.6, "line", 0.2, 1)}, duration=18.0)
        self.assertEqual([(s["start"], s["end"], s["crude"]["timing"]) for s in segs],   # one segment per line
                         [(15.2, 17.0, "aligned"), (17.1, 18.0, "line")])

    def test_subtitles_or_transcript_never_both(self):
        w = [{"start": k, "end": k + 0.5, "word": x} for k, x in enumerate("one two three four five six.".split())]
        cue = {"start": 9, "end": 10, "text": "One two three four five six."}
        self.assertEqual({x["source"] for x in crude._pick_lines(w, [cue])}, {"subtitles"})
        self.assertEqual({x["source"] for x in crude._pick_lines(w, [dict(cue, text="One.")])}, {"transcript"})
        self.assertEqual({x["source"] for x in crude._pick_lines(w, [])}, {"transcript"})

    def test_merge_into_review(self):
        doc = {"segments": [{"id": "s0001", "start": 5.0, "end": 6.0, "action": "mute", "category": "profanity"}]}
        segs = crude.build_segments([{"start": 1, "end": 2, "text": "x", "source": "subtitles"}], [0.99])
        crude.merge_into_review(doc, segs, {"model": "m"})
        self.assertEqual([s["id"] for s in doc["segments"]], ["s0001", "s0002"])
        self.assertEqual(doc["segments"][0]["category"], "crude sentence")
        self.assertEqual(doc["analysis"]["crude"], {"model": "m"})
        self.assertEqual(review.validate(dict(doc, schema=review.SCHEMA, status="pending_review")), [])
        # a second run replaces the first one's lines, but not a line the reviewer decided
        crude.merge_into_review(doc, segs)
        self.assertEqual(len(doc["segments"]), 2)
        doc["segments"][0].update(reviewed=True, action="keep")
        crude.merge_into_review(doc, segs)
        self.assertEqual([(s["category"], s["action"]) for s in doc["segments"]],
                         [("crude sentence", "keep"), ("profanity", "mute")])

    def test_detect_with_fakes(self):
        from cleanfilter.linejudge import LineJudge
        cues = [{"start": 1, "end": 2, "text": "Took his ass out!"}, {"start": 3, "end": 4, "text": "Blow job, please."},
                {"start": 5, "end": 6, "text": "Hello."}, {"start": 7, "end": 8, "text": "Something NAUGHTY."}]
        sc = FakeScorer()
        kw = dict(cues=cues, wordlist=str(ROOT / "config" / "profanity.txt"), scorer=sc, duration=10.0,
                  substitutions=str(ROOT / "config" / "subtitle-substitutions.txt"), log=io.StringIO(),
                  terms=crude.Terms(ROOT / "config" / "crude-terms.txt"))
        res = crude.detect(None, judge=LineJudge(model=FakeModel()), **kw)
        # the softened line ("butt") is what the classifier sees
        self.assertEqual(sc.seen[0][0], "Took his butt out!")
        self.assertEqual([s["label"] for s in res["segments"]], ["Blow job, please.", "Something NAUGHTY."])
        self.assertEqual(res["info"]["lines"], {"transcript": 0, "subtitles": 4})
        self.assertEqual(res["info"]["muted"], 2)
        # without the language model the word list and the classifier still work
        res = crude.detect(None, use_model=False, **kw)
        self.assertEqual([s["label"] for s in res["segments"]], ["Blow job, please."])

    def test_model_failure_is_not_fatal(self):
        class Broken:
            device = "cpu"

            def ask(self, *a, **k):
                raise RuntimeError("no memory")
        log = io.StringIO()
        res = crude.detect(None, cues=[{"start": 1, "end": 2, "text": "Blow job."}], scorer=FakeScorer(), judge=Broken(),
                           terms=crude.Terms(ROOT / "config" / "crude-terms.txt"),
                           wordlist=str(ROOT / "config" / "profanity.txt"), log=log)
        self.assertEqual(res["info"]["muted"], 1)
        self.assertIn("unavailable", res["info"]["model"])
        self.assertIn("WARNING", log.getvalue())


class TestSubtitles(unittest.TestCase):
    """The clean subtitles blank the crude line itself, however far the file's clock is from the audio."""

    def seg(self, line, cue, a, b, action="mute"):
        return {"start": a, "end": b, "action": action, "category": "crude sentence", "label": line,
                "crude": {"line": line, "cue_span": cue}}

    def test_drifted_clock(self):
        from cleanfilter.subclean import clean_cues
        cues = [{"start": 100.0, "end": 102.0, "text": "- Something\n<i>naughty.</i>"},
                {"start": 105.0, "end": 107.0, "text": "A clean line."}]
        seg = self.seg("Something naughty.", [100.0, 102.0], 105.1, 107.0)
        out, stats = clean_cues(cues, [seg], None)
        self.assertEqual([c["text"] for c in out], ["[...]", "A clean line."])
        self.assertEqual(stats["sentences_replaced"], 1)
        out, _ = clean_cues(cues, [dict(seg, action="keep")], None)
        self.assertEqual(out[0]["text"], cues[0]["text"])
        # another track with other wording: by time
        out, _ = clean_cues([{"start": 105.0, "end": 107.0, "text": "Something rude."}], [seg], None)
        self.assertEqual(out[0]["text"], "[...]")

    def test_repeated_line(self):
        from cleanfilter.subclean import clean_cues
        cues = [{"start": t, "end": t + 1.0, "text": "Balls in holes."} for t in (10.0, 14.0)]
        out, _ = clean_cues(cues, [self.seg("Balls in holes.", [14.0, 15.0], 15.2, 16.0)], None)
        self.assertEqual([c["text"] for c in out], ["Balls in holes.", "[...]"])


class TestClock(unittest.TestCase):
    def test_offsets_from_saved(self):
        from cleanfilter.profanity import offsets_from
        f = offsets_from({"0": 0.0, "2": 4.0})     # as saved in JSON: keys are strings
        self.assertEqual((f(0), f(150), f(750), f(9000)), (0.0, 0.0, 4.0, 4.0))
        self.assertAlmostEqual(f(450), 2.0)
        self.assertEqual(offsets_from({})(100), 0.0)


class TestLocateLines(unittest.TestCase):
    """closepass.locate_lines with a faked aligner."""

    def run_locate(self, results, cues=((10.0, 12.0, "one two"),), shift=0.0):
        from cleanfilter import closepass
        from cleanfilter.align import AlignedWord

        class Audio:
            has_centre, duration = True, 100.0

            def window(self, a, b, ch="mix"):
                return np.zeros(int(max(0, b - a) * 16000), np.float32)
        calls = []

        def ctc(audio, a, b, words, ch, log):
            calls.append((round(a, 2), round(b, 2), ch))
            return [AlignedWord(k, w, s, e, sc) for k, (w, (s, e, sc)) in enumerate(zip(words, results[ch]))]
        with mock.patch.object(closepass, "_ctc", ctc), \
                mock.patch.object(closepass, "_refine", lambda au, a, b, lo, hi: (a, b)):
            return closepass.locate_lines([0], list(cues), Audio(), (lambda t: shift), io.StringIO())[0], calls

    def test_aligned(self):
        good = [(15.0, 15.4, 0.9), (15.5, 16.5, 0.8)]
        sp, calls = self.run_locate({"fc": good, "mix": good}, shift=5.0)
        self.assertEqual((sp.timing, sp.start, sp.end), ("aligned", 14.8, 16.7))
        self.assertEqual(len(calls), 2)      # confident: no second, wider window

    def test_channels_disagree(self):
        sp, _ = self.run_locate({"fc": [(10.0, 10.4, 0.9), (10.5, 11.0, 0.8)], "mix": [(11.0, 11.4, 0.6), (12.0, 13.0, 0.6)]})
        self.assertEqual((sp.timing, sp.start, sp.end), ("wide", 9.8, 13.2))

    def test_unsure_mutes_the_line(self):
        bad = [(9.0, 9.1, 0.1), (11.0, 11.5, 0.1)]
        sp, calls = self.run_locate({"fc": bad, "mix": bad})
        self.assertEqual((sp.timing, sp.start, sp.end), ("line", 9.0, 12.5))
        self.assertEqual(len(calls), 4)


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
        q._crude_progress(job, "[crude] judging lines (sort): 40% (800/2000)")
        self.assertEqual(job.stage, "crude sentences (judging lines 40%)")
        q._crude_progress(job, "[crude] x.mkv: 3 crude-sentence segments (2 muted, rest review-only)")
        self.assertEqual(job.stage, "crude sentences done")

    def test_cli_flags(self):
        from cleanfilter.cli import build_parser
        a = build_parser().parse_args(["analyze", "x.mkv"])
        self.assertTrue(a.crude)  # on by default
        self.assertIsNone(a.crude_model)
        self.assertFalse(build_parser().parse_args(["analyze", "x.mkv", "--no-crude"]).crude)
        a = build_parser().parse_args(["render", "x.mkv", "--subtitle-style", "playful"])
        self.assertEqual((a.subtitle_style, a.tiers), ("playful", "default"))
        a = build_parser().parse_args(["detect-crude", "x.srt"])
        self.assertEqual((a.mute_threshold, a.review_threshold), (None, None))


@unittest.skipUnless(crude.model_dir().joinpath("model_quantized.onnx").is_file(), "crude model not downloaded")
class TestRealModel(unittest.TestCase):
    def test_scores(self):
        s = crude.Scorer(crude.model_dir())
        sc = s.score(["I'd love a blow job.", "Pass me the salt, please."])
        self.assertGreater(sc[0], 0.5)
        self.assertLess(sc[1], 0.1)


if __name__ == "__main__":
    unittest.main()
