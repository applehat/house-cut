import copy
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import profanity as P, verify  # noqa: E402
from cleanfilter.wordlist import WordList, normalize  # noqa: E402


def W(start, end, raw):
    return P.Word(start, end, normalize(raw), raw)


def seg(i, a, b, action="mute", **kw):
    d = {"id": f"s{i:04d}", "start": a, "end": b, "action": action, "suggested_action": action,
         "category": "profanity", "confidence": 0.9, "reason": "x", "label": "shit"}
    d.update(kw)
    return d


def doc(*segs):
    return {"schema": "cleanfilter-review", "version": 1, "status": "pending_review",
            "video": {"duration": 100.0}, "segments": list(segs)}


WL = WordList.load()


class ClassifyTests(unittest.TestCase):
    def test_leak_miss_and_side(self):
        d = doc(seg(1, 10.0, 10.5), seg(2, 40.0, 40.5))
        words = [W(9.8, 10.3, "shit"),        # starts before the mute: leak, side "start"
                 W(40.3, 40.9, "shit"),       # runs past the end: leak, side "end"
                 W(70.0, 70.4, "bitch")]      # nowhere near a segment: miss
        items = verify.classify(words, d, WL)
        self.assertEqual([(i["kind"], i["segment_id"], i.get("side")) for i in items],
                         [("leak", "s0001", "start"), ("leak", "s0002", "end"), ("miss", None, None)])

    def test_kept_words_are_not_reported(self):
        d = doc(seg(1, 10.0, 10.5, action="keep"))
        self.assertEqual(verify.classify([W(10.1, 10.4, "shit")], d, WL), [])
        # a keep elsewhere does not hide a word
        self.assertEqual(len(verify.classify([W(50.0, 50.4, "shit")], d, WL)), 1)

    def test_cut_ranges_count_as_segments(self):
        d = doc(seg(1, 10.0, 20.0, action="cut", category="nudity"))
        items = verify.classify([W(20.2, 20.6, "shit")], d, WL)
        self.assertEqual(items[0]["segment_id"], "s0001")


class FixTests(unittest.TestCase):
    def test_widen_add_and_mark(self):
        d = doc(seg(1, 10.0, 10.5))
        items = [{"start": 9.8, "end": 10.3, "word": "shit", "matched": "shit", "tier": "strong",
                  "kind": "leak", "segment_id": "s0001"},
                 {"start": 70.0, "end": 70.4, "word": "bitch", "matched": "bitch", "tier": "strong",
                  "kind": "miss", "segment_id": None}]
        ch = verify.apply_fix(d, items, centre_mode=True, round_no=1)
        self.assertEqual([c["change"] for c in ch], ["widened", "added"])
        s1, s2 = d["segments"]
        self.assertLessEqual(s1["start"], 9.72)
        self.assertTrue(s1["mute_all"])
        self.assertEqual(s2["source"], "verify")
        self.assertEqual(s2["id"], "s0002")
        self.assertFalse(s2["reviewed"])

    def test_a_word_at_the_edge_of_a_long_mute_ends(self):
        # Deadpool (2016), 50:14: a 3.6 s mute got the same new mute on top of it in every round
        d = doc(seg(1, 10.0, 13.6))
        it = {"start": 10.0, "end": 13.6, "word": "oh my god", "matched": "oh my god", "tier": "blasphemy",
              "kind": "leak", "cause": "edge", "segment_id": "s0001"}
        rounds = 0
        while verify.apply_fix(d, [it], True, 1):
            rounds += 1
        self.assertEqual((rounds, len(d["segments"])), (4, 1))
        self.assertEqual((d["segments"][0]["start"], d["segments"][0]["end"]), (9.0, 14.6))

    def test_a_new_analysis_keeps_what_the_checks_heard(self):
        film = {"size": 5, "mtime": 7}
        old, new = doc(seg(1, 10.0, 11.2, widened=1, mute_all=True), seg(2, 20.0, 21.0, source="verify", label="bitch"),
                       seg(3, 30.0, 30.5, source="verify", label="hell"), seg(4, 40.0, 40.5, source="verify", label="zounds"),
                       seg(5, 50.0, 50.5, "keep", source="verify", label="damn")), \
            doc(seg(1, 10.1, 10.9), seg(2, 29.9, 30.6, label="hell"))
        old["video"], new["video"] = dict(film), dict(film)
        self.assertEqual(verify.carry_over(old, new, WL), 3)
        self.assertEqual([(s["start"], s["end"], s["action"]) for s in new["segments"]],
                         [(10.0, 11.2, "mute"), (20.0, 21.0, "mute"), (29.9, 30.6, "mute"), (50.0, 50.5, "keep")])
        self.assertTrue(new["segments"][0]["mute_all"])
        self.assertEqual(len({s["id"] for s in new["segments"]}), 4)
        self.assertEqual(verify.carry_over(old, new, WL), 1)      # only the reviewer's keep has nothing to be covered by
        new["video"]["size"] = 6
        self.assertEqual(verify.carry_over(old, new, WL), 0)      # another file

    def test_what_is_silent_already_gets_no_second_mute(self):
        d = doc(seg(1, 10.0, 15.0, mute_all=True))
        it = {"start": 11.0, "end": 14.0, "word": "x", "matched": "x", "tier": "strong", "kind": "miss", "segment_id": None}
        self.assertEqual(verify.apply_fix(d, [it], True, 1), [])

    def test_a_later_pass_starts_elsewhere(self):
        self.assertIsNone(verify._turned(6000.0, 1))
        for n in (2, 3, 4):
            w = verify._turned(6000.0, n)
            self.assertEqual((w[0][1], w[1][0]), (6000.0, 0.0))
            self.assertAlmostEqual(w[1][1] - w[0][0], 2 * verify.WINDOW_PAD)     # nothing is left out in between

    def test_overlong_widening_adds_a_segment_instead(self):
        d = doc(seg(1, 10.0, 13.5))
        items = [{"start": 14.4, "end": 14.9, "word": "shit", "matched": "shit", "tier": "strong",
                  "kind": "leak", "segment_id": "s0001"}]
        ch = verify.apply_fix(d, items, False, 1)
        self.assertEqual(ch[0]["change"], "added")
        self.assertEqual(d["segments"][0]["end"], 13.5)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class RunTests(unittest.TestCase):
    """verify.run with a scripted transcriber: round 1 hears two words, after the fix none."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = Path(self.td.name)
        self.video = d / "v.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=5:d=4",
                        "-f", "lavfi", "-i", "sine=frequency=500:duration=4", "-c:v", "libx264", "-c:a", "aac",
                        str(self.video)], check=True)
        self.review = d / "v.cleanfilter.json"
        self.review.write_text(json.dumps(doc(seg(1, 1.0, 1.3))))
        self.calls = 0

    def tearDown(self):
        self.td.cleanup()

    def fake(self, wav, model, language, device, backend, log):
        self.calls += 1
        words = [W(0.8, 1.2, "shit"), W(3.0, 3.3, "bitch")] if self.calls == 1 else []
        return words, {"backend": "x", "model": "m", "device": "cpu", "transcribe_s": 0.1}

    def test_report_only(self):
        with mock.patch.object(verify, "_transcribe", self.fake):
            r = verify.run(self.video, self.review, log=io.StringIO())
        self.assertEqual((r["initial_count"], r["remaining"]), (2, 2))
        self.assertEqual([i["kind"] for i in r["items"]], ["leak", "miss"])
        self.assertEqual(json.loads(self.review.read_text())["segments"][0]["end"], 1.3)  # untouched
        self.assertTrue(verify.verify_path_for(self.review).exists())

    def test_fix_repeats_until_clean_and_marks_new_segments(self):
        with mock.patch.object(verify, "_transcribe", self.fake):
            r = verify.run(self.video, self.review, fix=True, log=io.StringIO())
        self.assertEqual((r["initial_count"], r["remaining"], len(r["rounds"])), (2, 0, 3))
        self.assertEqual([x["scope"] for x in r["rounds"]], ["whole film", "around the last fix", "whole film"])
        self.assertEqual((r["passes"], r["settled"]), (2, True))
        self.assertEqual(r["unverified_changes"], 0)
        saved = json.loads(self.review.read_text())["segments"]
        self.assertEqual(len(saved), 2)
        self.assertEqual([s.get("source") for s in saved], [None, "verify"])


if __name__ == "__main__":
    unittest.main()
