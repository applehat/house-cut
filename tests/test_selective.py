"""Selective crude mutes, subtitles on the film's clock, and text for what is muted."""
import io
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import closepass, crude, profanity as P, subclock, subtitles  # noqa: E402
from cleanfilter.align import AlignedWord  # noqa: E402
from cleanfilter.subclean import SubstitutionMap, clean_cues  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

WL = WordList.load()
VOCAB = [a + b + c for a in ("ba", "ko", "mi", "tu", "re") for b in ("la", "no", "si", "du", "ge") for c in ("rt", "mp", "nk", "st")]


def film(offset, n=400, step=6.0, seed=1):
    """(cues in the file's clock, transcript in the film's): cue k is spoken at t, the file says t - offset(t)."""
    rnd = random.Random(seed)
    cues, heard = [], []
    for k in range(n):
        t = 10.0 + step * k
        ws = [rnd.choice(VOCAB) for _ in range(5)]
        a = t - offset(t)
        cues.append({"start": a, "end": a + 2.0, "text": " ".join(ws)})
        heard += [{"start": t + 0.3 * j + rnd.uniform(-0.1, 0.1), "end": t + 0.3 * j + 0.25, "text": w}
                  for j, w in enumerate(ws)]
    return cues, heard


class ClockTests(unittest.TestCase):
    def error(self, cues, heard):
        out, info = subclock.shift_cues(cues, heard)
        return max(abs(c["start"] - (10.0 + 6.0 * k)) for k, c in enumerate(out)), info

    def test_frame_rate_drift_past_the_old_limit(self):
        err, info = self.error(*film(lambda t: 0.5 + 0.004 * t))      # 10 s off at the end
        self.assertLess(err, 0.2)
        self.assertEqual((info["shape"], info["moved"]), ("steady", True))
        self.assertGreater(info["end_s"], 9.0)

    def test_another_cut_with_a_jump(self):
        cues, heard = film(lambda t: 0.0 if t < 1200 else 7.0)
        out, info = subclock.shift_cues(cues, heard)
        self.assertEqual(info["shape"], "by part")
        far = [c["start"] - (10.0 + 6.0 * k) for k, c in enumerate(out) if abs(10.0 + 6.0 * k - 1200) > 150]
        self.assertLess(max(map(abs, far)), 0.4)

    def test_right_file_is_left_alone(self):
        cues, heard = film(lambda t: 0.0)
        out, info = subclock.shift_cues(cues, heard)
        self.assertIs(out, cues)
        self.assertFalse(info["moved"])

    def test_too_little_to_go_on(self):
        cues, _ = film(lambda t: 3.0)
        _, other = film(lambda t: 3.0, seed=2)
        self.assertEqual(subclock.shift_cues(cues, other[:200]), (cues, None))
        self.assertEqual(subclock.shift_cues(cues, None), (cues, None))

    def test_analysis_uses_it(self):
        cues, heard = film(lambda t: 0.5 + 0.004 * t)
        words = [P.Word(h["start"], h["end"], h["text"], h["text"]) for h in heard]
        off = P.estimate_sub_offsets([(c["start"], c["end"], c["text"]) for c in cues], words)
        self.assertAlmostEqual(off(2000.0), 0.5 + 0.004 * 2008, delta=0.4)


class TrackTests(unittest.TestCase):
    def test_muted_line_track_has_the_right_line_at_the_right_time(self):
        cues, heard = film(lambda t: 8.0)
        t = 10.0 + 6.0 * 200                     # line 200 is spoken here and muted whole
        seg = {"id": "s1", "start": t - 0.1, "end": t + 2.0, "action": "mute", "category": "crude sentence",
               "crude": {"line": cues[200]["text"], "cue_span": [cues[200]["start"], cues[200]["end"]],
                         "words": " ".join(cues[200]["text"].split()[3:]), "clean": "a kinder line"}}
        src = {"origin": "sidecar:x.srt", "language": "eng", "title": None, "forced": False, "cues": cues}
        out, _ = subtitles.process_sources(Path("x.mkv"), [], WL, True, [seg], "clean", SubstitutionMap(),
                                           sources=([src], []), transcript=heard)
        forced = [x for x in out if x.get("generated")][0]["cues"]
        self.assertEqual([c["text"] for c in forced], [" ".join(cues[200]["text"].split()[:3] + ["[...]"])])
        self.assertAlmostEqual(forced[0]["start"], t, delta=0.2)
        self.assertTrue(out[0]["stats"]["clock"]["moved"])
        self.assertEqual(out[0]["cues"][199]["text"], cues[199]["text"])    # the neighbours keep their words


class PhraseTests(unittest.TestCase):
    def test_span(self):
        f = crude.phrase_span
        line = "but I don't have a lot of vaginal sex.".split()
        self.assertEqual(f(line, "vaginal sex"), (7, 9))
        self.assertIsNone(f(line, "not there"))
        self.assertIsNone(f(line, " ".join(line)))
        self.assertIsNone(f("no no no more".split(), "no"))            # which one?
        self.assertEqual(f("pre-owned vehicles, motherfu...".split(), "motherfu"), (2, 3))

    def locate(self, results, at):
        class Audio:
            has_centre, duration = True, 100.0

            def window(self, a, b, ch="mix"):
                return np.zeros(int(max(0, b - a) * 16000), np.float32)
        words = "one two three four".split()

        def ctc(audio, a, b, ws, ch, log):
            return [AlignedWord(k, w, s, e, sc) for k, (w, (s, e, sc)) in enumerate(zip(words, results[ch]))]
        with mock.patch.object(closepass, "_ctc", ctc), \
                mock.patch.object(closepass, "_refine", lambda au, a, b, lo, hi: (a, b)):
            return closepass.locate_lines([0], [(10.0, 13.0, " ".join(words))], Audio(), None, io.StringIO(), {0: at})[0]

    GOOD = [(10.0, 10.5, 0.9), (10.6, 11.0, 0.9), (11.1, 11.6, 0.9), (12.0, 13.0, 0.9)]

    def test_certain_phrase_stops_at_its_neighbours(self):
        sp = self.locate({"fc": self.GOOD, "mix": self.GOOD}, (2, 3))
        self.assertEqual(sp.phrase, (11.0, 11.8))
        self.assertEqual((sp.start, sp.end), (9.8, 13.2))

    def test_unsure_or_disputed_phrase_is_not_used(self):
        weak = [self.GOOD[0], (10.6, 11.0, 0.4), (11.1, 11.6, 0.3), self.GOOD[3]]    # nor is a neighbour certain
        self.assertIsNone(self.locate({"fc": weak, "mix": weak}, (2, 3)).phrase)
        late = self.GOOD[:2] + [(11.8, 12.4, 0.9)] + self.GOOD[3:]
        self.assertIsNone(self.locate({"fc": self.GOOD, "mix": late}, (2, 3)).phrase)

    def test_unsure_phrase_between_certain_neighbours(self):
        weak = self.GOOD[:2] + [(11.1, 11.6, 0.1)] + self.GOOD[3:]
        self.assertEqual(self.locate({"fc": weak, "mix": weak}, (2, 3)).phrase, (10.95, 12.05))
        last = self.GOOD[:3] + [(12.0, 13.0, 0.1)]
        self.assertEqual(self.locate({"fc": last, "mix": last}, (3, 4)).phrase, (11.55, 13.25))

    def test_segment_edges(self):
        line = [{"start": 10.0, "end": 13.0, "text": "one two three four", "source": "subtitles"}]
        note = [{"words": "three"}]
        S = closepass.LineSpan
        s = crude.build_segments(line, [0.9], {0: S(9.8, 13.2, "aligned", 0.9, 4, (11.0, 11.8))}, note)[0]
        self.assertEqual((s["start"], s["end"], s["crude"]["muted"]), (11.0, 11.8, "words"))
        self.assertEqual(s["crude"]["line_span"], [9.8, 13.2])
        s = crude.build_segments(line, [0.9], {0: S(9.8, 13.2, "aligned", 0.9, 4, (9.9, 13.0))}, note)[0]
        self.assertEqual((s["start"], s["end"], s["crude"]["muted"]), (9.8, 13.2, "line"))   # saves nothing


class LineTextTests(unittest.TestCase):
    def text(self, style, **kw):
        c = {"line": "Put your greasy tits away.", "cue_span": [1.0, 3.0], "words": "greasy tits", "muted": "words",
             "clean": "Put your greasy chest away.", **kw}     # `clean`: only in reviews from earlier versions
        seg = {"start": 1.5, "end": 2.2, "action": "mute", "category": "crude sentence", "crude": c}
        cues, _ = clean_cues([{"start": 1.0, "end": 3.0, "text": c["line"]}], [seg], WL, style, SubstitutionMap())
        return cues[0]["text"]

    def test_only_the_crude_words_go(self):
        for style in ("stars", "clean", "playful"):
            for muted in ("words", "line"):     # also when the sound had to go for the whole line
                self.assertEqual(self.text(style, muted=muted), "Put your [...] away.")
        self.assertEqual(self.text("clean", words=None), "[...]")
        self.assertEqual(self.text("clean", words="Put your greasy tits away."), "[...]")

    def test_the_rest_still_goes_through_the_word_list(self):
        t = self.text("stars", line="Put your shit and greasy tits away.")
        self.assertEqual(t, "Put your ***** and [...] away.")


class RelaxTests(unittest.TestCase):
    def crude(self, i, score, **kw):
        return {"id": f"s{i:04d}", "start": 10.0 * i, "end": 10.0 * i + 2, "action": "mute", "category": "crude sentence",
                "label": "x", "crude": {"score": score, "judge": "some-model", "line": "x"}, **kw}

    def test_mild_lines_and_runs(self):
        part = {"label": "shit", "tier": "strong", "timing": "pinned"}
        run = {"id": "s0009", "start": 90.0, "end": 98.0, "action": "mute", "category": "profanity", "run": True, "label": "x",
               "mute_all": True, "parts": [dict(part, start=91.0, end=92.0), dict(part, start=95.0, end=96.0)]}
        unsure = {**run, "id": "s0010", "start": 190.0, "end": 198.0, "parts": [dict(part, start=190.0, end=198.0, timing="line")]}
        doc = {"segments": [self.crude(1, 0.55), self.crude(2, 0.9), self.crude(3, 0.55, reviewed=True), run, unsure]}
        self.assertEqual(crude.relax(doc), {"left_audible": 1, "runs_split": 1})
        self.assertEqual([s["action"] for s in doc["segments"]][:3], ["keep", "mute", "mute"])
        words = [s for s in doc["segments"] if s.get("split_from") == "s0009"]
        self.assertEqual([(s["start"], s["end"], s["mute_all"]) for s in words], [(91.0, 92.0, True), (95.0, 96.0, True)])
        self.assertIn(unsure, doc["segments"])


if __name__ == "__main__":
    unittest.main()
