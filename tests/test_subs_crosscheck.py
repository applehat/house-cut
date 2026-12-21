import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import profanity as P  # noqa: E402
from cleanfilter.wordlist import WordList, normalize  # noqa: E402


def W(start, end, raw):
    return P.Word(start, end, normalize(raw), raw)


class PhraseGapTests(unittest.TestCase):
    def test_phrase_split_by_a_long_silence_is_not_a_hit(self):
        wl = WordList.load(tiers=["all"])
        far = [W(10.0, 10.5, "Oh,"), W(15.4, 16.0, "God.")]          # two utterances 5 s apart
        near = [W(10.0, 10.5, "Oh,"), W(10.8, 11.3, "God.")]
        self.assertEqual(P.match_words(far, wl, 0.08, 0.12), [])
        hits = P.match_words(near, wl, 0.08, 0.12)
        self.assertEqual(len(hits), 1)
        self.assertLess(hits[0]["end"] - hits[0]["start"], 2.0)


class CueTimingTests(unittest.TestCase):
    CUES = [(100.0, 105.0, "Son of a bitch!")]

    def test_full_cue_span_without_rate(self):
        ws = P.words_from_cues(self.CUES)
        self.assertAlmostEqual(ws[-1].end, 105.0)

    def test_speech_rate_shortens_a_long_cue_and_keeps_the_cue_span(self):
        ws = P.words_from_cues(self.CUES, speech_rate=13.0)
        self.assertLess(ws[-1].end - 100.0, 2.0)
        self.assertEqual(ws[0].cue, (100.0, 105.0))

    def test_offsets_shift_the_cue(self):
        ws = P.words_from_cues(self.CUES, offsets=lambda t: 2.0)
        self.assertAlmostEqual(ws[0].start, 102.0)
        self.assertEqual(ws[0].cue, (102.0, 107.0))


class ClockOffsetTests(unittest.TestCase):
    def test_drift_is_estimated_and_interpolated(self):
        # subtitles run early by 0.5 s at the start and 3.5 s at 1500 s (a steady drift)
        words, cues = [], []
        def uniq(n):  # a distinct 6-letter word per index, so chance matches are rare
            return "".join(chr(97 + (n // 26 ** i) % 26) for i in range(5, -1, -1))
        for k in range(300):
            t = 5.0 * k
            drift = 0.5 + 3.0 * t / 1500.0
            text = f"{uniq(2 * k)} {uniq(2 * k + 1)}"
            cues.append((t - drift, t - drift + 2.0, text))
            for j, w in enumerate(text.split()):
                words.append(W(t + j + 0.5, t + j + 0.9, w))
        off = P.estimate_sub_offsets(cues, words)
        self.assertAlmostEqual(off(50.0), 0.5 + 3.0 * 50 / 1500, delta=0.6)
        self.assertAlmostEqual(off(1400.0), 0.5 + 3.0 * 1400 / 1500, delta=0.6)

    def test_no_estimate_means_zero(self):
        off = P.estimate_sub_offsets([(1.0, 2.0, "hello there")], [W(50.0, 51.0, "different")])
        self.assertEqual(off(10.0), 0.0)


class HeardNearbyTests(unittest.TestCase):
    def hit(self, start, end, matched="shit", span=None):
        h = {"start": start, "end": end, "matched": matched}
        if span:
            h["cue_span"] = list(span)
        return h

    def test_same_word_anywhere_in_the_cue_counts_as_heard(self):
        sub = self.hit(103.0, 103.5, span=(100.0, 104.0))
        heard = [self.hit(100.2, 100.8)]
        self.assertTrue(P._heard_nearby(sub, heard))

    def test_different_word_far_from_the_estimate_does_not(self):
        sub = self.hit(103.0, 103.5, span=(100.0, 104.0))
        self.assertFalse(P._heard_nearby(sub, [self.hit(100.2, 100.8, matched="fuck*")]))

    def test_far_away_hit_does_not(self):
        sub = self.hit(103.0, 103.5, span=(100.0, 104.0))
        self.assertFalse(P._heard_nearby(sub, [self.hit(130.0, 130.5)]))


if __name__ == "__main__":
    unittest.main()


class PaddingTests(unittest.TestCase):
    def test_end_padding_stops_where_the_next_word_starts(self):
        self.assertAlmostEqual(P.pad_end(10.0, 0.4, None), 10.4)           # end of transcript: full padding
        self.assertAlmostEqual(P.pad_end(10.0, 0.4, 12.0), 10.4)           # next word far away
        self.assertAlmostEqual(P.pad_end(10.0, 0.4, 10.2), 10.25)          # cut off just inside the next word
        self.assertAlmostEqual(P.pad_end(10.0, 0.4, 10.0), 10.12)          # adjacent: keep the old minimum

    def test_overlapping_next_word_does_not_shrink_the_padding(self):
        self.assertAlmostEqual(P.pad_end(10.0, 0.4, 9.9), 10.4)            # timing overlap: no information

    def test_match_words_uses_it(self):
        wl = WordList.load(tiers=["all"])
        ws = [W(9.0, 9.4, "what"), W(10.0, 10.4, "shit"), W(10.6, 11.0, "happened")]
        h = P.match_words(ws, wl, 0.08, 0.4)[0]
        self.assertAlmostEqual(h["end"], 10.65)
        self.assertAlmostEqual(h["start"], 9.92)
