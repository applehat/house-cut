"""verify.close_listen: words a whole-film transcription misses, told apart from Whisper's guesses."""
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import closepass, profanity as P, verify  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

WL = WordList.load()
R = verify.RATE


def seg(i, a, b, **kw):
    return {"id": f"s{i:04d}", "start": a, "end": b, "action": "mute", "category": "profanity", "label": "shit", **kw}


class CloseListenTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros(60 * R, np.int16)
        self.x[int(10.2 * R):int(10.4 * R)] = 9000     # still sounding inside the mute 10-10.5
        self.x[int(20.5 * R):int(20.6 * R)] = 9000     # a tail after the mute 20-20.5
        self.doc = {"segments": [seg(1, 10.0, 10.5), seg(2, 20.0, 20.5), seg(3, 30.0, 30.5), seg(4, 40.0, 40.5)]}

    def fake(self, audio, windows, **kw):
        """Hears the word where there is sound, and always imagines it around 30 s."""
        self.asked.append(len(windows))
        out = []
        for a, b, _ch in windows:
            hit = audio.window(a, b).any() or a < 30.2 < b
            out.append([P.Word(a + 0.5, a + 0.8, "shit", "shit")] if hit else [])
        return out

    def run_it(self, device="cuda", **kw):
        self.asked = []
        with mock.patch.object(closepass, "whisper_windows", self.fake), \
                mock.patch.object(P, "choose_backend", return_value={"backend": "whispercpp", "device": device}):
            return verify.close_listen(self.x, self.doc, WL, log=io.StringIO(), **kw)

    def test_causes_and_guesses(self):
        items = self.run_it()
        self.assertEqual([(i["segment_id"], i["cause"]) for i in items], [("s0001", "channels"), ("s0002", "edge")])
        self.assertEqual(self.asked, [8, 6, 4])      # the controls only listen to what was heard

    def test_a_silent_mute_cannot_leak(self):
        """Heard once and not in the control, but nothing sounds inside the mute: a guess that came and went."""
        self.x[:] = 0
        calls = []

        def fickle(audio, windows, **kw):
            calls.append(1)
            return [[P.Word(a + 0.5, a + 0.8, "shit", "shit")] if len(calls) == 1 else [] for a, _b, _c in windows]
        self.fake = fickle
        self.assertEqual(self.run_it(), [])

    def test_only_and_no_card(self):
        self.assertEqual([i["segment_id"] for i in self.run_it(only={"s0002"})], ["s0002"])
        self.assertEqual(self.run_it(device="cpu"), [])
        self.assertEqual(self.asked, [])

    def test_a_kept_word_next_to_a_mute_is_not_a_leak(self):
        self.doc["segments"].append(dict(seg(5, 11.0, 11.3), action="keep"))
        self.assertEqual([i["segment_id"] for i in self.run_it()], ["s0002"])

    def test_fixes(self):
        ch = verify.apply_fix(self.doc, self.run_it(), True, 1)
        self.assertEqual([c["change"] for c in ch], ["every channel", "widened"])
        s1, s2 = self.doc["segments"][:2]
        self.assertEqual((s1["start"], s1["end"], s1["mute_all"]), (10.0, 10.5, True))
        self.assertEqual((s2["start"], s2["end"]), (19.75, 20.75))


if __name__ == "__main__":
    unittest.main()
