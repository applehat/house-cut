"""A shouted word echoes in the other channels, so a mute whose dialogue channel is loud silences every channel."""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cleanfilter import centre, media

LAY = media.layout_of({"channels": 6, "channel_layout": "5.1"})


def window(centre_amp: float, others_amp: float, seconds: float = 1.0) -> np.ndarray:
    n = int(centre.RATE * seconds)
    t = np.arange(n) / centre.RATE
    w = np.zeros((n, 6), np.float32)
    w[:, LAY["centre"]] = centre_amp * np.sin(2 * np.pi * 1000 * t)
    for k in (0, 1, 4, 5):
        w[:, k] = others_amp * np.sin(2 * np.pi * 300 * t)
    return w


class LoudWordTests(unittest.TestCase):
    def plan(self, win, **env):
        with mock.patch.object(centre, "read_window", return_value=win), mock.patch.dict("os.environ", env):
            return centre.plan(Path("x.mkv"), 0, [{"start": 2.0, "end": 3.0}], lay=LAY, transcribe=False)

    def test_a_shout_mutes_every_channel(self):
        pl = self.plan(window(0.3, 0.003))          # centre about -13 dBFS, the rest 40 dB below it
        self.assertEqual(pl["loud"], 1)
        self.assertEqual(len(pl["others"]), 1)
        self.assertIn("loud word", pl["others"][0]["why"])

    def test_a_spoken_word_leaves_the_other_channels(self):
        pl = self.plan(window(0.03, 0.0003))        # centre about -33 dBFS
        self.assertEqual((pl["loud"], len(pl["others"])), (0, 0))

    def test_the_rule_can_be_switched_off(self):
        pl = self.plan(window(0.3, 0.003), CLEANFILTER_LOUD_DB="0")
        self.assertEqual((pl["loud"], len(pl["others"])), (0, 0))

    def test_a_segment_set_to_dialogue_only_is_never_widened(self):
        with mock.patch.object(centre, "read_window", return_value=window(0.3, 0.2)):
            pl = centre.plan(Path("x.mkv"), 0, [{"start": 2.0, "end": 3.0}], lay=LAY, transcribe=False,
                             forced=[{"start": 2.0, "end": 3.0, "centre_only": True}])
        self.assertEqual(pl["others"], [])

    def test_the_reviewers_choice_per_segment(self):
        from cleanfilter import render
        segs = [{"start": 1, "end": 2, "action": "mute"}, {"start": 3, "end": 4, "action": "mute", "mute_all": True},
                {"start": 5, "end": 6, "action": "mute", "mute_all": False},
                {"start": 7, "end": 8, "action": "keep", "mute_all": True}]
        self.assertEqual(render.forced_spans(segs), [{"start": 3.0, "end": 4.0},
                                                     {"start": 5.0, "end": 6.0, "centre_only": True}])
        sp = render.parse_preview_mutes("1-2,3-4-a,5-6-c")
        self.assertEqual([s["mute_all"] for s in sp], [None, True, False])

    def test_peak_finds_a_short_shout_in_a_long_mute(self):
        w = np.concatenate([window(0.001, 0, 3.0), window(0.3, 0, 0.6), window(0.001, 0, 3.0)])
        self.assertGreater(centre.peak_db(w[:, LAY["centre"]]), -21)
        self.assertLess(centre.level_db(w[:, LAY["centre"]]), -21)


if __name__ == "__main__":
    unittest.main()
