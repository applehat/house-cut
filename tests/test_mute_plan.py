"""What each mute silences is decided once, stored in the review and used everywhere."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cleanfilter import centre, media, muteplan, render
from cleanfilter.segments import read_json, write_json
from test_loud_word import window

SURROUND = {"codec_type": "audio", "channels": 6, "channel_layout": "5.1"}
STEREO = {"codec_type": "audio", "channels": 2, "channel_layout": "stereo"}


def seg(i, start, **kw):
    return {"id": f"s{i}", "start": float(start), "end": float(start) + 1, "action": "mute",
            "category": "profanity", **kw}


class MutePlanTests(unittest.TestCase):
    def ensure(self, doc, win=None, stream=SURROUND, heard=(), **kw):
        kw.setdefault("transcribe", False)
        with mock.patch.object(media, "probe", return_value={"streams": [stream]}), \
                mock.patch.object(media, "pick_audio_stream", return_value=0), \
                mock.patch.object(centre, "read_window", side_effect=lambda v, s, a, d, n: win(a) if callable(win) else win), \
                mock.patch.object(centre, "_heard_in_others",
                                  side_effect=lambda v, s, ms, *a: {id(m) for m in ms if m["start"] in heard}):
            return muteplan.ensure(Path("x.mkv"), doc, log=mock.Mock(), **kw)

    def test_reasons(self):
        doc = {"segments": [seg(1, 10), seg(2, 20), seg(3, 30), seg(4, 40)]}
        levels = {10: window(0.3, 0.2), 20: window(0.03, 0.02), 30: window(0.03, 0.0003), 40: window(0.03, 0.0003)}
        self.ensure(doc, lambda a: levels[round(a)], heard=(40.0,), transcribe=True)
        got = [(s["mute_auto"]["all"], s["mute_auto"]["why"], s["mute_auto"]["music"]) for s in doc["segments"]]
        self.assertEqual(got, [(True, "shouted", True),       # loud music does not hide a shout
                               (False, "spoken", True),       # loud music alone is only a tag
                               (False, "spoken", False), (True, "heard", False)])
        self.assertTrue(all(s["mute_auto"]["listened"] for s in doc["segments"]))
        self.assertEqual(doc["mute_plan"], {"stream": 0, "layout": "5.1", "centre": True})
        self.assertEqual(self.ensure(doc, None, transcribe=True), {})      # nothing left to decide

    def test_loudness_first_then_listening_completes_it(self):
        doc = {"segments": [seg(1, 10)]}
        self.ensure(doc, window(0.03, 0.0003))
        self.assertFalse(doc["segments"][0]["mute_auto"]["listened"])
        self.assertEqual(muteplan.auto_spans(doc["segments"]), [])         # still open: the render listens
        self.ensure(doc, window(0.03, 0.0003), heard=(10.0,), transcribe=True)
        self.assertEqual(doc["segments"][0]["mute_auto"]["why"], "heard")
        self.assertEqual(muteplan.auto_spans(doc["segments"]), [{"start": 10.0, "end": 11.0, "why": "heard"}])

    def test_stereo_has_no_dialogue_channel(self):
        doc = {"segments": [seg(1, 10)]}
        self.assertEqual(self.ensure(doc, None, stream=STEREO), {})
        self.assertFalse(doc["mute_plan"]["centre"])
        self.assertNotIn("mute_auto", doc["segments"][0])

    def test_pictures_are_left_out_and_kept_words_are_decided(self):
        doc = {"segments": [seg(1, 10, action="blur", category="nudity"), seg(2, 20, action="keep")]}
        self.ensure(doc, window(0.3, 0.003))
        self.assertNotIn("mute_auto", doc["segments"][0])
        self.assertTrue(doc["segments"][1]["mute_auto"]["all"])

    def test_the_reviewers_choice_wins_and_a_moved_segment_is_decided_again(self):
        auto = {"all": True, "why": "shouted", "music": False, "listened": True, "at": [10.0, 11.0]}
        segs = [seg(1, 10, mute_auto=auto, mute_all=False), seg(2, 14, mute_auto=auto),
                seg(3, 10, mute_auto={**auto, "all": False})]
        self.assertEqual(muteplan.auto_spans(segs), [{"start": 10.0, "end": 11.0, "centre_only": True}])
        self.assertEqual(render.forced_spans(segs), [{"start": 10.0, "end": 11.0, "centre_only": True}])

    def test_a_decision_for_another_track_is_dropped(self):
        auto = {"all": True, "why": "shouted", "music": False, "listened": True, "at": [10.0, 11.0]}
        doc = {"mute_plan": {"stream": 3}, "segments": [seg(1, 10, mute_auto=auto)]}
        self.ensure(doc, window(0.03, 0.0003))
        self.assertFalse(doc["segments"][0]["mute_auto"]["all"])

    def test_record_keeps_edits_made_meanwhile(self):
        doc = {"segments": [seg(1, 10), seg(2, 20)]}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            edited = copy.deepcopy(doc)
            edited["segments"][0]["action"] = "keep"
            edited["segments"][1].update(start=25.0, end=26.0)
            write_json(p, edited)
            new = self.ensure(doc, window(0.3, 0.003))
            muteplan.record(p, doc, new)
            now = read_json(p)["segments"]
        self.assertEqual(now[0]["action"], "keep")
        self.assertTrue(now[0]["mute_auto"]["all"])
        self.assertNotIn("mute_auto", now[1])          # it was moved: the decision no longer fits

    def test_a_page_loaded_before_the_check_does_not_undo_it(self):
        auto = {"all": True, "why": "heard", "music": False, "listened": True, "at": [10.0, 11.0]}
        old, new = [seg(1, 10, mute_auto=auto)], [seg(1, 10, mute_auto={**auto, "all": False, "listened": False})]
        muteplan.keep_newer(old, new)
        self.assertEqual(new[0]["mute_auto"], auto)
        self.assertEqual(muteplan.without(old), muteplan.without(new))

    def test_overlapping_decided_mutes_are_not_looked_at_again(self):
        spans = [{"start": 1.0, "end": 2.5}, {"start": 2.0, "end": 4.0, "centre_only": True}]
        with mock.patch.object(centre, "read_window") as rw:
            pl = centre.plan(Path("x.mkv"), 0, [{"start": 1.0, "end": 4.0}], lay=media.layout_of(SURROUND),
                             forced=spans, transcribe=False)
        rw.assert_not_called()
        self.assertEqual([(o["start"], o["end"]) for o in pl["others"]], [(1.0, 2.5)])


if __name__ == "__main__":
    unittest.main()
