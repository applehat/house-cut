"""The clean subtitles the review player draws: same cleaning as the render, original film time."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from cleanfilter.web import WebSettings, create_app
from test_web import _make_clip

SRT = """1
00:00:01,000 --> 00:00:03,000
What the fuck is that?

2
00:00:04,000 --> 00:00:05,000
A nice day.
"""


class TestCleanSubtitles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_subs_test_"))
        lib = self.tmp / "Movies"
        lib.mkdir()
        self.film = lib / "Alpha (2026).mp4"
        _make_clip(self.film)
        self.client = TestClient(create_app(WebSettings(libraries=[lib], review_dir=self.tmp / "_r",
                                                        preview_dir=self.tmp / "_p", output_mode="same-folder")))
        self.vid = self.client.get("/api/library").json()["items"][0]["id"]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def post(self, **body):
        return self.client.post(f"/api/media/{self.vid}/subtitles/clean", json=body)

    def test_no_subtitles(self) -> None:
        r = self.post()
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["available"])

    def test_cleaned_cues_keep_original_time_and_text(self) -> None:
        (self.film.parent / "Alpha (2026).en.srt").write_text(SRT, encoding="utf-8")
        d = self.post().json()
        self.assertTrue(d["available"])
        c = d["cues"]
        self.assertEqual([(x["start"], x["end"]) for x in c], [(1.0, 3.0), (4.0, 5.0)])
        self.assertIn("*", c[0]["text"])
        self.assertNotIn("fuck", c[0]["text"])
        self.assertEqual(c[0]["orig"], "What the fuck is that?")
        self.assertEqual(c[1]["text"], "A nice day.")

    def test_style_and_bad_style(self) -> None:
        (self.film.parent / "Alpha (2026).en.srt").write_text(SRT, encoding="utf-8")
        self.assertEqual(self.post(style="clean").json()["style"], "clean")
        self.assertEqual(self.post(style="nonsense").status_code, 400)

    def test_unsaved_keep_choice_is_used(self) -> None:
        (self.film.parent / "Alpha (2026).en.srt").write_text(SRT, encoding="utf-8")
        seg = {"id": "a", "start": 1.2, "end": 1.9, "action": "keep", "suggested_action": "mute",
               "category": "profanity", "label": "fuck"}
        kept = self.post(segments=[seg]).json()["cues"][0]["text"]
        muted = self.post(segments=[dict(seg, action="mute")]).json()["cues"][0]["text"]
        self.assertIn("fuck", kept)
        self.assertNotIn("fuck", muted)


if __name__ == "__main__":
    unittest.main()
