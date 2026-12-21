"""Web API: per-film subtitle style in the review JSON, preview endpoint, crude-sentence segments."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cleanfilter.web import WebSettings, create_app
from test_web import _make_clip


class TestSubtitleOptionsApi(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_subs_test_"))
        lib = self.tmp / "Movies"
        lib.mkdir()
        _make_clip(lib / "Alpha (2026).mp4")
        self.app = create_app(WebSettings(libraries=[lib], review_dir=self.tmp / "_reviews",
                                          preview_dir=self.tmp / "_previews", output_mode="same-folder"))
        self.client = TestClient(self.app)
        self.vid = self.client.get("/api/library").json()["items"][0]["id"]
        self.segs = [{"start": 1.0, "end": 2.0, "action": "mute", "category": "profanity", "label": "shit"},
                     {"start": 3.0, "end": 4.0, "action": "mute", "category": "crude sentence",
                      "label": "a crude line", "confirmed": True, "subtitle_text": "[joke]"}]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _put(self, body):
        return self.client.put(f"/api/review/{self.vid}", json=body)

    def test_style_roundtrip(self) -> None:
        r = self._put({"segments": self.segs, "subtitles": {"style": "clean"}})
        self.assertEqual(r.status_code, 200, r.text)
        doc = self.client.get(f"/api/review/{self.vid}").json()["review"]
        self.assertEqual(doc["subtitles"], {"style": "clean"})
        self.assertEqual(doc["segments"][1]["subtitle_text"], "[joke]")  # per-segment override kept
        self.assertEqual(doc["segments"][1]["category"], "crude sentence")
        # omitting "subtitles" leaves the setting alone; null style returns to the global default
        self._put({"segments": self.segs})
        self.assertEqual(self.client.get(f"/api/review/{self.vid}").json()["review"]["subtitles"], {"style": "clean"})
        self._put({"segments": self.segs, "subtitles": {"style": None}})
        self.assertNotIn("subtitles", self.client.get(f"/api/review/{self.vid}").json()["review"])
        self.assertEqual(self._put({"segments": self.segs, "subtitles": {"style": "bogus"}}).status_code, 400)

    def test_style_change_unapproves(self) -> None:
        self._put({"segments": self.segs})
        self.assertEqual(self.client.post(f"/api/review/{self.vid}/approve", json={}).status_code, 200)
        doc = self._put({"segments": self.segs, "subtitles": {"style": "remove"}}).json()["review"]
        self.assertEqual(doc["status"], "pending_review")

    def test_preview(self) -> None:
        g = lambda **p: self.client.get("/api/subtitles/preview", params=p)  # noqa: E731
        self.assertEqual(g(text="fucking", style="clean").json()["text"], "freaking")
        self.assertEqual(g(text="Shit!", style="playful").json()["text"], "Shiitake!")
        self.assertEqual(g(text="shit", style="stars").json()["text"], "*****")
        self.assertEqual(g(text="shit", style="remove").json()["text"], "")
        self.assertEqual(g(text="x", style="bogus").status_code, 400)
        with mock.patch.dict(os.environ, {"CLEANFILTER_SUBTITLE_STYLE": "clean"}):
            self.assertEqual(g(text="damn").json()["text"], "darn")

    def test_info(self) -> None:
        info = self.client.get("/api/info").json()
        self.assertEqual(info["subtitle_styles"], ["stars", "clean", "playful", "remove"])
        self.assertIn(info["subtitle_style_default"], info["subtitle_styles"])


if __name__ == "__main__":
    unittest.main()
