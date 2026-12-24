"""Output into a separate clean library: Plex naming, mirrored folders, per-render override."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cleanfilter import render
from cleanfilter.jobs import JobQueue
from cleanfilter.web import WebSettings, create_app
from test_web import _make_clip

LIBS = [Path("/data/Movies"), Path("/data/TV Series")]
CLEAN = Path("/clean")


def rel(v: str) -> str:
    return render.clean_library_path(Path(v), LIBS, CLEAN).relative_to(CLEAN).as_posix()


class TestNaming(unittest.TestCase):
    def test_movie_in_its_title_folder(self) -> None:
        self.assertEqual(rel("/data/Movies/Deadpool & Wolverine (2024)/Deadpool & Wolverine (2024) Remux-2160p.m2ts"),
                         "Deadpool & Wolverine (2024)/Deadpool & Wolverine (2024).mkv")
        self.assertEqual(rel("/data/Movies/Deadpool (2016)/Deadpool.2016.1080p.BluRay.x264.mkv"),
                         "Deadpool (2016)/Deadpool (2016).mkv")

    def test_movie_loose_in_the_library_and_with_edition_tag(self) -> None:
        self.assertEqual(rel("/data/Movies/Heat (1995) {edition-Clean}.mkv"), "Heat (1995)/Heat (1995).mkv")
        self.assertEqual(rel("/data/Movies/Heat (1995) [Bluray-1080p][x265].mkv"), "Heat (1995)/Heat (1995).mkv")

    def test_episode_keeps_show_and_season_folders(self) -> None:
        self.assertEqual(rel("/data/TV Series/Show (2019)/Season 01/Show (2019) - S01E02 - The Title [WEBDL-1080p][x265].mkv"),
                         "Show (2019)/Season 01/Show (2019) - S01E02 - The Title.mkv")
        self.assertEqual(rel("/data/TV Series/Show/Season 2/Show.S02E10.720p.HDTV.x264.mkv"),
                         "Show/Season 2/Show.S02E10.mkv")

    def test_result_is_always_inside_the_clean_root(self) -> None:
        for v in ("/data/Movies/../../etc/x (2000).mkv", "/elsewhere/Foo (2001)/Foo (2001).mkv"):
            out = render.clean_library_path(Path(v), LIBS, CLEAN)
            self.assertIn(CLEAN, out.parents)


class TestWebOutputMode(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_cleanlib_test_"))
        self.lib = self.tmp / "Movies"
        folder = self.lib / "Alpha (2026)"
        folder.mkdir(parents=True)
        self.film = folder / "Alpha (2026) Bluray-1080p.mp4"
        _make_clip(self.film)
        self.clean = self.tmp / "Cleaned Movies"
        self.make(clean_library=self.clean)

    def make(self, **kw) -> None:
        self.app = create_app(WebSettings(libraries=[self.lib], review_dir=self.tmp / "_r", preview_dir=self.tmp / "_p",
                                          output_mode=kw.pop("output_mode", "same-folder"), **kw))
        self.client = TestClient(self.app)
        self.vid = self.client.get("/api/library").json()["items"][0]["id"]
        self.client.put(f"/api/review/{self.vid}", json={"segments": [
            {"id": "a", "start": 1, "end": 2, "action": "mute", "category": "profanity", "label": "x"}]})
        self.client.post(f"/api/review/{self.vid}/approve")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def render_cmd(self, **body):
        with mock.patch.object(JobQueue, "enqueue") as enq:
            enq.return_value = mock.Mock(summary=lambda: {"id": "j"})
            r = self.client.post("/api/jobs/render", json={"video_id": self.vid, **body})
        return r, (enq.call_args.kwargs if enq.called else None)

    def test_system_info_reports_the_clean_library(self) -> None:
        self.assertEqual(self.client.get("/api/info").json()["clean_library"], str(self.clean))

    def test_per_render_override_writes_into_the_clean_library(self) -> None:
        r, kw = self.render_cmd(output_mode="clean-library", keep_other_audio=True)
        self.assertEqual(r.status_code, 200, r.text)
        want = self.clean / "Alpha (2026)" / "Alpha (2026).mkv"
        self.assertEqual(Path(kw["expected_output"]), want)
        cmd = kw["cmd"]
        self.assertEqual(Path(cmd[cmd.index("--output") + 1]), want)
        self.assertNotIn("--out-dir", cmd)
        self.assertIn("--keep-other-audio", cmd)
        self.assertTrue(kw["plex_scan"])           # the scan trigger gets the clean library file
        self.assertTrue(self.film.exists())        # the original is untouched

    def test_the_picture_is_encoded_again_only_when_asked(self) -> None:
        self.assertNotIn("--full-encode", self.render_cmd()[1]["cmd"])
        self.assertIn("--full-encode", self.render_cmd(full_encode=True)[1]["cmd"])
        page = self.client.get("/").text
        self.assertIn('id="rnFull"', page)
        self.assertIn('full_encode: document.getElementById("rnFull").checked', page)

    def test_default_mode_is_unchanged(self) -> None:
        r, kw = self.render_cmd()
        self.assertEqual(Path(kw["expected_output"]).parent, self.film.parent)
        self.assertNotIn("--output", kw["cmd"])

    def test_global_setting_and_missing_folder(self) -> None:
        self.make(clean_library=self.clean, output_mode="clean-library")
        _, kw = self.render_cmd()
        self.assertIn(self.clean, Path(kw["expected_output"]).parents)
        self.make(clean_library=None)
        r, _ = self.render_cmd(output_mode="clean-library")
        self.assertEqual(r.status_code, 400)
        r, _ = self.render_cmd(output_mode="somewhere")
        self.assertEqual(r.status_code, 400)

    def test_clean_edition_in_the_library_is_reported_and_not_listed_as_a_source(self) -> None:
        out = self.clean / "Alpha (2026)" / "Alpha (2026).mkv"
        out.parent.mkdir(parents=True)
        out.write_bytes(b"x")
        item = self.client.get("/api/library").json()["items"][0]
        self.assertTrue(item["has_clean_edition"])
        # a clean library inside a library root must not be offered as source films
        self.make(clean_library=self.lib / "_clean")
        (self.lib / "_clean" / "Beta (2026)").mkdir(parents=True)
        (self.lib / "_clean" / "Beta (2026)" / "Beta (2026).mkv").write_bytes(b"x")
        self.client.post("/api/library/rescan") if False else None
        names = [i["filename"] for i in self.client.get("/api/library?refresh=1").json()["items"]]
        self.assertNotIn("Beta (2026).mkv", names)


if __name__ == "__main__":
    unittest.main()
