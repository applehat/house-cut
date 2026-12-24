"""The analysis writes a review where the web page and the command line look for it, for every combination of
CLEANFILTER_REVIEW_DIR and CLEANFILTER_WORK_DIR, and reviews saved before a setting changed stay visible."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cleanfilter import cli, review
from cleanfilter.segments import read_json, write_json
from cleanfilter.web import WebSettings, create_app

BARE = ["--no-profanity", "--no-nudity", "--no-scenes", "--no-crude"]
COMBOS = [(False, False, "lib"), (False, True, "work"), (True, False, "reviews"), (True, True, "reviews")]


class ReviewFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf_reviewdir_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.video = self.tmp / "lib" / "Film (2000).mkv"
        self.video.parent.mkdir()
        self.video.write_bytes(b"x")        # nothing here decodes it

    def env(self, rev: bool, work: bool):
        e = {k: v for k, v in os.environ.items() if k not in ("CLEANFILTER_REVIEW_DIR", "CLEANFILTER_WORK_DIR")}
        e |= {"CLEANFILTER_CONFIG": str(self.tmp / "cfg"), "CLEANFILTER_AUTO_THREAD": "0"}
        if rev:
            e["CLEANFILTER_REVIEW_DIR"] = str(self.tmp / "reviews")
        if work:
            e["CLEANFILTER_WORK_DIR"] = str(self.tmp / "work")
        return mock.patch.dict(os.environ, e, clear=True)

    def clear(self) -> None:
        for p in self.tmp.rglob("*.json"):
            p.unlink()

    def save(self, folder: str, by: str, age: int = 0) -> Path:
        p = review.review_path_for(self.video, self.tmp / folder)
        p.parent.mkdir(exist_ok=True)
        write_json(p, review.build(self.video, None, None, {"by": by}))
        os.utime(p, (1_700_000_000 - age,) * 2)
        return p

    def client(self) -> tuple[TestClient, str]:
        c = TestClient(create_app(WebSettings(libraries=[self.tmp / "lib"], preview_dir=self.tmp / "prev")))
        return c, c.get("/api/library").json()["items"][0]["id"]

    def cli_path(self) -> Path:
        return cli.saved_review(self.video, mock.Mock(spec=["review_dir"], review_dir=None))

    def test_written_where_it_is_read(self) -> None:
        for rev, work, folder in COMBOS:
            with self.subTest(review_dir=rev, work_dir=work), self.env(rev, work):
                self.clear()
                cli.main(["analyze", str(self.video), *BARE])
                want = review.review_path_for(self.video, self.tmp / folder)
                self.assertEqual([p for p in self.tmp.rglob("*.cleanfilter.json")], [want])
                self.assertEqual(self.cli_path(), want)
                c, vid = self.client()
                self.assertIsNotNone(c.get(f"/api/review/{vid}").json()["review"])
                self.assertEqual(c.get("/api/library").json()["items"][0]["review_status"], "pending_review")
                # an edit lands in the same file, so the render sees it
                self.assertEqual(c.post(f"/api/review/{vid}/approve", json={"by": "t"}).status_code, 200)
                self.assertEqual(read_json(want)["status"], "approved")
                self.assertEqual(len(list(self.tmp.rglob("*.cleanfilter.json"))), 1)

    def test_a_review_in_any_earlier_place_is_found(self) -> None:
        for rev, work, _ in COMBOS:
            for old in ("lib", "work"):
                if old == "work" and not work:
                    continue        # the app cannot know about that folder any more
                with self.subTest(review_dir=rev, work_dir=work, old=old), self.env(rev, work):
                    self.clear()
                    p = self.save(old, "old")
                    self.assertEqual(self.cli_path(), p)
                    c, vid = self.client()
                    self.assertEqual(c.get(f"/api/review/{vid}").json()["review"]["analysis"]["by"], "old")

    def test_which_one_wins(self) -> None:
        with self.env(False, True):
            a, b = self.save("lib", "film", age=10), self.save("work", "work")
            self.assertEqual(self.cli_path(), b)
            self.save("work", "work", age=20)
            self.assertEqual(self.cli_path(), a)
        with self.env(True, True):
            r = self.save("reviews", "reviews", age=99)
            self.assertEqual(self.cli_path(), r)        # also when an older place has a newer file

    def test_a_new_analysis_replaces_what_is_shown_and_keeps_the_old_file(self) -> None:
        for rev, work, folder in COMBOS[1:]:
            with self.subTest(review_dir=rev, work_dir=work), self.env(rev, work):
                self.clear()
                old = self.save("lib", "old")
                before = old.read_bytes()
                cli.main(["analyze", str(self.video), *BARE])
                self.assertEqual(self.cli_path(), review.review_path_for(self.video, self.tmp / folder))
                self.assertEqual(old.read_bytes(), before)

    def test_review_dir_on_the_command_line_means_that_folder(self) -> None:
        with self.env(False, False):
            self.save("lib", "old")
            a = mock.Mock(spec=["review_dir"], review_dir=str(self.tmp / "other"))
            self.assertEqual(cli.saved_review(self.video, a).parent, self.tmp / "other")


if __name__ == "__main__":
    unittest.main()
