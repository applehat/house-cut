"""Which Plex library a render refreshes, and the re-analysis of a replaced file. The server is a fake written by
hand: nothing here was recorded from a real Plex server."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

from cleanfilter import plex, plexauth

TOKEN = "SECRET-TOKEN-123456"


class FakeServer:
    """`sections`: [(key, type, [folders])]; `files`: {key: {ratingKey: file}}; `fail`: part of a URL that breaks."""

    def __init__(self, sections, files=None, fail=None):
        self.sections, self.files, self.fail = sections, files or {}, fail
        self.calls: list[tuple[str, str]] = []

    def urlopen(self, req, timeout=0):
        u = urllib.parse.urlparse(req.full_url)
        q = dict(urllib.parse.parse_qsl(u.query))
        self.calls.append((req.get_method(), urllib.parse.unquote(u.path + ("?" + u.query if u.query else ""))))
        assert req.get_header("X-plex-token") == TOKEN and TOKEN not in req.full_url
        if self.fail and self.fail in req.full_url:
            raise urllib.error.URLError(f"broken for {TOKEN}")
        mc: dict = {}
        if u.path == "/library/sections":
            mc = {"Directory": [{"key": k, "type": t, "title": f"Lib {k}", "Location": [{"path": p} for p in ps]}
                                for k, t, ps in self.sections]}
        elif u.path.endswith("/all"):
            rows = list(self.files.get(u.path.split("/")[3], {}).items())
            a, n = int(q["X-Plex-Container-Start"]), int(q["X-Plex-Container-Size"])
            mc = {"totalSize": len(rows), "Metadata": [
                {"ratingKey": k, "Media": [{"Part": [{"file": f}]}]} for k, f in rows[a:a + n]]}
        resp = mock.MagicMock(status=200)
        resp.read.return_value = json.dumps({"MediaContainer": mc}).encode() if mc else b""
        resp.__enter__.return_value = resp
        return resp

    def paths(self, part):
        return [p for _, p in self.calls if part in p]


class ScanTests(unittest.TestCase):
    def scan(self, server, path, rows=(), **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"CLEANFILTER_CONFIG": d}), \
                mock.patch.object(urllib.request, "urlopen", server.urlopen):
            plexauth.save_path_map(Path(d), list(rows))
            res = plex.trigger_scan(path, "http://plex:32400", TOKEN, **kw)
        self.assertNotIn(TOKEN, json.dumps(res))
        return res

    def test_nothing_matches_refreshes_nothing(self):
        s = FakeServer([("1", "movie", ["/data/Movies"]), ("2", "show", ["/data/TV"])])
        res = self.scan(s, "/out/Movies-cleaned/A (2000)/A (2000).mkv")
        self.assertFalse(res["ok"])
        self.assertIn("/out/Movies-cleaned/A (2000)", res["error"])
        self.assertIn("path mapping", res["error"])
        self.assertEqual([p for _, p in s.calls], ["/library/sections"])

    def test_similar_folder_name_is_not_a_match(self):
        s = FakeServer([("1", "movie", ["/data/Movies"])])
        self.assertFalse(self.scan(s, "/data/Movies-cleaned/A/A.mkv")["ok"])

    def test_no_path_refreshes_every_video_library(self):
        s = FakeServer([("1", "movie", ["/m"]), ("2", "show", ["/t"]), ("3", "artist", ["/a"])])
        self.assertTrue(self.scan(s, None)["ok"])
        self.assertEqual(s.paths("refresh"), ["/library/sections/1/refresh", "/library/sections/2/refresh"])

    def test_deepest_folder_wins(self):
        s = FakeServer([("1", "movie", ["/data"]), ("2", "movie", ["/data/clean/"])])
        self.scan(s, "/data/clean/A/A.mkv")
        self.assertEqual(s.paths("refresh"), ["/library/sections/2/refresh?path=/data/clean/A"])

    def test_same_letter_case_wins(self):
        s = FakeServer([("1", "movie", ["/data/movies"]), ("2", "movie", ["/data/Movies"])])
        self.scan(s, "/data/Movies/A/A.mkv")
        self.assertEqual(s.paths("refresh"), ["/library/sections/2/refresh?path=/data/Movies/A"])

    def test_windows_unc_and_letter_case(self):
        for loc, path, want in (
                ("D:\\Media\\Movies", "d:\\media\\movies\\A\\A.mkv", "D:\\Media\\Movies\\A"),
                ("D:\\", "D:/A/A.mkv", "D:\\A"),
                ("\\\\TOWER\\Media\\Movies-cleaned\\", "\\\\tower\\Media\\Movies-cleaned\\A\\A.mkv",
                 "\\\\TOWER\\Media\\Movies-cleaned\\A"),
                ("\\\\tower\\Media", "//tower/Media/A/A.mkv", "\\\\tower\\Media\\A"),
                ("/data/Movies", "/data/movies/A/A.mkv", "/data/Movies/A")):
            with self.subTest(loc=loc, path=path):
                s = FakeServer([("1", "movie", [loc])])
                self.assertTrue(self.scan(s, path)["ok"])
                self.assertEqual(s.paths("refresh"), ["/library/sections/1/refresh?path=" + want])

    def test_path_mapping_between_windows_and_linux(self):
        s = FakeServer([("1", "movie", ["/data/Movies-cleaned"])],
                       {"1": {"77": "/data/Movies-cleaned/A/A.mkv"}})
        res = self.scan(s, "\\\\tower\\Media\\Movies-cleaned\\A\\A.mkv",
                        [{"plex": "/data", "local": "\\\\tower\\Media"}])
        self.assertEqual(res["refreshed"][0]["path"], "/data/Movies-cleaned/A")
        self.assertEqual(res["refreshed"][0]["analyzed"], "77")

    def test_replaced_file_is_analysed_after_the_refresh(self):
        files = {str(k): f"/data/Movies/F{k}/F{k}.mkv" for k in range(1, 451)}     # found on the third page
        s = FakeServer([("1", "movie", ["/data/Movies"])], {"1": files})
        res = self.scan(s, "/data/Movies/F444/F444.mkv")
        self.assertTrue(res["ok"])
        self.assertEqual(s.calls[1][1], "/library/sections/1/refresh?path=/data/Movies/F444")
        self.assertEqual(s.calls[-1], ("PUT", "/library/metadata/444/analyze"))

    def test_episode(self):
        s = FakeServer([("2", "show", ["/tv"])], {"2": {"9": "/tv/S/Season 01/S - S01E01.mkv"}})
        self.assertEqual(self.scan(s, "/tv/S/Season 01/S - S01E01.mkv")["refreshed"][0]["analyzed"], "9")
        self.assertIn("type=4", s.paths("/all")[0])

    def test_new_file_is_not_analysed(self):
        s = FakeServer([("1", "movie", ["/data"])], {"1": {"5": "/data/B/B.mkv"}})
        res = self.scan(s, "/data/A/A.mkv")
        self.assertTrue(res["ok"])
        self.assertNotIn("warning", res["refreshed"][0])
        self.assertEqual(s.paths("analyze"), [])

    def test_failed_analysis_is_a_warning(self):
        for fail in ("/analyze", "/all"):
            s = FakeServer([("1", "movie", ["/data"])], {"1": {"5": "/data/A/A.mkv"}}, fail=fail)
            res = self.scan(s, "/data/A/A.mkv")
            self.assertTrue(res["ok"])
            self.assertIn("old audio and subtitle tracks", res["refreshed"][0]["warning"])

    def test_token_with_a_line_break_is_not_quoted_in_the_error(self):
        res = plex.trigger_scan("/data/A/A.mkv", "http://127.0.0.1:9", "SECRET\nTOKEN-123456", timeout=1)
        self.assertFalse(res["ok"])
        self.assertNotIn("TOKEN-123456", json.dumps(res))


if __name__ == "__main__":
    unittest.main()
