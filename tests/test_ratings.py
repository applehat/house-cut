"""Rating parsing, ordering, NFO reading and Plex matching (Plex is mocked, never contacted)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cleanfilter import ratings as R


def _plex_fetch(requests: list[str] | None = None):
    sections = {"MediaContainer": {"Directory": [
        {"key": "1", "type": "movie", "title": "Movies"},
        {"key": "2", "type": "show", "title": "TV"},
        {"key": "3", "type": "artist", "title": "Music"},
    ]}}
    movies = [
        {"title": "Deadpool", "contentRating": "R",
         "Media": [{"Part": [{"file": "/mnt/user/Media/Movies/Deadpool (2016)/Deadpool (2016).mkv"}]}]},
        {"title": "Paddington", "contentRating": "PG",
         "Media": [{"Part": [{"file": "/mnt/user/Media/Movies/Paddington (2014)/Paddington (2014).mkv"}]}]},
        {"title": "Foreign", "contentRating": "gb/15",
         "Media": [{"Part": [{"file": "/mnt/user/Media/Movies/Foreign (2000)/Foreign (2000).mkv"}]}]},
    ]
    shows = [{"title": "Demo Show", "contentRating": "TV-MA", "Location": [{"path": "/mnt/user/Media/TV/Demo Show"}]}]
    episodes = [
        {"title": "Pilot", "Media": [{"Part": [{"file": "/mnt/user/Media/TV/Demo Show/Season 01/Demo Show - S01E01.mkv"}]}]},
        {"title": "Kid", "contentRating": "TV-Y7",
         "Media": [{"Part": [{"file": "/mnt/user/Media/TV/Demo Show/Season 01/Demo Show - S01E02.mkv"}]}]},
    ]

    def fetch(path: str) -> dict:
        if requests is not None:
            requests.append(path)
        if path == "/library/sections":
            return sections
        # one page only: totalSize == len(items)
        items = {"/library/sections/1/all?type=1": movies, "/library/sections/2/all?type=2": shows,
                 "/library/sections/2/all?type=4": episodes}[path.split("&X-Plex")[0]]
        return {"MediaContainer": {"totalSize": len(items), "size": len(items), "Metadata": items}}
    return fetch


class TestParsing(unittest.TestCase):
    def test_us_labels(self) -> None:
        for raw, want in [("PG-13", "PG-13"), ("pg13", "PG-13"), ("Rated R", "R"), ("R for violence", "R"),
                          ("NC-17", "NC-17"), ("TV-MA", "TV-MA"), ("tv14", "TV-14"), ("TV-Y7-FV", "TV-Y7"),
                          ("TV-14-DLSV", "TV-14"), ("NR", "Unrated"), ("Not Rated", "Unrated"),
                          ("us/PG-13", "PG-13"), ("US:R", "R"), ("United States:TV-PG", "TV-PG"),
                          ("USA: G", "G")]:
            self.assertEqual(R.parse_rating(raw), want, raw)

    def test_other_countries_and_junk_are_unknown(self) -> None:
        for raw in ["gb/15", "de/FSK 12", "Germany:16", "15", "12A", "M", "", None, "banana", "au/MA15+"]:
            self.assertIsNone(R.parse_rating(raw), raw)

    def test_ordering_and_cross_scale(self) -> None:
        movie = [R.level_of(x) for x in R.MOVIE_SCALE]
        tv = [R.level_of(x) for x in R.TV_SCALE]
        self.assertEqual(movie, sorted(movie))
        self.assertEqual(tv, sorted(tv))
        self.assertEqual(len(set(movie)), len(movie))
        self.assertTrue(R.meets_threshold("R", "PG-13"))
        self.assertTrue(R.meets_threshold("PG-13", "PG-13"))
        self.assertFalse(R.meets_threshold("PG", "PG-13"))
        self.assertTrue(R.meets_threshold("TV-MA", "PG-13"))  # a TV-MA movie still counts
        self.assertFalse(R.meets_threshold("TV-PG", "TV-14"))
        self.assertTrue(R.meets_threshold("NC-17", "R"))
        self.assertTrue(R.meets_threshold("Unrated", "NC-17"))
        self.assertIsNone(R.meets_threshold(None, "R"))
        self.assertEqual(R.scale_for("TV-14"), "tv")
        self.assertEqual(R.scale_for("R"), "movie")

    def test_filter(self) -> None:
        r = {"rating": "R"}
        self.assertTrue(R.matches_filter(r, ""))
        self.assertTrue(R.matches_filter(r, "min:PG-13"))
        self.assertFalse(R.matches_filter({"rating": "PG"}, "min:PG-13"))
        self.assertTrue(R.matches_filter({"rating": None}, "unknown"))
        self.assertFalse(R.matches_filter({"rating": None}, "min:PG-13"))
        self.assertTrue(R.matches_filter(r, "R"))
        self.assertFalse(R.matches_filter(r, "PG"))

    def test_kind_guess(self) -> None:
        self.assertEqual(R.guess_kind(Path("Show - S01E02 - Name.mkv")), "episode")
        self.assertEqual(R.guess_kind(Path("Show 1x05.mkv")), "episode")
        self.assertEqual(R.guess_kind(Path("Deadpool (2016).mkv")), "movie")


class TestNfo(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(R.parse_nfo("<movie><mpaa>Rated PG-13</mpaa></movie>"), "PG-13")
        self.assertEqual(R.parse_nfo("<movie><certification>US:R</certification></movie>"), "R")
        self.assertEqual(R.parse_nfo("<movie><mpaa>DE:16, US:R</mpaa></movie>"), "R")
        self.assertIsNone(R.parse_nfo("<movie><mpaa>DE:16</mpaa></movie>"))
        self.assertIsNone(R.parse_nfo("<movie><title>x</title></movie>"))
        self.assertEqual(R.parse_nfo("junk <mpaa>R</mpaa> <broken"), "R")  # not well-formed XML

    def test_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "A (2000)").mkdir()
            v = root / "A (2000)" / "A (2000).mkv"
            v.write_bytes(b"x")
            self.assertIsNone(R.rating_from_nfo(v))
            (root / "A (2000)" / "movie.nfo").write_text("<movie><mpaa>R</mpaa></movie>", encoding="utf-8")
            self.assertEqual(R.rating_from_nfo(v), "R")
            show = root / "Show" / "Season 1"
            show.mkdir(parents=True)
            ep = show / "Show - S01E01.mkv"
            ep.write_bytes(b"x")
            (root / "Show" / "tvshow.nfo").write_text("<tvshow><mpaa>TV-14</mpaa></tvshow>", encoding="utf-8")
            self.assertEqual(R.rating_from_nfo(ep), "TV-14")


class TestPlex(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reqs: list[str] = []
        self.svc = R.RatingService(Path(self.tmp.name) / "cache.json", plex_fetch=_plex_fetch(self.reqs))

    def test_index_and_lookup_with_different_mount(self) -> None:
        self.assertTrue(self.svc.refresh_plex(force=True)["ok"])
        # the app sees the same files under a different root (/data instead of /mnt/user/Media)
        info = self.svc.lookup(Path("/data/Movies/Deadpool (2016)/Deadpool (2016).mkv"))
        self.assertEqual((info.rating, info.source, info.kind), ("R", "plex", "movie"))
        self.assertEqual(self.svc.lookup(Path("D:/Media/Movies/Paddington (2014)/Paddington (2014).mkv")).rating, "PG")
        # other-country rating: unknown, but the raw text is kept for display
        info = self.svc.lookup(Path("/data/Movies/Foreign (2000)/Foreign (2000).mkv"))
        self.assertIsNone(info.rating)
        self.assertEqual(info.raw, "gb/15")
        # nothing known
        self.assertIsNone(self.svc.lookup(Path("/data/Movies/Other/Other.mkv")).rating)

    def test_episode_inherits_show_rating(self) -> None:
        self.svc.refresh_plex(force=True)
        ep1 = self.svc.lookup(Path("/data/TV/Demo Show/Season 01/Demo Show - S01E01.mkv"))
        self.assertEqual((ep1.rating, ep1.kind), ("TV-MA", "episode"))
        ep2 = self.svc.lookup(Path("/data/TV/Demo Show/Season 01/Demo Show - S01E02.mkv"))
        self.assertEqual(ep2.rating, "TV-Y7")

    def test_requests_use_documented_endpoints_and_paging(self) -> None:
        self.svc.refresh_plex(force=True)
        self.assertEqual(self.reqs[0], "/library/sections")
        self.assertIn("/library/sections/1/all?type=1&X-Plex-Container-Start=0&X-Plex-Container-Size=200", self.reqs)
        self.assertFalse(any("/library/sections/3/" in r for r in self.reqs))  # music is not queried

    def test_cache_survives_restart_and_ttl(self) -> None:
        self.svc.refresh_plex(force=True)
        n = len(self.reqs)
        again = R.RatingService(Path(self.tmp.name) / "cache.json", plex_fetch=_plex_fetch(self.reqs))
        self.assertEqual(again.lookup(Path("/x/Deadpool (2016)/Deadpool (2016).mkv")).rating, "R")
        self.assertTrue(again.refresh_plex().get("cached"))  # fresh cache: no new requests
        self.assertEqual(len(self.reqs), n)

    def test_plex_preferred_over_nfo_and_nfo_fallback(self) -> None:
        self.svc.refresh_plex(force=True)
        root = Path(self.tmp.name)
        (root / "Deadpool (2016)").mkdir()
        v = root / "Deadpool (2016)" / "Deadpool (2016).mkv"
        v.write_bytes(b"x")
        v.with_suffix(".nfo").write_text("<movie><mpaa>PG</mpaa></movie>", encoding="utf-8")
        self.assertEqual(self.svc.lookup(v).rating, "R")  # Plex wins
        (root / "New").mkdir()
        n = root / "New" / "New (2024).mkv"
        n.write_bytes(b"x")
        n.with_suffix(".nfo").write_text("<movie><mpaa>PG-13</mpaa></movie>", encoding="utf-8")
        info = self.svc.lookup(n)
        self.assertEqual((info.rating, info.source), ("PG-13", "nfo"))

    def test_plex_failure_is_reported_without_token(self) -> None:
        def boom(path: str) -> dict:
            raise OSError("connection refused for token=SECRET123")
        import os
        os.environ["PLEX_TOKEN"] = "SECRET123"
        self.addCleanup(os.environ.pop, "PLEX_TOKEN", None)
        svc = R.RatingService(None, plex_fetch=boom)
        res = svc.refresh_plex(force=True)
        self.assertFalse(res["ok"])
        self.assertNotIn("SECRET123", res["error"])

    def test_unconfigured(self) -> None:
        import os
        for k in ("PLEX_URL", "PLEX_TOKEN"):
            os.environ.pop(k, None)
        svc = R.RatingService(None)
        self.assertFalse(svc.plex_available())
        self.assertTrue(svc.refresh_plex()["skipped"])


if __name__ == "__main__":
    unittest.main()
