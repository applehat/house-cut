"""Auto-analysis: threshold decisions, stable-file check, watcher skip rules, settings endpoints.

Plex is mocked; ratings come from .nfo files or a fake fetch. Nothing is analysed or contacted.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from cleanfilter import autoanalyze as A
from cleanfilter.ratings import RatingInfo, RatingService
from cleanfilter.web import LibraryIndex, WebSettings, create_app


class FakeJobs:
    def __init__(self) -> None:
        self.active: list[dict] = []

    def active_jobs(self, origin=None):
        return [j for j in self.active if origin is None or j["origin"] == origin]

    def active_for_video(self, vid):
        return None


def _nfo(video: Path, rating: str) -> None:
    video.with_suffix(".nfo").write_text(f"<movie><mpaa>{rating}</mpaa></movie>", encoding="utf-8")


class TestDecisions(unittest.TestCase):
    def test_threshold_decisions(self) -> None:
        s = A.merge_settings(A.AutoSettings(), {"movie_threshold": "PG-13", "tv_threshold": "TV-14"})
        mk = lambda r, k="movie": RatingInfo(r, r, "plex", k)  # noqa: E731
        self.assertEqual(A.decide(mk("R"), s), (True, "rated R"))
        self.assertEqual(A.decide(mk("PG-13"), s), (True, "rated PG-13"))
        self.assertEqual(A.decide(mk("PG"), s)[0], False)
        self.assertEqual(A.decide(mk("TV-14", "episode"), s)[0], True)
        self.assertEqual(A.decide(mk("TV-PG", "episode"), s)[0], False)
        self.assertEqual(A.decide(mk("TV-MA", "movie"), s)[0], True)  # TV-rated film vs film threshold

    def test_unknown_policy(self) -> None:
        unk = RatingInfo(None, None, None, "movie")
        s = A.AutoSettings()
        self.assertEqual(A.decide(unk, s), (False, "rating unknown"))  # default: do not analyse
        s2 = A.merge_settings(s, {"unknown_policy": "analyze"})
        self.assertTrue(A.decide(unk, s2)[0])

    def test_settings_validation(self) -> None:
        s = A.AutoSettings()
        for bad in [{"movie_threshold": "TV-MA"}, {"tv_threshold": "R"}, {"unknown_policy": "maybe"},
                    {"quiet_start": "25:00"}, {"nope": 1}, {"options": {"fps": 99}},
                    {"options": {"no_profanity": True, "no_nudity": True, "scenes": False, "crude": False}}, {"libraries": "Movies"}]:
            with self.assertRaises(ValueError, msg=str(bad)):
                A.merge_settings(s, bad)
        self.assertFalse(s.enabled)  # off by default
        self.assertEqual(s.unknown_policy, "skip")

    def test_quiet_hours(self) -> None:
        s = A.merge_settings(A.AutoSettings(), {"quiet_enabled": True, "quiet_start": "23:00", "quiet_end": "07:00"})
        at = lambda h, m: time.mktime((2026, 1, 5, h, m, 0, 0, 0, -1))  # noqa: E731
        self.assertTrue(A.in_quiet_hours(s, at(23, 30)))
        self.assertTrue(A.in_quiet_hours(s, at(3, 0)))
        self.assertFalse(A.in_quiet_hours(s, at(7, 0)))
        self.assertFalse(A.in_quiet_hours(s, at(12, 0)))
        day = A.merge_settings(s, {"quiet_start": "09:00", "quiet_end": "17:00"})
        self.assertTrue(A.in_quiet_hours(day, at(10, 0)))
        self.assertFalse(A.in_quiet_hours(day, at(18, 0)))
        off = A.merge_settings(s, {"quiet_enabled": False})
        self.assertFalse(A.in_quiet_hours(off, at(3, 0)))


class TestStableTracker(unittest.TestCase):
    def test_growing_file_is_not_stable(self) -> None:
        t = A.StableTracker(100)
        self.assertFalse(t.observe("f", 10, 1000.0, now=1000.0))  # first sighting
        self.assertFalse(t.observe("f", 20, 1050.0, now=1050.0))  # grew
        self.assertFalse(t.observe("f", 20, 1050.0, now=1100.0))  # unchanged only 50 s
        self.assertTrue(t.observe("f", 20, 1050.0, now=1160.0))  # unchanged 110 s

    def test_recent_mtime_blocks_even_if_size_same(self) -> None:
        t = A.StableTracker(100)
        t.observe("f", 5, 1050.0, now=1000.0)
        # size unchanged for 100 s, but the file was modified only 50 s before "now" (clock skew / just written)
        self.assertFalse(t.observe("f", 5, 1050.0, now=1100.0))
        self.assertTrue(t.observe("f", 5, 1050.0, now=1200.0))

    def test_mtime_change_resets(self) -> None:
        t = A.StableTracker(10)
        t.observe("f", 5, 1.0, now=100.0)
        self.assertTrue(t.observe("f", 5, 1.0, now=200.0))
        self.assertFalse(t.observe("f", 5, 2.0, now=201.0))


class TestExtras(unittest.TestCase):
    def test_extras(self) -> None:
        for p in ["Movies/X (2000)/Trailers/a.mkv", "Movies/X/Extras/b.mkv", "Movies/X/Behind The Scenes/c.mkv",
                  "Movies/X/X-trailer.mkv", "Movies/X/Making Of-featurette.mkv", "Movies/X/sample.mkv",
                  "Movies/X/Deleted Scenes/d.mkv"]:
            self.assertIsNotNone(A.extras_reason(Path(p)), p)
        for p in ["Movies/X (2000)/X (2000).mkv", "Movies/Shortcut (2001)/Shortcut (2001).mkv", "TV/Show/S01/E01.mkv"]:
            self.assertIsNone(A.extras_reason(Path(p)), p)


class WatcherBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf_auto_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.lib = self.tmp / "lib"
        (self.lib / "Movies").mkdir(parents=True)
        (self.lib / "TV").mkdir(parents=True)
        self.cfg = self.tmp / "config"
        self.web = WebSettings(libraries=[self.lib], preview_dir=self.tmp / "prev",
                               output_dir=self.tmp / "out", review_dir=None)
        self.index = LibraryIndex(self.web)
        self.jobs = FakeJobs()
        self.queued: list[tuple[str, dict, str]] = []
        self.now = 1_000_000.0
        self.ratings = RatingService(None, plex_fetch=None)
        os.environ.pop("PLEX_URL", None)
        os.environ.pop("PLEX_TOKEN", None)

        def enqueue(item, options, reason):
            self.queued.append((item["name"], options, reason))
            self.jobs.active.append({"origin": "auto"})
            return {}
        self.watch = A.AutoAnalyzer(index=self.index, jobs=self.jobs, ratings=self.ratings, web_settings=self.web,
                                    enqueue=enqueue, config_dir=self.cfg, clock=lambda: self.now,
                                    stable_seconds=100, interval=1)

    def add(self, rel: str, rating: str | None = None, age: float = 10_000.0) -> Path:
        p = self.lib / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 100)
        mt = self.now - age
        os.utime(p, (mt, mt))
        if rating:
            _nfo(p, rating)
        return p

    def settle(self, n: int = 3) -> dict:
        """Run ticks a stable-window apart, so unchanged files become stable."""
        out: dict = {}
        for _ in range(n):
            out = self.watch.tick()
            self.now += 101
        return out


class TestWatcher(WatcherBase):
    def test_off_by_default_does_nothing(self) -> None:
        self.add("Movies/A (2020)/A (2020).mkv", "R")
        self.assertFalse(self.watch.settings.enabled)
        self.assertEqual(self.watch.tick()["enabled"], False)
        self.assertEqual(self.queued, [])

    def test_existing_media_is_ignored_new_media_is_queued(self) -> None:
        self.add("Movies/Old (2000)/Old (2000).mkv", "R")
        self.watch.update_settings({"enabled": True})
        self.add("Movies/New (2024)/New (2024).mkv", "R")
        self.add("Movies/Kid (2024)/Kid (2024).mkv", "PG")
        self.settle()
        self.assertEqual([q[0] for q in self.queued], ["New (2024)"])
        self.assertEqual(self.queued[0][2], "new, rated R")
        self.assertEqual(self.queued[0][1]["scenes"], True)
        self.assertEqual(self.queued[0][1]["crude"], True)  # crude lines are on by default

    def test_not_queued_while_copying(self) -> None:
        self.watch.update_settings({"enabled": True})
        p = self.add("Movies/Big (2024)/Big (2024).mkv", "R", age=0)
        self.watch.tick()
        self.now += 101
        with p.open("ab") as f:  # still growing
            f.write(b"y" * 50)
        mt = self.now
        os.utime(p, (mt, mt))
        self.watch.tick()
        self.now += 50
        self.watch.tick()
        self.assertEqual(self.queued, [])
        self.settle(3)
        self.assertEqual(len(self.queued), 1)

    def test_skip_rules(self) -> None:
        self.watch.update_settings({"enabled": True})
        self.add("Movies/T (2024)/Trailers/t.mkv", "R")
        self.add("Movies/T (2024)/T (2024)-trailer.mkv", "R")
        self.add("Movies/Rev (2024)/Rev (2024).mkv", "R")
        (self.lib / "Movies/Rev (2024)/Rev (2024).cleanfilter.json").write_text("{}", encoding="utf-8")
        self.add("Movies/Cl (2024)/Cl (2024).mkv", "R")
        (self.lib / "Movies/Cl (2024)/Cl (2024) {edition-Clean}.mkv").write_bytes(b"x")
        self.add("Movies/Hid (2024)/.hidden.mkv", "R")
        self.add("Movies/Ok (2024)/Ok (2024).mkv", "R")
        self.settle()
        self.assertEqual([q[0] for q in self.queued], ["Ok (2024)"])

    def test_edition_files_never_analysed(self) -> None:
        self.watch.update_settings({"enabled": True})
        self.add("Movies/E (2024)/E (2024) {edition-Clean}.mkv", "R")
        self.settle()
        self.assertEqual(self.queued, [])

    def test_unknown_rating_default_is_not_analysed_policy_can_change(self) -> None:
        self.watch.update_settings({"enabled": True})
        self.add("Movies/U (2024)/U (2024).mkv")  # no nfo, no Plex
        self.settle()
        self.assertEqual(self.queued, [])
        self.assertTrue(any(h["reason"] == "rating unknown" for h in self.watch.status()["history"]))
        self.watch.update_settings({"unknown_policy": "analyze"})
        self.add("Movies/U2 (2024)/U2 (2024).mkv")
        self.settle()
        self.assertEqual([q[2] for q in self.queued], ["new, rating unknown"])

    def test_waits_for_plex_before_calling_a_rating_unknown(self) -> None:
        calls: list[str] = []

        def fetch(path: str) -> dict:
            calls.append(path)
            return {"MediaContainer": {"Directory": []}}
        self.ratings = RatingService(None, plex_fetch=fetch)
        self.watch.ratings = self.ratings
        self.watch.update_settings({"enabled": True, "unknown_policy": "analyze"})
        self.add("Movies/P (2024)/P (2024).mkv")
        self.settle(3)
        self.assertEqual(self.queued, [])  # still inside Plex's grace period
        self.now += A.PLEX_GRACE_SECONDS
        self.settle(2)
        self.assertEqual(len(self.queued), 1)

    def test_one_at_a_time_and_user_jobs_block(self) -> None:
        self.watch.update_settings({"enabled": True})
        self.add("Movies/A (2024)/A (2024).mkv", "R")
        self.add("Movies/B (2024)/B (2024).mkv", "R")
        self.jobs.active = [{"origin": "user"}]
        self.settle(4)
        self.assertEqual(self.queued, [])  # a user job is running
        self.jobs.active = []
        self.watch.tick()
        self.assertEqual(len(self.queued), 1)
        self.watch.tick()
        self.assertEqual(len(self.queued), 1)  # the auto job from the first is still active
        self.jobs.active = []
        self.watch.tick()
        self.assertEqual(len(self.queued), 2)

    def test_allow_during_user_job(self) -> None:
        self.watch.update_settings({"enabled": True, "allow_during_user_job": True})
        self.add("Movies/A (2024)/A (2024).mkv", "R")
        self.jobs.active = [{"origin": "user"}]
        self.settle(3)
        self.assertEqual(len(self.queued), 1)

    def test_quiet_hours_hold_the_queue(self) -> None:
        self.watch.update_settings({"enabled": True, "quiet_enabled": True})
        self.add("Movies/A (2024)/A (2024).mkv", "R")
        orig = A.in_quiet_hours
        A.in_quiet_hours = lambda s, now=None: True
        try:
            self.settle(3)
            self.assertEqual(self.queued, [])
            self.assertEqual(self.watch.status()["backlog"], 1)
        finally:
            A.in_quiet_hours = orig
        self.watch.tick()
        self.assertEqual(len(self.queued), 1)

    def test_library_filter_and_tv_threshold(self) -> None:
        self.watch.update_settings({"enabled": True, "libraries": ["TV"]})
        self.add("Movies/M (2024)/M (2024).mkv", "R")
        ep = self.add("TV/Show/Season 1/Show - S01E01.mkv")
        ep.with_name("tvshow.nfo")  # not used
        (self.lib / "TV/Show/tvshow.nfo").write_text("<tvshow><mpaa>TV-MA</mpaa></tvshow>", encoding="utf-8")
        self.settle()
        self.assertEqual([q[0] for q in self.queued], ["Show - S01E01"])
        self.assertEqual(self.queued[0][2], "new, rated TV-MA")

    def test_switching_on_again_rebaselines(self) -> None:
        self.watch.update_settings({"enabled": True})
        self.watch.update_settings({"enabled": False})
        self.add("Movies/During (2024)/During (2024).mkv", "R")  # appeared while off
        self.watch.update_settings({"enabled": True})
        self.settle()
        self.assertEqual(self.queued, [])

    def test_persistence_roundtrip(self) -> None:
        self.watch.update_settings({"enabled": True, "movie_threshold": "R", "options": {"scenes": True}})
        again = A.AutoAnalyzer(index=self.index, jobs=self.jobs, ratings=self.ratings, web_settings=self.web,
                               enqueue=lambda *a: {}, config_dir=self.cfg)
        self.assertTrue(again.settings.enabled)
        self.assertEqual(again.settings.movie_threshold, "R")
        self.assertTrue(again.settings.options["scenes"])
        self.assertIsNotNone(again.settings.enabled_since)

    def test_corrupt_settings_fall_back_to_off(self) -> None:
        self.cfg.mkdir(parents=True, exist_ok=True)
        (self.cfg / A.SETTINGS_FILE).write_text('{"enabled": true, "movie_threshold": "bogus"}', encoding="utf-8")
        again = A.AutoAnalyzer(index=self.index, jobs=self.jobs, ratings=self.ratings, web_settings=self.web,
                               enqueue=lambda *a: {}, config_dir=self.cfg)
        self.assertFalse(again.settings.enabled)


class TestQueueExisting(WatcherBase):
    def test_preview_counts_and_confirm(self) -> None:
        self.add("Movies/R1 (2000)/R1 (2000).mkv", "R")
        self.add("Movies/R2 (2001)/R2 (2001).mkv", "PG-13")
        self.add("Movies/K (2002)/K (2002).mkv", "G")
        self.add("Movies/U (2003)/U (2003).mkv")
        self.add("Movies/Done (2004)/Done (2004).mkv", "R")
        (self.lib / "Movies/Done (2004)/Done (2004).cleanfilter.json").write_text("{}", encoding="utf-8")
        self.watch.update_settings({"enabled": True})
        prev = self.watch.preview_existing()
        self.assertEqual(prev["count"], 2)
        self.assertEqual(prev["by_rating"], {"R": 1, "PG-13": 1})
        self.assertEqual(prev["unknown_skipped"], 1)
        self.assertEqual(self.watch.status()["backlog"], 0)  # preview queues nothing
        with self.assertRaises(ValueError):
            self.watch.queue_existing(expected_count=5)
        self.assertEqual(self.watch.queue_existing(expected_count=2)["queued"], 2)
        self.watch.tick()
        self.assertEqual(len(self.queued), 1)  # one at a time
        self.assertTrue(self.queued[0][2].startswith("existing, rated"))
        self.assertEqual(self.watch.status()["backlog"], 1)


class TestEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf_auto_web_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for k, v in {"CLEANFILTER_CONFIG": str(self.tmp / "cfg"), "CLEANFILTER_AUTO_THREAD": "0"}.items():
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)
        for k in ("PLEX_URL", "PLEX_TOKEN"):
            os.environ.pop(k, None)
        lib = self.tmp / "lib" / "Movies"
        (lib / "Rated R (2020)").mkdir(parents=True)
        (lib / "Kids (2020)").mkdir(parents=True)
        (lib / "Mystery (2020)").mkdir(parents=True)
        for name, rating in [("Rated R (2020)", "R"), ("Kids (2020)", "PG"), ("Mystery (2020)", None)]:
            v = lib / name / f"{name}.mkv"
            v.write_bytes(b"x")
            if rating:
                _nfo(v, rating)
        self.app = create_app(WebSettings(libraries=[self.tmp / "lib"], preview_dir=self.tmp / "prev",
                                          output_dir=self.tmp / "out"))
        self.c = TestClient(self.app)

    def test_library_shows_rating_and_filters(self) -> None:
        items = {i["name"]: i for i in self.c.get("/api/library").json()["items"]}
        self.assertEqual(items["Rated R (2020)"]["rating"]["rating"], "R")
        self.assertEqual(items["Rated R (2020)"]["rating"]["source"], "nfo")
        self.assertIsNone(items["Mystery (2020)"]["rating"]["rating"])  # visible unknown state
        names = lambda q: sorted(i["name"] for i in self.c.get("/api/library?" + q).json()["items"])  # noqa: E731
        self.assertEqual(names("rating=min:PG-13"), ["Rated R (2020)"])
        self.assertEqual(names("rating=unknown"), ["Mystery (2020)"])
        self.assertEqual(names("rating=PG"), ["Kids (2020)"])
        self.assertEqual(len(names("")), 3)

    def test_settings_get_put(self) -> None:
        d = self.c.get("/api/auto").json()
        self.assertFalse(d["settings"]["enabled"])
        self.assertEqual(d["settings"]["unknown_policy"], "skip")
        self.assertEqual(d["scales"]["movie"][:3], ["G", "PG", "PG-13"])
        self.assertIn("Movies", d["libraries"])
        r = self.c.put("/api/auto", json={"enabled": True, "movie_threshold": "PG-13", "options": {"scenes": True}})
        self.assertEqual(r.status_code, 200)
        s = r.json()["settings"]
        self.assertTrue(s["enabled"])
        self.assertTrue(s["options"]["scenes"])
        self.assertIsNotNone(s["enabled_since"])
        self.assertTrue((self.tmp / "cfg" / A.SETTINGS_FILE).exists())
        self.assertTrue(self.c.get("/api/auto").json()["settings"]["enabled"])
        # partial update keeps the rest
        self.c.put("/api/auto", json={"quiet_enabled": True})
        s = self.c.get("/api/auto").json()["settings"]
        self.assertTrue(s["enabled"])
        self.assertEqual(s["movie_threshold"], "PG-13")

    def test_settings_validation_errors(self) -> None:
        self.assertEqual(self.c.put("/api/auto", json={"movie_threshold": "TV-MA"}).status_code, 400)
        self.assertEqual(self.c.put("/api/auto", json={"unknown_policy": "x"}).status_code, 400)
        self.assertEqual(self.c.put("/api/auto", json={"bogus": 1}).status_code, 422)
        self.assertFalse(self.c.get("/api/auto").json()["settings"]["enabled"])

    def test_queue_existing_requires_confirmation(self) -> None:
        self.c.put("/api/auto", json={"enabled": True})
        p = self.c.post("/api/auto/queue-existing", json={}).json()
        self.assertFalse(p["confirmed"])
        self.assertEqual(p["count"], 1)  # only the R film; unknown and PG are not queued
        self.assertEqual(p["unknown_skipped"], 1)
        self.assertEqual(self.c.get("/api/auto").json()["status"]["backlog"], 0)
        self.assertEqual(self.c.post("/api/auto/queue-existing", json={"confirm": True, "expected_count": 7}).status_code, 409)
        ok = self.c.post("/api/auto/queue-existing", json={"confirm": True, "expected_count": 1}).json()
        self.assertEqual(ok["queued"], 1)
        self.assertEqual(self.c.get("/api/auto").json()["status"]["backlog"], 1)

    def test_ratings_refresh_without_plex(self) -> None:
        r = self.c.post("/api/ratings/refresh").json()
        self.assertTrue(r.get("skipped"))

    def test_job_summary_has_origin(self) -> None:
        self.assertEqual(self.c.get("/api/jobs").json(), {"jobs": []})


if __name__ == "__main__":
    unittest.main()
