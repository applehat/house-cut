"""Web API and job plumbing of the verification pass and the per-film mute mode."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cleanfilter import verify
from cleanfilter.jobs import Job, JobQueue
from cleanfilter.web import WebSettings, create_app
from test_web import _make_clip


class TestVerifyApi(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_verify_test_"))
        lib = self.tmp / "Movies"
        lib.mkdir()
        _make_clip(lib / "Alpha (2026).mp4")
        self.app = create_app(WebSettings(libraries=[lib], review_dir=self.tmp / "_reviews",
                                          preview_dir=self.tmp / "_previews", output_mode="same-folder"))
        self.client = TestClient(self.app)
        self.vid = self.client.get("/api/library").json()["items"][0]["id"]
        self.segs = [{"start": 1.0, "end": 2.0, "action": "mute", "category": "profanity", "label": "shit",
                      "source": "centre", "mute_all": True}]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _put(self, **extra):
        return self.client.put(f"/api/review/{self.vid}", json={"segments": self.segs, **extra})

    def test_a_page_opened_before_a_repair_saves_without_undoing_it(self):
        page = self._put().json()["review"]
        rp = next((self.tmp / "_reviews").glob("*.cleanfilter.json"))
        doc = json.loads(rp.read_text())
        sid = doc["segments"][0]["id"]
        changes = verify.apply_fix(doc, [{"start": 2.1, "end": 2.3, "word": "shit", "matched": "shit", "kind": "leak",
                                          "segment_id": sid},
                                         {"start": 3.0, "end": 3.2, "word": "damn", "matched": "damn", "kind": "miss",
                                          "segment_id": None}], False, 1)
        verify.save_fixes(rp, doc, changes)
        url = f"/api/review/{self.vid}"
        stale = {"segments": page["segments"], "repair_seen": 0}
        got = self.client.put(url, json=stale).json()["review"]
        self.assertEqual([(s["start"], s["end"]) for s in got["segments"]], [(1.0, 2.7), (2.92, 3.6)])
        # the page now knows of the repair: deleting its mute is the reviewer's choice
        kept = {"segments": got["segments"][:1], "repair_seen": got["repairs"][-1]["n"]}
        self.assertEqual(len(self.client.put(url, json=kept).json()["review"]["segments"]), 1)

    def test_verify_needs_a_review(self) -> None:
        r = self.client.post("/api/jobs/verify", json={"video_id": self.vid})
        self.assertEqual(r.status_code, 400)

    def test_verify_job_command_and_result_endpoint(self) -> None:
        self._put()
        with mock.patch.object(JobQueue, "enqueue") as enq:
            enq.return_value = mock.Mock(summary=lambda: {"id": "j1"})
            r = self.client.post("/api/jobs/verify", json={"video_id": self.vid, "fix": True})
        self.assertEqual(r.status_code, 200, r.text)
        kw = enq.call_args.kwargs
        self.assertEqual(kw["kind"], "verify")
        self.assertEqual(kw["cmd"][3], "verify")
        self.assertIn("--fix", kw["cmd"])
        self.assertIn("--review", kw["cmd"])
        # no result yet, then the file next to the review is served
        self.assertIsNone(self.client.get(f"/api/review/{self.vid}/verify").json()["result"])
        rp = self.tmp / "_reviews"
        review_json = next(rp.glob("*.cleanfilter.json"))
        verify_file = verify.verify_path_for(review_json)
        verify_file.write_text(json.dumps({"remaining": 3, "items": []}))
        self.assertEqual(self.client.get(f"/api/review/{self.vid}/verify").json()["result"]["remaining"], 3)

    def test_segment_extras_survive_a_save(self) -> None:
        self._put()
        seg = self.client.get(f"/api/review/{self.vid}").json()["review"]["segments"][0]
        self.assertEqual((seg["source"], seg["mute_all"]), ("centre", True))

    def test_mute_mode_roundtrip_and_validation(self) -> None:
        self._put(audio={"mute_mode": "centre"})
        self.assertEqual(self.client.get(f"/api/review/{self.vid}").json()["review"]["audio"], {"mute_mode": "centre"})
        self._put()  # omitted: unchanged
        self.assertEqual(self.client.get(f"/api/review/{self.vid}").json()["review"]["audio"], {"mute_mode": "centre"})
        self._put(audio={"mute_mode": None})
        self.assertNotIn("audio", self.client.get(f"/api/review/{self.vid}").json()["review"])
        self.assertEqual(self._put(audio={"mute_mode": "bogus"}).status_code, 400)

    def test_mute_mode_change_unapproves(self) -> None:
        self._put()
        self.client.post(f"/api/review/{self.vid}/approve", json={})
        doc = self._put(audio={"mute_mode": "all"}).json()["review"]
        self.assertEqual(doc["status"], "pending_review")


class TestVerifyJobParsing(unittest.TestCase):
    def job(self, kind):
        return Job(id="j", kind=kind, video_id="v", video_path="x", video_name="x", cmd=[])

    def test_result_line_is_kept_and_stage_shown(self) -> None:
        q = JobQueue.__new__(JobQueue)
        import threading
        q._lock = threading.Lock()
        for kind in ("render", "verify"):
            j = self.job(kind)
            j.status = "running"
            q._update_progress(j, "[verify] round 1: building the clean audio of stream 1 (all muting)")
            self.assertIn("Listen to the muted film", j.stage)
            q._update_progress(j, '[verify-result] {"initial_count": 4, "remaining": 1}')
            self.assertEqual(j.verify, {"initial_count": 4, "remaining": 1})


if __name__ == "__main__":
    unittest.main()
