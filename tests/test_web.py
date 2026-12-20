"""End-to-end tests for the CleanFilter FastAPI web UI and API."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from cleanfilter import plex
from cleanfilter.web import WebSettings, create_app

SYNTH_MKV = Path(__file__).resolve().parent / "media" / "Synth Test (2026).mkv"
SYNTH_SRT = Path(__file__).resolve().parent / "media" / "Synth Test (2026).en.srt"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestWebUI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_web_test_"))
        self.movies_dir = self.tmp / "Movies" / "Synth Test (2026)"
        self.tv_dir = self.tmp / "TV Series" / "Demo Show"
        self.movies_dir.mkdir(parents=True)
        self.tv_dir.mkdir(parents=True)
        self.out_dir = self.tmp / "_clean_out"
        self.preview_dir = self.tmp / "_previews"

        self.video = self.movies_dir / SYNTH_MKV.name
        shutil.copy2(SYNTH_MKV, self.video)
        if SYNTH_SRT.exists():
            shutil.copy2(SYNTH_SRT, self.movies_dir / SYNTH_SRT.name)
        self.orig_hash = _sha256(self.video)

        settings = WebSettings(
            libraries=[self.tmp / "Movies", self.tmp / "TV Series"],
            output_mode="same-folder",
            output_dir=self.out_dir,
            preview_dir=self.preview_dir,
        )
        self.app = create_app(settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _wait_job(self, job_id: str, timeout: float = 120.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            if data["status"] in ("done", "error"):
                return data
            time.sleep(0.25)
        self.fail(f"Job {job_id} timed out")

    def test_full_web_workflow(self) -> None:
        # 1. HTML UI & /api/info
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("CleanFilter", r.text)

        info = self.client.get("/api/info").json()
        self.assertIn("encoders", info)
        self.assertIn("devices", info)
        self.assertEqual(info["output_mode"], "same-folder")

        # 2. Browse & search library
        lib = self.client.get("/api/library").json()
        self.assertEqual(lib["total"], 1)
        item = lib["items"][0]
        vid = item["id"]
        self.assertEqual(item["library"], "Movies")
        self.assertEqual(item["review_status"], "none")
        self.assertFalse(item["has_clean_edition"])

        # Search miss & hit
        self.assertEqual(self.client.get("/api/library?q=nonexistent").json()["total"], 0)
        self.assertEqual(self.client.get("/api/library?q=synth").json()["total"], 1)

        # 3. HTTP Range streaming on original
        r_range = self.client.get(f"/api/media/{vid}/stream", headers={"Range": "bytes=0-1023"})
        self.assertEqual(r_range.status_code, 206)
        self.assertEqual(len(r_range.content), 1024)
        self.assertIn("content-range", r_range.headers)

        # 4. FFmpeg preview clip generation
        r_clip = self.client.get(f"/api/media/{vid}/clip?start=2.0&end=4.0&pad=1.5")
        self.assertEqual(r_clip.status_code, 200)
        self.assertEqual(r_clip.headers["content-type"], "video/mp4")
        self.assertGreater(len(r_clip.content), 1000)
        self.assertIn("x-clip-start", r_clip.headers)

        # 5. Render blocked before analyze/approve
        r_block = self.client.post("/api/jobs/render", json={"video_id": vid})
        self.assertEqual(r_block.status_code, 400)

        # 6. Run Analyze job (fast subs pass + no nudity so test runs in ~1s)
        j = self.client.post("/api/jobs/analyze", json={
            "video_id": vid,
            "source": "subs",
            "no_nudity": True,
            "overwrite": True,
        })
        self.assertEqual(j.status_code, 200)
        done = self._wait_job(j.json()["id"])
        self.assertEqual(done["status"], "done", f"Analyze failed: {done}")
        self.assertEqual(done["progress"], 100.0)
        self.assertTrue(len(done["logs"]) > 0)

        # 7. Fetch review JSON, edit segments (change action, adjust time, add, delete), save
        rev = self.client.get(f"/api/review/{vid}").json()["review"]
        self.assertEqual(rev["status"], "pending_review")
        self.assertGreater(len(rev["segments"]), 0)

        segs = rev["segments"]
        segs[0]["action"] = "keep"
        segs[0]["end"] = round(segs[0]["end"] + 0.25, 3)
        segs.append({
            "start": 1.0,
            "end": 1.8,
            "action": "mute",
            "category": "manual",
            "confidence": 1.0,
            "reason": "manual test",
        })
        put_res = self.client.put(f"/api/review/{vid}", json={"segments": segs})
        self.assertEqual(put_res.status_code, 200)
        saved = put_res.json()["review"]
        self.assertEqual(len(saved["segments"]), len(segs))

        # Still blocked from rendering before approve
        self.assertEqual(self.client.post("/api/jobs/render", json={"video_id": vid}).status_code, 400)

        # 8. Approve review
        app_res = self.client.post(f"/api/review/{vid}/approve", json={"by": "test-user"})
        self.assertEqual(app_res.status_code, 200)
        self.assertEqual(app_res.json()["review"]["status"], "approved")

        # 9. Render Clean edition in same-folder mode
        rj = self.client.post("/api/jobs/render", json={
            "video_id": vid,
            "output_mode": "same-folder",
            "overwrite": True,
            "plex_scan": False,
        })
        self.assertEqual(rj.status_code, 200)
        rdone = self._wait_job(rj.json()["id"])
        self.assertEqual(rdone["status"], "done", f"Render failed: {rdone}")
        expected_same = self.movies_dir / "Synth Test (2026) {edition-Clean}.mkv"
        self.assertTrue(expected_same.exists())

        # Verify library now reports has_clean_edition=True and still only 1 source title
        lib2 = self.client.get("/api/library").json()
        self.assertEqual(lib2["total"], 1)
        self.assertTrue(lib2["items"][0]["has_clean_edition"])

        # 10. Render Clean edition in separate-dir mode
        rj2 = self.client.post("/api/jobs/render", json={
            "video_id": vid,
            "output_mode": "separate-dir",
            "overwrite": True,
            "plex_scan": False,
        })
        self.assertEqual(rj2.status_code, 200)
        rdone2 = self._wait_job(rj2.json()["id"])
        self.assertEqual(rdone2["status"], "done", f"Separate-dir render failed: {rdone2}")
        self.assertTrue((self.out_dir / "Synth Test (2026) {edition-Clean}.mkv").exists())

        # 11. Original file untouched
        self.assertEqual(_sha256(self.video), self.orig_hash)


class TestPlexTrigger(unittest.TestCase):
    def test_trigger_scan_matches_section_path(self) -> None:
        seen: list[tuple[str, str]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("X-Plex-Token", "")))
                if self.path == "/library/sections":
                    body = json.dumps({
                        "MediaContainer": {
                            "Directory": [
                                {"key": "1", "type": "movie", "title": "Movies", "Location": [{"path": "/data/Movies"}]},
                                {"key": "2", "type": "show", "title": "TV", "Location": [{"path": "/data/TV Series"}]},
                            ]
                        }
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(200)
                    self.end_headers()

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = plex.trigger_scan(
                "/data/Movies/Matrix (1999)/Matrix (1999) {edition-Clean}.mkv",
                plex_url=f"http://127.0.0.1:{port}",
                plex_token="secret-token-xyz",
            )
            self.assertTrue(res["ok"])
            self.assertNotIn("secret-token-xyz", json.dumps(res))
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][1], "secret-token-xyz")
            self.assertIn("/library/sections/1/refresh?path=", seen[1][0])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
