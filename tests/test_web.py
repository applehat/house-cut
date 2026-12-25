"""End-to-end tests for the House Cut FastAPI web UI and API."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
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
        self.assertIn("House Cut", r.text)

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
            "crude": False,  # would download the language model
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


def _make_clip(path: Path, vcodec: str = "libx264") -> None:
    """Tiny self-contained synthetic video (no speech/espeak needed)."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=6",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
         "-c:v", vcodec, "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True,
    )


class TestReviewUiBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_reviewui_test_"))
        lib = self.tmp / "Movies"
        lib.mkdir()
        self.mp4 = lib / "Alpha (2026).mp4"
        self.mkv = lib / "Beta (2026).mkv"
        _make_clip(self.mp4)
        _make_clip(self.mkv)
        self.hashes = {p: _sha256(p) for p in (self.mp4, self.mkv)}
        self.review_dir = self.tmp / "_reviews"
        self.preview_dir = self.tmp / "_previews"
        self.app = create_app(WebSettings(
            libraries=[lib], review_dir=self.review_dir, preview_dir=self.preview_dir,
            output_mode="same-folder",
        ))
        self.client = TestClient(self.app)
        items = self.client.get("/api/library").json()["items"]
        self.ids = {i["filename"]: i["id"] for i in items}
        self.alpha = self.ids[self.mp4.name]
        self.beta = self.ids[self.mkv.name]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _put(self, vid: str, segs: list[dict]):
        return self.client.put(f"/api/review/{vid}", json={"segments": segs})

    def test_review_roundtrip_fields(self) -> None:
        samples = [{"t": 2.0, "boxes": [[0.1, 0.1, 0.5, 0.6, "EXPOSED_BREAST_F", 0.9]]}]
        seg = {
            "id": "x1", "start": 1.0, "end": 3.0, "action": "blur", "suggested_action": "cut",
            "category": "nudity", "confidence": 0.77, "reason": "r", "label": "L", "tier": "high",
            "samples": samples, "reviewed": True,
            # fields the UI does not know about must round-trip untouched
            "confirmed": False, "confirm": {"frames": 18, "hit_frames": 1},
        }
        r = self._put(self.alpha, [seg, {"start": 4.0, "end": 5.0, "action": "mute"}])
        self.assertEqual(r.status_code, 200, r.text)
        got = self.client.get(f"/api/review/{self.alpha}").json()["review"]["segments"]
        self.assertEqual(len(got), 2)
        for k, v in seg.items():
            self.assertEqual(got[0][k], v, k)
        self.assertIs(got[1]["reviewed"], False)

    def test_bridge_card_fields(self) -> None:
        seg = {"id": "c1", "start": 1.0, "end": 9.0, "action": "cut", "category": "sex scene",
               "treatment": "bridge", "card_text": "They talk about the plan.", "card_source": "model:qwen3-4b"}
        r = self._put(self.alpha, [seg])
        self.assertEqual(r.status_code, 200, r.text)
        got = self.client.get(f"/api/review/{self.alpha}").json()["review"]["segments"][0]
        for k in ("treatment", "card_text", "card_source"):
            self.assertEqual(got[k], seg[k])
        bad = self._put(self.alpha, [dict(seg, treatment="explode")])
        self.assertEqual(bad.status_code, 400)
        self.assertIn("treatment", bad.text)

    def test_summary_endpoint(self) -> None:
        from unittest import mock
        from cleanfilter import summary
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {
                "CLEANFILTER_MODELS_DIR": td, summary.DOWNLOAD_ENV: "0"}):
            r = self.client.post(f"/api/review/{self.alpha}/summary", json={"start": 1.0, "end": 9.0})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["source"], "fallback")
        self.assertEqual(d["fallback"], "Scene removed.")
        self.assertIn("not installed", d["reason"])
        # with a model: the answer comes back, the review file is not touched
        with mock.patch.object(summary, "status", return_value={
                "model": "x", "installed": True, "download_enabled": True, "size_mb": 1, "path": td}), \
                mock.patch.object(summary, "dialogue_cues", return_value=(
                    [{"start": 2.0, "end": 3.0, "text": "We leave for the city tonight."}], "test")), \
                mock.patch.object(summary, "summarize", return_value={
                    "text": "They decide to leave for the city.", "source": "model", "model": "x"}):
            d = self.client.post(f"/api/review/{self.alpha}/summary", json={"start": 1.0, "end": 9.0}).json()
        self.assertEqual(d["text"], "They decide to leave for the city.")
        self.assertEqual(d["dialogue_source"], "test")
        self.assertEqual(self.client.post(f"/api/review/{self.alpha}/summary",
                                          json={"start": 5.0, "end": 2.0}).status_code, 400)

    def test_pending_list(self) -> None:
        self.assertEqual(self.client.get("/api/reviews/pending").json(), {"total": 0, "items": []})
        self._put(self.alpha, [{"start": 1.0, "end": 2.0, "action": "mute", "category": "profanity", "tier": "high"}])
        time.sleep(1.1)
        self._put(self.beta, [{"start": 1.0, "end": 2.0, "action": "cut", "category": "nudity"},
                              {"start": 3.0, "end": 4.0, "action": "keep", "category": "nudity"}])
        data = self.client.get("/api/reviews/pending").json()
        self.assertEqual(data["total"], 2)
        self.assertEqual([i["id"] for i in data["items"]], [self.beta, self.alpha])  # newest first
        b = data["items"][0]
        self.assertEqual(set(b), {"id", "name", "filename", "rel_path", "library", "duration", "updated_at",
                                  "created_at", "segment_counts", "category_counts", "tier_counts",
                                  "has_clean_edition"})
        self.assertEqual(b["segment_counts"]["total"], 2)
        self.assertEqual(b["category_counts"], {"nudity": 2})
        a = data["items"][1]
        self.assertEqual(a["tier_counts"], {"high": 1})
        self.assertFalse(a["has_clean_edition"])
        # approved titles drop out
        self.assertEqual(self.client.post(f"/api/review/{self.beta}/approve", json={}).status_code, 200)
        data = self.client.get("/api/reviews/pending").json()
        self.assertEqual([i["id"] for i in data["items"]], [self.alpha])

    def test_media_info(self) -> None:
        a = self.client.get(f"/api/media/{self.alpha}/info").json()
        self.assertEqual(set(a), {"filename", "container", "mime", "video_codec", "audio_codec", "duration",
                                  "browser_playable", "reason", "stream_url"})
        self.assertEqual(a["video_codec"], "h264")
        self.assertEqual(a["audio_codec"], "aac")
        self.assertTrue(a["browser_playable"])
        self.assertAlmostEqual(a["duration"], 6.0, delta=0.5)
        self.assertEqual(a["stream_url"], f"/api/media/{self.alpha}/stream")
        b = self.client.get(f"/api/media/{self.beta}/info").json()
        self.assertFalse(b["browser_playable"])
        self.assertTrue(b["reason"])
        self.assertEqual(self.client.get(f"/api/media/{self.alpha}/proxy").status_code, 404)
        self.assertEqual(self.client.get("/api/media/nope/info").status_code, 404)

    def test_the_finished_copy_can_be_looked_at(self) -> None:
        url = f"/api/media/{self.beta}"
        self.assertEqual(self.client.get(url + "/clean").status_code, 404)
        self.assertEqual(self.client.get(url + "/frame?t=1&clean=true").status_code, 404)
        from cleanfilter.render import edition_output_path
        out = edition_output_path(self.mkv, "Clean", None)
        self.addCleanup(out.unlink, missing_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x36:r=5:d=3", "-c:v", "libx264",
                        str(out)], check=True)
        d = self.client.get(url + "/clean").json()
        self.assertEqual((d["path"], d["streams"][0]["width"]), (str(out), 64))
        a, b = (self.client.get(url + f"/frame?t=1{q}") for q in ("&clean=true", ""))
        self.assertEqual((a.status_code, b.status_code), (200, 200))
        self.assertNotEqual(a.content, b.content)

    def test_frame(self) -> None:
        r = self.client.get(f"/api/media/{self.alpha}/frame?t=2.0&w=200")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["content-type"], "image/jpeg")
        self.assertTrue(r.content.startswith(b"\xff\xd8"))
        self.assertEqual(self.client.get(f"/api/media/{self.alpha}/frame?t=2.0&w=10").status_code, 422)
        self.assertEqual(self.client.get(f"/api/media/{self.alpha}/frame?t=2.0&w=5000").status_code, 422)
        # past the end falls back to the last frame
        self.assertEqual(self.client.get(f"/api/media/{self.alpha}/frame?t=500").status_code, 200)
        # boxes: nearest sample is drawn; result is a separate cache entry from the plain frame
        self._put(self.alpha, [{
            "id": "s1", "start": 1.0, "end": 3.0, "action": "blur",
            "samples": [{"t": 1.0, "boxes": []},
                        {"t": 2.0, "boxes": [[0.1, 0.1, 0.9, 0.9, "EXPOSED_BREAST_F", 0.9]]}],
        }])
        plain = self.client.get(f"/api/media/{self.alpha}/frame?t=2.0&w=320").content
        boxed = self.client.get(f"/api/media/{self.alpha}/frame?t=2.1&w=320&segment=s1")
        self.assertEqual(boxed.status_code, 200)
        self.assertTrue(boxed.content.startswith(b"\xff\xd8"))
        try:
            import cv2  # noqa: F401
            self.assertNotEqual(boxed.content, plain)
        except ImportError:
            pass
        nobox = self.client.get(f"/api/media/{self.alpha}/frame?t=2.1&w=320&segment=s1&boxes=false")
        self.assertEqual(nobox.status_code, 200)
        self.assertTrue(list((self.preview_dir / "frames").glob("*.jpg")))
        self.assertEqual(self.client.get(f"/api/media/{self.alpha}/frame?t=1&segment=missing").status_code, 200)

    def test_static_assets(self) -> None:
        from cleanfilter import web
        sdir = self.tmp / "static"
        sdir.mkdir()
        (sdir / "review.js").write_text("console.log(1)", encoding="utf-8")
        (sdir / "review.css").write_text("body{}", encoding="utf-8")
        (sdir / "notes.txt").write_text("x", encoding="utf-8")
        (self.tmp / "secret.js").write_text("secret", encoding="utf-8")
        orig = web.STATIC_DIR
        web.STATIC_DIR = sdir
        try:
            r = self.client.get("/static/review.js")
            self.assertEqual(r.status_code, 200)
            self.assertIn("javascript", r.headers["content-type"])
            self.assertEqual(r.headers["cache-control"], "no-cache")
            r = self.client.get("/static/review.css")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.headers["content-type"].startswith("text/css"))
            for bad in ("missing.js", "notes.txt", "..%2Fsecret.js", "%2e%2e/secret.js", "..\\secret.js"):
                self.assertEqual(self.client.get(f"/static/{bad}").status_code, 404, bad)
        finally:
            web.STATIC_DIR = orig

    def test_clip_headers_and_cap(self) -> None:
        r = self.client.get(f"/api/media/{self.alpha}/clip?start=0.5&end=50&pad=1")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertAlmostEqual(float(r.headers["x-clip-start"]), 0.0)
        # source is only 6 s long; the requested window (51 s) is below the 60 s cap
        self.assertAlmostEqual(float(r.headers["x-clip-duration"]), 51.0)
        r = self.client.get(f"/api/media/{self.alpha}/clip?start=0&end=100&pad=0")
        self.assertAlmostEqual(float(r.headers["x-clip-duration"]), 60.0)

    def test_originals_untouched(self) -> None:
        self.client.get(f"/api/media/{self.alpha}/frame?t=1")
        self.client.get(f"/api/media/{self.beta}/clip?start=1&end=2")
        self.client.get(f"/api/media/{self.beta}/info")
        for p, h in self.hashes.items():
            self.assertEqual(_sha256(p), h)
        self.assertEqual(sorted(x.name for x in self.mp4.parent.iterdir()), sorted([self.mp4.name, self.mkv.name]))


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
            self.assertEqual(sum("/refresh" in p for p, _ in seen), 1)
            self.assertEqual(seen[0][1], "secret-token-xyz")
            self.assertIn("/library/sections/1/refresh?path=", seen[1][0])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
