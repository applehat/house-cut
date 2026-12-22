"""Browser test: clicking a job on the Jobs page shows its logs (needs playwright + Chrome/Chromium)."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SYNTH_MKV = Path(__file__).resolve().parent / "media" / "Synth Test (2026).mkv"
SRC = Path(__file__).resolve().parents[1] / "src"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestJobLogsUI(unittest.TestCase):
    def test_clicking_job_shows_logs(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright not installed")
        if not SYNTH_MKV.exists():
            self.skipTest("synthetic clip missing (run tests/make_synth.py)")

        tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_ui_"))
        movie = tmp / "Movies" / "Synth Test (2026)"
        movie.mkdir(parents=True)
        shutil.copy2(SYNTH_MKV, movie / SYNTH_MKV.name)
        port = _free_port()
        env = dict(os.environ, PYTHONPATH=str(SRC), CLEANFILTER_CONFIG=str(tmp / "config"),
                   CLEANFILTER_REVIEW_DIR=str(tmp / "reviews"), CLEANFILTER_WORK_DIR=str(tmp / "work"))
        (tmp / "config").mkdir()
        proc = subprocess.Popen(
            [sys.executable, "-m", "cleanfilter", "serve", "--host", "127.0.0.1", "--port", str(port),
             "--library", str(tmp / "Movies")],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            import urllib.request
            base = f"http://127.0.0.1:{port}"
            for _ in range(100):
                try:
                    urllib.request.urlopen(base + "/api/info", timeout=2).read()
                    break
                except Exception:
                    time.sleep(0.2)
            import json
            lib = json.loads(urllib.request.urlopen(base + "/api/library").read())
            vid = lib["items"][0]["id"]
            req = urllib.request.Request(base + "/api/jobs/analyze", method="POST",
                                         data=json.dumps({"video_id": vid, "source": "subs", "no_nudity": True, "crude": False}).encode(),
                                         headers={"Content-Type": "application/json"})
            job = json.loads(urllib.request.urlopen(req).read())

            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch()
                except Exception:
                    try:
                        browser = pw.chromium.launch(channel="chrome")
                    except Exception as e:
                        self.skipTest(f"no browser for playwright: {e}")
                page = browser.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                detail_calls: list[str] = []
                page.on("request", lambda r: detail_calls.append(r.url) if "/api/jobs/" in r.url else None)
                page.goto(base + "/")
                page.click("button[data-tab=jobs]")
                page.wait_for_selector(".job-item", timeout=15000)
                page.click(".job-item")
                page.wait_for_function(
                    "() => { const b = document.getElementById('jobLogBox'); return b && b.textContent.includes('$ '); }",
                    timeout=15000)
                text = page.text_content("#jobLogBox")
                browser.close()
            self.assertTrue(detail_calls, "clicking a job should request GET /api/jobs/{id}")
            self.assertIn(job["id"], " ".join(detail_calls))
            self.assertIn("analyze", text)
            self.assertEqual(errors, [])
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

