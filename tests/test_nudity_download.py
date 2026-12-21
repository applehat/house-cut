"""640m weights: download on first use, sha256 check, fallback to the bundled 320n (network mocked)."""
import hashlib
import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cleanfilter import nudity  # noqa: E402

PAYLOAD = b"fake onnx weights"
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
BUNDLED = Path("bundled/320n.onnx")


def fake_fetch(url, dest, log=None, label=None):
    Path(dest).write_bytes(PAYLOAD)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.models = root / "models"
        env = {"CLEANFILTER_MODELS_DIR": str(self.models)}
        self.patches = [
            mock.patch.dict(os.environ, env),
            mock.patch.object(Path, "home", return_value=root / "home"),
            mock.patch.object(nudity, "MODEL_640M_SHA256", PAYLOAD_SHA),
        ]
        for p in self.patches:
            p.start()
        for k in ("CLEANFILTER_NUDENET_640M", "CLEANFILTER_MODELS", "CLEANFILTER_NUDENET_DOWNLOAD",
                  "CLEANFILTER_NUDENET_640M_URL"):
            os.environ.pop(k, None)
        real_find = nudity.find_model
        self.find = mock.patch.object(nudity, "find_model",
                                      side_effect=lambda n: BUNDLED if n == "320n" else real_find(n))
        self.find.start()
        self.log = io.StringIO()

    def tearDown(self):
        self.find.stop()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def leftovers(self):
        return sorted(p.name for p in self.models.glob("*")) if self.models.exists() else []

    def test_auto_on_cuda_downloads_and_verifies(self):
        with mock.patch.object(nudity, "_fetch", side_effect=fake_fetch) as f:
            name, path = nudity.resolve_model("auto", "cuda", self.log)
        self.assertEqual(name, "640m")
        self.assertEqual(path, self.models / "640m.onnx")
        self.assertEqual(path.read_bytes(), PAYLOAD)
        self.assertEqual(f.call_args[0][0], nudity.MODEL_640M_URL)
        self.assertEqual(self.leftovers(), ["640m.onnx"])  # temp file renamed, nothing else left
        self.assertIn("[nudity-download] downloaded 640m.onnx", self.log.getvalue())
        # second call finds it, no download
        with mock.patch.object(nudity, "_fetch", side_effect=AssertionError("downloaded twice")):
            self.assertEqual(nudity.resolve_model("auto", "cuda", self.log), ("640m", path))

    def test_explicit_640m_downloads_even_on_cpu(self):
        with mock.patch.object(nudity, "_fetch", side_effect=fake_fetch):
            self.assertEqual(nudity.resolve_model("640m", "cpu", self.log)[0], "640m")

    def test_sha_mismatch_deletes_and_falls_back(self):
        def bad(url, dest, log=None, label=None):
            Path(dest).write_bytes(b"login page html")
        with mock.patch.object(nudity, "_fetch", side_effect=bad):
            name, path = nudity.resolve_model("auto", "cuda", self.log)
        self.assertEqual((name, path), ("320n", BUNDLED))
        self.assertEqual(self.leftovers(), [])
        self.assertIn("sha256 mismatch", self.log.getvalue())
        self.assertIn("using the bundled 320n", self.log.getvalue())

    def test_network_failure_falls_back(self):
        import urllib.error
        with mock.patch.object(nudity, "_fetch", side_effect=urllib.error.URLError("offline")):
            self.assertEqual(nudity.resolve_model("640m", "cuda", self.log), ("320n", BUNDLED))
        self.assertEqual(self.leftovers(), [])
        self.assertIn("could not download", self.log.getvalue())

    def test_partial_download_is_removed(self):
        def boom(url, dest, log=None, label=None):
            Path(dest).write_bytes(b"half")
            raise IOError("incomplete download")
        with mock.patch.object(nudity, "_fetch", side_effect=boom):
            self.assertEqual(nudity.resolve_model("auto", "cuda", self.log)[0], "320n")
        self.assertEqual(self.leftovers(), [])

    def test_auto_on_cpu_never_downloads(self):
        with mock.patch.object(nudity, "_fetch", side_effect=AssertionError("must not download")):
            self.assertEqual(nudity.resolve_model("auto", "cpu", self.log), ("320n", BUNDLED))

    def test_download_disabled_by_env(self):
        os.environ["CLEANFILTER_NUDENET_DOWNLOAD"] = "0"
        with mock.patch.object(nudity, "_fetch", side_effect=AssertionError("must not download")):
            self.assertEqual(nudity.resolve_model("auto", "cuda", self.log), ("320n", BUNDLED))
        self.assertIn("downloads are disabled", self.log.getvalue())
        # an existing file is still used
        self.models.mkdir(parents=True)
        (self.models / "640m.onnx").write_bytes(PAYLOAD)
        self.assertEqual(nudity.resolve_model("auto", "cuda", self.log)[0], "640m")

    def test_url_override(self):
        os.environ["CLEANFILTER_NUDENET_640M_URL"] = "http://mirror.local/640m.onnx"
        with mock.patch.object(nudity, "_fetch", side_effect=fake_fetch) as f:
            nudity.resolve_model("auto", "cuda", self.log)
        self.assertEqual(f.call_args[0][0], "http://mirror.local/640m.onnx")


class DownloadStageTests(unittest.TestCase):
    def test_download_lines_set_stage(self):
        from cleanfilter.jobs import Job, JobQueue
        q = JobQueue.__new__(JobQueue)
        q._lock = threading.Lock()
        job = Job(id="x", kind="analyze", video_id="v", video_path="v", video_name="v", cmd=[])
        job.progress = 50.0
        q._update_progress(job, "[nudity-download] 640m.onnx: 40% (41/104 MB, 12.3 MB/s)")
        self.assertEqual(job.stage, "nudity (downloading 640m model 40%)")
        self.assertEqual(job.progress, 55.0)


if __name__ == "__main__":
    unittest.main()
