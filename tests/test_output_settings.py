"""Output settings from the web UI: saved, win over the environment, and refuse unsafe folders."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cleanfilter import outsettings
from cleanfilter.jobs import JobQueue
from cleanfilter.web import WebSettings, create_app

ENV = ("CLEANFILTER_OUTPUT_MODE", "CLEANFILTER_CLEAN_LIBRARY", "CLEANFILTER_PICTURE", "CLEANFILTER_SOUND", "CLEANFILTER_LOUDNESS",
       "CLEANFILTER_CUTS")


class TestOutputSettings(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_output_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = {k: v for k, v in os.environ.items() if k not in ENV}
        env.update(CLEANFILTER_CONFIG=str(self.tmp / "config"), CLEANFILTER_AUTO_THREAD="0")
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.lib = self.tmp / "media" / "Movies"
        (self.lib / "Alpha (2026)").mkdir(parents=True)
        self.film = self.lib / "Alpha (2026)" / "Alpha (2026).mkv"
        self.film.write_bytes(b"film")
        self.clean = self.tmp / "media" / "Movies-cleaned"
        self.clean.mkdir()
        self.start()

    def start(self) -> None:
        self.client = TestClient(create_app(WebSettings(libraries=[self.lib], preview_dir=self.tmp / "_p")))

    def put(self, **body):
        return self.client.put("/api/output", json=body)

    def render_cmd(self, **body) -> list[str]:
        vid = self.client.get("/api/library").json()["items"][0]["id"]
        self.client.put(f"/api/review/{vid}", json={"segments": [
            {"id": "a", "start": 1, "end": 2, "action": "mute", "category": "profanity", "label": "x"}]})
        self.client.post(f"/api/review/{vid}/approve")
        with mock.patch.object(JobQueue, "enqueue", autospec=True) as enq:
            enq.return_value.summary.return_value = {}
            r = self.client.post("/api/jobs/render", json={"video_id": vid, **body})
        self.assertEqual(r.status_code, 200, r.text)
        return enq.call_args.kwargs["cmd"]

    def test_defaults_then_saved_and_kept_after_restart(self) -> None:
        o = self.client.get("/api/output").json()
        self.assertEqual((o["output_mode"], o["clean_library"], o["picture"], o["sound"], o["cuts"]),
                         ("same-folder", None, "1080p-sdr", "both", "blank"))
        r = self.put(output_mode="clean-library", clean_library=str(self.clean), picture="4k-hdr", sound="stereo", cuts="splice")
        self.assertEqual(r.status_code, 200, r.text)
        self.start()
        info = self.client.get("/api/info").json()
        self.assertEqual((info["output_mode"], info["clean_library"], info["picture_default"], info["sound_default"], info["cuts_default"]),
                         ("clean-library", str(self.clean), "4k-hdr", "stereo", "splice"))

    def test_saved_choice_wins_over_environment(self) -> None:
        other = self.tmp / "env-clean"
        other.mkdir()
        with mock.patch.dict(os.environ, {"CLEANFILTER_CLEAN_LIBRARY": str(other), "CLEANFILTER_SOUND": "5.1"}):
            self.start()
            o = self.client.get("/api/output").json()
            self.assertEqual((o["output_mode"], o["clean_library"], o["sound"]), ("clean-library", str(other), "5.1"))
            self.assertEqual(self.put(output_mode="same-folder", sound="both").status_code, 200)
            self.start()
            o = self.client.get("/api/output").json()
            self.assertEqual((o["output_mode"], o["sound"]), ("same-folder", "both"))

    def test_render_uses_saved_settings_and_dialog_can_override(self) -> None:
        self.put(output_mode="clean-library", clean_library=str(self.clean), sound="stereo")
        cmd = self.render_cmd()
        self.assertEqual(cmd[cmd.index("--output") + 1], str(self.clean / "Alpha (2026)" / "Alpha (2026).mkv"))
        self.assertEqual(cmd[cmd.index("--sound") + 1], "stereo")
        cmd = self.render_cmd(output_mode="same-folder", sound="5.1")
        self.assertNotIn("--output", cmd)
        self.assertEqual(cmd[cmd.index("--sound") + 1], "5.1")

    def test_loudness_is_saved_like_the_sound(self) -> None:
        self.assertEqual(self.client.get("/api/output").json()["loudness"], "off")
        self.assertNotIn("--loudness", self.render_cmd())
        with mock.patch.dict(os.environ, {"CLEANFILTER_LOUDNESS": "night"}):
            self.assertEqual(self.client.get("/api/info").json()["loudness_default"], "night")
            self.assertEqual(self.put(loudness="clearer").status_code, 200)
            self.start()
            self.assertEqual(self.client.get("/api/info").json()["loudness_default"], "clearer")   # the saved one wins
        cmd = self.render_cmd()
        self.assertEqual(cmd[cmd.index("--loudness") + 1], "clearer")
        cmd = self.render_cmd(loudness="off")
        self.assertEqual(cmd[cmd.index("--loudness") + 1], "off")
        self.assertEqual(self.put(loudness="max").status_code, 400)

    def test_refuses_folders_that_would_hide_the_films(self) -> None:
        for bad in (self.lib, self.lib.parent, self.lib / "Alpha (2026)"):
            r = self.put(output_mode="clean-library", clean_library=str(bad))
            self.assertEqual(r.status_code, 400, str(bad))
        self.assertEqual(self.client.get("/api/output").json()["output_mode"], "same-folder")
        self.assertEqual(len(self.client.get("/api/library").json()["items"]), 1)

    def test_refuses_missing_relative_unwritable_and_unmapped(self) -> None:
        for bad in ("", "Movies-cleaned", str(self.tmp / "nope"), str(self.film)):
            self.assertEqual(self.put(output_mode="clean-library", clean_library=bad).status_code, 400, bad)
        with mock.patch.object(outsettings, "writable", return_value=False):
            self.assertIn("write", self.put(output_mode="clean-library", clean_library=str(self.clean)).json()["detail"])
        with mock.patch.object(outsettings, "lost_on_update", return_value=True):
            self.assertIn("lost", self.put(output_mode="clean-library", clean_library=str(self.clean)).json()["detail"])
        self.assertEqual(self.put(picture="8k").status_code, 400)
        self.assertEqual(list(self.clean.iterdir()), [])

    def test_damaged_file_counts_as_nothing_saved(self) -> None:
        cfg = self.tmp / "config"
        cfg.mkdir(exist_ok=True)
        for text in ("{", "[]", '{"output_mode": "x", "sound": 3}'):
            (cfg / outsettings.FILE).write_text(text)
            self.assertEqual(outsettings.load(cfg), {})

    def test_picker_lists_folders_only_and_creates_one(self) -> None:
        r = self.client.get("/api/folders").json()
        self.assertEqual(r["path"], str(self.lib.parent))
        self.assertEqual([f["name"] for f in r["folders"]], ["Movies", "Movies-cleaned"])
        r = self.client.get("/api/folders", params={"path": str(self.film.parent)}).json()
        self.assertEqual((r["folders"], r["parent"]), ([], str(self.lib)))
        self.assertEqual(self.client.get("/api/folders", params={"path": str(self.tmp / "nope")}).status_code, 400)
        r = self.client.post("/api/folders", json={"parent": str(self.lib.parent), "name": "New"})
        self.assertTrue(Path(r.json()["path"]).is_dir())
        for bad in ("..", "a/b", "", ".x"):
            self.assertEqual(self.client.post("/api/folders", json={"parent": str(self.lib), "name": bad}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
