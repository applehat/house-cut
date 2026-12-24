"""Every part of the app finds the owner's word list, also in the Docker image (which has no <root>/config)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cleanfilter import cli, jobs, wordlist  # noqa: E402
from cleanfilter.wordlist import WordList  # noqa: E402

TIERS = "[tier:moderate]\n[tier:blasphemy]\n[tier:strong]\n"
LIST = TIERS + "zorp\n"


class WordlistPathTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / "app"
        self.cfg = Path(td.name) / "config"
        (self.root / "config-defaults").mkdir(parents=True)
        self.cfg.mkdir()
        (self.root / "config-defaults" / "profanity.txt").write_text(TIERS + "defaultword\n")
        env = {k: v for k, v in os.environ.items() if k != "CLEANFILTER_WORDLIST"}
        env["CLEANFILTER_CONFIG"] = str(self.cfg)
        for p in (mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.object(wordlist, "project_root", lambda: self.root)):
            p.start()
            self.addCleanup(p.stop)

    def words(self):
        return [e.text for e in WordList.load().entries]

    def test_default_load_uses_the_config_folder(self):
        (self.cfg / "profanity.txt").write_text(LIST)
        self.assertEqual(self.words(), ["zorp"])
        self.assertEqual(cli.wordlist_path(None), str(self.cfg / "profanity.txt"))

    def test_falls_back_to_the_image_defaults(self):
        self.assertEqual(self.words(), ["defaultword"])

    def test_the_mute_check_gets_the_list(self):
        (self.cfg / "profanity.txt").write_text(LIST)
        a = mock.Mock(spec=["verify_rounds"], verify_rounds=1, verify_passes=4)
        with mock.patch("cleanfilter.verify.run", side_effect=RuntimeError("stop")) as run:
            cli._run_verify(Path("v.mkv"), "v.json", a, True)
        self.assertEqual(run.call_args.kwargs["wordlist"], str(self.cfg / "profanity.txt"))

    def test_a_failed_mute_check_is_shown_on_the_job(self):
        for line in ('[verify-result] {"error": "no list"}', "[centre] channel-group transcription skipped (x); y"):
            job = jobs.Job(id="1", kind="render", video_id="v", video_name="v", video_path="v", cmd=[])
            jobs.JobQueue()._update_progress(job, line)
            self.assertIn("still be heard", job.warning)


if __name__ == "__main__":
    unittest.main()
