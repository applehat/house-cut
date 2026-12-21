"""Several soundtracks in one file: which ones the clean edition keeps, their order, flags and language tags."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import media, render, verify  # noqa: E402


def _noise(seed: int, d: int = 8) -> str:
    return f"anoisesrc=d={d}:c=pink:a=0.4:seed={seed}:r=48000"


class TestAudioTracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory(prefix="cleanfilter_tracks_")
        cls.dir = Path(cls.td.name)
        cls.log = open(cls.dir / "log.txt", "w")
        # 0: Russian dub (own programme), 1: English main (programme B), 2: English compatibility copy of B,
        # 3: English but a different programme (does not line up), 4: English commentary
        cls.src = cls.dir / "film.mkv"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24:duration=8"]
        for seed in (1, 2, 2, 3, 4):
            cmd += ["-f", "lavfi", "-i", _noise(seed)]
        cmd += ["-map", "0:v"] + sum((["-map", f"{i}:a"] for i in range(1, 6)), [])
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "96k",
                "-metadata:s:a:0", "language=rus", "-metadata:s:a:1", "language=eng", "-metadata:s:a:2", "language=eng",
                "-metadata:s:a:3", "language=eng", "-metadata:s:a:4", "language=eng",
                "-metadata:s:a:4", "title=Director's Commentary", str(cls.src)]
        subprocess.run(cmd, check=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.log.close()
        cls.td.cleanup()

    def test_language_comes_from_the_tag(self) -> None:
        langs = media.audio_languages(self.src, detect=False)
        self.assertEqual([t["language"] for t in langs], ["ru", "en", "en", "en", "en"])
        self.assertTrue(all(t["source"] == "tag" for t in langs))

    def test_main_track_is_the_english_one_not_the_first(self) -> None:
        self.assertEqual(media.pick_audio_stream(self.src, language="en"), 1)
        self.assertEqual(media.pick_audio_stream(self.src, language="ru"), 0)

    def test_aligned_tracks(self) -> None:
        ok, lag, peak = media.tracks_aligned(self.src, 1, 2)
        self.assertTrue(ok, (lag, peak))
        ok, lag, peak = media.tracks_aligned(self.src, 1, 3)
        self.assertFalse(ok, (lag, peak))

    def test_plan_keeps_main_first_and_only_aligned_same_language_tracks(self) -> None:
        p = media.plan_audio_tracks(self.src, "en")
        self.assertEqual(p["keep"], [1, 2])
        reasons = {d["index"]: d["reason"] for d in p["dropped"]}
        self.assertIn("language ru", reasons[0])
        self.assertIn("does not line up", reasons[3])
        self.assertIn("commentary", reasons[4])

    def test_keep_other_keeps_everything_main_first(self) -> None:
        p = media.plan_audio_tracks(self.src, "en", keep_other=True)
        self.assertEqual(p["keep"][0], 1)
        self.assertEqual(sorted(p["keep"]), [0, 1, 2, 3, 4])
        self.assertEqual(p["dropped"], [])

    def _render(self, name: str, **kw) -> list[dict]:
        review = self.dir / "r.json"
        review.write_text(json.dumps({
            "schema": "cleanfilter-review", "version": 1, "status": "approved",
            "video": {"path": str(self.src), "duration": 8.0}, "analysis": {"language": "en"},
            "segments": [{"id": "s1", "start": 2.0, "end": 3.0, "action": "mute", "suggested_action": "mute",
                          "category": "profanity", "confidence": 0.9, "reason": "x"}]}))
        out = self.dir / name
        out.unlink(missing_ok=True)
        render.render(self.src, review, out=out, force=True, subtitles=False, sidecar=False, log=self.log, **kw)
        raw = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                              "stream=index,codec_name:stream_tags=language:stream_disposition=default",
                              "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout
        self.out = out
        return json.loads(raw)["streams"]

    def test_render_writes_main_first_default_with_language_tags(self) -> None:
        s = self._render("o1.mkv")
        self.assertEqual(len(s), 2)
        self.assertEqual([x["disposition"]["default"] for x in s], [1, 0])
        self.assertEqual([x["tags"]["language"] for x in s], ["eng", "eng"])
        # every kept track is muted
        for k in range(2):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "2.2", "-t", "0.6", "-i", str(self.out), "-map", f"0:a:{k}",
                                  "-ac", "1", "-f", "f32le", "-"], capture_output=True, check=True).stdout
            self.assertLess(float(np.sqrt(np.mean(np.frombuffer(raw, np.float32) ** 2))), 0.01, k)

    def test_render_keep_other_audio_keeps_all_with_tags(self) -> None:
        s = self._render("o2.mkv", keep_other_audio=True)
        self.assertEqual(len(s), 5)
        self.assertEqual(s[0]["disposition"]["default"], 1)
        self.assertEqual(sum(x["disposition"]["default"] for x in s), 1)
        self.assertIn("rus", [x["tags"]["language"] for x in s])

    def test_verify_listens_to_every_kept_track(self) -> None:
        from cleanfilter import profanity as P
        from cleanfilter.wordlist import normalize

        def W(a, b, raw):
            return P.Word(a, b, normalize(raw), raw)
        review = self.dir / "v.cleanfilter.json"
        review.write_text(json.dumps({
            "schema": "cleanfilter-review", "version": 1, "status": "approved", "analysis": {"language": "en"},
            "video": {"path": str(self.src), "duration": 8.0},
            "segments": [{"id": "s1", "start": 2.0, "end": 2.5, "action": "mute", "suggested_action": "mute",
                          "category": "profanity", "confidence": 0.9, "reason": "x"}]}))
        calls = []

        def fake(wav, model, language, device, backend, log):
            calls.append(wav)
            # only the second kept track still has the word audible
            words = [W(2.6, 2.9, "shit")] if len(calls) == 2 else []
            return words, {"backend": "x", "model": "m", "device": "cpu", "transcribe_s": 0.0}
        with mock.patch.object(verify, "_transcribe", fake):
            r = verify.run(self.src, review, log=io.StringIO())
        self.assertEqual(r["audio_streams"], [1, 2])
        self.assertEqual(len(calls), 2)
        self.assertEqual([(i["track"], i["kind"]) for i in r["items"]], [(2, "leak")])


if __name__ == "__main__":
    unittest.main()
