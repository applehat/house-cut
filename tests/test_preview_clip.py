"""Preview clips: the clean variant plays the renderer's mute graph, and clips start exactly at film time."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from cleanfilter import render
from cleanfilter.web import WebSettings, create_app

DW = Path(r"C:\Users\camer\cleanfilter-devlib\Movies\Deadpool & Wolverine (2024)\Deadpool & Wolverine (2024) Remux-2160p.m2ts")


def _make_surround(path: Path, secs: int = 9) -> None:
    """5.1 film: noise in the centre (the dialogue), a much quieter noise in the other channels."""
    fc = ("anoisesrc=d={d}:c=pink:a=0.5:seed=7:r=48000[c];anoisesrc=d={d}:c=white:a=0.02:seed=3:r=48000[o];"
          "[o]asplit=5[o1][o2][o3][o4][o5];"
          "[o1][o2][c][o3][o4][o5]amerge=inputs=6,channelmap=channel_layout=5.1[a]").format(d=secs)
    # channel order of amerge inputs: FL FR FC LFE BL BR  (the centre is third)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=24:duration={secs}",
                    "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "24", "-c:a", "ac3", "-b:a", "448k", str(path)], check=True)


def _pcm(path: Path, ss: float | None = None, t: float | None = None, pre: float = 0.0, stream: str = "0:a:0") -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"]
    if ss is not None:
        cmd += ["-ss", f"{ss - pre:.3f}"]
    cmd += ["-i", str(path)]
    if ss is not None and pre:
        cmd += ["-ss", f"{pre:.3f}"]
    if t is not None:
        cmd += ["-t", f"{t:.3f}"]
    cmd += ["-map", stream, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _lag(a: np.ndarray, b: np.ndarray, sr: int = 8000) -> tuple[float, float]:
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    c = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    c = np.concatenate([c[-n + 1:], c[:n]])
    k = int(np.argmax(c)) - (n - 1)
    return k / sr, float(c.max() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _rms(x: np.ndarray, a: float, b: float, sr: int = 8000) -> float:
    seg = x[int(a * sr):int(b * sr)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


class TestCleanClip(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_clip_test_"))
        lib = cls.tmp / "Movies"
        lib.mkdir()
        cls.film = lib / "Surround (2026).mkv"
        _make_surround(cls.film)
        app = create_app(WebSettings(libraries=[lib], review_dir=cls.tmp / "_reviews",
                                     preview_dir=cls.tmp / "_previews", output_mode="same-folder"))
        cls.client = TestClient(app)
        cls.vid = cls.client.get("/api/library").json()["items"][0]["id"]
        cls.out = cls.tmp / "out"
        cls.out.mkdir()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _clip(self, name: str, **q) -> Path:
        r = self.client.get(f"/api/media/{self.vid}/clip", params={"start": 1, "end": 8, "pad": 0, **q})
        self.assertEqual(r.status_code, 200, r.text)
        p = self.out / name
        p.write_bytes(r.content)
        return p

    def test_clean_clip_is_silent_where_muted_and_keeps_the_rest(self) -> None:
        orig = _pcm(self._clip("o.mp4"))
        clean_p = self._clip("c.mp4", clean=1, mutes="3-4.5", mode="all")
        clean = _pcm(clean_p)
        # clip covers film 1..8; mute is film 3..4.5 -> clip 2..3.5
        self.assertLess(_rms(clean, 2.1, 3.4), 0.001)
        self.assertGreater(_rms(clean, 0.2, 1.8), 0.02)
        self.assertGreater(_rms(clean, 4.0, 6.5), 0.02)
        self.assertAlmostEqual(_rms(clean, 0.2, 1.8), _rms(orig, 0.2, 1.8), delta=0.02)
        # video is copied from the original clip, only the audio is new
        v = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_name",
                            "-of", "csv=p=0", str(clean_p)], capture_output=True, text=True).stdout.strip()
        self.assertEqual(v, "h264")

    def test_centre_mode_silences_the_dialogue_channel_only(self) -> None:
        from unittest import mock
        # the pure mechanism: no turning down of the other channels, no shouted-word rule
        with mock.patch.dict("os.environ", {"CLEANFILTER_DUCK_DB": "0", "CLEANFILTER_LOUD_DB": "0"}):
            clean = _pcm(self._clip("cc.mp4", clean=1, mutes="3-4.5", mode="centre"))
        loud = _rms(clean, 0.2, 1.8)
        quiet = _rms(clean, 2.1, 3.4)
        self.assertLess(quiet, loud * 0.2)       # the dialogue channel is gone
        self.assertGreater(quiet, 0.0005)         # the bed in the other channels is still there
        every = _pcm(self._clip("ca.mp4", clean=1, mutes="3-4.5-a", mode="centre"))
        self.assertLess(_rms(every, 2.1, 3.4), 0.001)   # "-a": every channel, as a hand-set span does

    def test_unsaved_changes_change_the_clip(self) -> None:
        a = self._clip("u1.mp4", clean=1, mutes="3-4.5", mode="all")
        b = self._clip("u2.mp4", clean=1, mutes="", mode="all")
        self.assertNotEqual(a.read_bytes(), b.read_bytes())
        self.assertGreater(_rms(_pcm(b), 2.1, 3.4), 0.02)

    def test_bad_input_is_rejected(self) -> None:
        for q in ({"mutes": "x-y"}, {"mutes": "5-4"}, {"mode": "bogus"}):
            r = self.client.get(f"/api/media/{self.vid}/clip", params={"start": 1, "end": 4, "pad": 0, "clean": 1, **q})
            self.assertEqual(r.status_code, 400, q)

    def test_clip_audio_is_aligned_with_film_time(self) -> None:
        for start in (0.0, 2.0, 5.0):
            clip = _pcm(self._clip(f"s{start}.mp4", start=start, end=start + 3))
            ref = _pcm(self.film, ss=start, t=len(clip) / 8000, pre=min(start, 2.0))
            lag, corr = _lag(clip, ref)
            self.assertLess(abs(lag), 0.05, (start, lag, corr))
            self.assertGreater(corr, 0.8)

    def test_parse_preview_mutes(self) -> None:
        self.assertEqual(render.parse_preview_mutes("1-2,3.5-4-a")[1]["mute_all"], True)
        self.assertEqual(render.parse_preview_mutes(""), [])
        with self.assertRaises(ValueError):
            render.parse_preview_mutes("1")


@unittest.skipUnless(DW.exists() and os.environ.get("CLEANFILTER_SYNC_TEST_DW") == "1",
                     "set CLEANFILTER_SYNC_TEST_DW=1 with the Deadpool & Wolverine remux in the dev library")
class TestClipSyncOnRemux(unittest.TestCase):
    """The .m2ts remux has a container start time of 600 s and open-GOP HEVC."""

    def test_clip_audio_matches_reference_extract(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="cleanfilter_dwsync_"))
        try:
            lib = DW.parent.parent
            app = create_app(WebSettings(libraries=[lib], review_dir=tmp / "r", preview_dir=tmp / "p",
                                         output_mode="same-folder"))
            client = TestClient(app)
            vid = next(i["id"] for i in client.get("/api/library").json()["items"] if "Wolverine" in i["name"])
            for start in (90.0, 92.0, 125.0):
                r = client.get(f"/api/media/{vid}/clip", params={"start": start, "end": start + 8, "pad": 0})
                self.assertEqual(r.status_code, 200, r.text)
                p = tmp / f"c{start}.mp4"
                p.write_bytes(r.content)
                aidx = int(r.headers["X-Audio-Stream"])
                clip = _pcm(p)
                ref = _pcm(DW, ss=start, t=len(clip) / 8000, pre=30.0, stream=f"0:a:{aidx}")
                lag, corr = _lag(clip, ref)
                self.assertLess(abs(lag), 0.05, (start, lag, corr))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
