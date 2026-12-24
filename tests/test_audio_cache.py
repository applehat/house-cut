"""The decoded audio of a film is kept: decoded once for every step, never half, never more than allowed."""
import io
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import audiocache as A, centre, closepass, verify  # noqa: E402

SRC = str(Path(__file__).resolve().parent.parent / "src")


def make_film(path, dur=6, delay=0.0, stereo_too=True):
    """5.1: a tone that changes over time in the centre, noise elsewhere; and a stereo track."""
    bed = f"aevalsrc='0.05*random(1)|0.05*random(2)|0.3*sin(2*PI*(300+80*t)*t)|0|0.02*random(3)|0.02*random(4)':c=5.1:s=48000:d={dur}"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=32x32:r=5:d={dur + delay}",
           "-itsoffset", str(delay), "-f", "lavfi", "-i", bed, "-map", "0:v", "-map", "1:a"]
    if stereo_too:
        cmd += ["-map", "1:a", "-ac:a:1", "2"]
    subprocess.run(cmd + ["-c:v", "libx264", "-c:a", "flac", str(path)], check=True)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class CacheCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media = tempfile.TemporaryDirectory()
        cls.film = Path(cls.media.name) / "film.mkv"
        make_film(cls.film)

    @classmethod
    def tearDownClass(cls):
        cls.media.cleanup()

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.root, self.scratch = self.dir / "cache", self.dir / "scratch"
        env = mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CLEANFILTER_AUDIO_CACHE_GB", None)
        self.log = io.StringIO()
        self.decodes = 0
        real = subprocess.run

        def run(cmd, *a, **kw):
            self.decodes += cmd[0] == "ffmpeg"
            return real(cmd, *a, **kw)
        p = mock.patch.object(subprocess, "run", run)
        p.start()
        self.addCleanup(p.stop)

    def open(self, tracks=(0,), film=None, scratch=None):
        t = A.open_tracks(film or self.film, list(tracks), scratch or self.scratch, self.log)
        self.addCleanup(t.close)
        return t

    def entries(self):
        return sorted(p.name for p in self.root.iterdir()) if self.root.exists() else []


class SamplesTests(CacheCase):
    def test_a_kept_track_has_the_samples_of_a_fresh_decode(self):
        first = self.open((0, 1))
        self.assertEqual(self.decodes, 1)            # both tracks in one pass
        again = self.open((0, 1))
        self.assertEqual((self.decodes, again.decode_s), (1, 0.0))
        with mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_GB": "0"}):
            fresh = self.open((0, 1))
        self.assertEqual(self.decodes, 2)
        for t in (0, 1):
            np.testing.assert_array_equal(first[t].data, again[t].data)
            np.testing.assert_array_equal(fresh[t].data, again[t].data)
            self.assertEqual(fresh[t].mix_path.read_bytes(), again[t].mix_path.read_bytes())
        self.assertEqual((again[0].channels, again[1].channels), (6, 2))

    def test_the_same_samples_as_separate_decodes(self):
        """What the close pass and the mute check used to decode for themselves."""
        def raw(args):
            out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.film), *args, "-c:a", "pcm_s16le",
                                  "-f", "s16le", "-"], check=True, capture_output=True).stdout
            return np.frombuffer(out, np.int16)
        t = self.open()[0]
        np.testing.assert_array_equal(raw(["-map", "0:a:0", "-af", "aresample=16000:async=1:first_pts=0"]).reshape(-1, 6), t.data)
        np.testing.assert_array_equal(raw(["-map", "0:a:0", "-af", "pan=mono|c0=c2,aresample=16000"]), t.data[:, 2])
        np.testing.assert_array_equal(raw(["-map", "0:a:0", "-ac", "1", "-ar", "16000"]), closepass._read_wav(t.mix_path))

    def test_sample_n_is_film_time_when_the_sound_starts_late(self):
        late = self.dir / "late.mkv"
        make_film(late, dur=2, delay=0.6, stereo_too=False)
        au = closepass.FilmAudio.decode(late, 0, 2, self.scratch, self.log)
        self.addCleanup(au.close)
        for ch in ("mix", "fc"):
            self.assertEqual(float(np.abs(au.window(0.0, 0.55, ch)).max()), 0.0, ch)
            self.assertGreater(float(np.abs(au.window(0.65, 0.9, ch)).max()), 0.05, ch)

    def test_every_step_shares_one_decode(self):
        au = closepass.FilmAudio.decode(self.film, 0, 2, self.scratch, self.log)
        fc = closepass._read_wav(au.fc_path)
        np.testing.assert_array_equal(fc, np.asarray(au._fc))
        self.assertTrue(au.has_centre)
        del fc
        au.close()
        cache = verify.AudioCache(self.film, [0], self.scratch, self.log)
        want = cache.reader(0)(1.0, 0.5)
        cache.close()
        seen = []
        with mock.patch.object(centre, "read_window", side_effect=AssertionError("read from the film")), \
                mock.patch.object(centre, "_plan", lambda v, s, m, reader, **kw: seen.append(reader(1.0, 0.5))):
            centre.plan(self.film, 0, [{"start": 1.0, "end": 1.5}])
        np.testing.assert_array_equal(seen[0], want)
        self.assertEqual(self.decodes, 1)

    def test_a_changed_film_is_decoded_again(self):
        film = self.dir / "film.mkv"
        shutil.copy2(self.film, film)
        self.open(film=film).close()
        os.utime(film, (1, 1))
        self.open(film=film).close()
        self.assertEqual((self.decodes, len(self.entries())), (2, 2))


class SafetyTests(CacheCase):
    def test_a_damaged_entry_is_replaced(self):
        self.open().close()
        entry = self.root / self.entries()[0]
        with open(entry / "all.s16", "r+b") as f:
            f.truncate(1000)
        t = self.open()
        self.assertEqual((self.decodes, t[0].path), (2, entry))
        self.assertGreater(len(t[0].data), 90000)

    def test_a_killed_run_leaves_nothing_that_is_used(self):
        slow = self.dir / "ffmpeg"
        slow.write_text("#!/bin/sh\nfor o; do case $o in *all.s16) echo half > \"$o\";; esac; done\nexec sleep 60\n")
        slow.chmod(0o755)
        env = {**os.environ, "PYTHONPATH": SRC, "PATH": f"{self.dir}{os.pathsep}{os.environ['PATH']}"}
        p = subprocess.Popen([sys.executable, "-c", "import sys; from cleanfilter import audiocache as A; "
                              "A.open_tracks(sys.argv[1], [0], sys.argv[2])", str(self.film), str(self.scratch)], env=env,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        end = time.time() + 60
        while not list(self.root.glob("tmp-*/all.s16")) and time.time() < end:
            time.sleep(0.05)
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        left = self.entries()
        self.assertTrue(left and all(n.startswith("tmp-") for n in left))
        self.assertIsNone(A.open_kept(self.film, [0]))
        self.assertGreater(len(self.open()[0].data), 90000)
        self.assertEqual(len(self.entries()), 2)            # it may still be running: left alone for now
        for f in [self.root / left[0], *(self.root / left[0]).iterdir()]:
            os.utime(f, (1, 1))
        A.make_room(self.root, 0, 10**9)
        self.assertTrue(all(n.startswith("audio-") for n in self.entries()))

    def test_two_runs_at_the_same_film(self):
        code = ("import sys, hashlib; from cleanfilter import audiocache as A; "
                "t = A.open_tracks(sys.argv[1], [0], sys.argv[2]); print(hashlib.md5(t[0].data.tobytes()).hexdigest()); t.close()")
        env = {**os.environ, "PYTHONPATH": SRC}
        ps = [subprocess.Popen([sys.executable, "-c", code, str(self.film), str(self.dir / f"s{i}")], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for i in range(3)]
        got = {p.communicate(timeout=100)[0] for p in ps}
        self.assertEqual((len(got), [p.returncode for p in ps]), (1, [0, 0, 0]))
        self.assertEqual(len(self.entries()), 1)

    def test_the_other_run_finished_first(self):
        real = os.rename

        def beaten(src, dst):
            if Path(dst).name.startswith("audio-") and not Path(dst).exists():
                shutil.copytree(src, dst)
            return real(src, dst)
        with mock.patch.object(os, "rename", beaten):
            t = self.open()
        self.assertEqual((t[0].path.name, t[0].own), (self.entries()[0], False))
        self.assertEqual(len(self.entries()), 1)

    def falls_back(self, says):
        t = self.open()
        self.assertEqual(t[0].path.parent, self.scratch)
        self.assertIn(says, self.log.getvalue())
        self.assertGreater(len(t[0].data), 90000)
        self.assertEqual(len(self.open()[0].data), len(t[0].data))    # the steps of one run still share it
        return t

    def test_disk_full_before(self):
        with mock.patch.object(A.shutil, "disk_usage", return_value=mock.Mock(free=1000)):
            self.falls_back("no room")
        self.assertEqual(self.decodes, 1)

    def test_disk_full_while_decoding(self):
        real = subprocess.run
        root = str(self.root)

        def run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg" and any(str(c).startswith(root) for c in cmd):
                raise subprocess.CalledProcessError(228, "ffmpeg")
            return real(cmd, *a, **kw)
        with mock.patch.object(subprocess, "run", run):
            self.falls_back("not kept")
        self.assertEqual(self.entries(), [])

    def test_folder_cannot_be_written(self):
        self.root.write_text("a file is in the way")
        self.falls_back("not kept")

    @unittest.skipIf(not hasattr(os, "geteuid") or os.geteuid() == 0, "root may write anywhere")
    def test_read_only_folder(self):
        self.root.mkdir()
        self.root.chmod(0o555)
        self.addCleanup(self.root.chmod, 0o755)
        self.falls_back("not kept")

    def test_switched_off(self):
        with mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_GB": "0"}):
            self.open().close()
            self.assertIsNone(A.open_kept(self.film, [0]))
        self.assertFalse(self.root.exists())


class RoomTests(CacheCase):
    def fake(self, n, size, used, kind="audio"):
        d = self.root / f"{kind}-{n:020x}" if kind != "audio" else self.root / f"audio-{n:020x}-t0"
        d.mkdir(parents=True)
        (d / "all.s16").write_bytes(b"x" * size)
        os.utime(d / "all.s16", (used, used))
        return d

    def test_least_recently_used_goes_first_and_nothing_else_is_touched(self):
        now = time.time()
        new, old, mid = self.fake(1, 100, now), self.fake(2, 100, now - 300), self.fake(3, 100, now - 200)
        mine = self.root / "my recordings"
        mine.mkdir()
        self.assertTrue(A.make_room(self.root, 100, 300))
        self.assertEqual([d.exists() for d in (new, mid, old, mine)], [True, True, False, True])
        self.assertTrue(A.make_room(self.root, 250, 400, keep={mid.name}))
        self.assertEqual([d.exists() for d in (new, mid, mine)], [False, True, True])
        self.assertFalse(A.make_room(self.root, 500, 400))

    def test_opening_an_entry_counts_as_use(self):
        t = self.open()
        meta = t[0].path / "meta.json"
        t.close()
        os.utime(meta, (1, 1))
        self.open().close()
        self.assertGreater(meta.stat().st_mtime, 1000)

    def test_an_entry_windows_has_mapped_stays_whole(self):
        d = self.fake(1, 100, 1)
        with mock.patch.object(os, "rename", side_effect=PermissionError(13, "in use")):
            self.assertFalse(A.make_room(self.root, 100, 150))
        self.assertTrue((d / "all.s16").exists())

    def test_sizes(self):
        """The estimate the cap works with: 7.1 for two hours is 2.07 GB, so the default holds four and more."""
        need = 7200 * A.RATE * 2 * (8 + 1)
        self.assertAlmostEqual(need / 1e9, 2.07, places=2)
        self.assertGreaterEqual(A.cap_bytes() // need, 4)
        t = self.open()
        got = sum(f.stat().st_size for f in t[0].path.iterdir())
        self.assertAlmostEqual(got / (6 * A.RATE * 2 * 7), 1.0, delta=0.05)
        with mock.patch.dict(os.environ, {"CLEANFILTER_AUDIO_CACHE_GB": "rubbish"}):
            self.assertEqual(A.cap_bytes(), int(A.DEFAULT_GB * 1e9))


if __name__ == "__main__":
    unittest.main()
