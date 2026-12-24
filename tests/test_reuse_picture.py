"""A render whose picture is the same as in the existing clean copy copies it (reuse.py): the result must be the
file a full render would have made, and anything that touches the picture must encode it again."""
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cleanfilter import cutplan, media, render, reuse

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
MUTE = {"id": "m1", "start": 1.2, "end": 1.7, "action": "mute", "category": "profanity", "label": "fuck"}
MUTE2 = {"id": "m2", "start": 7.1, "end": 7.6, "action": "mute", "category": "profanity", "label": "shit"}
BLANK = {"id": "b1", "start": 3.0, "end": 4.0, "action": "cut", "category": "nudity"}   # no treatment: goes black
CARD = {"id": "c1", "start": 5.0, "end": 6.0, "action": "cut", "category": "sex scene", "treatment": "bridge",
        "card_text": "They talk."}
BLUR = {"id": "u1", "start": 8.0, "end": 9.0, "action": "blur", "category": "nudity",
        "samples": [{"t": 8.0, "boxes": [[0.3, 0.3, 0.7, 0.7, "X", 0.9]]}]}


def packets(path):
    """Every packet of every stream: times, flags and a hash of the data."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_data_hash", "md5", "-show_entries",
                          "packet=stream_index,pts_time,dts_time,duration_time,flags,data_hash", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    by = {}
    for p in json.loads(out)["packets"]:
        by.setdefault(p.pop("stream_index"), []).append(p)
    return by


def facts(path):
    d = media.probe(path)
    d["format"].pop("filename")
    return d


class RecordTests(unittest.TestCase):
    """The decision alone, without ffmpeg."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        env = mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": str(self.d / "cfg")})
        env.start()
        self.addCleanup(env.stop)
        self.out = self.d / "clean.mkv"
        self.out.write_bytes(b"x" * 100)
        self.video = {"codec": "h264", "width": 64, "height": 36, "pix_fmt": "yuv420p", "start": 0.0, "length": 10.0,
                      "file_start": 0.0}
        self.key = self.make()
        reuse.record(self.out, self.key, self.video)
        self.got = {**self.video, "start": 0.023}
        p = mock.patch.object(reuse, "video_facts", side_effect=lambda _p: self.got)
        p.start()
        self.addCleanup(p.stop)

    def make(self, **kw):
        a = {"source": {"size": 5, "mtime": 1000.0}, "picture": "1080p-sdr", "encoder": ["libx264", "-crf", "22"],
             "fps": "24/1", "cuts": [cutplan.Cut(1.0, 2.0, "bridge", "They talk.")], "blanks": [{"start": 3, "end": 4}],
             "blur": {"segments": [{"boxes": [1]}]}, "filters": ["scale"]}
        return reuse.picture_key(**{**a, **kw})

    def test_same_picture_is_found_and_moved_back_to_its_start(self):
        hit, why = reuse.find(self.out, self.make())
        self.assertEqual(why, "")
        self.assertAlmostEqual(hit["offset"], -0.023)

    def test_anything_the_picture_depends_on_encodes_again(self):
        cases = {
            "source film": {"source": {"size": 6, "mtime": 1000.0}},
            "source": {"source": {"size": 5, "mtime": 1010.0}},
            "profile": {"picture": "4k-sdr"},
            "encoder": {"encoder": ["libx264", "-crf", "18"]},
            "frame rate": {"fps": "25/1"},
            "cuts": {"cuts": [cutplan.Cut(1.0, 2.5, "bridge", "They talk.")]},
            "cards": {"cuts": [cutplan.Cut(1.0, 2.0, "bridge", "They leave.")]},
            "blanked": {"blanks": []},
            "blurred": {"blur": {"segments": [{"boxes": [2]}]}},
            "processed": {"filters": ["scale", "gblur"]},
        }
        for word, kw in cases.items():
            with self.subTest(word):
                hit, why = reuse.find(self.out, self.make(**kw))
                self.assertIsNone(hit)
                self.assertIn(word, why)
        with mock.patch.object(reuse, "PICTURE_FORMAT", reuse.PICTURE_FORMAT + 1):
            self.assertIn("differently", reuse.find(self.out, self.make())[1])

    def test_a_file_that_is_not_the_recorded_one_is_not_used(self):
        self.got = {**self.got, "length": 7.0}
        self.assertIn("looks wrong", reuse.find(self.out, self.key)[1])
        self.got = {**self.got, "length": 10.0, "codec": "hevc"}
        self.assertIn("codec", reuse.find(self.out, self.key)[1])
        os.utime(self.out, (5, 5))
        self.assertIn("not the file", reuse.find(self.out, self.key)[1])
        self.assertIn("no record", reuse.find(self.d / "other.mkv", self.key)[1])

    def test_damaged_records_and_unwritable_folder_only_mean_a_full_encode(self):
        (self.d / "cfg" / reuse.FILE).write_text("{broken")
        self.assertIn("no record", reuse.find(self.out, self.key)[1])
        (self.d / "cfg" / reuse.FILE).write_text(json.dumps({reuse._name(self.out): {"key": 3}}))
        self.assertIn("cannot be read", reuse.find(self.out, self.key)[1])
        log = io.StringIO()
        with mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": str(self.out / "nofolder")}):
            reuse.record(self.out, self.key, self.video, log)
        self.assertIn("could not remember", log.getvalue())

    def test_a_picture_in_the_wrong_place_is_refused(self):
        self.got = dict(self.video)
        self.assertIsNone(reuse.check(self.out, self.video))
        self.got["start"] = 0.023
        self.assertIn("starts at", reuse.check(self.out, self.video))


class Clip(unittest.TestCase):
    """A 10 s film with 5.1 sound and subtitles, and a config folder of its own."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.td.cleanup)
        cls.d = d = Path(cls.td.name)
        env = mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": str(d / "cfg")})
        env.start()
        cls.addClassCleanup(env.stop)
        srt = d / "in.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nWhat the fuck?\n\n"
                       "2\n00:00:07,000 --> 00:00:08,000\nOh shit.\n", encoding="utf-8")
        cls.src = d / "film.mkv"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24000/1001:d=10",
             "-f", "lavfi", "-i", "aevalsrc=" + "|".join(f"0.2*sin({300 + 90 * k}*t)" for k in range(6))
             + ":c=5.1:s=48000:d=10", "-i", str(srt), "-map", "0:v", "-map", "1:a", "-map", "2:s", "-c:v", "libx264",
             "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "ac3", "-c:s", "srt",
             "-metadata:s:a:0", "language=eng", "-metadata:s:s:0", "language=eng", str(cls.src)], check=True, timeout=60)
        srt.unlink()

    def render(self, name, segs, src=None, **kw):
        rv = self.d / f"{name}.cleanfilter.json"
        rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved",
                                  "video": {"name": "film.mkv"}, "segments": copy.deepcopy(segs)}), encoding="utf-8")
        log = io.StringIO()
        kw = {"sound": "both", "encoder": "software", "snap": False, "cuts_default": "blank", **kw}
        res = render.render(src or self.src, rv, out=self.d / f"{name}.mkv", force=True, log=log, **kw)
        return self.d / f"{name}.mkv", res, log.getvalue()

    def assertSameFile(self, a, b):
        pa, pb = packets(a), packets(b)
        self.assertEqual(sorted(pa), sorted(pb))
        for i in pa:
            self.assertEqual(pa[i], pb[i], f"stream {i}")
        fa, fb = facts(a), facts(b)
        # the length label of the picture may differ by a rounded millisecond (the last frame's); nothing else
        va, vb = (f["streams"][0]["tags"].pop("DURATION") for f in (fa, fb))
        self.assertLessEqual(abs(float(va.split(":")[2]) - float(vb.split(":")[2])), 0.0011)
        self.assertEqual(fa["streams"], fb["streams"])
        da, db = (float(f["format"].pop("duration")) for f in (fa, fb))   # the same label for the whole file
        self.assertLessEqual(abs(da - db), 0.0011)
        for f in (fa, fb):
            f["format"].pop("bit_rate")   # size / duration
        # every packet is compared above; the container around them may take a few bytes more (8 seen once, ffmpeg 8 in CI)
        sa, sb = (int(f["format"].pop("size")) for f in (fa, fb))
        self.assertLessEqual(abs(sa - sb), 64)
        self.assertEqual(fa["format"], fb["format"])

    def check_reuse(self, name, first, then, src=None, **kw):
        """Render `first`, then `then` over it twice (reused) and once elsewhere (encoded): all the same file."""
        out, res, _ = self.render(name, first, src, **kw)
        self.assertFalse(res["picture_reused"])
        before = packets(out)
        for _ in range(2):   # twice: a slip of the picture would add up
            out, res, log = self.render(name, then, src, **kw)
            self.assertTrue(res["picture_reused"], log)
            self.assertIn("copying it from the existing clean copy", log)
            self.assertEqual(res["encoder"], "copy")
        full, res, log = self.render(name + "-full", then, src, **kw)
        self.assertFalse(res["picture_reused"])
        self.assertSameFile(out, full)
        after = packets(out)
        self.assertEqual([p["data_hash"] for p in before[0]], [p["data_hash"] for p in after[0]])
        self.assertNotEqual([p["data_hash"] for p in before[1]], [p["data_hash"] for p in after[1]])
        return out


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class SameAsFullRenderTests(Clip):
    def test_a_changed_mute_with_blanked_scene_and_card(self):
        out = self.check_reuse("cuts", [MUTE, BLANK, CARD], [MUTE, MUTE2, BLANK, CARD])
        srt = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(out), "-map", "0:s:0", "-f", "srt", "-"],
                             capture_output=True, text=True, check=True).stdout
        self.assertNotIn("shit", srt)

    def test_a_changed_mute_with_blur_and_a_bleep(self):
        self.check_reuse("blur", [MUTE, BLUR], [MUTE2, BLUR], bleep=True, sound="original")

    def test_a_film_whose_picture_starts_late(self):
        late = self.d / "late-src.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-itsoffset", "0.5", "-i", str(self.src), "-i",
                        str(self.src), "-map", "0:v", "-map", "1:a", "-c", "copy", str(late)], check=True, timeout=60)
        self.check_reuse("late", [MUTE, BLANK], [MUTE2, BLANK], src=late)

    def test_a_film_whose_sound_starts_late(self):
        late = self.d / "latea-src.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(self.src), "-itsoffset", "0.5", "-i",
                        str(self.src), "-map", "0:v", "-map", "1:a", "-c", "copy", str(late)], check=True, timeout=60)
        self.check_reuse("latea", [MUTE, BLANK], [MUTE2, BLANK], src=late, subtitles=False)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class OtherSourceTests(Clip):
    def test_a_transport_stream_that_does_not_start_at_zero(self):
        ts = self.d / "disc-src.ts"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(self.src), "-map", "0:v", "-map", "0:a",
                        "-c", "copy", str(ts)], check=True, timeout=60)
        self.assertGreater(float(media.probe(ts)["format"]["start_time"]), 1.0)
        self.check_reuse("disc", [MUTE, BLANK], [MUTE2, BLANK], src=ts)

    @unittest.skipUnless(HAVE_FFMPEG and "libx265" in subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout, "no libx265")
    def test_an_hdr_film_keeps_its_hdr_data(self):
        hdr = self.d / "hdr-src.mkv"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(self.src), "-map", "0:v", "-map", "0:a", "-c:a", "copy",
             "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
             "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
             "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
             "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", str(hdr)],
            check=True, timeout=60)
        out = self.check_reuse("hdr", [MUTE, BLANK], [MUTE2, BLANK], src=hdr)
        v = media.probe(out)["streams"][0]
        self.assertEqual((v["codec_name"], v["color_transfer"]), ("hevc", "smpte2084"))


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class EncodeAgainTests(Clip):
    def test_what_changes_the_picture_encodes_it_again(self):
        src = self.d / "own.mkv"
        shutil.copy2(self.src, src)
        first = [MUTE, BLANK]
        self.render("enc", first, src)

        def again(why, segs=first, **kw):
            out, res, log = self.render("enc", segs, src, **kw)
            self.assertFalse(res["picture_reused"])
            self.assertIn("encoding the picture again: " + why, log)
            return out
        again("the blanked scenes changed", [MUTE, {**BLANK, "end": 4.5}])
        again("the blanked scenes changed")                            # and back
        again("the picture profile changed", picture="1080p-sdr")
        out = again("the picture profile changed")
        again("asked for", full_encode=True)
        with open(out, "r+b") as f:                                    # the output was touched by something else
            f.seek(5000)
            f.write(b"tampered")
        os.utime(out, (1_000_000, 1_000_000))
        again("the existing clean copy is not the file this app wrote")
        os.utime(src, (2_000_000, 2_000_000))                          # the source was replaced
        again("the source film changed")
        self.assertTrue(self.render("enc", [MUTE2, BLANK], src)[1]["picture_reused"])

    def test_a_copy_that_comes_out_wrong_falls_back_to_a_full_encode(self):
        self.render("fall", [MUTE, BLANK])
        with mock.patch.object(reuse, "check", return_value="the picture starts at 1.000 s, not 0.000 s"):
            out, res, log = self.render("fall", [MUTE2, BLANK])
        self.assertFalse(res["picture_reused"])
        self.assertIn("encoding the picture again: the picture starts at 1.000 s", log)
        self.assertSameFile(out, self.render("fall-full", [MUTE2, BLANK])[0])

    def test_a_failed_render_leaves_the_old_copy_alone(self):
        out, _, _ = self.render("fail", [MUTE, BLANK])
        old = out.read_bytes()
        real = subprocess.run

        def run(cmd, *a, **k):   # the last step, writing the subtitles in, fails half way
            if cmd[0] == "ffmpeg" and str(cmd[-1]).endswith("done.mkv"):
                Path(cmd[-1]).write_bytes(b"half")
                raise subprocess.CalledProcessError(1, cmd)
            return real(cmd, *a, **k)
        with mock.patch.object(render.subprocess, "run", side_effect=run), self.assertRaises(subprocess.CalledProcessError):
            self.render("fail", [MUTE2, BLANK])
        self.assertEqual(out.read_bytes(), old)
        self.assertFalse(list(self.d.glob("cleanfilter-*")))
        self.assertTrue(self.render("fail", [MUTE2, BLANK])[1]["picture_reused"])

    def test_a_render_that_copies_the_source_picture_keeps_no_record(self):
        out, res, log = self.render("copy", [MUTE])
        self.assertEqual(res["notes"]["video"], "copy")
        self.assertNotIn(reuse._name(out), reuse._load())
        self.assertNotIn("[picture]", self.render("copy", [MUTE2])[2])


if __name__ == "__main__":
    unittest.main()
