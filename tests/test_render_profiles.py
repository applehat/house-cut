"""Picture and sound profiles of the clean edition, and cuts that blank the picture instead of splicing."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from cleanfilter import media, render

HAVE_FFMPEG = bool(shutil.which("ffmpeg"))
UHD_HDR = {"width": 3840, "height": 2160, "color_transfer": "smpte2084", "pix_fmt": "yuv420p10le"}
HD_SDR = {"width": 1920, "height": 800, "color_transfer": "bt709", "pix_fmt": "yuv420p"}


class PicturePlanTests(unittest.TestCase):
    def test_4k_hdr_to_1080p_sdr(self):
        p = render.picture_plan(UHD_HDR, "1080p-sdr")
        self.assertTrue(p["reencode"])
        self.assertIn("zscale=w=1920:h=1080", p["filters"][0])
        self.assertIn("tonemap", p["filters"][1])
        self.assertIn("bt709", p["tags"])
        self.assertEqual(p["quality"], render.PICTURE_QUALITY["1080p-sdr"])

    def test_a_source_that_already_fits_is_left_alone(self):
        for pic in ("1080p-sdr", "4k-sdr", "4k-hdr", "original"):
            self.assertFalse(render.picture_plan(HD_SDR, pic)["reencode"], pic)
        self.assertFalse(render.picture_plan(UHD_HDR, "original")["reencode"])

    def test_wide_and_tall_pictures_keep_their_shape(self):
        wide = render.picture_plan({"width": 3840, "height": 1600, "color_transfer": "bt709"}, "1080p-sdr")
        self.assertEqual(wide["filters"], ["scale=1920:800:flags=bicubic"])
        tall = render.picture_plan({"width": 2880, "height": 2160, "color_transfer": "bt709"}, "1080p-sdr")
        self.assertEqual(tall["filters"], ["scale=1440:1080:flags=bicubic"])

    def test_4k_profiles(self):
        self.assertEqual(len(render.picture_plan(UHD_HDR, "4k-sdr")["filters"]), 1)       # tone-map only
        hdr = render.picture_plan(UHD_HDR, "4k-hdr")
        self.assertTrue(hdr["reencode"])
        self.assertEqual((hdr["filters"], hdr["tags"]), ([], []))

    def test_quality_replaces_the_encoders_own(self):
        self.assertEqual(render._with_quality(["-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"], 24),
                         ["-preset", "p5", "-rc", "vbr", "-cq", "24", "-b:v", "0"])
        self.assertEqual(render._with_quality(["-crf", "18"], None), ["-crf", "18"])


class SoundOutputTests(unittest.TestCase):
    def out(self, ch, sound, label="[am0]", codec="truehd"):
        return render.sound_outputs(1, label, "[0:a:1]", {"channels": ch, "codec_name": codec}, sound, ".mkv", "sp0")

    def test_surround_71_becomes_one_51_track_after_the_mutes(self):
        stmts, outs = self.out(8, "5.1")
        self.assertEqual(stmts, ["[am0]aformat=channel_layouts=5.1[sp0o0]"])
        self.assertEqual(outs, [{"map": "[sp0o0]", "codec": ["ac3", "640k"], "title": "5.1"}])

    def test_both_gives_two_tracks_from_one_muted_track(self):
        stmts, outs = self.out(8, "both")
        self.assertIn("asplit=2", stmts[0])
        self.assertEqual([(o["title"], o["codec"][0]) for o in outs], [("Stereo", "aac"), ("5.1", "ac3")])   # stereo first: the default track
        self.assertIn("pan=stereo|c0=FL+FC+0.5*SL|c1=FR+FC+0.5*SR", stmts[1])     # dialogue at full level
        self.assertIn("alimiter", stmts[1])

    def test_an_untouched_51_track_is_copied(self):
        stmts, outs = self.out(6, "5.1", label=None, codec="ac3")
        self.assertEqual((stmts, outs), ([], [{"map": "0:a:1", "codec": ["copy", None], "title": None}]))

    def test_stereo_sources_stay_as_they_are(self):
        _stmts, outs = self.out(2, "both", label=None, codec="aac")
        self.assertEqual(outs, [{"map": "0:a:1", "codec": ["copy", None], "title": None}])


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not installed")
class BlankedSceneTests(unittest.TestCase):
    def test_a_blanked_cut_keeps_the_length_and_goes_black_and_silent(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src, out = d / "v.mkv", d / "o.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=8",
                            "-f", "lavfi", "-i", "sine=frequency=500:duration=8", "-c:v", "libx264", "-c:a", "aac",
                            str(src)], check=True)
            rv = d / "v.cleanfilter.json"
            rv.write_text(json.dumps({"schema": "cleanfilter-review", "version": 1, "status": "approved", "video": {},
                                      "segments": [{"id": "s0001", "start": 3.0, "end": 5.0, "action": "cut",
                                                    "category": "sex scene"}]}))
            res = render.render(src, rv, out=out, cuts_default="blank", encoder="software", subtitles=False, log=io.StringIO())
            self.assertEqual((res["blanks"], res["skips"]), (1, 0))
            self.assertAlmostEqual(media.duration(out), 8.0, delta=0.3)       # nothing was spliced out

            def luma(t):
                raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1",
                                      "-vf", "scale=16:9,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
                return sum(raw) / max(1, len(raw))

            def loud(t):
                r = subprocess.run(["ffmpeg", "-v", "info", "-ss", str(t), "-t", "0.8", "-i", str(out), "-vn", "-af",
                                    "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
                return float(r.split("mean_volume:")[1].split("dB")[0])

            self.assertLess(luma(4.0), 30)
            self.assertGreater(luma(1.0), 60)
            self.assertLess(loud(3.6), -70)
            self.assertGreater(loud(1.0), -40)
            # the same cut spliced out, as before
            out2 = d / "o2.mkv"
            res2 = render.render(src, rv, out=out2, cuts_default="splice", encoder="software", subtitles=False, log=io.StringIO())
            self.assertEqual((res2["blanks"], res2["skips"]), (0, 1))
            self.assertGreater(abs(media.duration(out2) - 8.0), 0.5)   # shorter, or longer by its card


if __name__ == "__main__":
    unittest.main()


class GpuPictureTests(unittest.TestCase):
    def test_nvidia_route_scales_and_tone_maps_on_the_card(self):
        pic = render.picture_plan(UHD_HDR, "1080p-sdr")
        opts, f = render.gpu_picture(pic, {"opencl": "0.0"})
        self.assertEqual(opts[:4], ["-init_hw_device", "opencl=ocl:0.0", "-filter_hw_device", "ocl"])
        self.assertEqual(opts[4:], ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
        self.assertEqual(f[0], "scale_cuda=1920:1080:format=p010le")
        self.assertIn("tonemap_opencl", f[4])
        self.assertEqual(f[-1], "format=nv12")

    def test_no_opencl_means_no_gpu_tone_map(self):
        self.assertIsNone(render.gpu_picture(render.picture_plan(UHD_HDR, "1080p-sdr"), {"opencl": None}))

    def test_sdr_downscale_needs_no_opencl(self):
        pic = render.picture_plan({"width": 3840, "height": 2160, "color_transfer": "bt709", "pix_fmt": "yuv420p"}, "1080p-sdr")
        opts, f = render.gpu_picture(pic, {"opencl": None})
        self.assertEqual(opts, ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
        self.assertEqual(f, ["scale_cuda=1920:1080:format=nv12", "hwdownload", "format=nv12"])

    def test_only_nvenc_gets_the_gpu_route(self):
        from cleanfilter import encoders
        self.assertIsNone(encoders.gpu_convert({"encoder": "libx265"}))
        self.assertIsNone(encoders.gpu_convert({"encoder": "hevc_qsv"}))
