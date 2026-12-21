import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cleanfilter import media  # noqa: E402


def a(codec, ch, br=0, **tags):
    d = {"codec_name": codec, "channels": ch, "bit_rate": str(br), "tags": tags, "disposition": {}}
    return d


class PickAudioTests(unittest.TestCase):
    def pick(self, streams):
        with mock.patch.object(media, "streams", return_value=streams):
            return media.pick_audio_stream("x.mkv")

    def test_single_or_first(self):
        self.assertEqual(self.pick([a("ac3", 6)]), 0)
        self.assertEqual(self.pick([a("truehd", 8, language="eng"), a("ac3", 6, language="eng")]), 0)

    def test_prefers_main_mix_over_odd_first_track(self):
        # Deadpool & Wolverine remux: 5.1 AC3 384k first, TrueHD 7.1 second, AC3 640k third
        self.assertEqual(self.pick([a("ac3", 6, 384000), a("truehd", 8), a("ac3", 6, 640000)]), 1)

    def test_skips_commentary_and_foreign(self):
        s = [a("ac3", 2, language="eng", title="Director's Commentary"), a("dts", 6, language="fre"),
             a("ac3", 6, language="eng")]
        self.assertEqual(self.pick(s), 2)


if __name__ == "__main__":
    unittest.main()
