"""Tests for the whisper.cpp backend: JSON -> words mapping, backend choice, progress, compare."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from cleanfilter import devices, whispercpp
from cleanfilter.compare import compare, format_report
from cleanfilter.jobs import Job, JobQueue, whisper_band_progress
from cleanfilter.profanity import Word, choose_backend, match_words
from cleanfilter.wordlist import WordList


def tok(text, a, b, p=0.9):
    return {"text": text, "offsets": {"from": int(a * 1000), "to": int(b * 1000)}, "p": p, "t_dtw": -1}


def seg(a, b, text, tokens):
    return {"offsets": {"from": int(round(a * 1000)), "to": int(round(b * 1000))}, "text": text, "tokens": tokens}


# whisper-cli -ojf output WITHOUT vad: token offsets are on the original timeline
NOVAD = {"transcription": [
    seg(5.0, 8.0, " Oh my god, damn it.", [
        tok("[_BEG_]", 0, 0), tok(" Oh", 5.2, 5.5), tok(" my", 5.5, 5.8), tok(" god", 5.8, 6.2),
        tok(",", 6.2, 6.3), tok(" damn", 6.5, 6.9), tok(" it", 6.9, 7.1), tok(".", 7.1, 7.2),
        tok("[_TT_400]", 8, 8)]),
    seg(10.0, 12.0, " shit-faced dumbass", [
        tok(" sh", 10.0, 10.2), tok("it", 10.2, 10.4), tok("-", 10.4, 10.4), tok("faced", 10.4, 10.9),
        tok(" dumb", 11.0, 11.3), tok("ass", 11.3, 11.6)]),
]}

# whisper-cli -ojf -ml 1 -sow WITH vad: segment offsets are mapped to the original timeline,
# token offsets are on the shortened VAD timeline and must be ignored.
VAD = {"transcription": [
    seg(7.47, 7.60, "", [tok("[_BEG_]", 0, 0)]),
    seg(7.47, 8.95, " Oh", [tok(" Oh", 4.43, 4.56)]),
    seg(8.95, 9.11, " my", [tok(" my", 4.56, 4.72)]),
    seg(9.11, 9.50, " god,", [tok(" god", 4.72, 4.96, 0.7), tok(",", 4.96, 5.10)]),
    seg(15.0, 15.8, " shit-faced", [tok(" shit", 9.0, 9.2), tok("-", 9.2, 9.2), tok("faced", 9.2, 9.6, 0.5)]),
    seg(20.0, 20.9, " dumbass", [tok(" dumb", 12.0, 12.3), tok("ass", 12.3, 12.6)]),
]}


class TestJsonToWords(unittest.TestCase):
    def test_novad_token_grouping(self):
        words, transcript, method = whispercpp.words_from_json(NOVAD, vad=False)
        raw = [w[3] for w in words]
        self.assertEqual(raw, ["Oh", "my", "god,", "damn", "it.", "shit", "faced", "dumbass"])
        self.assertEqual(words[0][0], 5.2)
        self.assertEqual(words[2][3], "god,")
        self.assertAlmostEqual(words[2][2] and 1, 1)
        self.assertEqual(words[2][1], 6.3)  # comma attached to "god"
        self.assertEqual([w[2] for w in words], ["oh", "my", "god", "damn", "it", "shit", "faced", "dumbass"])
        # hyphen split shares the span
        self.assertAlmostEqual(words[5][0], 10.0)
        self.assertAlmostEqual(words[6][1], 10.9)
        self.assertEqual(len(transcript), 2)
        self.assertIn("token", method)

    def test_vad_uses_mapped_segment_times(self):
        words, transcript, method = whispercpp.words_from_json(VAD, vad=True)
        raw = [w[3] for w in words]
        self.assertEqual(raw, ["Oh", "my", "god,", "shit", "faced", "dumbass"])
        # "Oh" is mapped to 7.47-8.95 but a word cannot last 1.5 s: the end is capped (0.35 s + 0.1 s/letter)
        self.assertEqual(words[0][0], 7.47)
        self.assertAlmostEqual(words[0][1], 7.47 + 0.55)
        self.assertEqual((words[2][0], words[2][1]), (9.11, 9.50))
        self.assertAlmostEqual(words[2][4], 0.7)
        self.assertAlmostEqual(words[3][4], 0.5)
        self.assertIn("ml 1", method)

    def test_word_end_stretched_over_silence_is_capped(self):
        doc = {"transcription": [{"offsets": {"from": 3128870, "to": 3248120}, "text": " Fucking",
                                  "tokens": [{"text": " Fucking", "p": 0.9, "offsets": {"from": 0, "to": 1}}]}]}
        words, _, _ = whispercpp.words_from_json(doc, vad=True)
        self.assertEqual(len(words), 1)
        self.assertAlmostEqual(words[0][0], 3128.87)
        self.assertAlmostEqual(words[0][1] - words[0][0], 0.35 + 0.1 * len("fucking"))

    def test_matching_unchanged(self):
        wl = WordList.load()
        for doc, vad in ((NOVAD, False), (VAD, True)):
            tuples, _, _ = whispercpp.words_from_json(doc, vad=vad)
            words = [Word(a, b, n, r, p) for a, b, n, r, p in tuples]
            labels = [h["matched"] for h in match_words(words, wl, 0.08, 0.12)]
            self.assertIn("oh my god", labels)
            self.assertTrue(any(l.startswith("dumbass") for l in labels), labels)

    def test_model_names(self):
        self.assertEqual(whispercpp.model_filename("large-v3-turbo"), "ggml-large-v3-turbo.bin")
        self.assertEqual(whispercpp.model_filename("ggml-large-v3-turbo-q5_0.bin"), "ggml-large-v3-turbo-q5_0.bin")
        self.assertEqual(whispercpp.dtw_preset("large-v3-turbo-q8_0"), "large.v3.turbo")
        self.assertEqual(whispercpp.dtw_preset("small.en"), "small.en")


class TestBackendChoice(unittest.TestCase):
    def choose(self, gpu, cc, fw_cuda, exe, cuda_build, backend="auto"):
        with mock.patch.object(devices, "cuda_available", return_value=gpu), \
             mock.patch.object(devices, "compute_capability", return_value=cc), \
             mock.patch.object(devices, "whisper_cuda_available", return_value=fw_cuda), \
             mock.patch.object(whispercpp, "binary", return_value=exe), \
             mock.patch.object(whispercpp, "binary_info", return_value={"cuda_build": cuda_build, "vad": True}), \
             mock.patch.dict(os.environ, {"CLEANFILTER_WHISPER_BACKEND": ""}):
            return choose_backend(backend)

    def test_newer_gpu_prefers_faster_whisper_cuda(self):
        c = self.choose(True, (8, 6), True, "/usr/local/bin/whisper-cli", True)
        self.assertEqual((c["backend"], c["device"]), ("faster-whisper", "cuda"))

    def test_maxwell_uses_whispercpp_cuda(self):
        c = self.choose(True, (5, 2), False, "/usr/local/bin/whisper-cli", True)
        self.assertEqual((c["backend"], c["device"]), ("whispercpp", "cuda"))
        self.assertIn("5.2", c["reason"])

    def test_maxwell_without_whispercpp_falls_back_to_cpu(self):
        c = self.choose(True, (5, 2), False, None, False)
        self.assertEqual((c["backend"], c["device"]), ("faster-whisper", "cpu"))

    def test_no_gpu(self):
        c = self.choose(False, None, False, "/usr/local/bin/whisper-cli", True)
        self.assertEqual((c["backend"], c["device"]), ("faster-whisper", "cpu"))

    def test_forced(self):
        c = self.choose(True, (8, 6), True, "/x/whisper-cli", True, backend="whispercpp")
        self.assertEqual(c["backend"], "whispercpp")
        c = self.choose(True, (5, 2), False, "/x/whisper-cli", True, backend="faster-whisper")
        self.assertEqual((c["backend"], c["device"]), ("faster-whisper", "cpu"))


class TestProgress(unittest.TestCase):
    def test_band(self):
        self.assertEqual(whisper_band_progress(0, 100), 20.0)
        self.assertAlmostEqual(whisper_band_progress(50, 100), 37.5)
        self.assertEqual(whisper_band_progress(100, 100), 55.0)
        self.assertEqual(whisper_band_progress(150, 100), 55.0)
        self.assertEqual(whisper_band_progress(5, 0), 20.0)

    def test_job_progress_lines(self):
        q = JobQueue.__new__(JobQueue)  # no worker thread needed
        import threading
        q._lock = threading.Lock()
        job = Job(id="x", kind="analyze", video_id="v", video_path="/v", video_name="v", cmd=[])
        job.progress = 5.0
        q._update_progress(job, "[whisper] backend=whispercpp model=large-v3-turbo (reason)")
        self.assertEqual(job.stage, "profanity (whispercpp large-v3-turbo)")
        self.assertEqual(job.progress, 20.0)
        q._update_progress(job, "[whisper-progress] whisper.cpp large-v3-turbo 34:10 / 1:52:00 (2050.0/6720.0s)")
        self.assertEqual(job.stage, "profanity (whisper.cpp large-v3-turbo) 34:10 / 1:52:00")
        self.assertAlmostEqual(job.progress, 20 + 35 * 2050 / 6720, places=3)
        q._update_progress(job, "[whisper-progress] whisper.cpp large-v3-turbo 10:00 / 1:52:00 (600.0/6720.0s)")
        self.assertGreater(job.progress, 30.0)  # never goes backwards
        q._update_progress(job, "[profanity] v: 3 mute segments")
        self.assertEqual(job.progress, 55.0)


class TestCompare(unittest.TestCase):
    def test_compare(self):
        a = {"type": "profanity", "video": "m.mkv", "duration": 120.0, "elapsed_s": 30.0,
             "whisper": {"model": "small", "device": "cpu", "transcribe_s": 20.0},
             "segments": [{"start": 10.0, "end": 10.5, "label": "shit", "action": "mute"},
                          {"start": 50.0, "end": 50.6, "label": "damn", "action": "mute"},
                          {"start": 80.0, "end": 80.6, "label": "fuck", "action": "mute"}]}
        b = {"schema": "cleanfilter-review", "video": {"name": "m.mkv", "duration": 120.0},
             "analysis": {"elapsed_s": 40.0, "profanity": {"elapsed_s": 12.0},
                          "transcription": {"backend": "whisper.cpp", "model": "large-v3-turbo",
                                            "device": "cuda", "transcribe_s": 10.0}},
             "segments": [{"start": 10.2, "end": 10.6, "label": "Shit!", "category": "profanity", "action": "mute"},
                          {"start": 50.1, "end": 50.9, "label": "damn", "category": "profanity", "action": "mute"},
                          {"start": 100.0, "end": 100.4, "label": "bitch", "category": "profanity", "action": "mute"},
                          {"start": 80.0, "end": 82.0, "label": "nudity", "category": "nudity", "action": "blur"}]}
        r = compare(a, b)
        self.assertEqual(r["summary"]["matched"], 2)
        self.assertEqual([s["label"] for s in r["only_in_a"]], ["fuck"])
        self.assertEqual([s["label"] for s in r["only_in_b"]], ["bitch"])
        self.assertAlmostEqual(r["matched"][0]["start_delta"], 0.2)
        self.assertEqual(r["a"]["backend"], "faster-whisper")
        self.assertEqual(r["a"]["profanity_s_per_min"], 15.0)
        self.assertEqual(r["b"]["transcribe_s_per_min"], 5.0)
        self.assertEqual(r["b"]["analysis_s_per_min"], 20.0)
        txt = format_report(r)
        self.assertIn("only in B: 1", txt)


if __name__ == "__main__":
    unittest.main()

