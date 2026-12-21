"""Subtitle cleaning that follows the review: keep vs mute, matching tolerance, styles, grammar."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleanfilter import subclean, subtitles  # noqa: E402
from cleanfilter.subclean import (Cleaner, SubstitutionMap, add_suffix, clean_cues, match_case,  # noqa: E402
                                  style_for, tidy)
from cleanfilter.wordlist import DEFAULT_TIERS, WordList, normalize  # noqa: E402

WL = WordList.load(ROOT / "config" / "profanity.txt")
MAP = SubstitutionMap.load(ROOT / "config" / "subtitle-substitutions.txt")


def cue(a, b, text):
    return {"start": a, "end": b, "text": text}


def seg(a, b, action="mute", label=None, category="profanity", **kw):
    d = {"start": a, "end": b, "action": action, "category": category}
    if label is not None:
        d["label"] = label
    d.update(kw)
    return d


def run(cues, segs, style="stars", unmatched="mask"):
    out, stats = clean_cues(cues, segs, WL, style, MAP, unmatched)
    return [c["text"] for c in out], stats


class TestFollowsReview(unittest.TestCase):
    def test_mute_masks_keep_leaves(self):
        cues = [cue(10, 12, "This shit is great."), cue(20, 22, "Holy crap, a fucking dog.")]
        segs = [seg(10.4, 10.9, "keep", "shit"), seg(20.0, 20.8, "mute", "Holy crap,"),
                seg(21.0, 21.5, "keep", "fucking")]
        texts, st = run(cues, segs)
        self.assertEqual(texts, ["This shit is great.", "*****, a fucking dog."])
        self.assertEqual(st["kept_words"], 2)
        self.assertEqual(st["masked_words"], 1)
        self.assertEqual(st["unmatched_masked"], 0)

    def test_unmatched_listed_word(self):
        cues = [cue(10, 12, "Oh shit.")]
        self.assertEqual(run(cues, [])[0], ["Oh *****."])  # safe default: no segment -> masked
        self.assertEqual(run(cues, [], unmatched="keep")[0], ["Oh shit."])
        # a segment too far away does not count
        texts, st = run(cues, [seg(16.0, 16.5, "keep", "shit")])
        self.assertEqual(texts, ["Oh *****."])
        self.assertEqual(st["unmatched_masked"], 1)

    def test_timing_tolerance(self):
        # subtitle timing is approximate: a segment 1.5 s away still decides
        cues = [cue(10, 11, "Shit.")]
        self.assertEqual(run(cues, [seg(12.4, 12.8, "keep", "shit")])[0], ["Shit."])
        self.assertEqual(run(cues, [seg(8.0, 8.6, "keep", "shit")])[0], ["Shit."])

    def test_segment_covering_several_cues(self):
        # one merged segment "fuck, shit" spans the end of one cue and the start of the next
        cues = [cue(10, 11.0, "Well, fuck."), cue(11.1, 12, "Shit, shit!")]
        texts, _ = run(cues, [seg(10.5, 11.8, "mute", "fuck, shit")])
        self.assertEqual(texts, ["Well, *****.", "*****, *****!"])
        texts, st = run(cues, [seg(10.5, 11.8, "keep", "fuck, shit")])
        self.assertEqual(texts, ["Well, fuck.", "Shit, shit!"])
        self.assertEqual(st["kept_words"], 3)

    def test_nearest_segment_decides(self):
        c = [cue(10, 14, "Fuck this and fuck that.")]
        segs = [seg(10.0, 10.5, "mute", "fuck"), seg(12.4, 12.9, "keep", "fuck")]
        self.assertEqual(run(c, segs)[0], ["***** this and fuck that."])
        segs = [seg(10.0, 10.5, "keep", "fuck"), seg(12.4, 12.9, "mute", "fuck")]
        self.assertEqual(run(c, segs)[0], ["Fuck this and ***** that."])

    def test_comma_in_label_and_spelling_variants(self):
        c = [cue(10, 12, "Oh, God. What a shitswizzler.")]
        segs = [seg(10.0, 10.8, "keep", "Oh, God."), seg(11.0, 12.0, "keep", "shitswhizzler")]
        self.assertEqual(run(c, segs)[0], ["Oh, God. What a shitswizzler."])
        self.assertEqual(run(c, [seg(10.0, 10.8, "mute", "Oh, God.")])[0], ["*****. What a *****."])

    def test_label_forms(self):
        # whisper label "fuckin'" vs subtitle "fucking"; phrase label vs split tokens
        c = [cue(5, 7, "You fucking idiot."), cue(8, 10, "God damn it!")]
        segs = [seg(5.2, 5.8, "keep", "fuckin'"), seg(8.0, 9.0, "keep", "goddamn it")]
        self.assertEqual(run(c, segs)[0], ["You fucking idiot.", "God damn it!"])

    def test_manual_mute(self):
        # a manual mute with no label masks the words spoken inside it (listed or not)
        c = [cue(10, 14, "I really like your frickin hat")]
        texts, _ = run(c, [seg(12.6, 14.0, "mute", category="manual")])
        self.assertEqual(texts, ["I really like your ***** *****"])
        # a manual segment with a label masks that word even though it is not in the wordlist
        texts, _ = run(c, [seg(10.0, 14.0, "mute", "frickin", category="manual")])
        self.assertEqual(texts, ["I really like your ***** hat"])
        # manual keep / cut segments do nothing here
        self.assertEqual(run(c, [seg(10, 14, "cut", category="manual")])[0], [c[0]["text"]])

    def test_visual_segments_ignored(self):
        c = [cue(10, 12, "Shit.")]
        segs = [seg(9, 13, "keep", "shit", category="nudity"), seg(9, 13, "keep", category="sex scene")]
        self.assertEqual(run(c, segs)[0], ["*****."])

    def test_crude_sentence(self):
        c = [cue(10, 12, "Suck a cock."), cue(13, 15, "What the hell?")]
        segs = [seg(10.1, 11.9, "mute", "Suck a cock.", category="crude sentence")]
        texts, st = run(c, segs)
        self.assertEqual(texts, ["[...]", "What the *****?"])
        self.assertEqual(st["sentences_replaced"], 1)
        # kept crude sentence: the line stays, listed words inside still follow their own segments
        segs = [seg(10.1, 11.9, "keep", "Suck a cock.", category="crude sentence")]
        self.assertEqual(run(c[:1], segs)[0], ["***** a *****."])  # no word segments: masked
        segs += [seg(10.0, 10.6, "keep", "Suck"), seg(11.0, 11.9, "mute", "cock.")]
        self.assertEqual(run(c[:1], segs)[0], ["Suck a *****."])
        # small overlap does not blank a neighbouring cue; override text is used
        segs = [seg(11.8, 13.2, "mute", "x", category="crude sentence", subtitle_text="[rude joke]")]
        self.assertEqual(run(c, segs)[0], ["***** a *****.", "What the *****?"])
        segs = [seg(10, 12, "mute", "x", category="crude sentence", subtitle_text="[rude joke]")]
        self.assertEqual(run(c[:1], segs)[0], ["[rude joke]"])

    def test_override_text(self):
        c = [cue(10, 12, "Oh my God, look.")]
        texts, _ = run(c, [seg(10, 11, "mute", "Oh my God,", subtitle_text="Oh wow")], style="clean")
        self.assertEqual(texts, ["Oh wow, look."])
        texts, _ = run(c, [seg(10, 11, "mute", "Oh my God,", subtitle_text="")])
        self.assertEqual(texts, ["Look."])

    def test_tags_and_lines_kept(self):
        c = [cue(1, 3, "<i>Oh my God</i>, this\nshit!")]
        texts, st = run(c, [])
        self.assertEqual(texts, ["<i>*****</i>, this\n*****!"])
        self.assertEqual(st["masked_words"], 2)


class TestStyles(unittest.TestCase):
    CUES = [cue(1, 3, "What the fuck?"), cue(4, 6, "THIS IS FUCKING GREAT."), cue(7, 9, "Fuck!"),
            cue(10, 12, "You son of a bitch, fuck off."), cue(13, 15, "Damn, I'm not shitting you.")]

    def texts(self, style):
        return run(self.CUES, [], style=style)[0]

    def test_stars(self):
        self.assertEqual(self.texts("stars"), ["What the *****?", "THIS IS ***** GREAT.", "*****!",
                                               "You *****, ***** off.", "*****, I'm not ***** you."])

    def test_clean(self):
        self.assertEqual(self.texts("clean"), ["What the heck?", "THIS IS FREAKING GREAT.", "Heck!",
                                               "You son of a gun, buzz off.", "Darn, I'm not kidding you."])

    def test_playful(self):
        self.assertEqual(self.texts("playful"), ["What the french toast?", "THIS IS FUDGING GREAT.", "Fudge!",
                                                 "You son of a biscuit, buzz off.", "Dang, I'm not kidding you."])

    def test_remove(self):
        texts, st = run(self.CUES, [], style="remove")
        self.assertEqual(texts, ["What the?", "THIS IS GREAT.", "You, off.", "I'm not you."])
        self.assertEqual(st["cues_removed"], 1)

    def test_no_entry_falls_back_to_stars(self):
        self.assertEqual(run([cue(1, 2, "You twat.")], [], style="clean")[0], ["You *****."])

    def test_style_resolution(self):
        with mock.patch.dict(os.environ, {"CLEANFILTER_SUBTITLE_STYLE": ""}):
            self.assertEqual(style_for(None), "stars")
            self.assertEqual(style_for({"subtitles": {"style": "clean"}}), "clean")
            self.assertEqual(style_for({"subtitles": {"style": "clean"}}, "remove"), "remove")
            self.assertEqual(style_for({"subtitles": {"style": "bogus"}}), "stars")
        with mock.patch.dict(os.environ, {"CLEANFILTER_SUBTITLE_STYLE": "playful"}):
            self.assertEqual(style_for({}), "playful")
            self.assertEqual(style_for({"subtitles": {"style": "stars"}}), "stars")
        with self.assertRaises(ValueError):
            Cleaner([], WL, "bogus")


class TestGrammar(unittest.TestCase):
    def test_add_suffix(self):
        cases = {("darn", "ed"): "darned", ("fudge", "ing"): "fudging", ("fudge", "ed"): "fudged",
                 ("jerk", "s"): "jerks", ("witch", "es"): "witches", ("pee", "ing"): "peeing",
                 ("crud", "ing"): "crudding", ("heck", "er"): "hecker", ("jerk", "ers"): "jerkers",
                 ("dummy", "s"): "dummies", ("gosh darn", "ed"): "gosh darned", ("freak", "in"): "freakin"}
        for (w, s), want in cases.items():
            self.assertEqual(add_suffix(w, s), want, (w, s))

    def test_derived_forms(self):
        want = {"fuckers": "jerks", "fucked": "messed", "damned": "darned", "pissing": "peeing",
                "bitches": "witches", "sucks": "stinks", "sucked": "stunk", "sucking": "stinking",
                "assholes": "jerks", "asses": "butts", "motherfuckers": "jerks", "fuckin": "freakin",
                "dicks": "jerks", "bastards": "creeps"}
        for w, r in want.items():
            self.assertEqual(MAP.word(normalize(w)), r, w)
        self.assertEqual(MAP.word("fucking", playful=True), "fudging")
        self.assertEqual(MAP.word("motherfuckers", playful=True), "mother-truckers")
        self.assertIsNone(MAP.word("cunt"))

    def test_match_case(self):
        self.assertEqual(match_case("FUCK", "heck"), "HECK")
        self.assertEqual(match_case("Fuck", "heck"), "Heck")
        self.assertEqual(match_case("fuck", "heck"), "heck")
        self.assertEqual(match_case("I", "x"), "X")

    def test_parse(self):
        m = SubstitutionMap.parse("# c\nfoo = bar  # note\n[playful]\nfoo = baz\nbad line\nwhat the foo = huh\n")
        self.assertEqual(m.word("foo"), "bar")
        self.assertEqual(m.word("foo", True), "baz")
        self.assertEqual(m.phrase(("what", "the", "foo"), True), "huh")
        self.assertEqual(m.phrase(("what", "the", "foo")), None)

    def test_default_map_is_clean(self):
        """No replacement in the shipped map may itself be a default-tier wordlist word."""
        wl = WordList.load(ROOT / "config" / "profanity.txt", DEFAULT_TIERS)
        for sec, entries in MAP.sections.items():
            for key, rep in entries.items():
                toks = [normalize(t) for t in rep.replace("-", " ").split() if normalize(t)]
                for i in range(len(toks)):
                    self.assertIsNone(wl.match_at(toks, i), f"[{sec}] {' '.join(key)} = {rep}")

    def test_tidy(self):
        self.assertEqual(tidy("What the ?"), "What the?")
        self.assertEqual(tidy(", I said ,  no ."), "I said, no.")
        self.assertEqual(tidy("- !\nHello"), "Hello")
        self.assertEqual(tidy("<i>, hi</i>"), "<i>Hi</i>")
        self.assertEqual(tidy("Nine. ."), "Nine.")
        self.assertEqual(tidy("10! !"), "10!")
        self.assertEqual(tidy("Oh. you, Wade."), "Oh. You, Wade.")
        self.assertEqual(tidy(" it. I got this."), "It. I got this.")
        self.assertEqual(tidy("Wait... what?"), "Wait... what?")


class TestProcessSources(unittest.TestCase):
    def test_clean_before_retime(self):
        """Cleaning uses ORIGINAL times (review segments), then cues are retimed for cuts."""
        src = {"origin": "sidecar:x.srt", "language": "eng", "title": None, "forced": False, "default": False,
               "cues": [cue(5, 6, "Inside the cut, shit."), cue(20, 22, "Shit, it worked."),
                        cue(30, 32, "Kept shit here.")]}
        segs = [seg(20.0, 20.6, "mute", "shit"), seg(30.5, 31.2, "keep", "shit"),
                {"start": 4.0, "end": 8.0, "action": "cut", "category": "sex scene"}]
        cuts = [{"start": 4.0, "end": 8.0}]
        with mock.patch.object(subtitles, "collect_sources", return_value=([src], [])):
            sources, _ = subtitles.process_sources(Path("x.mkv"), cuts, WL, True, segments=segs, style="clean",
                                                   subs_map=MAP)
        cues = sources[0]["cues"]
        self.assertEqual([c["text"] for c in cues], ["Shoot, it worked.", "Kept shit here."])
        self.assertAlmostEqual(cues[0]["start"], 16.0)  # 20 - 4 s cut
        st = sources[0]["stats"]
        # the cue inside the cut was cleaned too (unmatched word) before retiming dropped it
        self.assertEqual((st["input_cues"], st["dropped_in_cut"], st["masked_words"], st["kept_words"]), (3, 1, 2, 1))
        self.assertEqual(st["style"], "clean")

    def test_no_mask(self):
        src = {"origin": "s", "language": None, "title": None, "forced": False, "default": False,
               "cues": [cue(1, 2, "Shit.")]}
        with mock.patch.object(subtitles, "collect_sources", return_value=([src], [])):
            sources, _ = subtitles.process_sources(Path("x.mkv"), [], None, False)
        self.assertEqual(sources[0]["cues"][0]["text"], "Shit.")


class TestAnalysisTrack(unittest.TestCase):
    def test_forced_track_not_used_for_cross_check(self):
        """Deadpool's first English text track is FORCED (1 cue); analysis must read a full one, and
        prefers the SDH one (closest to verbatim)."""
        from cleanfilter import profanity
        streams = [{"index": 11, "codec_name": "subrip", "tags": {"language": "eng", "title": "FORCED"}},
                   {"index": 12, "codec_name": "subrip", "tags": {"language": "eng"}},
                   {"index": 13, "codec_name": "subrip", "tags": {"language": "eng", "title": "SDH"}}]
        used = []

        def fake_run(cmd, check=True):
            used.append(cmd[cmd.index("-map") + 1])
            Path(cmd[-1]).write_text("1\n00:00:01,000 --> 00:00:02,000\nhi\n", encoding="utf-8")

        with mock.patch.object(profanity.media, "streams", return_value=streams), \
                mock.patch.object(profanity.subprocess, "run", side_effect=fake_run):
            profanity.extract_embedded(Path("x.mkv"))
        self.assertEqual(used, ["0:13"])
        self.assertTrue(profanity.is_forced({"disposition": {"forced": 1}}))


class TestRenderTiers(unittest.TestCase):
    def test_subclean_style_constants(self):
        self.assertEqual(subclean.STYLES, ("stars", "clean", "playful", "remove"))
        self.assertEqual(subclean.STAR_MASK, "*****")
        self.assertEqual(subclean.SENTENCE_MASK, "[...]")


if __name__ == "__main__":
    unittest.main()
