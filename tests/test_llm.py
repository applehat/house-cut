"""The language-model client, its settings and the crude-line pass, against a local fake server."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cleanfilter import crude, crude_llm, llm  # noqa: E402
from cleanfilter.jobs import Job, JobQueue  # noqa: E402
from cleanfilter.web import WebSettings, create_app  # noqa: E402
from fake_llm import KEY, FakeLLM, flag_naughty, script_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MSG = [{"role": "user", "content": "say json"}]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf_llm_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = self.tmp / "cfg"
        p = mock.patch.dict(os.environ, {"CLEANFILTER_CONFIG": str(self.cfg), "CLEANFILTER_AUTO_THREAD": "0"})
        p.start()
        self.addCleanup(p.stop)
        for k in (llm.URL_ENV, llm.MODEL_ENV, llm.KEY_ENV):
            os.environ.pop(k, None)
        self.waits: list[float] = []

    def fake(self, *script, **kw) -> FakeLLM:
        f = FakeLLM(*script, **kw)
        self.addCleanup(f.close)
        return f

    def client(self, f: FakeLLM, **kw) -> llm.Client:
        return llm.Client(f.conn(), sleep=self.waits.append, **kw)

    def fails(self, kind: str, *script, **kw) -> llm.LLMError:
        f = self.fake(*script)
        with self.assertRaises(llm.LLMError) as cm:
            self.client(f, **kw).chat_json(MSG)
        self.assertEqual(cm.exception.kind, kind, str(cm.exception))
        self.assertNotIn(KEY, str(cm.exception))
        self.last = f
        return cm.exception


class TestClientBehaviour(Base):
    def test_good_reply_and_usage(self) -> None:
        f = self.fake('{"a": 1}')
        c = self.client(f)
        self.assertEqual(c.chat_json(MSG), {"a": 1})
        r = f.requests[0]
        self.assertEqual((r["_path"], r["model"], r["response_format"], r["stream"]),
                         ("/chat/completions", "m1", {"type": "json_object"}, False))
        self.assertEqual(f.auth, ["Bearer " + KEY])
        self.assertNotIn("max_tokens", r)       # refused by newer OpenAI models; DeepSeek has its own default
        self.assertEqual(c.usage, {"model": "m1", "requests": 1, "prompt_tokens": 100, "completion_tokens": 10,
                                   "cached_tokens": 40, "reasoning_tokens": 4})
        self.assertNotIn(KEY, repr(c))

    def test_no_key_sends_no_header(self) -> None:
        f = self.fake("{}")
        llm.Client(f.conn(key="")).chat_json(MSG)
        self.assertEqual(f.auth, [None])

    def test_malformed_then_good(self) -> None:
        f = self.fake("Sure! Here you go", "   ", '```json\n{"a": 2}\n```')
        c = self.client(f)
        self.assertEqual(c.chat_json(MSG), {"a": 2})
        self.assertEqual(c.usage["requests"], 3)    # tokens of bad replies count too
        self.fails("reply", "never json")
        self.assertEqual(len(self.last.requests), 3)

    def test_parse_json(self) -> None:
        self.assertEqual(llm.parse_json('<think>{"no": 1}</think>\n{"a": 1}'), {"a": 1})
        self.assertEqual(llm.parse_json('Here: {"a": 1} done'), {"a": 1})
        with self.assertRaises(ValueError):
            llm.parse_json("")

    def test_wrong_key_is_not_retried(self) -> None:
        e = self.fails("auth", {"status": 401, "body": {"error": {"message": f"bad key {KEY}"}}})
        self.assertIn("Check the key", str(e))
        self.assertTrue(e.fatal)
        self.assertEqual(len(self.last.requests), 1)

    def test_balance_and_model(self) -> None:
        self.assertIn("no balance", str(self.fails("balance", {"status": 402})))
        self.fails("model", {"status": 400, "body": {"error": {"message": "Model Not Exist"}}})
        self.fails("model", {"status": 404})
        self.fails("model", {"status": 302, "headers": {"Location": "http://example.invalid/"}})  # key not forwarded

    def test_429_then_success(self) -> None:
        f = self.fake({"status": 429, "headers": {"Retry-After": "7"}}, {"status": 429}, {"status": 503}, '{"ok": true}')
        said: list[str] = []
        self.assertEqual(self.client(f, say=said.append).chat_json(MSG), {"ok": True})
        self.assertEqual(self.waits[0], 7)
        self.assertTrue(3 <= self.waits[1] <= 5 and 6 <= self.waits[2] <= 10, self.waits)
        self.assertIn("HTTP 429", said[0])

    def test_gives_up(self) -> None:
        self.fails("rate", {"status": 429})
        self.assertEqual((len(self.last.requests), len(self.waits)), (5, 4))
        self.fails("server", {"finish": "insufficient_system_resource", "content": ""})

    def test_timeout(self) -> None:
        e = self.fails("timeout", {"sleep": 1.0, "content": "{}"}, read_timeout=0.1)
        self.assertEqual(len(self.last.requests), 2)
        self.assertIn("did not answer in time", str(e))

    def test_unreachable(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with self.assertRaises(llm.LLMError) as cm:
            llm.Client({"url": f"http://127.0.0.1:{port}", "model": "m", "key": KEY}, attempts=2,
                       sleep=self.waits.append).chat(MSG)
        self.assertEqual(cm.exception.kind, "network")

    def test_optional_fields_fall_back(self) -> None:
        def picky(body):
            for k in ("temperature", "response_format"):
                if k in body:
                    return {"status": 400, "body": {"error": {"message": f"'{k}' is not supported here"}}}
            return '{"a": 1}'
        f = self.fake(picky)
        c = self.client(f)
        c.chat_json(MSG)
        c.chat_json(MSG)
        self.assertEqual(len(f.requests), 4)    # two refusals, then remembered
        self.fails("request", {"status": 422, "body": {"detail": "always wrong"}})
        self.assertEqual(len(self.last.requests), 2)

    def test_balance(self) -> None:
        doc = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "4.2", "granted_balance": "0",
                                                        "topped_up_balance": "4.2"}]}
        f = self.fake("{}", balance=doc)
        c = self.client(f)
        self.assertIsNone(c.balance())      # a custom server: no such capability
        c.preset = llm.PRESETS["deepseek"]
        self.assertEqual(c.balance(), {"available": True, "balances": [{"currency": "USD", "total": "4.20"}]})
        f.balance = None
        self.assertIsNone(c.balance())


class TestSettings(Base):
    def test_not_configured_by_default(self) -> None:
        c = llm.load(self.cfg)
        self.assertEqual((c["configured"], c["url"], c["model"], c["preset"]),
                         (False, "https://api.deepseek.com", "deepseek-flash", "deepseek"))

    def test_urls(self) -> None:
        self.assertEqual(llm.clean_url(" https://api.deepseek.com/chat/completions/ "), "https://api.deepseek.com")
        self.assertEqual(llm.clean_url("http://box:11434/v1/"), "http://box:11434/v1")
        for bad in ("", "api.deepseek.com", "ftp://x", "https://k@x.com", "https://x.com/?key=1", "http://x y", "http://x:99999"):
            with self.assertRaises(ValueError, msg=bad):
                llm.clean_url(bad)

    def test_key_stays_with_its_server(self) -> None:
        llm.save(self.cfg, "https://api.deepseek.com", "deepseek-flash", KEY)
        llm.save(self.cfg, "https://api.deepseek.com/v1", "deepseek-v4-pro", "")    # same server: kept
        self.assertEqual(llm.load(self.cfg)["key"], KEY)
        self.assertEqual(llm.merge(self.cfg, "http://evil.example/v1", "m", "")["key"], "")
        self.assertEqual(llm.merge(self.cfg, "http://api.deepseek.com", "m", KEY)["key"], KEY)
        with self.assertRaises(ValueError):     # https -> http is another server: no silent plain-text key
            llm.merge(self.cfg, "http://api.deepseek.com", "m", "")
        with self.assertRaises(ValueError):
            llm.save(self.cfg, "https://api.deepseek.com", "m", "two words")

    def test_env(self) -> None:
        llm.save(self.cfg, "http://box/v1", "stored", KEY)
        with mock.patch.dict(os.environ, {llm.KEY_ENV: "sk-env"}):     # a key alone means DeepSeek
            c = llm.load(self.cfg)
            self.assertEqual((c["url"], c["model"], c["key"], c["source"]),
                             ("https://api.deepseek.com", "deepseek-flash", "sk-env", "env"))
        with mock.patch.dict(os.environ, {llm.URL_ENV: "http://other/v1", llm.MODEL_ENV: "x"}):
            c = llm.load(self.cfg)
            self.assertEqual((c["url"], c["key"], c["configured"]), ("http://other/v1", "", True))
        with mock.patch.dict(os.environ, {llm.MODEL_ENV: "only-model"}):
            self.assertEqual(llm.load(self.cfg)["model"], "only-model")
            self.assertEqual(llm.load(self.cfg)["key"], KEY)

    def test_usage_total(self) -> None:
        self.assertEqual(llm.usage_total(self.cfg)["requests"], 0)
        for _ in range(2):
            llm.record_usage(self.cfg, {"model": "m", "requests": 2, "prompt_tokens": 5, "completion_tokens": 1}, "crude lines")
        llm.record_usage(self.cfg, {"requests": 0}, "nothing")
        with open(self.cfg / "llm-usage.jsonl", "a") as f:
            f.write("broken\n")
        t = llm.usage_total(self.cfg)
        self.assertEqual((t["passes"], t["requests"], t["prompt_tokens"], t["completion_tokens"]), (2, 4, 10, 2))


class TestJudge(Base):
    def judge(self, texts, *script, **kw):
        f = self.fake(*script)
        self.log = io.StringIO()
        self.last = f
        return crude_llm.judge(texts, self.client(f), prompt="PROMPT", log=self.log, **kw)

    def test_whole_script_is_covered_with_overlap(self) -> None:
        texts = [f"line {i}" + (" NAUGHTY" if i in (0, 99, 100, 249) else "") for i in range(250)]
        texts[7] = ""
        v = self.judge(texts)
        self.assertEqual(sorted(v.flags), [0, 99, 100, 249])
        self.assertEqual((v.flags[0].score, v.flags[0].category, v.flags[0].reason), (0.9, "sexual", "a joke"))
        self.assertEqual(v.unread, set())
        sent = sorted([n for n, _ in script_lines(b)] for b in self.last.requests)
        self.assertEqual([(s[0], s[-1]) for s in sent], [(1, 112), (89, 212), (189, 250)])
        self.assertNotIn(8, sent[0])            # empty lines are not sent
        self.assertIn("json", self.last.requests[0]["messages"][0]["content"].lower())     # DeepSeek's JSON mode requires it
        self.assertIn("100% (250/250)", self.log.getvalue())

    def test_answers_are_validated(self) -> None:
        texts = ["one", "two rude words", "three", ""]
        rows = [{"n": 1, "words": "RUDE words!", "confidence": "80%", "category": "weird", "reason": "x\ny"},     # off by one
                {"n": 99}, {"n": 0}, {"n": 4}, {"x": 1}, "junk", {"n": "3", "confidence": None}]
        out, dropped = crude_llm.read_answer({"lines": rows}, texts, range(4))
        self.assertEqual({i: (f.score, f.category, f.reason) for i, f in out.items()},
                         {1: (0.8, "other", "x y"), 2: (0.7, "other", "")})
        self.assertEqual(dropped, 5)
        for bad in ({"a": 1}, "text", {"lines": [{"n": 99}]}):
            with self.assertRaises(ValueError):
                crude_llm.read_answer(bad, texts, range(4))
        self.assertEqual([crude_llm._confidence(x) for x in (90, 0.9, "90 %", 0, 250, "high")], [0.9, 0.9, 0.9, 0.0, 1.0, 0.7])

    def test_refused_line_is_isolated(self) -> None:
        def filtered(body):
            if any("FORBIDDEN" in t for _, t in script_lines(body)):
                return {"status": 400, "body": {"error": {"message": "Content Exists Risk"}}}
            return flag_naughty(body)
        texts = [f"line {i}" for i in range(40)]
        texts[5], texts[20] = "FORBIDDEN", "NAUGHTY"
        v = self.judge(texts, filtered, overlap=2)
        self.assertIn(20, v.flags)
        self.assertIn(5, v.refused)
        self.assertLessEqual(len(v.unread), 3)
        self.assertIn("refused by the provider", self.log.getvalue())

    def test_cut_off_answer_is_split(self) -> None:
        def short(body):
            return flag_naughty(body) if len(script_lines(body)) <= 30 else {"finish": "length", "content": '{"lines": [{"n'}
        v = self.judge([f"NAUGHTY {i}" for i in range(60)], short, overlap=1)
        self.assertEqual((len(v.flags), v.unread), (60, set()))

    def test_fatal_and_total_failure(self) -> None:
        with self.assertRaises(llm.LLMError) as cm:
            self.judge(["a"] * 1000, {"status": 401})
        self.assertEqual(cm.exception.kind, "auth")
        self.assertLessEqual(len(self.last.requests), 6)    # the other chunks are not tried
        with self.assertRaises(llm.LLMError):
            self.judge(["a", "b"], "not json")

    def test_prompt_file(self) -> None:
        p = crude_llm.load_prompt(ROOT / "config" / "crude-prompt.txt")
        self.assertTrue(p.startswith("You check the subtitles"))
        self.assertNotIn("#", p)
        self.cfg.mkdir()
        (self.cfg / "crude-prompt.txt").write_text("# note\nMine", encoding="utf-8")
        self.assertEqual(crude_llm.load_prompt(), "Mine")

    def test_an_unedited_copy_of_an_older_prompt_is_replaced(self) -> None:
        self.cfg.mkdir()
        own, old = self.cfg / "crude-prompt.txt", b"# old\nOld default\n"
        with mock.patch.object(crude_llm, "OLD_PROMPTS", {hashlib.sha256(old).hexdigest()}):
            own.write_bytes(old.replace(b"\n", b"\r\n"))       # saved on Windows, still the same text
            self.assertTrue(crude_llm.load_prompt().startswith("You check the subtitles"))
            self.assertEqual(own.read_bytes(), (ROOT / "config" / "crude-prompt.txt").read_bytes())
            own.write_bytes(old + b"and a line of my own\n")
            self.assertIn("a line of my own", crude_llm.load_prompt())


class Scorer:
    def __init__(self, fail=False):
        self.seen, self.fail = [], fail

    def score(self, texts):
        if self.fail:
            raise RuntimeError("offline")
        self.seen += texts
        return np.array([0.8 if "ZESTY" in t else 0.0 for t in texts])


class TestDetect(Base):
    CUES = [{"start": i * 3.0, "end": i * 3.0 + 2, "text": t} for i, t in enumerate(
        ["Hello there.", "NAUGHTY joke.", "ZESTY talk.", "Shit!", "Bye now."])]

    def detect(self, scorer=None, **kw):
        self.log = io.StringIO()
        return crude.detect(None, cues=self.CUES, scorer=scorer or Scorer(), log=self.log, wordlist=str(ROOT / "config" / "profanity.txt"),
                            terms=crude.Terms(ROOT / "config" / "crude-terms.txt"), **kw)

    def test_with_a_configured_model(self) -> None:
        f = self.fake()
        llm.save(self.cfg, f.url, "m1", KEY)
        sc = Scorer()
        res = self.detect(sc)
        self.assertEqual([(s["label"], s["action"]) for s in res["segments"]], [("NAUGHTY joke.", "mute")])
        c = res["segments"][0]["crude"]
        self.assertEqual((c["why"], c["category"], c["judge"]), ("a joke", "sexual", "m1"))
        self.assertEqual(sc.seen, [])       # the local filter has nothing left to do
        self.assertEqual(res["info"]["llm"]["usage"]["prompt_tokens"], 100)
        self.assertEqual(llm.usage_total(self.cfg)["prompt_tokens"], 100)
        self.assertNotIn(KEY, self.log.getvalue() + json.dumps(res))

    def test_not_configured_sends_nothing_and_says_so(self) -> None:
        res = self.detect()
        self.assertEqual([s["label"] for s in res["segments"]], ["ZESTY talk."])
        self.assertIn("no language model is configured, so the weaker local filter was used", self.log.getvalue())
        self.assertEqual((res["info"]["judge"], res["info"]["llm_not_used"]), ("local filter", "not set up"))

    def test_wrong_key_falls_back_loudly(self) -> None:
        f = self.fake({"status": 401})
        llm.save(self.cfg, f.url, "m1", KEY)
        res = self.detect()
        self.assertEqual([s["label"] for s in res["segments"]], ["ZESTY talk."])
        self.assertIn("refused the API key", res["info"]["llm_not_used"])
        job = Job(id="1", kind="analyze", video_id="v", video_path="x", video_name="x", cmd=[])
        for ln in self.log.getvalue().splitlines():
            JobQueue._update_progress(mock.Mock(_lock=mock.MagicMock()), job, ln)
        self.assertIn("refused the API key", job.summary()["warning"])

    def test_no_llm_switch(self) -> None:
        f = self.fake()
        llm.save(self.cfg, f.url, "m1", KEY)
        self.detect(use_llm=False)
        self.assertEqual(f.requests, [])

    def test_missing_local_model_keeps_the_answers(self) -> None:
        f = self.fake(lambda b: {"status": 400, "body": {"error": {"message": "Content Exists Risk"}}}
                      if any("Hello" in t for _, t in script_lines(b)) else flag_naughty(b))
        llm.save(self.cfg, f.url, "m1", KEY)
        res = self.detect(Scorer(fail=True))
        self.assertIn(("NAUGHTY joke.", "mute"), [(s["label"], s["action"]) for s in res["segments"]])
        self.assertIn(("Hello there.", "keep"), [(s["label"], s["action"]) for s in res["segments"]])   # refused: for review
        self.assertIn("local filter is not available", self.log.getvalue())

    def test_swearing_is_added_only_where_nothing_mutes_it(self) -> None:
        # line 2 (3-5 s): an invented swear word; line 3 (6-8 s): swearing the language pass already mutes
        f = self.fake(json.dumps({"lines": [
            {"n": 2, "words": "NAUGHTY", "category": "swearing", "confidence": 90, "reason": "invented swear word"},
            {"n": 3, "words": "ZESTY", "category": "swearing", "confidence": 90, "reason": "swear word"}]}))
        llm.save(self.cfg, f.url, "m1", KEY)
        res = self.detect(words_muted=True, muted_spans=[(6.6, 6.9)], clock_offsets={0: 0.0})
        self.assertEqual([s["label"] for s in res["segments"]], ["NAUGHTY joke."])
        self.assertEqual(res["segments"][0]["crude"]["category"], "swearing")
        sw = res["info"]["swearing"]
        self.assertEqual((sw["flagged"], sw["already_muted"], sw["added"]), (2, 1, 1))
        self.assertEqual(sw["unlisted_words"], ["naughty"])

    def test_a_rewritten_line_is_not_asked_for_and_ignored(self) -> None:
        # a prompt file from an earlier version may still get one
        f = self.fake(json.dumps({"lines": [
            {"n": 2, "words": "NAUGHTY", "category": "sexual", "confidence": 90, "reason": "r", "clean": "Silly joke."},
            {"n": 3, "words": "ZESTY", "category": "sexual", "confidence": 90, "reason": "r", "clean": {"x": 1}}]}))
        llm.save(self.cfg, f.url, "m1", KEY)
        res = self.detect()
        self.assertEqual([(s["label"], s["action"], s["crude"]["words"]) for s in res["segments"]],
                         [("NAUGHTY joke.", "mute", "NAUGHTY"), ("ZESTY talk.", "mute", "ZESTY")])
        self.assertNotIn("Silly", json.dumps(res))
        self.assertTrue(all("clean" not in s["crude"] for s in res["segments"]))
        self.assertNotIn("rewrit", f.requests[0]["messages"][0]["content"])

    def test_a_term_with_an_innocent_meaning_is_left_to_the_model(self) -> None:
        cues = [{"start": 0.0, "end": 2.0, "text": "Anchovies in virgin olive oil."}, {"start": 3.0, "end": 5.0, "text": "A blowjob joke."}]
        f = self.fake(json.dumps({"lines": []}))
        llm.save(self.cfg, f.url, "m1", KEY)
        with mock.patch.object(self, "CUES", cues):
            self.assertEqual([s["label"] for s in self.detect()["segments"]], ["A blowjob joke."])
            self.assertEqual(len(self.detect(use_llm=False)["segments"]), 2)    # without the model a person looks

    def test_lines_of_only_listed_words(self) -> None:
        f = self.fake(json.dumps({"lines": [{"n": 4, "confidence": 95}, {"n": 2, "confidence": 30}]}))
        llm.save(self.cfg, f.url, "m1", KEY)
        self.assertEqual([s["label"] for s in self.detect()["segments"]], ["NAUGHTY joke.", "Shit!"])
        res = self.detect(words_muted=True)     # the language pass mutes "Shit!" itself
        self.assertEqual([(s["label"], s["action"], s["confirmed"]) for s in res["segments"]], [("NAUGHTY joke.", "keep", False)])


class TestApi(Base):
    def setUp(self) -> None:
        super().setUp()
        (self.tmp / "lib").mkdir()
        self.api = TestClient(create_app(WebSettings(libraries=[self.tmp / "lib"])))

    def test_save_test_and_secrecy(self) -> None:
        f = self.fake('{"ok": true}')
        seen = []

        def call(method, path, **kw):
            r = self.api.request(method, path, **kw)
            seen.append(r.text)
            return r
        self.assertEqual(call("GET", "/api/llm").json()["key"], "not set")
        body = {"url": f.url, "model": "m1", "key": KEY}
        r = call("POST", "/api/llm/test", json=body).json()         # before saving
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["tokens"], r["usage"]["requests"]), (110, 1))
        d = call("PUT", "/api/llm", json=body).json()
        self.assertEqual((d["key"], d["configured"], d["preset"]), ("set", True, "custom"))
        self.assertTrue(call("POST", "/api/llm/test", json=dict(body, key="")).json()["ok"])        # the saved key
        self.assertEqual(f.auth, ["Bearer " + KEY] * 2)
        self.assertEqual(call("GET", "/api/llm/balance").json(), {"balance": None})
        call("PUT", "/api/llm", json={"url": "nonsense", "model": 5, "key": {"k": KEY}})
        call("PUT", "/api/llm", json={"key": KEY})
        call("POST", "/api/llm/test", json={"url": f.url, "key": [KEY]})
        self.assertNotIn(KEY, "".join(seen))
        if os.name == "posix":
            self.assertEqual(llm.settings_path(self.cfg).stat().st_mode & 0o777, 0o600)
        self.assertEqual(call("DELETE", "/api/llm").json()["configured"], False)
        self.assertFalse(llm.settings_path(self.cfg).exists())

    def test_wrong_key(self) -> None:
        f = self.fake({"status": 401, "body": {"error": {"message": "Authentication Fails"}}})
        r = self.api.post("/api/llm/test", json={"url": f.url, "model": "m", "key": KEY}).json()
        self.assertEqual((r["ok"], r["kind"]), (False, "auth"))

    def test_env_wins(self) -> None:
        f = self.fake('{"ok": true}')
        with mock.patch.dict(os.environ, {llm.URL_ENV: f.url, llm.MODEL_ENV: "em", llm.KEY_ENV: KEY}):
            self.assertTrue(self.api.get("/api/llm").json()["env_overrides"])
            self.assertEqual(self.api.put("/api/llm", json={"url": f.url, "model": "x"}).status_code, 409)
            self.assertTrue(self.api.post("/api/llm/test", json={}).json()["ok"])
        self.assertEqual(f.requests[0]["model"], "em")


class TestCrudeTry(Base):
    def test_a_try_flags_lines_and_leaves_the_review_alone(self) -> None:
        lib = self.tmp / "lib"
        lib.mkdir()
        (lib / "F (2001).mkv").write_bytes(b"x" * 100)
        c = TestClient(create_app(WebSettings(libraries=[lib])))
        vid = c.get("/api/library").json()["items"][0]["id"]
        url = f"/api/media/{vid}/crude-try"
        self.assertEqual(c.post(url, json={}).status_code, 400)     # no language model
        f = self.fake()
        llm.save(self.cfg, f.url, "m1", KEY)
        cues = [{"start": 0, "end": 1, "text": "Hello."}, {"start": 1, "end": 2, "text": "NAUGHTY joke."}]
        with mock.patch("cleanfilter.scenes._subtitle_sources", return_value=[{"forced": False, "cues": cues}]) as read:
            r = c.post(url, json={"system": "My own words"}).json()
            c.post(url, json={})
        self.assertEqual((r["texts"], [x["line"] for x in r["flags"]]), (["Hello.", "NAUGHTY joke."], [1]))
        self.assertEqual(read.call_count, 1)        # the subtitles are kept for the next try
        sent = [b["messages"][0]["content"] for b in f.requests]
        self.assertEqual(sent[0], "My own words")
        self.assertIn("You check the subtitles", sent[-1])
        self.assertEqual([p.name for p in lib.iterdir()], ["F (2001).mkv"])


class TestJobs(Base):
    def test_usage_is_summed(self) -> None:
        job = Job(id="1", kind="analyze", video_id="v", video_path="x", video_name="x", cmd=[])
        q = mock.Mock(_lock=mock.MagicMock())
        for _ in range(2):
            JobQueue._update_progress(q, job, '[llm-usage] {"model": "m", "requests": 1, "prompt_tokens": 7}')
        JobQueue._update_progress(q, job, "[llm-usage] junk")
        self.assertEqual(job.summary()["llm_usage"], {"model": "m", "requests": 2, "prompt_tokens": 14})


if __name__ == "__main__":
    unittest.main()
