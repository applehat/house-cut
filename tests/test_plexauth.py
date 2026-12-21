"""Sign in with Plex: PIN flow, server pick, token storage and secrecy, path mapping. All HTTP is mocked."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient  # noqa: E402

from cleanfilter import plexauth  # noqa: E402
from cleanfilter.web import WebSettings, create_app  # noqa: E402
from fake_plex import ACCOUNT_TOKEN, MACHINE_ID, SERVER_TOKEN, FakePlex  # noqa: E402


class PlexTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cf_plexauth_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = self.tmp / "cfg"
        for k, v in {"CLEANFILTER_CONFIG": str(self.cfg), "CLEANFILTER_AUTO_THREAD": "0"}.items():
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)
        for k in ("PLEX_URL", "PLEX_TOKEN"):
            old = os.environ.pop(k, None)
            if old is not None:
                self.addCleanup(os.environ.__setitem__, k, old)
        self.fake = FakePlex()
        self.auth = plexauth.PlexAuth(lambda: self.cfg, self.fake.http)


class TestFlow(PlexTestBase):
    def test_pin_request_and_auth_url(self) -> None:
        res = self.auth.start()
        method, url, headers = self.fake.calls[0]
        self.assertEqual((method, url), ("POST", "https://plex.tv/api/v2/pins?strong=true"))
        self.assertEqual(headers["X-Plex-Product"], "Plex Clean Filter")
        self.assertTrue(res["auth_url"].startswith("https://app.plex.tv/auth#?clientID="))
        self.assertIn("code=ABCD1234", res["auth_url"])
        self.assertIn("context%5Bdevice%5D%5Bproduct%5D=Plex%20Clean%20Filter", res["auth_url"])

    def test_client_id_is_stable_and_random(self) -> None:
        a = self.auth.client_id()
        self.assertGreaterEqual(len(a), 16)
        self.assertEqual(a, plexauth.PlexAuth(lambda: self.cfg, self.fake.http).client_id())
        other = plexauth.PlexAuth(lambda: self.tmp / "cfg2", self.fake.http)
        self.assertNotEqual(a, other.client_id())

    def test_poll_waits_then_signs_in_and_lists_only_servers(self) -> None:
        self.auth.start()
        self.assertEqual(self.auth.poll()["state"], "waiting")
        res = self.auth.poll()
        self.assertEqual((res["state"], res["account"]), ("signed_in", "alice"))
        servers = self.auth.servers()
        self.assertEqual([s["name"] for s in servers], ["Test Server"])  # the "client" device is not a server
        conns = servers[0]["connections"]
        self.assertTrue(conns[0]["local"])  # local first, relay last
        self.assertTrue(conns[-1]["relay"])
        self.assertNotIn("access_token", json.dumps(servers))

    def test_pin_expiry(self) -> None:
        now = [1000.0]
        auth = plexauth.PlexAuth(lambda: self.cfg, self.fake.http, clock=lambda: now[0])
        auth.start()
        now[0] += 3600
        self.assertEqual(auth.poll()["state"], "expired")
        self.assertEqual(auth.poll()["state"], "none")

    def test_choose_stores_server_token_not_account_token(self) -> None:
        self.auth.start(); self.auth.poll(); self.auth.poll()
        st = self.auth.choose(MACHINE_ID, connection_index=0)
        stored = json.loads((self.cfg / "plex-connection.json").read_text())
        self.assertEqual(stored["token"], SERVER_TOKEN)
        self.assertNotIn(ACCOUNT_TOKEN, json.dumps(stored))
        self.assertEqual(stored["url"], "http://192.168.1.50:32400")
        self.assertEqual((st["account"], st["server_name"], st["source"]), ("alice", "Test Server", "stored"))
        self.assertNotIn(SERVER_TOKEN, json.dumps(st))
        self.assertFalse(st["choosing_server"])  # the account token was dropped
        with self.assertRaises(plexauth.PlexAuthError):
            self.auth.choose(MACHINE_ID, connection_index=0)

    def test_typed_url_and_wrong_server_and_down(self) -> None:
        self.auth.start(); self.auth.poll(); self.auth.poll()
        self.fake.down = True
        with self.assertRaises(plexauth.PlexAuthError) as cm:
            self.auth.choose(MACHINE_ID, url="http://nas:32400")
        self.assertNotIn(SERVER_TOKEN, str(cm.exception))
        self.fake.down = False
        with self.assertRaises(plexauth.PlexAuthError):
            self.auth.choose(MACHINE_ID, url="nas:32400")
        self.assertIsNone(plexauth.load_connection(self.cfg))
        self.auth.choose(MACHINE_ID, url="http://nas:32400/")
        self.assertEqual(plexauth.load_connection(self.cfg)["url"], "http://nas:32400")

    def test_sign_out_forgets_everything(self) -> None:
        self.auth.start(); self.auth.poll(); self.auth.poll()
        self.auth.choose(MACHINE_ID, connection_index=0)
        st = self.auth.sign_out()
        self.assertFalse((self.cfg / "plex-connection.json").exists())
        self.assertEqual((st["signed_in"], st["source"]), (False, None))

    def test_token_file_permissions(self) -> None:
        self.auth.start(); self.auth.poll(); self.auth.poll()
        self.auth.choose(MACHINE_ID, connection_index=0)
        if os.name != "nt":
            self.assertEqual((self.cfg / "plex-connection.json").stat().st_mode & 0o777, 0o600)

    def test_env_takes_precedence(self) -> None:
        self.auth.start(); self.auth.poll(); self.auth.poll()
        self.auth.choose(MACHINE_ID, connection_index=0)
        os.environ["PLEX_URL"], os.environ["PLEX_TOKEN"] = "http://env:32400/", "ENVTOKEN123456"
        self.addCleanup(os.environ.pop, "PLEX_URL", None)
        self.addCleanup(os.environ.pop, "PLEX_TOKEN", None)
        st = self.auth.status()
        self.assertEqual((st["source"], st["env_overrides"], st["server_url"]), ("env", True, "http://env:32400"))
        from cleanfilter import plex
        self.assertEqual(plex.plex_config(), ("http://env:32400", "ENVTOKEN123456"))


class TestPathMap(unittest.TestCase):
    def test_translate(self) -> None:
        rows = [{"plex": "/data/movies", "local": "/media/Movies"}, {"plex": "/data", "local": "/other"}]
        self.assertEqual(plexauth.to_local("/data/movies/A/a.mkv", rows), "/media/Movies/A/a.mkv")
        self.assertEqual(plexauth.to_local("/data/tv/x.mkv", rows), "/other/tv/x.mkv")
        self.assertEqual(plexauth.to_plex("/media/Movies/A/a.mkv", rows), "/data/movies/A/a.mkv")
        self.assertEqual(plexauth.to_local("/elsewhere/a.mkv", rows), "/elsewhere/a.mkv")

    def test_rating_lookup_uses_map(self) -> None:
        from cleanfilter.ratings import PlexIndex
        idx = PlexIndex({"files": [{"file": "/data/movies/A/a.mkv", "raw": "R", "kind": "movie"},
                                   {"file": "/data/old/A/a.mkv", "raw": "PG", "kind": "movie"}]},
                        [{"plex": "/data/movies", "local": "/media/Movies"}])
        self.assertEqual(idx.match(Path("/media/Movies/A/a.mkv"))[0], "R")  # tie broken by the mapped prefix

    def test_scan_trigger_translates_local_to_plex_path(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="cf_map_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        os.environ["CLEANFILTER_CONFIG"] = str(tmp)
        self.addCleanup(os.environ.pop, "CLEANFILTER_CONFIG", None)
        plexauth.save_path_map(tmp, [{"plex": "/data/movies", "local": "/media/Movies"}])
        fake = FakePlex()
        refreshed = []
        import urllib.request
        from unittest import mock

        class Resp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"MediaContainer": {"Directory": [
                {"key": "1", "type": "movie", "title": "Movies", "Location": [{"path": "/data/movies"}]}]}}).encode()
        def fake_open(req, timeout=0):
            refreshed.append(req.full_url)
            return Resp()
        from cleanfilter import plex
        with mock.patch.object(urllib.request, "urlopen", fake_open):
            plex.trigger_scan("/media/Movies/A/a.mkv", "http://x:1", "tok123456")
        self.assertTrue(any("path=/data/movies/A" in u for u in refreshed), refreshed)
        del fake


class TestConnectionTest(PlexTestBase):
    def _run(self, roots, rows=(), files=None, sections=None, samples=()):
        fake = FakePlex(files=files, section_paths=sections)
        return plexauth.connection_test("http://s:32400", SERVER_TOKEN, roots, list(rows), list(samples), fake.http)

    def test_mapped_when_prefix_map_covers_root(self) -> None:
        res = self._run(["/media/Movies"], [{"plex": "/data/movies", "local": "/media/Movies"}])
        self.assertEqual(res["server_name"], "Test Server")
        loc = res["sections"][0]["locations"][0]
        self.assertEqual((loc["plex_path"], loc["status"]), ("/data/movies", "mapped"))
        self.assertTrue(res["ok"])

    def test_unmapped_with_suggestion_from_sample_files(self) -> None:
        res = self._run(["/media/Movies"], samples=["/media/Movies/Rated R (2020)/Rated R (2020).mkv"])
        loc = res["sections"][0]["locations"][0]
        self.assertEqual(loc["status"], "unmapped")
        self.assertEqual(loc["suggestion"], {"plex": "/data/movies", "local": "/media/Movies"})
        self.assertFalse(res["ok"])

    def test_unmapped_without_any_hint(self) -> None:
        res = self._run(["/media/Movies"])
        loc = res["sections"][0]["locations"][0]
        self.assertEqual(loc["status"], "unmapped")
        self.assertNotIn("suggestion", loc)

    def test_bad_token_is_a_clear_error(self) -> None:
        with self.assertRaises(plexauth.PlexAuthError) as cm:
            plexauth.check_server("http://s:32400", "WRONG-TOKEN-xx", FakePlex().http)
        self.assertIn("refused", str(cm.exception))


class TestEndpoints(PlexTestBase):
    def setUp(self) -> None:
        super().setUp()
        lib = self.tmp / "lib" / "Movies" / "Rated R (2020)"
        lib.mkdir(parents=True)
        (lib / "Rated R (2020).mkv").write_bytes(b"x")
        self.app = create_app(WebSettings(libraries=[self.tmp / "lib" / "Movies"], preview_dir=self.tmp / "prev",
                                          output_dir=self.tmp / "out"))
        self.app.state.plexauth._http = self.fake.http
        self.c = TestClient(self.app)
        self.everything: list[str] = []

    def _remember(self, r) -> dict:
        self.everything.append(r.text)
        return r.json()

    def test_full_sign_in_and_no_token_in_any_response(self) -> None:
        st = self._remember(self.c.get("/api/plex/auth"))
        self.assertEqual((st["signed_in"], st["source"]), (False, None))
        start = self._remember(self.c.post("/api/plex/auth/start"))
        self.assertIn("app.plex.tv/auth", start["auth_url"])
        self.assertEqual(self._remember(self.c.get("/api/plex/auth/poll"))["state"], "waiting")
        done = self._remember(self.c.get("/api/plex/auth/poll"))
        self.assertEqual((done["state"], done["account"]), ("signed_in", "alice"))
        self.assertEqual(done["servers"][0]["id"], MACHINE_ID)
        chosen = self._remember(self.c.post("/api/plex/auth/choose", json={"server_id": MACHINE_ID, "connection_index": 0}))
        self.assertTrue(chosen["signed_in"])
        self.assertEqual((chosen["account"], chosen["server_name"]), ("alice", "Test Server"))
        self.assertNotIn("token", {k.lower() for k in chosen})
        test = self._remember(self.c.get("/api/plex/test"))
        self.assertEqual(test["server_name"], "Test Server")
        self.assertEqual(test["sections"][0]["locations"][0]["status"], "unmapped")
        sug = test["sections"][0]["locations"][0]["suggestion"]
        saved = self._remember(self.c.put("/api/plex/paths", json={"map": [sug]}))
        self.assertEqual(saved["path_map"], [sug])
        test2 = self._remember(self.c.get("/api/plex/test"))
        self.assertEqual(test2["sections"][0]["locations"][0]["status"], "mapped")
        self._remember(self.c.get("/api/auto"))
        self._remember(self.c.get("/api/system"))
        out = self._remember(self.c.post("/api/plex/auth/sign-out"))
        self.assertFalse(out["signed_in"])
        self.assertEqual(self.c.get("/api/plex/test").status_code, 400)
        blob = "\n".join(self.everything)
        for secret in (ACCOUNT_TOKEN, SERVER_TOKEN):
            self.assertNotIn(secret, blob)

    def test_choose_errors_are_clean(self) -> None:
        r = self.c.post("/api/plex/auth/choose", json={"server_id": "nope"})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("TOKEN", r.text)

    def test_env_overrides_and_ui_is_told(self) -> None:
        os.environ["PLEX_URL"], os.environ["PLEX_TOKEN"] = "http://env:32400", "ENVTOKEN123456"
        self.addCleanup(os.environ.pop, "PLEX_URL", None)
        self.addCleanup(os.environ.pop, "PLEX_TOKEN", None)
        st = self.c.get("/api/plex/auth").json()
        self.assertTrue(st["env_overrides"])
        self.assertNotIn("ENVTOKEN123456", json.dumps(st))

    def test_tokens_not_logged(self) -> None:
        with self.assertNoLogs(level="DEBUG"):
            pass  # placeholder to document intent: plexauth has no logging calls at all
        src = Path(plexauth.__file__).read_text(encoding="utf-8")
        self.assertNotIn("logging", src)
        self.assertNotIn("print(", src)


if __name__ == "__main__":
    unittest.main()
