"""An in-memory stand-in for plex.tv and one Plex Media Server, used by the tests and the browser check.

``FakePlex.http`` has the signature plexauth expects: (method, url, headers, timeout) -> (status, json).
Nothing here touches the network.
"""
from __future__ import annotations

import urllib.parse
from typing import Any

ACCOUNT_TOKEN = "ACCOUNT-TOKEN-aaaaaaaaaaaa"
SERVER_TOKEN = "SERVER-TOKEN-bbbbbbbbbbbb"
MACHINE_ID = "0123456789abcdef0123456789abcdef01234567"


class FakePlex:
    def __init__(self, approve_after: int = 1, files: list[str] | None = None,
                 section_paths: list[str] | None = None) -> None:
        self.approve_after = approve_after  # polls that answer "not yet" before the PIN is approved
        self.polls = 0
        self.calls: list[tuple[str, str, dict[str, str]]] = []
        self.files = files if files is not None else ["/data/movies/Rated R (2020)/Rated R (2020).mkv"]
        self.section_paths = section_paths if section_paths is not None else ["/data/movies"]
        self.down = False  # server unreachable

    def http(self, method: str, url: str, headers: dict[str, str], timeout: float = 10.0) -> tuple[int, Any]:
        self.calls.append((method, url, dict(headers)))
        u = urllib.parse.urlparse(url)
        if u.netloc == "plex.tv":
            return self._plex_tv(method, u, headers)
        if self.down:
            raise ConnectionError("connection refused")
        if headers.get("X-Plex-Token") != SERVER_TOKEN:
            return 401, None
        path = u.path
        if path in ("", "/"):
            return 200, {"MediaContainer": {"friendlyName": "Test Server", "machineIdentifier": MACHINE_ID, "version": "1.40"}}
        if path == "/library/sections":
            return 200, {"MediaContainer": {"Directory": [
                {"key": "1", "type": "movie", "title": "Movies", "Location": [{"path": p} for p in self.section_paths]}]}}
        if path == "/library/sections/1/all":
            return 200, {"MediaContainer": {"totalSize": len(self.files), "Metadata": [
                {"contentRating": "R", "Media": [{"Part": [{"file": f}]}]} for f in self.files]}}
        return 404, None

    def _plex_tv(self, method: str, u: urllib.parse.ParseResult, headers: dict[str, str]) -> tuple[int, Any]:
        if u.path == "/api/v2/pins" and method == "POST":
            return 201, {"id": 4242, "code": "ABCD1234", "expiresIn": 1800, "authToken": None}
        if u.path == "/api/v2/pins/4242":
            self.polls += 1
            return 200, {"id": 4242, "authToken": ACCOUNT_TOKEN if self.polls > self.approve_after else None}
        if headers.get("X-Plex-Token") != ACCOUNT_TOKEN:
            return 401, None
        if u.path == "/api/v2/user":
            return 200, {"username": "alice", "title": "alice"}
        if u.path == "/api/v2/resources":
            return 200, [
                {"name": "Test Server", "provides": "server", "owned": True, "clientIdentifier": MACHINE_ID,
                 "accessToken": SERVER_TOKEN, "connections": [
                     {"protocol": "https", "address": "1.2.3.4", "port": 32400, "uri": "https://1-2-3-4.abc.plex.direct:32400", "local": False, "relay": False},
                     {"protocol": "https", "address": "relay", "port": 8443, "uri": "https://relay.plex.direct:8443", "local": False, "relay": True},
                     {"protocol": "http", "address": "192.168.1.50", "port": 32400, "uri": "http://192.168.1.50:32400", "local": True, "relay": False}]},
                {"name": "Alice Phone", "provides": "client", "owned": True, "clientIdentifier": "phone", "connections": []},
            ]
        return 404, None
