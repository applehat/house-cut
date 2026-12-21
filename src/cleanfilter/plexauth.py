"""Sign in with Plex (plex.tv PIN link flow), server discovery and the stored connection.

This is the only module that talks to plex.tv, and only for sign-in and server discovery:

* ``POST https://plex.tv/api/v2/pins?strong=true``  (create a PIN)
* ``GET  https://plex.tv/api/v2/pins/{id}``         (poll until it carries ``authToken``)
* ``GET  https://plex.tv/api/v2/user``              (the account name, for "signed in as")
* ``GET  https://plex.tv/api/v2/resources``         (the account's servers and their connections)

Sent to plex.tv: the product name "Plex Clean Filter", a random client identifier (kept in the
config directory), the PIN, and the account token on the two calls that need it. No media
information, library paths or titles are ever sent.

Token handling. The *account* token (the PIN's ``authToken``) can manage the whole Plex account,
so it is only held in memory while the user picks a server (and dropped after 30 minutes, after
a pick, or on sign-out). What is stored on disk is the chosen server's own ``accessToken`` from
``/api/v2/resources``, which Plex scopes to that server. It reads library metadata and triggers a
scan. The token file has owner-only permissions where the OS supports them and no endpoint or log
line ever includes it.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

PRODUCT = "Plex Clean Filter"
PLEX_TV = "https://plex.tv"
AUTH_APP = "https://app.plex.tv/auth"
ACCOUNT_TOKEN_TTL = 30 * 60  # seconds the account token may wait in memory for a server pick

# (method, url, headers, timeout) -> (status, parsed json or None)
Http = Callable[[str, str, dict[str, str], float], tuple[int, Any]]


def default_http(method: str, url: str, headers: dict[str, str], timeout: float = 15.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers=headers, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else None)
    except urllib.error.HTTPError as exc:
        return exc.code, None


class PlexAuthError(Exception):
    pass


def _write_private(path: Path, text: str) -> None:
    """Write a file readable by the owner only (0600 where chmod means something)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def connection_path(config_dir: Path) -> Path:
    return config_dir / "plex-connection.json"


def paths_file(config_dir: Path) -> Path:
    return config_dir / "plex-paths.json"


def load_connection(config_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(connection_path(config_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get("url") and data.get("token"):
        return data
    return None


def load_path_map(config_dir: Path) -> list[dict[str, str]]:
    try:
        data = json.loads(paths_file(config_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for row in (data.get("map") if isinstance(data, dict) else None) or []:
        if isinstance(row, dict) and str(row.get("plex", "")).strip() and str(row.get("local", "")).strip():
            out.append({"plex": str(row["plex"]).strip(), "local": str(row["local"]).strip()})
    return out


def save_path_map(config_dir: Path, rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    clean = []
    for row in rows:
        p, l = str(row.get("plex", "")).strip(), str(row.get("local", "")).strip()
        if p and l:
            clean.append({"plex": p, "local": l})
    config_dir.mkdir(parents=True, exist_ok=True)
    paths_file(config_dir).write_text(json.dumps({"map": clean}, indent=2), encoding="utf-8")
    return clean


def _split(path: str) -> list[str]:
    return [p for p in re.split(r"[\\/]+", str(path)) if p]


def _is_prefix(prefix: list[str], parts: list[str]) -> bool:
    return len(prefix) <= len(parts) and all(a.lower() == b.lower() for a, b in zip(prefix, parts))


def translate(path: str, rows: list[dict[str, str]], src: str, dst: str) -> str:
    """Replace the longest matching ``src`` prefix of ``path`` with ``dst`` ('plex'<->'local')."""
    parts = _split(path)
    best = None
    for row in rows:
        pre = _split(row[src])
        if pre and _is_prefix(pre, parts) and (best is None or len(pre) > len(_split(best[src]))):
            best = row
    if not best:
        return path
    rest = parts[len(_split(best[src])):]
    base = best[dst].rstrip("/\\")
    sep = "\\" if ("\\" in base and "/" not in base) else "/"
    return base + (sep + sep.join(rest) if rest else "")


def to_local(path: str, rows: list[dict[str, str]]) -> str:
    return translate(path, rows, "plex", "local")


def to_plex(path: str, rows: list[dict[str, str]]) -> str:
    return translate(path, rows, "local", "plex")


def effective_connection(config_dir: Path) -> tuple[str, str, str]:
    """(url, token, source) with source 'env', 'stored' or ''. PLEX_URL + PLEX_TOKEN win."""
    url = (os.environ.get("PLEX_URL") or "").strip().rstrip("/")
    token = (os.environ.get("PLEX_TOKEN") or "").strip()
    if url and token:
        return url, token, "env"
    stored = load_connection(config_dir)
    if stored:
        return str(stored["url"]).rstrip("/"), str(stored["token"]), "stored"
    return url, token, ""


def redact(text: str, *secrets: str) -> str:
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "***")
    return text


def rank_connections(conns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Local first, then direct remote, relay last; https before http within a group."""
    def key(c: dict[str, Any]) -> tuple[int, int]:
        group = 2 if c.get("relay") else (0 if c.get("local") else 1)
        return group, 0 if str(c.get("uri", "")).startswith("https") else 1
    return sorted(conns, key=key)


class PlexAuth:
    def __init__(self, config_dir_fn: Callable[[], Path], http: Http | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self._dir = config_dir_fn
        self._http = http or default_http
        self._clock = clock
        self._lock = threading.Lock()
        self._pin: dict[str, Any] | None = None  # {id, code, expires_at}
        self._account_token: str | None = None
        self._account_name: str | None = None
        self._account_at = 0.0
        self._servers: list[dict[str, Any]] = []

    # -- plumbing
    def client_id(self) -> str:
        p = self._dir() / "plex-client-id"
        try:
            v = p.read_text(encoding="utf-8").strip()
            if len(v) >= 16:
                return v
        except OSError:
            pass
        v = uuid.uuid4().hex
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v, encoding="utf-8")
        return v

    def _headers(self, token: str | None = None) -> dict[str, str]:
        h = {
            "Accept": "application/json",
            "X-Plex-Product": PRODUCT,
            "X-Plex-Client-Identifier": self.client_id(),
            "X-Plex-Device-Name": PRODUCT,
        }
        if token:
            h["X-Plex-Token"] = token
        return h

    def _call(self, method: str, url: str, token: str | None = None) -> tuple[int, Any]:
        try:
            return self._http(method, url, self._headers(token), 15.0)
        except Exception as exc:
            raise PlexAuthError(redact(f"Could not reach plex.tv: {type(exc).__name__}: {exc}", token or "")) from None

    # -- sign in
    def start(self) -> dict[str, Any]:
        status, data = self._call("POST", f"{PLEX_TV}/api/v2/pins?strong=true")
        if status not in (200, 201) or not isinstance(data, dict) or not data.get("id") or not data.get("code"):
            raise PlexAuthError(f"plex.tv did not create a sign-in PIN (HTTP {status})")
        expires = float(data.get("expiresIn") or 900)
        with self._lock:
            self._pin = {"id": data["id"], "code": data["code"], "expires_at": self._clock() + expires}
        frag = urllib.parse.urlencode({
            "clientID": self.client_id(), "code": data["code"], "context[device][product]": PRODUCT,
        }, quote_via=urllib.parse.quote)
        return {"auth_url": f"{AUTH_APP}#?{frag}", "expires_in": int(expires)}

    def poll(self) -> dict[str, Any]:
        with self._lock:
            pin = self._pin
        if not pin:
            return {"state": "none"}
        if self._clock() >= pin["expires_at"]:
            with self._lock:
                self._pin = None
            return {"state": "expired"}
        status, data = self._call(
            "GET", f"{PLEX_TV}/api/v2/pins/{urllib.parse.quote(str(pin['id']))}?code={urllib.parse.quote(pin['code'])}")
        if status == 404:
            with self._lock:
                self._pin = None
            return {"state": "expired"}
        token = data.get("authToken") if isinstance(data, dict) else None
        if not token:
            return {"state": "waiting"}
        name = self._fetch_account_name(token)
        with self._lock:
            self._pin = None
            self._account_token, self._account_name, self._account_at = token, name, self._clock()
        self._load_servers()
        return {"state": "signed_in", "account": name}

    def _fetch_account_name(self, token: str) -> str:
        try:
            status, data = self._call("GET", f"{PLEX_TV}/api/v2/user", token)
        except PlexAuthError:
            return "Plex user"
        if status == 200 and isinstance(data, dict):
            return str(data.get("username") or data.get("title") or "Plex user")
        return "Plex user"

    def _account(self) -> str | None:
        with self._lock:
            if self._account_token and self._clock() - self._account_at > ACCOUNT_TOKEN_TTL:
                self._account_token = None
                self._servers = []
            return self._account_token

    def _load_servers(self) -> None:
        token = self._account()
        if not token:
            return
        status, data = self._call("GET", f"{PLEX_TV}/api/v2/resources?includeHttps=1&includeRelay=1&includeIPv6=0", token)
        if status != 200 or not isinstance(data, list):
            raise PlexAuthError(f"plex.tv did not list your servers (HTTP {status})")
        servers = []
        for res in data:
            if "server" not in str(res.get("provides", "")).split(","):
                continue
            conns = [
                {"uri": str(c.get("uri", "")), "local": bool(c.get("local")), "relay": bool(c.get("relay")),
                 "address": str(c.get("address", "")), "protocol": str(c.get("protocol", ""))}
                for c in res.get("connections") or [] if c.get("uri")
            ]
            servers.append({
                "id": str(res.get("clientIdentifier", "")), "name": str(res.get("name", "Plex server")),
                "owned": bool(res.get("owned")), "access_token": res.get("accessToken") or "",
                "connections": rank_connections(conns),
            })
        with self._lock:
            self._servers = servers

    def servers(self) -> list[dict[str, Any]]:
        """Servers for the picker. Never includes tokens."""
        if not self._account():
            return []
        if not self._servers:
            self._load_servers()
        out = []
        for s in self._servers:
            out.append({k: v for k, v in s.items() if k != "access_token"})
        return out

    def choose(self, server_id: str, url: str | None = None, connection_index: int | None = None) -> dict[str, Any]:
        """Store the chosen server's URL and its access token after checking they work together."""
        if not self._account():
            raise PlexAuthError("Sign in with Plex first")
        srv = next((s for s in self._servers if s["id"] == server_id), None)
        if not srv:
            raise PlexAuthError("That server is not on your account")
        if not srv["access_token"]:
            raise PlexAuthError("plex.tv gave no access token for this server")
        if not url:
            conns = srv["connections"]
            if connection_index is None or not (0 <= connection_index < len(conns)):
                raise PlexAuthError("Pick a connection or type a URL")
            url = conns[connection_index]["uri"]
        url = url.strip().rstrip("/")
        if not re.match(r"^https?://[^\s/]+", url):
            raise PlexAuthError("The URL must start with http:// or https://")
        token = srv["access_token"]
        info = check_server(url, token, self._http)
        if info["machine_id"] and srv["id"] and info["machine_id"] != srv["id"]:
            raise PlexAuthError(f"That address answered as a different server ({info['name']})")
        rec = {"url": url, "token": token, "server_name": info["name"] or srv["name"],
               "server_id": srv["id"], "account": self._account_name or "Plex user", "saved_at": self._clock()}
        _write_private(connection_path(self._dir()), json.dumps(rec, indent=2))
        with self._lock:  # the account token has done its job
            self._account_token, self._servers = None, []
        return self.status()

    def sign_out(self) -> dict[str, Any]:
        with self._lock:
            self._pin = None
            self._account_token, self._servers, self._account_name = None, [], None
        try:
            connection_path(self._dir()).unlink()
        except OSError:
            pass
        return self.status()

    def status(self) -> dict[str, Any]:
        """Safe for any API response: names and sources only, no tokens, no token-bearing URLs."""
        url, token, source = effective_connection(self._dir())
        stored = load_connection(self._dir())
        picking = bool(self._account())
        return {
            "source": source or None,  # "env" | "stored" | None
            "signed_in": bool(stored),
            "account": (stored or {}).get("account") if stored else (self._account_name if picking else None),
            "server_name": (stored or {}).get("server_name") if stored else None,
            "server_url": url if (url and token) else None,
            "env_overrides": source == "env",
            "has_stored": bool(stored),
            "choosing_server": picking,
            "pin_pending": bool(self._pin),
        }


def check_server(url: str, token: str, http: Http | None = None) -> dict[str, Any]:
    """Ask the server for its identity. Raises PlexAuthError (token redacted) when unreachable."""
    http = http or default_http
    try:
        status, data = http("GET", url.rstrip("/") + "/", {"X-Plex-Token": token, "Accept": "application/json"}, 10.0)
    except Exception as exc:
        raise PlexAuthError(redact(f"Could not reach {url}: {type(exc).__name__}: {exc}", token)) from None
    if status in (401, 403):
        raise PlexAuthError("The server refused the token")
    if status != 200 or not isinstance(data, dict):
        raise PlexAuthError(f"The server answered HTTP {status}")
    mc = data.get("MediaContainer") or {}
    return {"name": str(mc.get("friendlyName") or ""), "machine_id": str(mc.get("machineIdentifier") or ""),
            "version": str(mc.get("version") or "")}


def connection_test(url: str, token: str, roots: list[str], path_map: list[dict[str, str]],
                    sample_paths: list[str], http: Http | None = None) -> dict[str, Any]:
    """Server name, library sections with their paths, and how each maps onto the app's roots.

    ``sample_paths`` are file paths of the app's own library; a section is "mapped" when its path,
    translated through the prefix map, is inside (or contains) an app root. When it is not, a
    suggested prefix pair is derived from the longest common trailing path between a few Plex files
    and the app's files.
    """
    http = http or default_http
    info = check_server(url, token, http)

    def get(path: str) -> Any:
        status, data = http("GET", url.rstrip("/") + path, {"X-Plex-Token": token, "Accept": "application/json"}, 15.0)
        if status != 200 or not isinstance(data, dict):
            raise PlexAuthError(f"The server answered HTTP {status} for {path.split('?')[0]}")
        return data

    sections_raw = (get("/library/sections").get("MediaContainer") or {}).get("Directory") or []
    root_parts = [(r, _split(r)) for r in roots]
    local_index: dict[str, list[list[str]]] = {}
    for sp in sample_paths:
        parts = _split(sp)
        if parts:
            local_index.setdefault(parts[-1].lower(), []).append(parts)

    sections = []
    for sec in sections_raw:
        if sec.get("type") not in ("movie", "show"):
            continue
        key = str(sec.get("key", ""))
        locs = []
        plex_files: list[str] = []
        try:
            md = (get(f"/library/sections/{urllib.parse.quote(key)}/all?type={1 if sec.get('type') == 'movie' else 4}"
                      "&X-Plex-Container-Start=0&X-Plex-Container-Size=25").get("MediaContainer") or {}).get("Metadata") or []
            for m in md:
                for media in m.get("Media") or []:
                    for part in media.get("Part") or []:
                        if part.get("file"):
                            plex_files.append(str(part["file"]))
        except PlexAuthError:
            pass
        for loc in sec.get("Location") or []:
            lp = str(loc.get("path", ""))
            if not lp:
                continue
            local = to_local(lp, path_map)
            lparts = _split(local)
            hit = next((r for r, rp in root_parts if rp and (_is_prefix(rp, lparts) or _is_prefix(lparts, rp))), None)
            entry: dict[str, Any] = {"plex_path": lp, "local_path": local if local != lp else None,
                                     "status": "mapped" if hit else "unmapped", "root": hit}
            if not hit:
                sug = _suggest(lp, plex_files, local_index)
                if sug:
                    entry["suggestion"] = sug
            locs.append(entry)
        sections.append({"key": key, "title": str(sec.get("title", key)), "type": sec.get("type"), "locations": locs})
    return {
        "server_name": info["name"], "version": info["version"], "sections": sections,
        "roots": roots, "ok": all(l["status"] == "mapped" for s in sections for l in s["locations"]) and bool(sections),
    }


def _suggest(plex_dir: str, plex_files: list[str], local_index: dict[str, list[list[str]]]) -> dict[str, str] | None:
    """A prefix pair that makes a Plex file land on one of the app's files (longest shared tail wins)."""
    pdir = _split(plex_dir)
    best: tuple[int, list[str], list[str]] | None = None
    for pf in plex_files:
        pp = _split(pf)
        if not pp or not _is_prefix(pdir, pp):
            continue
        for lp in local_index.get(pp[-1].lower(), []):
            n = 0
            while n < len(pp) and n < len(lp) and pp[-1 - n].lower() == lp[-1 - n].lower():
                n += 1
            rel = len(pp) - len(pdir)  # path parts below the library folder: all must match for the map to hold
            if n >= max(rel, 1) and (best is None or n > best[0]):
                best = (n, pp, lp)
    if not best:
        return None
    _n, pp, lp = best
    rel = len(pp) - len(pdir)
    plex_prefix, local_prefix = pdir, lp[: len(lp) - rel]  # anchored at the library folder Plex reports
    local_abs = "/".join(local_prefix)
    lead = "/" if not re.match(r"^[A-Za-z]:$", local_prefix[0] if local_prefix else "") else ""
    return {"plex": "/" + "/".join(plex_prefix) if plex_prefix else "/", "local": (lead + local_abs) if local_abs else "/"}
