"""A small client for OpenAI-compatible chat completions, and the stored connection to one provider.

Nothing here knows about crude lines: `Client.chat` / `Client.chat_json` can serve any pass.

* Settings: base URL, model and API key, saved by the Settings card in ``<config>/llm.json`` (owner-only
  permissions where the OS has them), or given by ``CLEANFILTER_LLM_URL`` / ``_MODEL`` / ``_KEY``. With no
  URL, DeepSeek is assumed. Nothing is contacted until one of these is set up.
* The key is sent to the configured URL only (redirects are not followed). It is never logged, printed,
  returned by `status` or put in an error message, and a stored key is dropped when the URL's host changes.
* DeepSeek (https://api-docs.deepseek.com/) is the default preset. Only plain OpenAI fields are sent, and
  optional ones (``response_format``, ``temperature``) are dropped when an endpoint refuses them.
* Tokens: every reply's ``usage`` is summed on the client; `record_usage` keeps a running total.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from .plexauth import _write_private, redact

URL_ENV, MODEL_ENV, KEY_ENV = "CLEANFILTER_LLM_URL", "CLEANFILTER_LLM_MODEL", "CLEANFILTER_LLM_KEY"
# parallel: requests at a time. balance_path: optional account-balance endpoint (per provider).
PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {"label": "DeepSeek", "url": "https://api.deepseek.com", "model": "deepseek-flash",
                 "key_required": True, "parallel": 6, "balance_path": "/user/balance",
                 "key_page": "https://platform.deepseek.com/api_keys"},
    "custom": {"label": "Custom (OpenAI-compatible)", "url": "", "model": "", "key_required": False,
               "parallel": 2, "balance_path": None, "key_page": None},
}
DEFAULT_PRESET = "deepseek"
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 300.0      # silence on the line; a slow local model sends nothing until it is done
TOTAL_TIMEOUT = 900.0     # one request, whatever keep-alive bytes arrive
ATTEMPTS = 5
MAX_WAIT = 60.0
MAX_REPLY = 32 << 20


class LLMError(Exception):
    """A request that failed for good. `kind`: auth, balance, model, request, refused, rate, server,
    timeout, network, reply, length. `fatal`: other requests would fail the same way."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind

    @property
    def fatal(self) -> bool:
        return self.kind in ("auth", "balance", "model", "network")


# ------------------------------------------------------------------ settings
def settings_path(config_dir: Path) -> Path:
    return Path(config_dir) / "llm.json"


def clean_url(url: str) -> str:
    """Normalised base URL; raises ValueError when it cannot be one."""
    url = re.sub(r"(/chat/completions)?/*$", "", str(url or "").strip())
    try:
        u = urlsplit(url)
        ok = u.scheme in ("http", "https") and u.hostname and (u.port is None or u.port > 0)
    except ValueError:
        ok = False
    if not ok or re.search(r"[\s\x00-\x1f]", url):
        raise ValueError("The URL must look like https://api.deepseek.com or http://192.168.1.50:11434/v1")
    if u.username or u.password or u.query or u.fragment:
        raise ValueError("Put the key in the key field, not in the URL")
    return url


def clean_key(key: str) -> str:
    key = str(key or "").strip()
    if re.search(r"[^\x21-\x7e]", key):
        raise ValueError("The API key contains spaces or other characters a key cannot have")
    return key


def origin(url: str) -> tuple[str, str, int]:
    u = urlsplit(url)
    return u.scheme, (u.hostname or "").lower(), u.port or (443 if u.scheme == "https" else 80)


def preset_of(url: str) -> str:
    """The preset a URL belongs to, by its host."""
    host = origin(url)[1]
    return next((k for k, p in PRESETS.items() if p["url"] and origin(p["url"])[1] == host), "custom")


def _stored(config_dir: Path) -> dict[str, Any]:
    try:
        d = json.loads(settings_path(config_dir).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load(config_dir: Path) -> dict[str, Any]:
    """{"url","model","key","source","preset","configured"}: holds the key, so never return it from an API.
    A URL or key in the environment replaces the whole stored connection: a key never goes to a host it
    was not entered for."""
    env = {k: (os.environ.get(e) or "").strip() for k, e in (("url", URL_ENV), ("model", MODEL_ENV), ("key", KEY_ENV))}
    from_env = bool(env["url"] or env["key"])
    d = env if from_env else _stored(config_dir)
    default = PRESETS[DEFAULT_PRESET]
    url = str(d.get("url") or "") or default["url"]
    error = ""
    try:
        url = clean_url(url)
        key = clean_key(d.get("key") or "")
    except ValueError as exc:
        key, error = "", str(exc)
    preset = preset_of(url) if not error else "custom"
    model = env["model"] or str(d.get("model") or "").strip() or PRESETS[preset]["model"]
    return {"url": url, "model": model, "key": key, "preset": preset, "error": error or None,
            "source": "env" if from_env else ("stored" if d else None),
            "configured": bool(not error and model and d and (key or not PRESETS[preset]["key_required"]))}


def merge(config_dir: Path, url: str, model: str, key: str | None) -> dict[str, Any]:
    """The connection the Settings form describes. key None or "" = keep the stored one, but only for the
    server it was entered for. Raises ValueError."""
    url, model = clean_url(url), str(model or "").strip()
    if not model:
        raise ValueError("Enter a model name")
    key = clean_key(key or "")
    if not key:
        old = _stored(config_dir)
        try:
            if old.get("key") and origin(clean_url(old.get("url") or "")) == origin(url):
                key = clean_key(old["key"])
        except ValueError:
            pass
    preset = preset_of(url)
    if PRESETS[preset]["key_required"] and not key:
        raise ValueError(f"{PRESETS[preset]['label']} needs an API key")
    return {"url": url, "model": model, "key": key, "preset": preset, "source": "stored", "configured": True,
            "error": None}


def save(config_dir: Path, url: str, model: str, key: str | None = None) -> None:
    c = merge(config_dir, url, model, key)
    _write_private(settings_path(config_dir), json.dumps({k: c[k] for k in ("url", "model", "key")}, indent=2))


def forget(config_dir: Path) -> None:
    settings_path(config_dir).unlink(missing_ok=True)


def status(config_dir: Path) -> dict[str, Any]:
    """Safe for any API response: whether a key is set, never the key."""
    c = load(config_dir)
    return {"configured": c["configured"], "source": c["source"], "env_overrides": c["source"] == "env",
            "preset": c["preset"], "url": c["url"], "model": c["model"], "key": "set" if c["key"] else "not set",
            "error": c["error"], "has_balance": bool(PRESETS[c["preset"]]["balance_path"]),
            "presets": [{"id": k, **{f: p[f] for f in ("label", "url", "model", "key_required", "key_page")}}
                        for k, p in PRESETS.items()],
            "usage": usage_total(config_dir)}


# ------------------------------------------------------------------ token usage
USAGE_FIELDS = ("requests", "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens")


def _usage_path(config_dir: Path) -> Path:
    return Path(config_dir) / "llm-usage.jsonl"


def record_usage(config_dir: Path, usage: dict[str, Any], purpose: str) -> None:
    """Add one pass to the running total (one line per pass, so jobs and the web app never overwrite
    each other). No dialogue, titles or keys."""
    if not usage.get("requests"):
        return
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": purpose, "model": usage.get("model"),
           **{k: int(usage.get(k) or 0) for k in USAGE_FIELDS}}
    try:
        Path(config_dir).mkdir(parents=True, exist_ok=True)
        with open(_usage_path(config_dir), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass    # a read-only config folder must not fail the pass


def usage_total(config_dir: Path) -> dict[str, Any]:
    tot: dict[str, Any] = {"since": None, "passes": 0, **{k: 0 for k in USAGE_FIELDS}}
    try:
        rows = _usage_path(config_dir).read_text(encoding="utf-8").splitlines()
    except OSError:
        return tot
    for line in rows:
        try:
            r = json.loads(line)
            add = {k: int(r.get(k) or 0) for k in USAGE_FIELDS}
        except (ValueError, TypeError, AttributeError):
            continue
        tot["since"] = tot["since"] or r.get("at")
        tot["passes"] += 1
        for k, v in add.items():
            tot[k] += v
    return tot


# ------------------------------------------------------------------ client
def parse_json(text: str) -> Any:
    """The JSON in a model's reply: bare, in a ``` fence, or after a <think> block. ValueError if none."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    for t in (text, m.group(1) if m else "", text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""):
        try:
            return json.loads(t)
        except ValueError:
            continue
    raise ValueError("the reply is not JSON" if text else "the reply is empty")


def _count(v: Any) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0


class Client:
    """Thread-safe. `say` gets short progress messages (retries), never the key or the text sent."""

    def __init__(self, conn: dict[str, Any], *, attempts: int = ATTEMPTS, read_timeout: float = READ_TIMEOUT,
                 total_timeout: float = TOTAL_TIMEOUT, sleep: Callable[[float], None] = time.sleep,
                 say: Callable[[str], None] | None = None):
        self.url, self.model, self._key = conn["url"], conn["model"], conn.get("key") or ""
        self.host = urlsplit(self.url).netloc
        self.preset = PRESETS[preset_of(self.url)]
        self.parallel = int(self.preset["parallel"])
        self.attempts, self.read_timeout, self.total_timeout = attempts, read_timeout, total_timeout
        self._sleep, self._say = sleep, say or (lambda _m: None)
        self._dropped: set[str] = set()     # optional fields this endpoint refused
        self._lock = threading.Lock()
        self.usage: dict[str, Any] = {"model": self.model, **{k: 0 for k in USAGE_FIELDS}}

    def __repr__(self) -> str:
        return f"<llm.Client {self.model} at {self.host}>"

    # -- one HTTP exchange
    def _http(self, method: str, path: str, body: dict | None = None,
              read_timeout: float | None = None) -> tuple[int, dict[str, str], bytes]:
        u = urlsplit(self.url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        c = cls(u.hostname, u.port, timeout=CONNECT_TIMEOUT)
        headers = {"Accept": "application/json", "User-Agent": "cleanfilter"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        deadline = time.monotonic() + self.total_timeout
        try:
            c.connect()
            c.sock.settimeout(read_timeout or self.read_timeout)
            c.request(method, u.path.rstrip("/") + path, data, headers)
            r = c.getresponse()
            out = bytearray()
            while True:     # DeepSeek sends blank lines while a request waits: they never end the socket timeout
                chunk = r.read1(65536)
                if not chunk:
                    break
                out += chunk
                if time.monotonic() > deadline:
                    raise TimeoutError("no complete reply")
                if len(out) > MAX_REPLY:
                    raise http.client.HTTPException("reply too large")
            return r.status, {k.lower(): v for k, v in r.getheaders()}, bytes(out)
        finally:
            c.close()

    def _detail(self, raw: bytes) -> str:
        """The provider's own error text, shortened, with the key removed."""
        text = raw.decode("utf-8", errors="replace").strip()
        try:
            d = json.loads(text)
            e = d.get("error", d) if isinstance(d, dict) else d
            text = str(e.get("message") or e) if isinstance(e, dict) else str(e)
        except (ValueError, AttributeError):
            text = re.sub(r"<[^>]+>", " ", text)
        return redact(" ".join(text.split()), self._key)[:300]

    def _failure(self, status: int, raw: bytes) -> LLMError:
        d = self._detail(raw)
        if status in (401, 403):     # some providers echo part of the key here, so their text is left out
            return LLMError("auth", f"{self.host} refused the API key (HTTP {status}). Check the key in Settings."
                            if self._key else f"{self.host} wants an API key (HTTP {status}). Enter one in Settings.")
        if status == 402:
            return LLMError("balance", f"The account at {self.host} has no balance left (HTTP 402). Top it up and try again.")
        if status == 404:
            return LLMError("model", f"{self.host} does not know this address or the model \"{self.model}\" (HTTP 404): {d}")
        if status == 429:
            return LLMError("rate", f"{self.host} is limiting requests (HTTP 429): {d}")
        if status >= 500:
            return LLMError("server", f"{self.host} had a server error (HTTP {status}): {d}")
        if status in (400, 422) and re.search(r"content exists risk|content.?(filter|policy|management)", d, re.I):
            return LLMError("refused", f"{self.host} refused the text (content filter)")
        if status in (400, 422) and re.search(r"model", d, re.I) and re.search(
                r"not exist|not found|unknown|invalid model|no such|not supported|supported .*models?", d, re.I):
            return LLMError("model", f"{self.host} does not accept the model \"{self.model}\": {d}")
        if 300 <= status < 400:
            return LLMError("model", f"{self.host} redirects to another address (HTTP {status}); enter the final URL")
        return LLMError("request", f"{self.host} did not accept the request (HTTP {status}): {d}")

    # -- chat
    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        """The assistant's text. Retries what can pass (429, 5xx, dropped connections, interrupted
        answers) with growing waits; raises LLMError otherwise."""
        err: LLMError | None = None
        timeouts = tries = 0
        while tries < self.attempts:
            optional: dict[str, Any] = {"temperature": 0}
            if json_mode:
                optional["response_format"] = {"type": "json_object"}
            optional = {k: v for k, v in optional.items() if k not in self._dropped}
            wait = None
            try:
                status, headers, raw = self._http("POST", "/chat/completions",
                                                  {"model": self.model, "messages": messages, "stream": False, **optional})
            except (TimeoutError, socket.timeout):
                err, timeouts = LLMError("timeout", f"{self.host} did not answer in time"), timeouts + 1
                if timeouts >= 2:
                    raise err from None
            except ssl.SSLCertVerificationError:
                raise LLMError("network", f"The certificate of {self.host} could not be verified") from None
            except (OSError, http.client.HTTPException) as exc:
                err = LLMError("network", redact(f"Could not reach {self.host}: {type(exc).__name__}: {exc}", self._key))
            else:
                if status == 200:
                    try:
                        return self._read(raw)
                    except LLMError as exc:
                        if exc.kind != "server" and exc.kind != "reply":
                            raise
                        err = exc
                else:
                    err = self._failure(status, raw)
                    if err.kind == "request" and optional:
                        named = {k for k in optional if k.split("_")[0] in self._detail(raw).lower()}
                        self._dropped |= named or set(optional)     # plain request next time; not counted as a try
                        continue
                    if err.kind not in ("rate", "server"):
                        raise err
                    try:
                        wait = min(MAX_WAIT, max(0.0, float(headers.get("retry-after", ""))))
                    except ValueError:
                        pass
            tries += 1
            if tries < self.attempts:
                wait = wait if wait is not None else min(MAX_WAIT, 2.0 ** tries) * random.uniform(0.75, 1.25)
                self._say(f"{err}; trying again in {wait:.0f}s ({tries}/{self.attempts - 1})")
                self._sleep(wait)
        assert err is not None
        raise err

    def _read(self, raw: bytes) -> str:
        try:
            d = json.loads(raw)
            choice = d["choices"][0]
            msg = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("reply", f"{self.host} did not answer like a chat completions API: {self._detail(raw)[:120]}") from None
        u = d.get("usage") if isinstance(d.get("usage"), dict) else {}
        pd, cd = (x if isinstance(x, dict) else {} for x in (u.get("prompt_tokens_details"), u.get("completion_tokens_details")))
        with self._lock:
            for k, v in (("requests", 1), ("prompt_tokens", u.get("prompt_tokens")),
                         ("completion_tokens", u.get("completion_tokens")),
                         ("cached_tokens", pd.get("cached_tokens") or u.get("prompt_cache_hit_tokens")),
                         ("reasoning_tokens", cd.get("reasoning_tokens"))):
                self.usage[k] += _count(v)
        why = choice.get("finish_reason")
        if why == "content_filter" or msg.get("refusal"):
            raise LLMError("refused", f"{self.host} refused the text (content filter)")
        if why == "length":
            raise LLMError("length", "the answer was cut off")
        if why in ("insufficient_system_resource", "aborted"):
            raise LLMError("server", f"{self.host} interrupted the answer ({why})")
        content = msg.get("content")
        return content if isinstance(content, str) else ""

    def chat_json(self, messages: list[dict[str, str]], check: Callable[[Any], Any] | None = None, tries: int = 3) -> Any:
        """The reply parsed as JSON; `check` may convert it or raise ValueError. A bad reply (DeepSeek
        documents blank ones) is asked for again. The messages must mention JSON."""
        for k in range(tries):
            try:
                doc = parse_json(self.chat(messages, json_mode=True))
                return check(doc) if check else doc
            except ValueError as exc:
                if k + 1 < tries:
                    self._say(f"unusable answer ({exc}); asking again ({k + 1}/{tries - 1})")
                last = str(exc)
        raise LLMError("reply", f"{self.model} did not return usable JSON: {last}")

    # -- account
    def balance(self) -> dict[str, Any] | None:
        """{"available", "balances": [{"currency", "total"}]}, or None when the provider has no such
        endpoint or it does not answer."""
        path = self.preset["balance_path"]
        if not path or not self._key:
            return None
        try:
            status, _h, raw = self._http("GET", path, read_timeout=15.0)
            d = json.loads(raw)
            if status != 200:
                return None
            rows = [{"currency": str(b["currency"])[:8], "total": f"{float(b['total_balance']):.2f}"}
                    for b in d["balance_infos"]]
            return {"available": bool(d.get("is_available")), "balances": rows}
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
            return None


def test_connection(conn: dict[str, Any], config_dir: Path, **kw) -> dict[str, Any]:
    """One tiny request, made the way the passes make theirs. Never raises for a provider's refusal."""
    c = Client(conn, **{"attempts": 1, "read_timeout": 60.0, "total_timeout": 90.0, **kw})
    t0 = time.time()
    try:
        doc = c.chat_json([{"role": "user", "content": 'Reply with exactly this JSON: {"ok": true}'}], tries=2)
        res = {"ok": isinstance(doc, dict), "message": f"{c.model} at {c.host} answered in {time.time() - t0:.1f} s"}
        if not res["ok"]:
            res["message"] = f"{c.model} at {c.host} answered, but not with the JSON it was asked for"
    except LLMError as exc:
        res = {"ok": False, "kind": exc.kind, "message": str(exc)}
    record_usage(config_dir, c.usage, "connection test")
    return {**res, "model": c.model, "tokens": c.usage["prompt_tokens"] + c.usage["completion_tokens"]}
