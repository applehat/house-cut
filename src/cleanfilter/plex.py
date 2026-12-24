"""Optional Plex Media Server library scan trigger.

After a render only the library folder that holds the new file is refreshed, and an item Plex already
has at that path is analysed again (Plex keeps the old track list of a replaced file until asked).
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def plex_config() -> tuple[str, str]:
    """(url, token): PLEX_URL + PLEX_TOKEN when both are set, else the connection saved by Sign in with Plex."""
    from . import plexauth
    from .cli import config_dir
    url, token, _source = plexauth.effective_connection(config_dir())
    return url, token


def path_map() -> list[dict[str, str]]:
    from . import plexauth
    from .cli import config_dir
    return plexauth.load_path_map(config_dir())


def is_configured() -> bool:
    url, token = plex_config()
    return bool(url and token)


def _why(exc: Exception, token: str) -> str:
    """An error for the job log, without the token (http.client quotes a bad header value in its message)."""
    from .plexauth import redact
    return redact(f"{type(exc).__name__}: {exc}", token, repr(token)[1:-1])


def _parent(path: str) -> str:
    """The folder of a path written the Windows, UNC or POSIX way, whatever system this runs on."""
    return re.sub(r"[\\/]+[^\\/]*$", "", path)


def match_sections(folder: str, dirs: list[dict]) -> list[tuple[dict, str]]:
    """The sections with the deepest library folder that holds `folder` -> [(section, folder as the server writes it)].

    Slash direction and letter case do not matter, but a folder with the same letter case wins over one
    without (on a Linux server they can be two folders).
    """
    from .plexauth import _is_prefix, _split
    parts = _split(folder)
    best: tuple[int, int] = (0, 0)
    found: list[tuple[dict, str]] = []
    for d in dirs:
        for loc in d.get("Location") or []:
            loc_path = str(loc.get("path") or "")
            pre = _split(loc_path)
            if not pre or not _is_prefix(pre, parts):
                continue
            rank = (len(pre), sum(a == b for a, b in zip(pre, parts)))
            if rank < best:
                continue
            if rank > best:
                best, found = rank, []
            sep = "\\" if "\\" in loc_path else "/"
            here = sep.join([loc_path.rstrip("\\/"), *parts[len(pre):]])
            if not any(x is d for x, _ in found):
                found.append((d, here))
    return found


def _find_item(get, section: dict, file: str, page: int = 200) -> str | None:
    """ratingKey of the movie or episode whose file is `file` (a path as Plex sees it), or None."""
    from .plexauth import _split
    want = _split(file)
    loose = None
    start = 0
    key = urllib.parse.quote(str(section.get("key", "")))
    kind = 4 if section.get("type") == "show" else 1
    while True:
        mc = get(f"/library/sections/{key}/all?type={kind}&X-Plex-Container-Start={start}"
                 f"&X-Plex-Container-Size={page}").get("MediaContainer") or {}
        items = mc.get("Metadata") or []
        for md in items:
            for media in md.get("Media") or []:
                for part in media.get("Part") or []:
                    have = _split(part.get("file") or "")
                    if have == want:
                        return str(md.get("ratingKey") or "") or None
                    if loose is None and [x.lower() for x in have] == [x.lower() for x in want]:
                        loose = str(md.get("ratingKey") or "") or None
        start += len(items)
        if not items or start >= int(mc.get("totalSize") or 0):
            return loose


def trigger_scan(
    rendered_path: Path | str | None = None,
    plex_url: str | None = None,
    plex_token: str | None = None,
    timeout: float = 10.0,
    analyze: bool = True,
) -> dict:
    """Refresh the Plex library folder that holds `rendered_path`; without a path, every movie and show library.

    A path no library contains refreshes nothing: the answer says which folder it was. With `analyze`, an
    item Plex already has for this very file is analysed again; a failure there is only a warning.
    Never includes the Plex token in the returned dict or error strings.
    """
    env_url, env_token = plex_config()
    url = (plex_url or env_url).strip().rstrip("/")
    token = (plex_token or env_token).strip()
    if not url or not token:
        return {"ok": False, "skipped": True, "reason": "PLEX_URL and PLEX_TOKEN not configured"}

    def call(path: str, method: str = "GET") -> tuple[int, bytes]:
        req = urllib.request.Request(url + path, headers={"X-Plex-Token": token, "Accept": "application/json"},
                                     method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()

    def get(path: str) -> dict[str, Any]:
        data = json.loads(call(path)[1].decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}

    try:
        dirs = (get("/library/sections").get("MediaContainer") or {}).get("Directory") or []
    except Exception as exc:
        return {"ok": False, "error": f"Failed to query Plex sections: {_why(exc, token)}"}

    matched: list[tuple[dict, str | None]]
    plex_file = ""
    if rendered_path:
        from . import plexauth
        # the app's mount may differ from the path Plex knows (user-set prefix map)
        plex_file = plexauth.to_plex(str(rendered_path), path_map())
        folder = _parent(plex_file)
        matched = list(match_sections(folder, dirs))
        if not matched:
            return {"ok": False, "refreshed": [], "errors": [], "folder": folder, "error":
                    f"No Plex library contains the folder {folder}, so nothing was refreshed. If Plex knows this "
                    "folder by another path, add a path mapping: Settings, Plex connection, Test connection. "
                    "Otherwise add the folder to a library in Plex."}
    else:
        matched = [(d, None) for d in dirs if d.get("type") in ("movie", "show")]

    refreshed: list[dict[str, Any]] = []
    errors: list[str] = []
    for d, folder_there in matched:
        key = str(d.get("key", ""))
        title = str(d.get("title") or key)
        q = f"?path={urllib.parse.quote(folder_there)}" if folder_there else ""
        try:
            status, _ = call(f"/library/sections/{urllib.parse.quote(key)}/refresh{q}")
        except Exception as exc:
            errors.append(f"section {title}: {_why(exc, token)}")
            continue
        entry = {"section_id": key, "title": title, "path": folder_there, "status": status}
        refreshed.append(entry)
        if analyze and plex_file and d.get("type") in ("movie", "show"):
            try:
                item = _find_item(get, d, plex_file)
                if item:        # not there: a new file, which Plex analyses when it adds it
                    call(f"/library/metadata/{urllib.parse.quote(item)}/analyze", "PUT")
                    entry["analyzed"] = item
            except Exception as exc:    # shown with the entry in the job log; the render is fine
                entry["warning"] = ("Plex was not asked to analyse the file again, so it may show the old audio and "
                                    f"subtitle tracks until you choose Analyze there: {_why(exc, token)}")
    return {"ok": bool(refreshed) and not errors, "refreshed": refreshed, "errors": errors}
