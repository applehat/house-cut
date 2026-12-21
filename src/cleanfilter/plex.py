"""Optional Plex Media Server library scan trigger."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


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


def trigger_scan(
    rendered_path: Path | str | None = None,
    plex_url: str | None = None,
    plex_token: str | None = None,
    timeout: float = 10.0,
) -> dict:
    """Trigger a Plex library refresh for the rendered file's section/folder.

    Never includes the Plex token in the returned dict or error strings.
    """
    env_url, env_token = plex_config()
    url = (plex_url or env_url).strip().rstrip("/")
    token = (plex_token or env_token).strip()
    if not url or not token:
        return {"ok": False, "skipped": True, "reason": "PLEX_URL and PLEX_TOKEN not configured"}

    headers = {"X-Plex-Token": token, "Accept": "application/json"}
    try:
        req = urllib.request.Request(f"{url}/library/sections", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return {"ok": False, "error": f"Failed to query Plex sections: {type(exc).__name__}: {exc}"}

    dirs = data.get("MediaContainer", {}).get("Directory", []) or []
    target_dir = str(Path(rendered_path).parent) if rendered_path else None
    if target_dir:  # the app's mount may differ from the path Plex knows (user-set prefix map)
        from . import plexauth
        target_dir = plexauth.to_plex(target_dir, path_map()).replace("\\", "/")

    matched: list[tuple[str, str, str | None]] = []
    if target_dir:
        best_len = -1
        best: tuple[str, str, str] | None = None
        for d in dirs:
            key = str(d.get("key", ""))
            title = str(d.get("title", key))
            for loc in d.get("Location", []) or []:
                loc_path = str(loc.get("path", "")).rstrip("/")
                if not loc_path:
                    continue
                if target_dir == loc_path or target_dir.startswith(loc_path + "/"):
                    if len(loc_path) > best_len:
                        best_len = len(loc_path)
                        best = (key, title, target_dir)
        if best:
            matched.append(best)

    if not matched:
        for d in dirs:
            if d.get("type") in ("movie", "show"):
                matched.append((str(d.get("key", "")), str(d.get("title", "")), None))

    refreshed = []
    errors = []
    for key, title, path_param in matched:
        q = f"?path={urllib.parse.quote(path_param)}" if path_param else ""
        refresh_url = f"{url}/library/sections/{urllib.parse.quote(key)}/refresh{q}"
        try:
            req = urllib.request.Request(refresh_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                refreshed.append({"section_id": key, "title": title, "path": path_param, "status": resp.status})
        except Exception as exc:
            errors.append(f"section {title or key}: {type(exc).__name__}: {exc}")

    return {"ok": bool(refreshed) and not errors, "refreshed": refreshed, "errors": errors}
