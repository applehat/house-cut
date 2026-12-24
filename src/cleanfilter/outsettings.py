"""Output settings chosen in the web UI: where clean copies go and the render defaults.

Saved in the config folder as ``output.json``. A value saved here wins over the environment variable
(or ``serve`` flag) for the same thing; anything never saved keeps coming from there.
"""
from __future__ import annotations

import json
import os
import string
import tempfile
from pathlib import Path
from typing import Any

from .loudness import LOUDNESS
from .render import PICTURES, SOUNDS

FILE = "output.json"
MODES = ("same-folder", "separate-dir", "clean-library")
CHOICES = {"output_mode": MODES, "picture": PICTURES, "sound": SOUNDS, "loudness": LOUDNESS,
           "cuts": ("blank", "splice")}
KEYS = (*CHOICES, "clean_library")
# folders of a Linux system (or container) that never hold media
_SYSTEM = {"bin", "boot", "dev", "etc", "lib", "lib32", "lib64", "libx32", "opt", "proc", "root", "run", "sbin",
           "sys", "tmp", "usr", "var", "app", "config"}


def load(config_dir: Path) -> dict[str, str]:
    """The saved values that are still valid; a damaged file counts as nothing saved."""
    try:
        raw = json.loads((config_dir / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out = {k: raw[k] for k, ok in CHOICES.items() if raw.get(k) in ok}
    if isinstance(raw.get("clean_library"), str) and raw["clean_library"].strip():
        out["clean_library"] = raw["clean_library"]
    return out


def save(config_dir: Path, values: dict[str, Any]) -> dict[str, str]:
    """Merge the given values into the saved ones. Raises ValueError for an unknown choice."""
    for k, ok in CHOICES.items():
        if values.get(k) is not None and values[k] not in ok:
            raise ValueError(f"Invalid {k.replace('_', ' ')}: {values[k]!r}")
    merged = {**load(config_dir), **{k: str(values[k]) for k in KEYS if values.get(k) is not None}}
    config_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=config_dir, prefix=".output-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        os.replace(tmp, config_dir / FILE)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise
    return merged


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def lost_on_update(folder: Path) -> bool:
    """In a container: is this folder part of the image instead of a mapped (or network) folder?"""
    if not Path("/.dockerenv").exists():
        return False
    try:
        return folder.stat().st_dev == Path("/").stat().st_dev
    except OSError:
        return False


def writable(folder: Path) -> bool:
    try:
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".cleanfilter-write-test-")
        os.close(fd)
        os.unlink(tmp)
        return True
    except OSError:
        return False


def check_clean_library(text: str, libraries: list[Path], films: list[Path]) -> Path:
    """The folder as a path, or ValueError with a message for the person who picked it."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Pick a folder for the clean library first")
    folder = Path(text)
    if not folder.is_absolute():
        raise ValueError("Use the full path of the folder")
    if not folder.is_dir():
        raise ValueError(f"The app cannot see a folder at {folder}")
    real = folder.resolve()
    # everything in the clean library is left out of the film list, so it must not hold the originals
    for lib in libraries:
        if lib.is_dir() and _inside(lib.resolve(), real):
            raise ValueError(f"{folder} is (or contains) {lib}, a folder the app scans for films. "
                             "Pick a separate folder for the clean copies")
    n = sum(1 for f in films if _inside(f, real))
    if n:
        raise ValueError(f"{folder} holds {n} film{'s' if n != 1 else ''} from your library. "
                         "Pick a separate folder for the clean copies")
    if lost_on_update(real):
        raise ValueError(f"{folder} is inside the container, not on a mapped folder, so its files would be lost "
                         "when the container is updated")
    if not writable(folder):
        raise ValueError(f"The app is not allowed to write to {folder}")
    return folder


def _roots() -> list[Path]:
    if os.name == "nt":
        return [Path(f"{c}:\\") for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]
    return [Path("/")]


def browse(path: str | None, libraries: list[Path]) -> dict[str, Any]:
    """Sub-folders of a folder (names only). Without a path: the folder next to the first library."""
    text = (path or "").strip()
    if text == "roots" and os.name == "nt":
        return {"path": "", "parent": None, "folders": [{"name": str(r), "path": str(r)} for r in _roots()]}
    if text and text != "roots":
        here = Path(text)
    elif not text and libraries and libraries[0].parent.is_dir():
        here = libraries[0].parent
    else:
        here = _roots()[0]
    if not here.is_absolute() or not here.is_dir():
        raise ValueError(f"The app cannot see a folder at {here}")
    names = []
    try:
        with os.scandir(here) as it:
            for e in it:
                try:
                    if e.is_dir() and not e.name.startswith((".", "$")):
                        names.append(e.name)
                except OSError:
                    continue
    except OSError:
        raise ValueError(f"The app is not allowed to open {here}")
    top = here.parent == here
    if top and os.name != "nt":
        names = [n for n in names if n not in _SYSTEM]
    return {"path": str(here), "parent": ("roots" if os.name == "nt" else None) if top else str(here.parent),
            "folders": [{"name": n, "path": str(here / n)} for n in sorted(names, key=str.lower)]}


def make_folder(parent: str, name: str) -> Path:
    name = (name or "").strip()
    if not name or name in (".", "..") or name.startswith(".") or any(c in name for c in '/\\:*?"<>|\0'):
        raise ValueError("That is not a usable folder name")
    base = Path((parent or "").strip())
    if not base.is_absolute() or not base.is_dir():
        raise ValueError("Open the folder to create it in first")
    if lost_on_update(base):
        raise ValueError(f"{base} is inside the container, not on a mapped folder, so its files would be lost "
                         "when the container is updated")
    try:
        (base / name).mkdir(exist_ok=True)
    except OSError:
        raise ValueError(f"The app is not allowed to create a folder in {base}")
    return base / name
