"""Editable tiered word/phrase list and matcher."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TIERS = ["strong", "moderate", "blasphemy"]

_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def project_root() -> Path:
    # src/cleanfilter/wordlist.py -> project root
    return Path(__file__).resolve().parents[2]


def default_wordlist_path() -> Path:
    env = os.environ.get("CLEANFILTER_WORDLIST")
    if env:
        return Path(env)
    # the owner's list in the config folder first; the Docker image has no /app/config, only the defaults
    from .cli import config_dir
    for d in (config_dir(), project_root() / "config", project_root() / "config-defaults"):
        if (d / "profanity.txt").is_file():
            return d / "profanity.txt"
    return project_root() / "config" / "profanity.txt"


_LL = re.compile(r"(?<=\w)'ll\b")


def normalize(token: str) -> str:
    """Lowercase, drop apostrophes, strip other punctuation.

    A "'ll" contraction is dropped with its apostrophe ("he'll" -> "he", "she'll" -> "she"):
    joining it would turn "he'll" into "hell" and "she'll" into "shell"."""
    t = token.lower().replace("\u2019", "'").replace("\u2018", "'")
    t = _LL.sub("", t).replace("'", "")
    return _PUNCT.sub("", t)


@dataclass
class Entry:
    words: tuple[str, ...]
    tier: str
    prefix: bool  # last word is a prefix wildcard

    @property
    def text(self) -> str:
        return " ".join(self.words) + ("*" if self.prefix else "")


@dataclass
class WordList:
    entries: list[Entry] = field(default_factory=list)
    tiers: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: str | Path | None = None, tiers: list[str] | None = None) -> "WordList":
        path = Path(path) if path else default_wordlist_path()
        wl = cls()
        tier = "strong"
        raw: list[tuple[str, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r"\[tier:([\w-]+)\]", line, re.I)
            if m:
                tier = m.group(1).lower()
                wl.tiers.add(tier)
                continue
            raw.append((line, tier))
        # tiers=None -> default tiers (mild is opt-in); tiers=["all"] -> every tier
        if tiers is None:
            tiers = DEFAULT_TIERS
        want = None if [t.lower() for t in tiers] == ["all"] else set(t.lower() for t in tiers)
        if want is not None:
            unknown = want - wl.tiers
            if unknown:
                raise SystemExit(f"Unknown tier(s) {sorted(unknown)}; available: {sorted(wl.tiers)}")
        seen = set()
        for text, t in raw:
            if want is not None and t not in want:
                continue
            toks = text.split()
            prefix = bool(toks and toks[-1].endswith("*"))
            toks = [normalize(w.replace("*", "")) for w in toks]
            toks = [w for w in toks if w]
            if not toks:
                continue
            key = (tuple(toks), prefix)
            if key in seen:
                continue
            seen.add(key)
            wl.entries.append(Entry(tuple(toks), t, prefix))
        # longest phrases first so phrases win over single words
        wl.entries.sort(key=lambda e: -len(e.words))
        return wl

    def match_at(self, words: list[str], i: int) -> tuple[int, Entry] | None:
        """Try to match an entry starting at words[i]; return (length, entry)."""
        for e in self.entries:
            n = len(e.words)
            if i + n > len(words):
                continue
            ok = True
            for k in range(n):
                w = words[i + k]
                if e.prefix and k == n - 1:
                    if not w.startswith(e.words[k]):
                        ok = False
                        break
                elif w != e.words[k]:
                    ok = False
                    break
            if ok:
                return n, e
        return None
