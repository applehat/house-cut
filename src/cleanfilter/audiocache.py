"""The decoded sound of a film, kept between steps so that a film is decoded once.

The analysis, the timing of crude lines, the mute repair and Check mutes all work on the same audio: every
channel of a track at 16 kHz, 16-bit, plus ffmpeg's mono mix of it. Decoding a two-hour lossless track takes
minutes, so the result is kept in one folder per film and track:

    <folder>/audio-<key>-t<track>/   all.s16 (every channel, interleaved), mix.wav (mono), meta.json

It is stored uncompressed: a step then opens it at once and reads only the seconds it needs. Two hours take
0.46 GB per pair of channels plus 0.23 GB for the mix (stereo 0.7 GB, 5.1 1.6 GB, 7.1 2.1 GB); FLAC would halve
that, but every step would have to unpack the whole track into a scratch file of the full size again.

Sample n is film time n / RATE, also when the sound starts later than the picture.

Rules that keep it safe:
* the key holds the file's name, size and modification time, the track and VERSION: a changed file is a new entry;
* an entry is written under another name and renamed when it is complete, so a killed run leaves no half entry,
  and two runs at the same film each write their own (the first to finish wins, the other uses that one);
* whatever goes wrong with the folder (full, read-only, switched off), the track is decoded into the caller's
  scratch folder, as it was before there was a cache;
* the folder is held under a total size, least recently used first. An entry another run has open is renamed
  before it is removed: Windows refuses that for a mapped file, and the entry then simply stays.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from . import media

RATE = 16000
VERSION = 1            # raise it when the decoding below changes: older entries are then never read
DEFAULT_GB = 10.0      # about five films with a 7.1 track, or fourteen with a stereo one
SPARE = 1 << 30        # bytes left free on the disk
STALE = 3600.0         # s without a write: an unfinished entry whose run was killed
JOB_ENV = "CLEANFILTER_JOB_ID"   # set by the web app for the commands it starts
_OURS = re.compile(r"(audio|tmp|old)-[0-9a-f]{20}(-t\d+)?$")    # nothing else in the folder is ever touched


def folder() -> Path:
    """$CLEANFILTER_AUDIO_CACHE_DIR, else audio-cache in the work folder, else in the config folder."""
    env = os.environ.get("CLEANFILTER_AUDIO_CACHE_DIR")
    if env:
        return Path(env)
    base = os.environ.get("CLEANFILTER_WORK_DIR") or os.environ.get("CLEANFILTER_CONFIG")
    if base:
        return Path(base) / "audio-cache"
    if Path("/config").is_dir():
        return Path("/config/audio-cache")
    from .wordlist import project_root
    return project_root() / "config" / "audio-cache"


def cap_bytes() -> int:
    """Total size allowed ($CLEANFILTER_AUDIO_CACHE_GB, 0 = keep nothing)."""
    try:
        gb = float(os.environ.get("CLEANFILTER_AUDIO_CACHE_GB") or DEFAULT_GB)
        return max(0, int(gb * 1e9))
    except (ValueError, OverflowError):
        return int(DEFAULT_GB * 1e9)


def _stamp(video: Path) -> tuple[str, int, int]:
    st = video.stat()
    return video.name, st.st_size, st.st_mtime_ns


def _name(stamp: tuple[str, int, int], track: int) -> str:
    key = hashlib.sha256(json.dumps([VERSION, *stamp, track]).encode("utf-8")).hexdigest()[:20]
    return f"audio-{key}-t{track}"


def _token() -> str:
    """20 hex digits for a working name. In a job of the web app they start with the job's id, so that the app
    can remove what a job it stopped left behind (`clear_job`) and nothing another run is writing."""
    job = os.environ.get(JOB_ENV) or ""
    return ((job if re.fullmatch(r"[0-9a-f]{8,16}", job) else "") + uuid.uuid4().hex)[:20]


def clear_job(job: str) -> None:
    """Remove the unfinished entries of a job whose processes are gone."""
    try:
        left = [d for d in folder().iterdir() if d.name.startswith((f"tmp-{job}", f"old-{job}")) and _OURS.fullmatch(d.name)]
    except OSError:
        return
    for d in left:
        for _ in range(10):     # Windows lets go of a killed process's files a moment later
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                break
            time.sleep(0.3)


def _unmap(m) -> None:
    mm = getattr(m, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except (BufferError, ValueError):
            pass


class Track:
    """One decoded track: `data` (samples, channels) int16 and `mix_path` / `mix`, the mono mix."""

    def __init__(self, path: Path, channels: int, own: bool = False):
        self.path, self.channels, self.own = path, channels, own
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta["channels"] != channels:
            raise ValueError("another channel count")
        for name, size in meta["files"].items():
            if (path / name).stat().st_size != size:
                raise ValueError(f"{name} is not complete")
        self.mix_path = path / "mix.wav"
        n = meta["files"]["all.s16"] // (2 * channels)
        self.data = (np.memmap(path / "all.s16", dtype=np.int16, mode="r", shape=(n, channels)) if n
                     else np.zeros((0, channels), np.int16))

    def close(self) -> None:
        """Release the memory map: Windows cannot delete a mapped file. Everything handed out is a copy."""
        m, self.data = self.data, np.zeros((0, self.channels), np.int16)
        _unmap(m)
        if self.own:
            shutil.rmtree(self.path, ignore_errors=True)


def _open(path: Path, channels: int) -> Track | None:
    try:
        tr = Track(path, channels)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        os.utime(path / "meta.json")       # last used
    except OSError:
        pass
    return tr


# ------------------------------------------------------------------ the folder
def _size(d: Path) -> tuple[int, float]:
    """(bytes, time of the last write or use) of an entry."""
    total, last = 0, 0.0
    try:
        for f in d.iterdir():
            st = f.stat()
            total, last = total + st.st_size, max(last, st.st_mtime)
        return total, last or d.stat().st_mtime
    except OSError:
        return total, last or time.time()


def _remove(d: Path) -> bool:
    """Delete an entry, unless it is open on Windows. Renamed first, so nobody opens it half deleted."""
    gone = d.with_name(f"old-{_token()}")
    try:
        os.rename(d, gone)
    except OSError:
        return False
    shutil.rmtree(gone, ignore_errors=True)
    return True


def make_room(root: Path, need: int, cap: int, keep: set[str] = frozenset()) -> bool:
    """Remove the least recently used entries until `need` more bytes fit under `cap` and on the disk.
    `keep` are entries this run has open. False when they cannot be made to fit."""
    if need > cap:
        return False
    entries, total = [], 0
    for d in root.iterdir():
        if not _OURS.fullmatch(d.name) or not d.is_dir():
            continue
        size, last = _size(d)
        if not d.name.startswith("audio-") and time.time() - last > STALE and _remove(d):
            continue
        total += size
        if d.name.startswith("audio-") and d.name not in keep:
            entries.append((last, size, d))
    for _last, size, d in sorted(entries, key=lambda e: e[0]):
        if total + need <= cap and shutil.disk_usage(root).free >= need + SPARE:
            break
        if _remove(d):
            total -= size
    return total + need <= cap and shutil.disk_usage(root).free >= need + SPARE


# ------------------------------------------------------------------ decoding
def _decode(video: Path, todo: dict[int, int], base: Path, stamp) -> dict[int, Track]:
    """Decode tracks ({track: channels}) in one pass through the film into entries of `base`."""
    tmp = {t: base / f"tmp-{_token()}" for t in todo}
    done: dict[int, Track] = {}
    try:
        graph, outs = [], []
        for t, d in tmp.items():
            d.mkdir(parents=True)
            # each branch has its own resampler: with a shared one ffmpeg makes the full track mono as well
            rs = f"aresample={RATE}:async=1:first_pts=0"
            graph.append(f"[0:a:{t}]asplit=2[a{t}][b{t}];[a{t}]{rs}[all{t}];"
                         f"[b{t}]{rs},aformat=channel_layouts=mono[mix{t}]")
            outs += ["-map", f"[all{t}]", "-c:a", "pcm_s16le", "-f", "s16le", str(d / "all.s16"),
                     "-map", f"[mix{t}]", "-c:a", "pcm_s16le", "-bitexact", str(d / "mix.wav")]
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-filter_complex", ";".join(graph),
                        *outs], check=True)
        same = _stamp(video) == stamp
        for t, d in tmp.items():
            files = {n: (d / n).stat().st_size for n in ("all.s16", "mix.wav")}
            (d / "meta.json").write_text(json.dumps({"version": VERSION, "video": video.name, "track": t,
                                                     "channels": todo[t], "files": files}), encoding="utf-8")
            final = base / _name(stamp, t)
            tr = None
            if same:            # a file that was replaced while it was read is used once and not kept
                for _ in range(2):
                    try:
                        os.rename(d, final)
                    except OSError:     # another run finished first, or what is there is damaged
                        tr = _open(final, todo[t])
                        if tr is not None or not _remove(final):
                            break
                        continue
                    tr = _open(final, todo[t])
                    break
            done[t] = tr if tr is not None else Track(d, todo[t], own=True)
        return done
    except BaseException:
        for tr in done.values():
            tr.close()
        raise
    finally:
        for t, d in tmp.items():
            if not (t in done and done[t].own):
                shutil.rmtree(d, ignore_errors=True)


class Tracks(dict):
    """{track: Track}, closed together. decode_s: seconds spent decoding (0.0 when everything was kept)."""
    decode_s = 0.0

    def close(self) -> None:
        for tr in self.values():
            tr.close()
        self.clear()


def _channels(video: Path, tracks: list[int]) -> dict[int, int]:
    auds = [s for s in media.probe(video)["streams"] if s["codec_type"] == "audio"]
    return {t: int((auds[t].get("channels") if t < len(auds) else 1) or 1) for t in tracks}


def open_kept(video: str | Path, tracks: list[int]) -> Tracks | None:
    """The tracks when all of them are in the cache already; never decodes."""
    video, out = Path(video), Tracks()
    try:
        if cap_bytes() <= 0:
            return None
        stamp, nch = _stamp(video), _channels(video, tracks)
        for t in tracks:
            tr = _open(folder() / _name(stamp, t), nch[t])
            if tr is None:
                out.close()
                return None
            out[t] = tr
        return out
    except (OSError, subprocess.CalledProcessError):
        out.close()
        return None


def open_tracks(video: str | Path, tracks: list[int], scratch: str | Path, log=sys.stderr) -> Tracks:
    """The decoded tracks, from the cache or decoded now. `scratch` takes them when the cache cannot; what is
    in it already is used, so steps that share a scratch folder decode once even without a cache."""
    video, scratch = Path(video), Path(scratch)
    stamp, nch = _stamp(video), _channels(video, tracks)
    cap, root = cap_bytes(), folder()
    out = Tracks()
    try:
        for t in tracks:
            tr = (_open(root / _name(stamp, t), nch[t]) if cap > 0 else None) or _open(scratch / _name(stamp, t), nch[t])
            if tr is not None:
                out[t] = tr
        if out:
            print(f"[audio] using the kept audio of track(s) {', '.join(map(str, out))}", file=log, flush=True)
        todo = {t: nch[t] for t in tracks if t not in out}
        if not todo:
            return out
        t0 = time.time()
        print(f"[audio] decoding audio track(s) {', '.join(map(str, todo))} once", file=log, flush=True)
        need = int(media.duration(video) * RATE * 2 * sum(n + 1 for n in todo.values()))
        why = None
        if cap > 0:
            try:
                root.mkdir(parents=True, exist_ok=True)
                if make_room(root, need, cap, {_name(stamp, t) for t in out}):
                    out.update(_decode(video, todo, root, stamp))
                else:
                    why = f"no room for {need / 1e9:.1f} GB"
            except (OSError, subprocess.CalledProcessError) as e:
                why = str(e)[:200]
        if why:
            print(f"[audio] the decoded audio is not kept in {root} ({why})", file=log, flush=True)
        if any(t not in out for t in todo):
            scratch.mkdir(parents=True, exist_ok=True)
            out.update(_decode(video, todo, scratch, stamp))
        out.decode_s = round(time.time() - t0, 1)
        print(f"[audio] decoded in {out.decode_s}s", file=log, flush=True)
        return out
    except BaseException:
        out.close()
        raise


def window(data, start: float, dur: float) -> np.ndarray:
    """float32 (frames, channels) copy of `dur` seconds from `start`."""
    i, j = max(0, int(round(start * RATE))), max(0, int(round((start + dur) * RATE)))
    return np.asarray(data[i:j], np.float32) / 32768.0


class LazyReader:
    """(start, duration) -> window of one track, which is opened (or decoded) at the first call."""

    def __init__(self, video: str | Path, track: int, scratch: str | Path, log=sys.stderr):
        self.args, self.track, self.tracks = (video, [track], scratch, log), track, None

    def __call__(self, start: float, dur: float) -> np.ndarray:
        if self.tracks is None:
            self.tracks = open_tracks(*self.args)
        return window(self.tracks[self.track].data, start, dur)

    def close(self) -> None:
        if self.tracks is not None:
            self.tracks.close()
            self.tracks = None
