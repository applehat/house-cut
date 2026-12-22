"""Experiment: read image subtitles (Blu-ray PGS, .sup) with local OCR and compare with a text track.

    ffmpeg -t 1800 -i film.mkv -map 0:14 -c copy sdh.sup         # a PGS track (copy, no re-encode)
    uv run --no-project --python 3.12 --with rapidocr-onnxruntime --with numpy \
        python pgs_ocr.py sdh.sup --srt sdh.srt --limit 1800 -o ocr.srt

The .sup parser follows the published PGS segment layout (PCS 0x16, WDS 0x17, PDS 0x14, ODS 0x15,
END 0x80; RLE as in the HDMV spec). OCR: RapidOCR (ONNX PaddleOCR models, Apache-2.0), CPU.
"""
from __future__ import annotations

import argparse
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np


def segments(data: bytes):
    i = 0
    while i + 13 <= len(data):
        if data[i:i + 2] != b"PG":
            raise ValueError(f"bad PGS magic at {i}")
        pts, _dts, typ, size = struct.unpack(">IIBH", data[i + 2:i + 13])
        yield pts / 90000.0, typ, data[i + 13:i + 13 + size]
        i += 13 + size


def rle_decode(buf: bytes, w: int, h: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.uint8)
    x = y = 0
    i = 0
    n = len(buf)
    while i < n and y < h:
        b = buf[i]
        i += 1
        if b:
            if x < w:
                out[y, x] = b
            x += 1
            continue
        b = buf[i]
        i += 1
        if b == 0:
            x, y = 0, y + 1
            continue
        flag = b >> 6
        ln = b & 0x3F
        if flag & 1:
            ln = (ln << 8) | buf[i]
            i += 1
        col = 0
        if flag & 2:
            col = buf[i]
            i += 1
        out[y, x:x + ln] = col
        x += ln
    return out


def display_sets(data: bytes):
    """Yield (start, end, gray image) for every shown subtitle: white text on black, as luminance*alpha."""
    palettes: dict[int, np.ndarray] = {}
    objects: dict[int, dict] = {}
    pending = None  # (start, image)
    comp = None
    for t, typ, seg in segments(data):
        if typ == 0x16:  # PCS
            w, h, _fr, _num, _state, _pupd, pal_id, nobj = struct.unpack(">HHBHBBBB", seg[:11])
            objs = []
            k = 11
            for _ in range(nobj):
                oid, _wid, crop, ox, oy = struct.unpack(">HBBHH", seg[k:k + 8])
                k += 8 + (8 if crop & 0x40 else 0)
                objs.append((oid, ox, oy))
            if pending is not None:
                yield pending[0], t, pending[1]
                pending = None
            comp = {"t": t, "w": w, "h": h, "pal": pal_id, "objs": objs}
        elif typ == 0x14:  # PDS
            pid = seg[0]
            pal = palettes.get(pid, np.zeros(256, dtype=np.float32))
            for k in range(2, len(seg), 5):
                e, yv, _cr, _cb, a = seg[k:k + 5]
                pal[e] = (yv / 255.0) * (a / 255.0)
            palettes[pid] = pal
        elif typ == 0x15:  # ODS
            oid, _ver, seq = struct.unpack(">HBB", seg[:4])
            if seq & 0x80:
                _ln = int.from_bytes(seg[4:7], "big")
                w, h = struct.unpack(">HH", seg[7:11])
                objects[oid] = {"w": w, "h": h, "rle": bytearray(seg[11:])}
            else:
                objects[oid]["rle"] += seg[4:]
        elif typ == 0x80 and comp is not None and comp["objs"]:  # END of a display set that shows something
            pal = palettes.get(comp["pal"])
            if pal is None:
                continue
            boxes = []
            for oid, ox, oy in comp["objs"]:
                o = objects.get(oid)
                if o:
                    boxes.append((ox, oy, pal[rle_decode(bytes(o["rle"]), o["w"], o["h"])]))
            if not boxes:
                continue
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[0] + b[2].shape[1] for b in boxes)
            y1 = max(b[1] + b[2].shape[0] for b in boxes)
            img = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            for ox, oy, im in boxes:
                img[oy - y0:oy - y0 + im.shape[0], ox - x0:ox - x0 + im.shape[1]] = im
            pending = (comp["t"], img)
            comp = None


def reading_order(res) -> str:
    """OCR boxes -> text: boxes whose vertical centres are within half a line height form one line,
    left to right; lines top to bottom."""
    boxes = []
    for quad, text, _score in res:
        ys = [pt[1] for pt in quad]
        xs = [pt[0] for pt in quad]
        boxes.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text))
    lines: list[list] = []
    for b in sorted(boxes):
        if lines and abs(b[0] - lines[-1][0][0]) < 0.5 * max(b[1], lines[-1][0][1]):
            lines[-1].append(b)
        else:
            lines.append([b])
    return "\n".join(" ".join(t for *_r, t in sorted(ln, key=lambda b: b[2])) for ln in lines)


def parse_srt(text: str):
    out = []
    for blk in re.split(r"\n\s*\n", text.replace("\r", "")):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", blk)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        body = blk[m.end():].strip()
        out.append((a, b, re.sub(r"<[^>]+>", "", body)))
    return out


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower().replace("’", "'"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sup")
    p.add_argument("--srt", help="text track of the same subtitles, to score against")
    p.add_argument("--limit", type=float, default=1e9, help="only subtitles starting before this (s)")
    p.add_argument("-o", "--output")
    a = p.parse_args()
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    data = Path(a.sup).read_bytes()
    t0 = time.time()
    cues = []
    for start, end, img in display_sets(data):
        if start > a.limit:
            break
        # dark text on white, with a margin: what the OCR models were trained on
        g = (255 - np.clip(img * 255, 0, 255)).astype(np.uint8)
        g = np.pad(g, 20, constant_values=255)
        rgb = np.stack([g, g, g], axis=-1)
        res, _ = ocr(rgb)
        cues.append((start, end, reading_order(res or [])))
    el = time.time() - t0
    print(f"{len(cues)} subtitles read in {el:.1f}s ({el / max(1, len(cues)):.2f}s each)", file=sys.stderr)
    if a.output:
        def ts(x):
            return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(round(x % 1 * 1000)) % 1000:03d}"
        Path(a.output).write_text("".join(f"{k + 1}\n{ts(s)} --> {ts(e)}\n{t}\n\n" for k, (s, e, t) in enumerate(cues)),
                                  encoding="utf-8")
    if a.srt:
        ref = [c for c in parse_srt(Path(a.srt).read_text(encoding="utf-8", errors="replace")) if c[0] <= a.limit]
        # match cues by time (start within 0.25 s), then compare words
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from cleanfilter.wordlist import WordList, normalize
        wl = WordList.load(None, None)

        def listed(ws):
            n = [normalize(w) for w in ws]
            out, i = [], 0
            while i < len(n):
                m = wl.match_at(n, i)
                if m:
                    out.append(m[1].text)
                    i += m[0]
                else:
                    i += 1
            return out
        matched = tot = same = 0
        lw_ref = lw_hit = 0
        diffs = []
        for (ra, rb, rt) in ref:
            c = min(cues, key=lambda c: abs(c[0] - ra), default=None)
            if c is None or abs(c[0] - ra) > 0.25:
                continue
            matched += 1
            rw, ow = words(rt), words(c[2])
            tot += len(rw)
            import difflib
            sm = difflib.SequenceMatcher(a=rw, b=ow)
            same += sum(bl.size for bl in sm.get_matching_blocks())
            lr, lo = listed(rw), listed(ow)
            lw_ref += len(lr)
            hit = sum(min(lr.count(x), lo.count(x)) for x in set(lr))
            lw_hit += hit
            if hit < len(lr) or sm.ratio() < 0.9:
                diffs.append((ra, rt.replace("\n", " / "), c[2].replace("\n", " / ")))
        print(f"text cues {len(ref)}, matched by time {matched}; words right {same}/{tot} ({same / max(1, tot):.1%}); "
              f"listed words read {lw_hit}/{lw_ref}", file=sys.stderr)
        for d in diffs[:40]:
            print(f"  {d[0]:8.2f}  REF {d[1]!r}\n            OCR {d[2]!r}", file=sys.stderr)


if __name__ == "__main__":
    main()
