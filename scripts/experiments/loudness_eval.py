"""Measure the loudness settings (src/cleanfilter/loudness.py) on synthetic cinema mixes: before, clearer, night.

    PYTHONPATH=src python scripts/experiments/loudness_eval.py [--jobs 4] [--mix film,talk] [--gain -4,0,4]

A mix is six scenes of 18 s in 5.1: espeak speech (tests/media/speech.wav, from tests/make_synth.py) at whisper, normal
and shouting level in the centre, shaped noise as ambience, music and explosions in the other channels, and gunshots
near full scale. "2ch" is a stereo downmix as the source. Columns: integrated loudness (LUFS), loudness range (LU), true
peak (dBTP), and the gated loudness of each scene. Real films differ: this is for comparing settings.
"""
import argparse
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cleanfilter import loudness, render

R, T = 48000, 18
ROOT = Path(__file__).resolve().parents[2]
db = lambda d: 10 ** (d / 20)
# per scene: speech, ambience, explosions (None = none), music, all in dB RMS
MIXES = {
    "film": [(-38, -55, None, None), (-30, -50, None, None), (-28, -48, None, -32), (-20, -40, -18, -26),
             (-32, -58, None, None), (None, -40, -16, None)],
    "talk": [(-32, -55, None, None), (-29, -52, None, None), (-36, -55, None, None), (-28, -50, None, -36),
             (-30, -50, None, None), (-31, -50, None, None)],
    "action": [(-24, -40, -17, -24), (-20, -40, -15, -22), (-28, -46, None, -26), (None, -36, -15, None),
               (-32, -50, None, None), (-20, -40, -18, -24)],
}


def speech() -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / "tests/media/speech.wav"), "-ar", str(R), "-ac", "1",
                          "-f", "f32le", "-"], capture_output=True, check=True, timeout=60).stdout
    x = np.frombuffer(raw, np.float32)
    return x / np.sqrt(np.mean(x[np.abs(x) > 0.01] ** 2))


def noise(n, lo, hi, rng) -> np.ndarray:
    X, f = np.fft.rfft(rng.standard_normal(n)), np.fft.rfftfreq(n, 1 / R)
    y = np.fft.irfft(X * ((f > lo) & (f < hi)) / np.sqrt(np.maximum(f, 20)), n)
    return y / np.sqrt(np.mean(y ** 2))


def make(kind: str) -> np.ndarray:
    rng, n, out = np.random.default_rng(1), T * R, []
    voice = np.resize(speech(), n)
    for talk, amb, boom, music in MIXES[kind]:
        x = np.zeros((n, 6))      # FL FR FC LFE SL SR
        if talk is not None:
            x[:, 2] = voice * db(talk)
        for k in (0, 1, 4, 5):
            back = k > 3
            x[:, k] += noise(n, 60, 12000, rng) * db(amb - 3 * back)
            if music is not None:
                x[:, k] += noise(n, 50, 9000, rng) * db(music - 6 * back) * (1 + 0.4 * np.sin(0.8 * np.pi * np.arange(n) / R))
        if boom is not None:
            env = np.zeros(n)
            for t0 in np.arange(1.0, T - 2, 3.1):
                i, m = int(t0 * R), 2 * R
                env[i:i + m] += np.exp(-np.arange(m) / (0.5 * R))
                i, m = i + R // 2, int(0.15 * R)
                shot = noise(m, 60, 12000, rng) * np.exp(-np.arange(m) / (0.02 * R))
                x[i:i + m, :2] += (shot * 0.9 / np.abs(shot).max())[:, None]
            for k in (0, 1, 4, 5):
                x[:, k] += noise(n, 40, 10000, rng) * env * db(boom - 3 * (k > 3))
            x[:, 2] += noise(n, 80, 8000, rng) * env * db(boom - 10)
            x[:, 3] += noise(n, 25, 110, rng) * env * db(boom + 5)
        out.append(x)
    return np.concatenate(out)


def write(path: Path, x: np.ndarray) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(R), "-ac", "6", "-channel_layout", "5.1(side)",
                    "-i", "-", "-c:a", "pcm_f32le", str(path)], input=np.clip(x, -1, 1).astype("<f4").tobytes(), check=True, timeout=60)


def row(path: Path, track: str, setting: str) -> str:
    pre, src, st = "", "[0:a]", {"channels": 6, "channel_layout": "5.1(side)", "codec_name": "pcm_f32le"}
    if track == "2ch":
        pre = ("[0:a]pan=stereo|c0=FL+0.707*FC+0.707*SL|c1=FR+0.707*FC+0.707*SR,"
               "alimiter=limit=0.98:level=false:latency=1[two];")
        src, st = "[two]", {"channels": 2, "channel_layout": "stereo", "codec_name": "aac"}
    stmts, outs = render.sound_outputs(0, src, "", st, "stereo" if track == "stereo" else "5.1", ".mkv", "x", setting)
    graph = pre + ";".join(stmts + [f"{outs[0]['map']}ebur128=peak=true[m]"])
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-filter_complex_threads", "2", "-i", str(path),
                          "-filter_complex", graph, "-map", "[m]", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=120).stderr
    if "Summary:" not in err:
        raise SystemExit(err[-1500:])
    log, summary = err.split("Summary:")
    level = lambda v: 10 * np.log10(np.mean(10 ** (v / 10))) if len(v) else float("nan")
    m = [(float(t), float(v)) for t, v in re.findall(r"t: *([\d.]+) .*?M: *(-?[\d.]+)", log)]
    scenes = []
    for k in range(6):
        v = np.array([x for t, x in m if k * T + 1 < t <= (k + 1) * T and x > -70])
        scenes.append(level(v[v > level(v) - 10]))
    i, lra, tp = (float(re.search(rf"{n}: *(\S+)", summary)[1]) for n in ("I", "LRA", "Peak"))
    return f"{path.stem:10s} {track:7s} {setting:8s} {i:6.1f} {lra:5.1f} {tp:5.1f}   " + " ".join(f"{x:6.1f}" for x in scenes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--mix", default="film,talk,action")
    ap.add_argument("--gain", default="0", help="the mix this many dB louder or quieter, e.g. -4,0,4")
    ap.add_argument("--track", default="5.1,stereo,2ch")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(a.jobs) as pool:
        jobs = []
        for kind in a.mix.split(","):
            x = make(kind)
            for g in a.gain.split(","):
                p = Path(td) / f"{kind}{float(g):+.0f}.wav"
                write(p, x * db(float(g)))
                jobs += [(p, t, s) for t in a.track.split(",") for s in loudness.LOUDNESS]
        print("mix        track   setting       I   LRA  peak   scenes")
        for line in pool.map(lambda j: row(*j), jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
