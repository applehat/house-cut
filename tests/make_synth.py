#!/usr/bin/env python3
"""Build a synthetic test movie with known profanity timings, cuts-free video,
embedded + sidecar subtitles. Speech is generated locally with espeak-ng / ffmpeg flite.

Output: tests/media/Synth Test (2026).mkv  (+ sidecar .srt)
Ground truth: tests/media/synth_truth.json
"""
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
MEDIA.mkdir(exist_ok=True)

SENTENCES = [
    ("Hello there, welcome to the show.", "espeak"),
    ("This is a shit day for a test.", "espeak"),
    ("Oh my god, look at that!", "flite"),
    ("The weather is nice and sunny.", "flite"),
    ("What the fuck is going on here?", "flite"),
    ("Jesus Christ, that was close.", "espeak"),
    ("Please pass the salt and pepper.", "espeak"),
    ("You are such a dumbass sometimes.", "flite"),
    ("God bless this family and our home.", "espeak"),
    ("That was damn good coffee.", "flite"),
]
GAP = 1.2  # silence between sentences
LEAD = 1.5


def dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True, check=True).stdout)


def tts(text, engine, out):
    if engine == "espeak":
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-w", str(out), text], check=True)
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"flite=text='{text}':voice=slt",
                        "-ar", "22050", str(out)], check=True)
    wav = out.with_suffix(".n.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-ar", "22050", "-ac", "1", str(wav)], check=True)
    return wav


def main():
    parts = []
    truth = []
    t = 0.0
    sil = MEDIA / "sil.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", str(LEAD), str(sil)], check=True)
    parts.append(sil); t += LEAD
    cues = []
    for i, (text, eng) in enumerate(SENTENCES):
        w = tts(text, eng, MEDIA / f"s{i}.wav")
        d = dur(w)
        truth.append({"text": text, "engine": eng, "start": round(t, 3), "end": round(t + d, 3)})
        cues.append((t, t + d, text))
        parts.append(w); t += d
        g = MEDIA / f"g{i}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", str(GAP), str(g)], check=True)
        parts.append(g); t += GAP
    lst = MEDIA / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    audio = MEDIA / "speech.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(audio)], check=True)
    total = dur(audio)

    def ts(x):
        ms = int(round(x * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    srt = "\n".join(f"{i}\n{ts(a)} --> {ts(b)}\n{txt}\n" for i, (a, b, txt) in enumerate(cues, 1))
    emb = MEDIA / "embedded.srt"
    emb.write_text(srt)
    name = "Synth Test (2026)"
    side = MEDIA / f"{name}.en.srt"
    side.write_text(srt)
    out = MEDIA / f"{name}.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration={total:.3f}",
                    "-i", str(audio), "-i", str(emb), "-map", "0:v", "-map", "1:a", "-map", "2:s",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "48", "-c:a", "aac", "-b:a", "128k",
                    "-c:s", "srt", "-metadata:s:s:0", "language=eng", "-shortest", str(out)], check=True)
    (MEDIA / "synth_truth.json").write_text(json.dumps({"duration": total, "sentences": truth}, indent=2))
    print(out, total)
    for s in truth:
        print(s)


if __name__ == "__main__":
    main()
