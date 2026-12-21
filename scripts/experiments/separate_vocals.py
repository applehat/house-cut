"""Vocal separation with Demucs (htdemucs, MIT licence) for the dialogue-isolation experiment.

    python separate_vocals.py IN_STEREO_44K.wav OUT_MONO_16K.wav

Run it in a venv with torch + demucs + soundfile (not part of the app's requirements).
Reads/writes with soundfile (torchaudio's saver needs extra packages) and processes in chunks so a
whole film fits in 8 GB of GPU memory.
"""
import sys

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

src, dst = sys.argv[1], sys.argv[2]
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = get_model("htdemucs").to(dev).eval()
sr = model.samplerate  # 44100
vocals_idx = model.sources.index("vocals")
info = sf.info(src)
assert info.samplerate == sr and info.channels == 2, (info.samplerate, info.channels)
chunk = sr * 60 * 5  # 5-minute pieces, 2 s overlap handled by apply_model's own segmenting inside each piece
out = sf.SoundFile(dst + ".44k.wav", "w", samplerate=sr, channels=1, subtype="PCM_16")
done = 0
with sf.SoundFile(src) as f:
    while True:
        x = f.read(chunk, dtype="float32", always_2d=True)
        if not len(x):
            break
        t = torch.from_numpy(x.T.copy())
        ref = t.mean(0)
        t = (t - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            y = apply_model(model, t[None].to(dev), split=True, overlap=0.25, progress=False)[0]
        v = y[vocals_idx].cpu().numpy() * (ref.std().item() + 1e-8) + ref.mean().item()
        out.write(np.clip(v.mean(0), -1, 1))
        done += len(x)
        print(f"{done / sr / 60:.0f} min", flush=True)
out.close()
