# Development

## Run from source

```bash
git clone https://github.com/applehat/plex-clean-filter
cd plex-clean-filter
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sudo apt-get install -y ffmpeg          # plus espeak-ng and flite only to rebuild the synthetic test clip
./cleanfilter info                      # shows detected GPU / working encoders
```

## Try the interface without a library

For trying the interface without a real library, `scripts/dev_server.py` starts the web UI on
a throwaway synthetic library with a realistic review file (everything lives under `.dev/`):

```bash
uv run --no-project --python 3.12 --with fastapi --with uvicorn --with numpy python scripts/dev_server.py --port 8791
```

Options: `--port N` (default 8790), `--lib DIR` (also serve a folder, repeatable), `--host H`
(use `0.0.0.0` to open it from a phone on your network) and `--reset` (regenerate the sample
review).

## Tests

```bash
python3 tests/make_synth.py        # build the synthetic test clip (needs espeak-ng)
PYTHONPATH=src python -m unittest discover -s tests -v
```

## This documentation

The pages live in `docs/` and are published on every push to `main`.

```bash
pip install -r docs/requirements.txt
mkdocs serve
```
