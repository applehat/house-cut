# Install with Docker

For hosts other than Unraid. Copy
[`docker-compose.yml`](https://github.com/applehat/plex-clean-filter/blob/main/docker-compose.yml), change the media
folder and the libraries, and start it:

```bash
docker compose up -d
```

Then open `http://<host>:8787/`.

The parts to change:

```yaml
volumes:
  - /path/to/Media:/data        # your media, read/write
  - ./config-data:/config       # settings, word list and downloaded models
environment:
  - CLEANFILTER_LIBRARIES=/data/Movies,/data/TV Series
```

The published image is for NVIDIA cards and needs the NVIDIA container runtime. For a CPU or Intel Quick Sync,
build the other image yourself: see [Docker images](../reference/docker-images.md).

Everything else, including where clean copies go, is set on the **Settings** tab.
