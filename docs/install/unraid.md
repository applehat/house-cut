# Install on Unraid

You need the **Nvidia Driver** plugin and a working NVIDIA GPU.

**1. Download the template.** In the Unraid terminal:

```bash
mkdir -p /boot/config/plugins/dockerMan/templates-user
curl -fsSL -o /boot/config/plugins/dockerMan/templates-user/my-plex-clean-filter.xml \
  https://raw.githubusercontent.com/applehat/plex-clean-filter/main/unraid/plex-clean-filter.xml
```

**2. Add the container.** Go to **Docker → Add Container**, pick **plex-clean-filter** from the *Template*
dropdown, check these values, and press **Apply**.

| Field | Value |
| --- | --- |
| Repository | `ghcr.io/applehat/plex-clean-filter:latest` |
| Network Type | `bridge` |
| Extra Parameters | `--runtime=nvidia` |
| WebUI Port | `8787` → `8787` |
| Media (Path) | `/data` → `/mnt/user/Media`, read/write |
| Appdata (Path) | `/config` → `/mnt/user/appdata/cleanfilter` |
| Libraries | `CLEANFILTER_LIBRARIES=/data/Movies,/data/TV Series` |
| NVIDIA_VISIBLE_DEVICES | `all` |
| NVIDIA_DRIVER_CAPABILITIES | `all` |

`Libraries` lists the folders with films to filter. Upper and lower case matter. Do not add the folder for
clean copies here.

**3. Open the page** at `http://<server>:8787/`. In **Settings**, choose [where clean copies go](../guide/render.md#where-clean-copies-go)
and, if you like, [connect Plex](../guide/plex.md).

Then try [your first film](../guide/first-film.md).

## Good to know

- Mount the media at the same container path Plex uses (often `/data`), so Plex can be asked to scan the right folder. If the paths differ, add a [path mapping](../guide/plex.md#path-mapping).
- Clean copies can go anywhere inside the mapped media folder. A folder outside it needs its own path mapping in the template first.
- Without the template, use **Add Container** in *advanced view* and enter the same values.
- Older cards such as the Quadro M4000 work, with limits: see [Older NVIDIA cards](../reference/transcription.md#older-nvidia-cards).
