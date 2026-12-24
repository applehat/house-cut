# Rendering and output

A film can be rendered once its review is approved. The choices on this page are set under **Settings → Clean
copies**, and the Render dialog can change them for one film.

![The Render dialog](../images/render.png){ width="640" }

## Where clean copies go

![The Clean copies settings, with the folder picker](../images/settings-output.png){ width="640" }

| Choice | Result |
| --- | --- |
| **Next to the original** (default) | `Title (Year) {edition-Clean}.mkv` in the film's own folder. Plex shows it as another edition. |
| **In a separate clean library folder** | `Title (Year)/Title (Year).mkv` in the folder you pick, and `Show/Season 01/...` for episodes. Point a separate Plex library at that folder. |

Press **Browse** to pick the folder. The app checks it can write there, and refuses a folder that holds your
originals. In Docker it also refuses a folder that is not on a mapped path, because those files would be lost
when the container is updated.

Films in the clean library are not listed as films to analyze. Two versions of one film, such as a 4K and a
1080p file, share one clean file name, so the second render replaces the first unless *Overwrite* is off.

## Picture

| Choice | Result |
| --- | --- |
| **1080p SDR** (default) | A small file. 4K is scaled down and HDR becomes SDR. A 56 GB remux came out at about 7 GB. |
| **4K SDR** | Keeps 4K, HDR becomes SDR. |
| **4K HDR** | Keeps both at a lower bitrate. |
| **Original** | Copied untouched, unless a blur or a cut has to change it. |

## Sound

| Choice | Result |
| --- | --- |
| **Stereo plus 5.1** (default) | The stereo track plays by default, with dialogue at full level for TVs and sound bars. |
| **Stereo only**, **5.1 only** | One of the two. |
| **Original** | Every kept track in its own layout. |

## Cut scenes

| Choice | Result |
| --- | --- |
| **Black screen and silence** (default) | "Scene removed" on screen; the film keeps its length. |
| **Remove the scene** | The film gets shorter, with a fade or a [card](../how-it-works/cuts.md). |

## Rendering a film again

Change a mute or the subtitle style, approve, and render again: the picture is copied from the clean copy you
already have, so only the sound and subtitles are made. A changed cut, blur or picture choice needs the full time
again. Tick **Encode the picture again** in the Render dialog to start from the original anyway. If a render
fails, the clean copy you had stays as it was.

For the details, see [how rendering works](../how-it-works/render.md).
