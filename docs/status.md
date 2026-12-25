# Project status

As of December 24, 2026.

One film has been taken all the way through on the owner's machine (Windows 11, RTX 3070 Ti): a
56 GB 4K HDR remux of a 2 h 08 m film became a 7.3 GB 1080p SDR clean copy in 32 minutes of rendering,
after about 16 minutes of analysis. What follows is what that run and the tests behind it showed.

A second film (88 minutes, 1080p) was done in the Docker container on an Unraid server with a Quadro M4000: 47 minutes
of analysis and 44 minutes for the first render, most of it the mute check listening to the film. A full encode took
28 minutes. Changing one mute reused the picture, and a cancelled render left the earlier copy whole.

A 4K HDR film (108 minutes, 48 GB) followed on the same server: 142 minutes of analysis, 32 minutes of mute check and 90
minutes for the picture, because that card cannot decode HEVC. The 1080p SDR copy was compared with the original by eye.

## Works, and was used on that film

| Step | What it does | Measured |
| --- | --- | --- |
| Language | Subtitles are the record of what is said; Whisper and a forced aligner time each listed word, and a word that cannot be pinned down mutes its whole line | 228 mutes; every listed subtitle word covered |
| Crude lines | A language model you configure (DeepSeek preset, any OpenAI-compatible endpoint) reads the script for innuendo, crude jokes, slurs and swear words the list does not have | 173 lines, about $0.29 for the film; it over-flags (a song lyric was muted) |
| Review | A list to skim on a phone or desktop: the line, what its subtitle will read, mute or keep; previews play the audio as it will be rendered | used by the owner on a phone |
| Mute repair | Before rendering, the muted audio is listened to and mutes are widened or added until no listed word is recognised | 8 minutes; 6 to 18 words fixed per run, 0 left |
| Surround muting | The dialogue channel is silenced and music plays on; shouted words and words carried by other channels silence everything | chosen by ear by the owner |
| Cut scenes | Black screen and silence for the scene's length ("Scene removed"); the film keeps its length | 2 scenes |
| Picture | 1080p SDR by default (also 4K SDR, 4K HDR, original); decode, scaling and tone-mapping on the NVIDIA card | 7.2 times real time |
| Sound | A stereo track with dialogue at full level, played by default, plus a 5.1 track; mixed down after the mutes | owner: "much better" than the 5.1 on a sound bar |
| Subtitles | A full cleaned track and a forced track with the lines long mutes silence | 210 words cleaned, 149 lines replaced |
| Output | Plex-named copy in a clean library folder, Plex scan | played from Plex |

## Built and tested, but not proven on a real film

- Nudity detection and blur: measured on two films (see [Nudity and sex scenes](how-it-works/nudity.md)); the
  verifier's true examples all come from one scene. Parked; treat the nudity list as suggestions.
- Sex-scene detection: on by default, mostly review-only suggestions, some false.
- Spliced cuts with bridge cards (the alternative to blanking): unit-tested and tried on excerpts; no full film.
- Automatic analysis of new media by age rating: tested against mocked Plex responses only.
- Cancel on Windows: tested with stand-ins only.
- The mute repair can miss words: on the second film a later check found four words the first had not heard.
- Loudness settings (*Clearer speech*, *Night*), off by default: measured, but nobody has listened to them yet.
- The Docker images: built and tested by CI on every push; the GPU picture route has only been run
  natively on Windows.

## Known gaps

The full list with details is in [ROADMAP.md](https://github.com/applehat/house-cut/blob/main/ROADMAP.md).

- Check mutes listens at the original level, not at the chosen loudness setting.
- A mute repair can still find a new word in a later run: small changes in noisy sound change what Whisper hears.
- Spliced cuts and blurs are still converted on the CPU, also with an NVIDIA card.
- That Plex shows the forced subtitle track by default is unchecked.
