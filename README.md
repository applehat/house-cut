<p align="center">
  <img src="assets/branding/banner.png" alt="House Cut logo: a teal and gold audio waveform with a pixelated blur block in the middle, next to the title House Cut and the tagline Your movies, your cut. Local, free, you approve every edit." width="100%">
</p>

<p align="center">
  <a href="https://github.com/applehat/house-cut/actions/workflows/docker.yml"><img src="https://github.com/applehat/house-cut/actions/workflows/docker.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://applehat.github.io/house-cut/"><img src="https://img.shields.io/badge/docs-website-teal.svg" alt="Documentation website"></a>
</p>

A local, free, VidAngel-style content filter for your own movies and shows. It finds swearing, crude lines, nudity
and sex scenes in a film, shows you a list to approve, and renders a **clean copy** with the words muted, scenes
blanked and subtitles cleaned to match. Your original files are never modified or deleted.

The result is an ordinary video file. House Cut works well with Plex: it can read age ratings from your server
and ask it to scan for new copies, but Plex is optional.

**[Read the documentation](https://applehat.github.io/house-cut/)**

<img src="docs/images/review.png" alt="Review page: the film paused on a muted line, the timeline with the mute marked, and a list of language items each with its line, its cleaned subtitle and mute or keep buttons" width="100%">

## How it works

1. **Analyze** a film. The app listens to it, reads its subtitles and looks at the picture.
2. **Review** the suggestions on a phone or computer: play a line, then *mute* or *keep*.
3. **Approve and render** one MKV, next to the original or in a separate clean library.

<table>
<tr>
<td width="34%" valign="top"><b>Review on a phone</b><br><br>
<img src="docs/images/review-phone.png" alt="Review page on a phone" width="100%"></td>
<td valign="top"><b>Library</b><br><br>
<img src="docs/images/library.png" alt="Library page listing films with their review status" width="100%"><br><br>
<b>Where clean copies go, and how they are made</b><br><br>
<img src="docs/images/settings-output.png" alt="Settings for clean copies: output folder with a folder picker, picture, sound and cut scenes" width="100%"></td>
</tr>
</table>

## Install

An NVIDIA GPU is recommended. The image is `ghcr.io/applehat/house-cut:latest`.

- [Unraid](https://applehat.github.io/house-cut/install/unraid/)
- [Docker](https://applehat.github.io/house-cut/install/docker/)
- [Windows with an NVIDIA GPU](https://applehat.github.io/house-cut/install/windows/)

Then follow [Your first film](https://applehat.github.io/house-cut/guide/first-film/).

The web page has no login, so keep it on your home network.

## Privacy

Everything runs on your machine. Two optional features contact other services once you set them up: a
[language model](https://applehat.github.io/house-cut/how-it-works/crude-lines/) that reads the dialogue text to find innuendo, and
[signing in to Plex](https://applehat.github.io/house-cut/guide/plex/).

## Status

Swearing, crude lines, muting and rendering have been used on a full film. Nudity and sex-scene detection are
still rough: treat them as suggestions. See the [project status](https://applehat.github.io/house-cut/status/) and the [roadmap](ROADMAP.md).

## License

MIT. See [LICENSE](LICENSE).

<sub>The film shown is <i>Night of the Living Dead</i> (1968), in the public domain. Also in the library: <i>Sintel</i>
and <i>Tears of Steel</i>, (CC) Blender Foundation, durian.blender.org and mango.blender.org, CC BY 3.0.</sub>
