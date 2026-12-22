# House Cut

A local, free content filter for your own movies and shows. It finds swearing, crude lines, nudity and sex
scenes in a film, shows you a list to approve, and renders a **clean copy**. Your original files are never
modified, moved or deleted.

![The review page: the film, its timeline, and a list of lines with mute and keep](images/review.png)

## How it goes

1. **Analyze.** The app listens to the film, reads its subtitles and looks at the picture. You get a list of suggestions.
2. **Review.** Skim the list on a phone or a computer. Play anything you are unsure about, and switch it between *mute* and *keep*.
3. **Approve and render.** You get one MKV with the words muted, scenes blanked and subtitles cleaned to match, ready for Plex or any other player.

[Install on Unraid](install/unraid.md){ .md-button .md-button--primary }
[Install with Docker](install/docker.md){ .md-button }
[Your first film](guide/first-film.md){ .md-button }

## What stays private

Everything runs on your own machine. There are two exceptions, both off until you set them up:

- A [language model](how-it-works/crude-lines.md) for finding innuendo. It receives the film's dialogue text, with no title, audio or video.
- [Signing in to Plex](guide/plex.md), which contacts plex.tv to find your server.

The first use of some features also downloads their models.

!!! warning "No login"
    The web page has no password. Keep it on your home network or tailnet, and do not expose port 8787 to the internet.

<small>The film shown throughout is *Night of the Living Dead* (1968), which is in the public domain.</small>
