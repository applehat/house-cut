# Automatic analysis

Off by default.

The **Settings** tab can make the app analyse new files by itself, so they are already waiting in the Review
queue when their age rating is at or above a level you choose (for example "PG-13 and above").
It only ever *analyses*: nothing is rendered until you review and approve the title.

- **Ratings** come from your Plex server (see [Connecting Plex](../guide/plex.md),
  matched to the file by path), then from `.nfo` files next to the media (`<mpaa>` / `<certification>`). No paid
  services. The rating is shown next to each title in the library, which can be filtered by it.
- Only the US film scale (G, PG, PG-13, R, NC-17, Unrated) and US TV scale (TV-Y, TV-Y7, TV-G,
  TV-PG, TV-14, TV-MA) are understood; a TV rating is compared with a film threshold as
  TV-14 = PG-13 and TV-MA = R. Another country's rating, or no rating, shows as
  **Rating unknown**, and by default unknown titles are *not* analysed (you can choose to
  analyse them anyway).
- Separate thresholds for movies and TV, which libraries to watch, what to detect (profanity,
  nudity, sex scenes, crude lines) and optional quiet hours. Settings are saved in the config folder
  (`auto-analyze.json`).
- The watcher scans the library every two minutes (`CLEANFILTER_AUTO_INTERVAL`, seconds), waits
  until a new file has stopped changing, skips trailers/extras, rendered editions and anything
  that already has a review or Clean edition, and queues **one job at a time**. It does not start
  while a job you started is running unless you allow that. Jobs it starts are marked "auto" in
  the Jobs list with the reason (for example "new, rated R").
- Only media that appears after you switch it on is considered. **Queue existing media...**
  is a separate action that first tells you how many titles it would queue and asks you to
  confirm.
