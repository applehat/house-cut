# Command line

```bash
CF=./cleanfilter
V="/data/Movies/Movie (2010)/Movie (2010).mkv"

$CF analyze "$V"                    # -> Movie (2010).cleanfilter.json, status pending_review
$CF analyze "/data/Movies/Some Folder" --recursive --limit 5
$CF show "Movie (2010).cleanfilter.json"
$CF approve "Movie (2010).cleanfilter.json" --by me
$CF render "$V"                     # finds the film's review file
$CF render "$V" --bleep             # 1 kHz bleep instead of silence
$CF render "$V" --force             # skip the approval check
$CF render "$V" --dry-run           # print the ffmpeg command
$CF render "$V" --overwrite         # render again; the picture is copied when only mutes or subtitles changed
$CF render "$V" --overwrite --full-encode   # render again and encode the picture too
$CF render "$V" --no-snap           # keep cut edges exactly as reviewed
$CF render "$V" --hard-cuts         # old-style hard splices: no snapping, fades or cards
$CF summarize "Movie (2010).cleanfilter.json"   # write bridge-card text for long cuts (local model)
$CF render "$V" --subtitle-style clean   # stars (default) | clean | playful | remove
$CF analyze "$V" --no-crude         # leave out crude lines (on by default)
$CF analyze "$V" --no-llm           # crude lines with the local filter only; nothing is sent anywhere
$CF analyze "$V" --thorough         # also listen to the centre channel (surround films; on by default with a GPU)
$CF analyze "$V" --no-thorough      # skip that second pass
$CF verify "$V"                     # build the clean audio, listen to it, list listed words still audible
$CF verify "$V" --fix               # widen leaking mutes / add missing ones, repeat up to 3 rounds
$CF narrow-crude "$V"               # older review: mute only the crude words of its crude lines (needs approval again)
$CF render "$V" --verify            # check the muted audio after rendering (result in the job, never blocks)
$CF render "$V" --verify-fix        # repair the review first, then render
$CF render "$V" --mute-mode all     # surround: silence every channel (default: the dialogue channel only)
$CF render "$V" --loudness clearer  # off (default) | clearer | night: comfortable on a TV at normal volume
$CF loudness-samples "$V" --at 1:02:03   # the same minute in every loudness setting, to pick by ear (not into the library)
$CF serve                           # web UI on port 8787

# individual detectors (write detector JSON, not review files)
$CF detect-profanity "$V" [--source whisper|subs|auto|both] [--backend auto|whispercpp|faster-whisper] [--model large-v3-turbo|small|...] [--tiers strong,blasphemy|all]
$CF detect-profanity "$V" --mode guided    # only listen around subtitle lines with listed words (faster)
$CF detect-profanity "$V" --no-close-pass  # previous behaviour: Whisper word times, no close pass
$CF render "$V" --sidecar-subs             # also write .srt sidecars (subtitles are embedded in the MKV by default)
$CF compare-reviews A.cleanfilter.json B.cleanfilter.json   # diff two analyses of the same title
$CF detect-nudity "$V" [--fps 2] [--threshold 0.45] [--policy auto|cut|blur] [--cut-longer-than 10]
                         [--no-verify] [--verify-accept 0.2] [--no-tonemap] [--no-shot-coverage]
$CF detect-crude "$V" | movie.srt [--subs movie.srt] [--profanity profanity.json] [--no-llm]   # crude lines only
$CF detect-scenes "$V" [--nudity review.json] [--prompts FILE]   # sex-scene blocks (experimental)
$CF analyze "$V" --no-scenes                                     # leave sex-scene detection out of a full analysis (on by default)

# EDL export for review in other tools
$CF make-edl "Movie (2010).cleanfilter.json" -o "Movie (2010)"   # .edl + .combined.json
```

`render`, `verify` and `narrow-crude` find the film's review [wherever the settings put it](settings.md#where-reviews-are-kept);
`--review-dir DIR` looks in that folder only.

Useful options: `--review-dir`, `--work-dir`, `--out-dir`, `--edition Name`,
`--encoder auto|nvenc|qsv|vaapi|software`, `--codec auto|h264|hevc`,
`--blur-method gaussian|box|pixelate`, `--blur-boxes interpolate|hold`,
`--no-subtitles`, `--no-mask-subs`, `--subtitle-style stars|clean|playful|remove`,
`--substitutions FILE`, `--overwrite`, `--device auto|cpu|cuda`.

Every setting that can also be an environment variable is listed under [Settings and variables](settings.md).

In Docker, the same commands work inside the container:

```bash
docker exec house-cut python3 -m cleanfilter info
```
