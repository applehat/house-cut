# Nudity and sex scenes

!!! warning "Treat these as suggestions"
    Nudity detection has been measured on two films and still flags things that are not nudity. Look at each item before you approve.

Frames sampled at 2 fps through NudeNet. Default classes:
exposed genitalia, female breast, buttocks, anus. Hits are merged across gaps up to
1.5 s and padded 0.5 s. Boxes are stored per sampled frame.
Policy `auto`: cut if an explicit class (genitalia/anus exposed) appears or the
segment is longer than `--cut-longer-than` (10 s); otherwise blur.
A single frame is weak evidence, so each hit is **confirmed** before it is trusted: the
moments around it are re-sampled densely (`--confirm-fps`, default 12 fps) and the hit counts
only if the same class shows up in at least `--confirm-min-frames` (default 5) consecutive
dense frames with a consistent box, tolerating `--confirm-max-gap` (default 2) misses.
Hits that fail are not discarded: they stay in the review with the action *keep*
(`"confirmed": false` in the review file) and the review screen shows them faded as *less certain*. The confirmed blur boxes are grown by 25 %
on each side (`--box-margin`) so the blur covers the whole area. Per-class confirmation
thresholds can be set with `--class-thresholds` (the default raises exposed male genitalia
to 0.55 because that class produces the most false alarms; `none` removes the overrides).
Black letterbox bars are cropped before detection so films shot in wide formats are not
squashed into the model's square input (`--no-letterbox-crop` turns that off).
Two NudeNet models are supported (`--nudity-model`): `320n` (bundled, fast) and `640m`
(larger and more accurate, recommended on a GPU). `auto`, the default, uses `640m` when the
scan runs on CUDA and `320n` otherwise. `640m.onnx` (about 104 MB) is downloaded on first use
into the models folder (`/config/models` in Docker), checked against a sha256, and the job
log shows the download progress; if the download fails the scan falls back to `320n` with a
warning. Set `CLEANFILTER_NUDENET_DOWNLOAD=0` to never download (offline setups): `640m` is
then used only if the file is already in the models folder or `CLEANFILTER_NUDENET_640M`
points to it.
HDR films are tone-mapped to SDR before detection (NudeNet was trained on SDR pictures; on raw
PQ frames skin-tight costumes score higher). `--no-tonemap` turns that off.

## A second opinion on every box

NudeNet alone confuses skin-tight superhero suits,
faces, hands, bare male chests and round objects with exposed skin, and a costume looks the same in
every frame, so the dense confirmation cannot catch it. Every box NudeNet reports is therefore also
shown to SigLIP (the same local zero-shot image model the sex-scene detector uses) with plenty of
context around it (four and six times the box size, so it sees the whole person, not a patch of
fabric). SigLIP compares "a topless woman", "bare breasts", "naked buttocks", "a naked person"
against "a clothed person", "a person in a costume", "a man's bare chest", "a face", "a hand" and
"an object". A segment keeps its suggested blur or cut when, in at least half its frames, the
nude prompts win at least 20 % of the probability (`--verify-accept`, default 0.2). Segments
between 0.05 and 0.2, or with one frame at 0.5 or more, become *unconfirmed* **keep** items for
you to check; the rest are left out of the review (and listed under `rejected` in the nudity
JSON). `--no-verify` turns the second opinion off. It costs a few minutes per film on a GPU.
How well this works is measured, with numbers, in [ROADMAP](https://github.com/applehat/plex-clean-filter/blob/main/ROADMAP.md); NudeNet and the second
opinion can both still be wrong, which is one reason for review-first.

## The blur covers whole shots

NudeNet misses frames (motion, a turned body, a partial view),
so a blur built from its hits alone switches off and on inside a shot, and the nudity flashes
between two blurs. Once a shot has accepted nudity, the blur now covers that shot from its first
frame to its last. The shot is re-detected at 6 fps. At each moment the blur covers every box seen
within half a second; across a longer miss the boxes on both sides are joined, and before the
first or after the last hit the nearest boxes are held to the shot's edges. Inside such a shot,
weaker boxes (down to 0.6 times the threshold) are covered too, so a second person is not left
out. When tracking is uncertain the whole frame is blurred for that shot: hits in under 30 % of
its frames, a very large region, or fast motion. Cutaways of up to 3 s between two covered shots
are covered as well. So are longer ones, up to 12 s, while covered shots make up most of the
scene so far. The covered shots become one segment, so a long stretch is suggested as a cut
(`--cut-longer-than`), with a bridge card. Shot cuts come from ffmpeg's scene score.
`--no-shot-coverage` goes back to blurring only around the hits.

## Sex scenes

On by default. Scattered nudity frames do not tell you where a
scene starts and ends, so a second detector looks for whole scenes. It adds roughly 10 to 30 minutes
per film; turn it off with `--no-scenes` on `analyze` or the *Detect sex scenes* box in the Analyze
dialog, or run it alone with `detect-scenes "$V"`.
It decodes only the keyframes, finds shot boundaries, scores each frame with a local zero-shot
image model (SigLIP base, Apache-2.0, downloaded on first use into the models folder) against a list of text prompts, and groups the shots into scene blocks, snapping the
edges to shot cuts and gaps in dialogue. Sound tags in subtitles such as "(moaning)" and
overlapping nudity hits count as small extra evidence.
A block is only suggested as a **cut** when the evidence is strong: at least two distinct
shots with a frame scoring 0.8 or more, and a peak frame of 0.9 or more. Anything weaker
that still looks suspicious becomes an *unconfirmed* **keep** segment for you to look at, and
its confidence is capped so it can never become a cut by itself. The prompts live in
`scene-prompts.txt` in the config folder (written there with the defaults on first use, so you
can edit it):
add a line under `[neutral]` when something scores high wrongly, or under `[positive]` for
something it misses. The thresholds were tuned on a single film, so treat the detector as
experimental and always check its segments in review.
