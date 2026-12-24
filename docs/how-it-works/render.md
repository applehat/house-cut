# How rendering works

* **Picture** (`--picture`, *Picture* in the Render dialog, default `$CLEANFILTER_PICTURE` or `1080p-sdr`):
  `1080p-sdr` scales a larger picture down to 1080p and converts HDR to SDR (a 56 GB 4K HDR remux comes out
  at 7.3 GB), `4k-sdr` only converts HDR to SDR, `4k-hdr` only lowers the
  bitrate, `original` leaves the picture alone. A source that already fits the profile is copied untouched
  unless a blur, a blanked scene or a spliced cut has to change it.
  With an NVIDIA card the film is decoded, scaled and tone-mapped on the card (NVDEC, `scale_cuda`,
  `tonemap_opencl`) and encoded with NVENC: a 4K HDR film converted at about 8 times real time on an
  RTX 3070 Ti, against 2.3 times with the same steps on the CPU (measured on excerpts). Spliced cuts and
  blur still convert on the CPU, as do machines without NVENC; if the GPU route fails to start the render
  falls back to the CPU by itself. `CLEANFILTER_GPU_CONVERT=0` forces the CPU route.
* **Sound** (`--sound`, default `$CLEANFILTER_SOUND` or `both`): the mutes are made on the full surround
  track, then it is mixed down. `both` writes a **stereo track that plays by default** and a 5.1 track
  (AC-3 640 kbit/s); `stereo` and `5.1` write one of them; `original` keeps every kept track in its own
  layout. The stereo mix puts the dialogue channel into both sides at full level, behind a limiter: a
  cinema mix has quiet speech, the usual downmix turns it down further, and on a TV or sound bar it gets
  lost. A stereo source stays as it is. With a profile other than `original` the clean edition has one
  language track set, not the duplicates in other formats.
* **Loudness** (`--loudness`, default `$CLEANFILTER_LOUDNESS` or `off`): `clearer` and `night` make the sound
  comfortable on a TV at normal volume, see [below](#loudness).
* **Cut scenes** (`--cuts`, default `$CLEANFILTER_CUTS` or `blank`): a cut without its own setting goes
  **black and silent for its length** ("Scene removed" on screen), so nothing is spliced and the film keeps
  its length; `splice` removes the scene instead (gentle cut or bridge card, below). Each cut can choose
  its own in the review.
* **Mutes only:** the video is stream-copied when it already fits the picture profile; audio re-encoded with `volume=enable='between(t,a,b)':volume=0`
  (or a bleep mixed in). With the default `--mute-mode centre`, surround tracks are split into channels
  (`channelsplit`), the centre gets the mute filter, the other channels are silenced over the spans the plan marks, and the channels are joined again.
* **Removed scenes:** kept ranges trimmed and concatenated, frame-accurate, video re-encoded, with
  gentle joins or bridge cards (see [Cuts and bridge cards](../how-it-works/cuts.md)).
* **Blur:** only the NudeNet boxes are blurred (Gaussian by default, soft elliptical edges),
  interpolated between samples. FFmpeg blurs the decoded frames itself; the app only streams
  a small greyscale mask per frame (480 px wide, scaled up in FFmpeg) that says where. So a
  blur render keeps the source's bit depth, colour signalling (BT.2020/PQ/HLG tags) and HDR10
  mastering-display / content-light metadata exactly as a cut-only render does. The blur
  strength of a segment follows its typical box size.
* Re-encoding (a picture profile that changes the film, cuts or blur): the whole video stream is re-encoded, not only the changed spans
  (HEVC NVENC `-preset p5 -rc vbr -cq 21`, or libx265 `-crf 20 -preset medium`, H.264 libx264
  `-crf 18`). Dolby Vision layers and HDR10+ dynamic metadata are dropped; a Dolby Vision
  profile 7 or 8 film keeps its HDR10 base picture, but a profile 5 file (no HDR10 base) would
  show wrong colours and should not be rendered.
* **Rendering again after a small change:** when only mutes, subtitles or the sound changed, the picture is copied
  from the existing clean copy and only the sound and subtitles are made, which takes a fraction of the time. The
  app records what each clean copy's picture was made from (the source's size and date, picture profile, encoder
  and quality, frame rate, cuts and cards, blanked and blurred scenes) in `clean-copies.json` in the config
  folder. The picture is only reused when all of that is the same, the clean copy on disk is still the file the
  app wrote, and the copied picture lands at the same time as before; otherwise it is encoded and the job log
  says why (`[picture] encoding the picture again: ...`). `--full-encode`, or *Encode the picture again* in the
  Render dialog, always encodes. *Overwrite* has to be on, as for any second render. A bigger or smaller cut, or
  a new blanked scene, changes the picture and needs the full encode.
* The old clean copy is replaced only when the new one is finished, so a render that fails leaves it as it was.
  Until then the disk holds the old copy, the new picture and sound, and the new file: about twice the size of
  the clean copy has to be free.
* Encoder auto-detect order: NVENC, then QSV, then VAAPI, then libx264/libx265.
  Each is tested with a tiny real encode first. If HEVC NVENC isn't available
  (some older cards), H.264 NVENC is used before falling back to the CPU.
* Output: `<name> {edition-Clean}.mkv` next to the original (or in `--out-dir`), or `Title (Year)/Title (Year).mkv` in the
  [clean library](../guide/render.md#where-clean-copies-go).
  An existing `{edition-...}` tag in the source name is replaced.

## Loudness

`clearer` and `night` (`src/cleanfilter/loudness.py`) run after the mutes and before the encoder, in the same pass as
the rest of the sound.

* On a surround track the dialogue channel and the other channels are levelled separately: slow compressors with a
  fixed make-up gain, 20 ms attack and 600 to 800 ms release. Quiet speech gets up to 12 dB (`clearer`) or 14 dB (`night`), the
  quiet parts of the other channels 3 or 5 dB, and loud parts are turned down. An explosion does not push the speech down
  and the music does not swell between lines. Stereo, mono and layouts without a dialogue channel are levelled as a whole, so there
  speech cannot be raised on its own.
* The stereo mix already has the dialogue in both sides at full level. The 5.1 track gets the 3 dB that takes
  to match; the stereo mix gets no extra boost.
* The levels aim at broadcast TV: ordinary speech near -24 LUFS and the whole film near -23 (EBU R128 asks for -23, the
  American ATSC A/85 for -24), so a film needs the same volume as a programme.
* A limiter keeps the samples below -3 dBFS, which leaves room for peaks between samples and for the encoder.
* **Muted words stay muted.** Every step multiplies the samples by a gain, so silence stays silence however far the
  gain has come up. The limiter's 5 ms look-ahead is taken off again, so nothing moves against the picture. During a mute of
  the dialogue channel only, the levels of the other channels do not depend on it. What those channels carry does play
  up to 3 dB (`clearer`) or 5 dB (`night`) louder than without the setting, less than speech gains.
* `--sound original` normally copies a track nothing has to change; with a loudness setting every kept track is
  encoded again in its own layout, and the job log says so.
* A change of only this setting copies the picture from the existing clean copy.
* *Check mutes* and `--verify` build the sound from the review without this setting, at the original levels. The muted
  parts are the same, but a faint word left in the other channels is quieter there than in the clean copy.

Measured on synthetic mixes (`scripts/experiments/loudness_eval.py`: computer speech, noise as music, explosions and
gunshots; no real film). I is the integrated loudness in LUFS, LRA the loudness range in LU, the peak is the true peak in
dBTP before encoding:

| Mix, track | Setting | I | LRA | Peak | Whisper | Speech | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Film, stereo mix | off | -20.5 | 21.1 | -0.1 | -36.9 | -28.7 | -17.2 |
| | clearer | -22.6 | 12.3 | -3.0 | -28.3 | -24.1 | -18.8 |
| | night | -23.8 | 9.6 | -3.0 | -27.3 | -24.4 | -20.8 |
| Film, 5.1 | off | -19.9 | 22.9 | 0.2 | -41.3 | -33.8 | -17.2 |
| | clearer | -22.1 | 12.5 | -3.3 | -28.2 | -24.1 | -18.3 |
| | night | -23.4 | 9.7 | -2.9 | -27.3 | -24.5 | -20.4 |
| Film, stereo source | off | -20.8 | 22.4 | 0.1 | -41.6 | -31.8 | -18.0 |
| | clearer | -21.7 | 12.7 | -2.0 | -30.9 | -27.2 | -18.3 |
| | night | -22.7 | 10.2 | -2.0 | -29.4 | -26.9 | -20.0 |

There is no measuring run first, so a film far from the usual level is not brought exactly to -23: the stereo mix of a
film that is nearly all talk came out at -24.6 and one that is nearly all action at -20.1 (`clearer`), and a mix 4 dB
louder or quieter ends about 2 dB louder or quieter. Measuring first would hit -23 every time at the price of decoding the
sound twice (about 3 minutes for a 2-hour remux), and it would turn the speech of an action film down.
