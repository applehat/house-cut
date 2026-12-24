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
