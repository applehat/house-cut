# Cuts and bridge cards

By default a cut scene is **blanked**: black and silent for its length, so the film keeps its running time. The rest of this page is about the alternative, **removing** the scene, which you choose per cut in the review or for a whole film with *Cut scenes* in the Render dialog.

A removed scene never jumps abruptly in the clean copy:

* **Snapping.** Each cut edge moves outward (a cut only ever grows) to a shot change or a gap in
  the dialogue if one is within about a second, so a cut does not chop a shot or a sentence.
  Shot changes are found with ffmpeg's scene score on a couple of seconds around each edge;
  dialogue comes from the saved transcript or the subtitles. Two cuts less than 1.5 s apart
  become one. `--no-snap` turns this off.
* **Gentle cut** (`plain`): a quick dip to black (0.25 s out, 0.25 s in) and a 0.12 s audio
  crossfade across the join. The crossfade takes 0.06 s of sound from each side of the join, so
  up to 0.06 s of audio from just inside the cut is mixed in at falling volume.
* **Bridge card** (`bridge`): the picture and sound fade out (0.75 s), a card is shown on
  black, then the picture fades back in. The card says *Skipped 1:19* and one or two sentences,
  e.g. "Wade and Vanessa spend a year together." It stays up 3.5 to 9 s depending on the
  amount of text, in a TV-readable size, with the sound silent. On HDR sources the text is drawn
  at about SDR white (not full PQ brightness).
* The output keeps the source's resolution, pixel format, colour signalling (HDR10 tags) and
  audio layout. Cut edges are put on the frame grid so picture and sound stay in sync however
  many cuts there are; subtitles shift by the cut time minus the card time.

## Card text

Type it in the review panel, or press **Write summary** (or run
`cleanfilter summarize <review.json>`). The summary is written by a small language model that
runs locally on the CPU (or an NVIDIA GPU in the CUDA image) from the dialogue (the fullest
English text subtitle track, or the Whisper transcript):

* It sees the dialogue inside the cut, plus up to 20 lines from the 3 minutes before and 12 lines
  from the 2 minutes after, in clearly marked sections, and is asked for one short sentence about
  the skipped part only, stating nothing the dialogue does not support. A part that is mostly
  music is described as a montage.
* It may only use names found in that dialogue: SDH speaker labels, or capitalised words said at
  least twice (once mid-sentence) and never in lower case. A word said once ("Hollywood") is not
  a name.
* Every answer is checked against the dialogue: each capitalised word must be an allowed name or
  written that way inside the skipped part ("Happy Valentine's day"), a place ("at a party") must
  come from the dialogue, and at most one other content word may be missing from it. A failed
  answer is retried once with the offending words banned, then dropped.
* Sound tags such as "(Moaning)" and listed swear words are removed before the model sees the
  dialogue, and an answer that mentions anything sexual, nudity or a listed word is thrown away.

With no dialogue, no model or a rejected answer the card just says "Scene removed." A wrong card
is worse than a plain one, so the checks lean towards the plain card. Still read the text before
you approve: the check catches invented names and places, not every wrong detail (for example the
wrong one of two characters who are both named nearby).

The default model is [Qwen3-4B-Instruct-2507](https://huggingface.co/onnx-community/Qwen3-4B-Instruct-2507-ONNX)
(Apache-2.0, 4-bit ONNX, about 4 GB). It is downloaded into the models folder (`/config/models/summary`
in Docker) the first time you ask for a summary, checked against pinned sha256 sums, and runs
with onnxruntime, so there is nothing else to install. A card takes about 10 to 15 s on a laptop
CPU and 5 to 7 s on a GPU, after a one-time 20 to 40 s load. Set `CLEANFILTER_SUMMARY_DOWNLOAD=0`
to never download it.
