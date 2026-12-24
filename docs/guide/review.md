# Reviewing a film

The **Review** tab, with no title picked, lists every title whose review is waiting for
approval, newest first. Pick one (or use **Review** on a library row) to open it. The page
address contains the title (`#review/<id>`), so you can bookmark it or send the link;
`#jobs` opens the Jobs tab the same way.

The layout also works on a phone: the library becomes one card per title, the review screen
stacks with the player pinned at the top, and dialogs open as bottom sheets.

![The review on a phone](../images/review-phone.png){ width="260" }

## The list

The review is a list you skim: accept what is suggested and spot-check. Each row shows
the time, the word or line, **what the clean subtitles will read** for it (the replacement word, the
whole cleaned line for a line mute, and for a crude line the line with `[...]` for the crude words, or your own
text), and the switch: **Mute all** (every speaker goes silent),
**Mute dialogue** (only the speech; music and effects play on) or **Keep**. The lit button is what will happen,
and the line above it says why ("Everything goes silent: shouted"). Switching between the two mutes plays the line so
you can hear the difference. See [Muting on surround tracks](../how-it-works/language.md#muting-on-surround-tracks);
a film without a dialogue channel (stereo) shows just *Mute* and *Keep*. Tap a row to play it; on a phone its details (custom
subtitle text, start and end) open under the row and a second tap
closes them. There is no one-by-one review queue.

## Filters

The chips at the top of the list pick the kind of content: *Language*, *Nudity*,
*Sex scenes*, *Crude sentences* or *Manual* (only kinds this film has). Under *Language* you can
narrow to a word tier (*Strong*, *Moderate*, *Blasphemy*, *Mild*; a word in two tiers counts under
both) and switch between **By time** and **By word** (all occurrences of a word together, with
one-click mute or keep for the whole group). On a surround film a second set narrows the mutes to *Mute all*,
*Mute dialogue*, *Loud music here* (music plays on loudly under the word: worth a listen) or *Changed by you*. Every chip's number is the number of rows it shows.

## Likely and less certain

Everything in the list is a suggestion from a detector. When a
detector is unsure (a nudity hit seen in too few neighbouring frames, see
[Nudity](../how-it-works/nudity.md); a weak sex-scene block; a crude sentence below the mute
threshold) the item comes in as *keep* and is shown **faded, with a "less certain" tag**, in
its place in the list, together with why it was flagged ("seen in 2 of 18 nearby frames").
Nothing is hidden: pick blur, cut or mute on any of them that is real. When a kind has both,
*Likely* and *Less certain* chips split it. Nudity hits that the second opinion rejects (costumes, faces, hands, objects)
are not in the list at all; the nudity JSON keeps them under `rejected`.

## Bulk actions

The *Bulk actions* panel follows the filters: per tier under Language
("Mute strong words"), and per kind for the others ("Blur all likely nudity", "Cut all sex scenes";
"likely" leaves the less certain ones alone). With a kind picked it shows only that kind's
actions. *Switch the N mutes in the list to* sets every mute the filters show to *Mute all*, *Mute dialogue* or back to
*Automatic*: filter to *Loud music here* and mute them all in one tap. *Reset to suggested* puts back what the detector suggested.

## Original / Clean

The switch above the player chooses what you hear and see.
*Original* is the film as it is (the main soundtrack, nothing muted, blurred or cut).
*Clean* is what the clean edition will be: the server makes each short clip with its audio run
through the same mute graph the render uses (the film's mute mode, the main audio track with its real
channel layout, then a stereo downmix), using your keep / mute choices as they are right now,
saved or not; change a segment and the clip is rebuilt. Blurred regions are blurred and cuts are
skipped on the picture. What each mute silences is what its row shows. The original is streamed straight from the
file only in *Original* mode, and only when the browser can play the file and its main
soundtrack is the first audio track.

## Player and timelines

A large player sits above two timelines. The *whole-movie* bar
shows every segment as a marker (tap or drag to seek). The *zoomed strip* shows the
selected segment's neighbourhood with handles you drag to adjust its start and end.
*Lead-in* (2, 3 or 5 s) sets how much plays before a segment. Previews are short
browser-playable clips made on demand (the original is streamed with Range requests
when your browser can play it); the clips for the next segments are fetched ahead of time.

## Actions

Language segments (profanity and crude sentences) can only be **mute** or
**keep**. Picture segments (nudity and sex scenes) can be **blur**, **cut** or **keep**.
*Keep* means "leave this alone".

## Subtitles

*Subtitles for muted words* (under the title) picks how muted words look in
this film's subtitles: `*****`, clean words, playful words or removed (see
[Subtitles](../how-it-works/subtitles.md)). The segment panel shows what the selected word will
become and lets you type custom subtitle text for that segment; a muted crude sentence
shows `[...]` for its crude words and keeps the rest, unless you type your own text for the whole line.

## Subtitles over the player

The *Subtitles* menu shows the subtitles that will be written
into the clean edition (cleaned with the film's subtitle style and your current keep / mute
choices), *Original* shows the untouched text, *Off* hides them. They are drawn from the player's
film-time clock, on the original timeline, so they line up with every preview clip.

## Cuts

For a **cut**, the panel also shows *In the clean edition*: **Black screen and silence, same length** (the
default), **Remove it: fade to a card** (a bridge card) or **Remove it: gentle cut, no card**. A cut with a card also
has an editable card text and a **Write summary** button that asks a local language model to describe what the
story loses in that cut (see
[Cuts and bridge cards](../how-it-works/cuts.md)).

## Detection thumbnails

Nudity and sex-scene items show a thumbnail (with the detected boxes
drawn on nudity detections). Thumbnails and preview clips are decoded from before the requested
time, so Blu-ray `.m2ts` files do not show grey, blocky pictures, and HDR films are tone-mapped so
they do not look washed out. Tap it to see that frame larger in a popup over the page; tap
anywhere or press **Esc** to close it. The page stays where it was, and you decide on the row
itself.

## Check mutes

Listens to the clean audio of the whole film, as the saved review has it, and lists listed words that can still be
recognised (see [What each step does](../how-it-works/language.md#checking-the-mutes)). Each row jumps to that time; **Widen** and
**Add mute** fix it in one click. *Muting on surround tracks* (under the title) chooses, per film, between
silencing everything everywhere and the per-row choice.

## Saving

*Save* writes the review file. Editing an approved review sets it back to
*pending review*, so it has to be approved again before rendering.
