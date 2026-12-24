# Crude lines

Innuendo, crude jokes and slurs often contain no swear word. *Detect crude lines* (on by default; also in
auto-analysis) mutes the crude words of such a line, or the whole line when they cannot be placed for certain.
Doubtful lines are added as review-only *keep* suggestions. The review screen says why each line was flagged and
when only some words are muted.

## Words or the whole line

The language model quotes the words that make a line unsuitable, and those are looked for in the film's sound.
Only they are muted when they were clearly heard, or when the words on both sides of them were. Otherwise the whole
line is muted: too much rather than a miss. `CLEANFILTER_CRUDE_MUTE=line` always mutes the whole line.

The subtitle keeps the line as it is spoken, with `[...]` for the crude words, also when the sound had to be muted for the
whole line. Mild innuendo (a language-model score below 0.7) is left audible and listed as a *keep* suggestion.

A review made before this can be updated without asking the language model again:
`cleanfilter narrow-crude FILM` (it then needs approval, and a new render).

## With a language model (recommended)

In Settings, *Language model for the crude-line pass*:

1. Keep **DeepSeek**, create a key at [platform.deepseek.com](https://platform.deepseek.com/api_keys) and paste it, or pick
   **Custom** for any OpenAI-compatible server: OpenAI (`https://api.openai.com/v1`), OpenRouter
   (`https://openrouter.ai/api/v1`), or your own Ollama (`http://BOX:11434/v1`) or llama.cpp.
2. Press **Test connection**, then **Save**.

This is the only feature that sends anything about a film to someone else: **the film's dialogue text**, as numbered
subtitle lines, goes to the provider you chose. The title, file name, audio and video are not sent. Your key is
stored in the config folder (`llm.json`) and is never shown again; change the server and you must enter it again.
The provider may charge for tokens: each job shows what it used, and Settings shows the running total and,
for DeepSeek, your balance. If the provider's content filter refuses a line, that line is added for review.

What the model looks for is in `crude-prompt.txt`, and lines with a term from `crude-terms.txt` are always flagged: muted, or
listed as a *keep* suggestion for the terms under `[tier:review]`. Both are editable in your config folder.

## Without one

Without a language model, or when it cannot be reached, a local model (Detoxify
[`unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta), Apache-2.0, 125 MB) and the
term list do the job, and the job log says so. They find the obvious lines only: 37 to 39% of the crude
lines in two test films.

Lines are timed by aligning their words with the film's audio, because subtitle files can be seconds off.
