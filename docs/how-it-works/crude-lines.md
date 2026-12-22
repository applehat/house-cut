# Crude lines

Innuendo, crude jokes and slurs often contain no swear word. *Detect crude lines* (on by default; also in
auto-analysis) mutes such a line as a whole and shows `[...]` in the clean subtitles. Doubtful lines are added
as review-only *keep* suggestions. The review screen says why each line was flagged.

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

What the model looks for is in `crude-prompt.txt`, and lines with a term from `crude-terms.txt` are always flagged. Both are
editable in your config folder.

## Without one

Without a language model, or when it cannot be reached, a local model (Detoxify
[`unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta), Apache-2.0, 125 MB) and the
term list do the job, and the job log says so. They find the obvious lines only: 37 to 39% of the crude
lines in two test films.

Lines are timed by aligning their words with the film's audio, because subtitle files can be seconds off.
