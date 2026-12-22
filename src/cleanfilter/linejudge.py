"""Line judge: a small local language model reads each line of dialogue with its neighbours and says
how likely it is that a parent would not want a young child to hear it.

* Model: the same Qwen3-4B-Instruct-2507 (Apache-2.0) that writes bridge cards (summary.py). On the CPU
  it is the very same 4 GB download; on an NVIDIA GPU the half-precision export (2.9 GB) is used, because
  onnxruntime's CUDA attention kernel only takes a float16 cache (with the float32 export the attention
  runs on the CPU and every token is about nine times slower).
* No text is generated. Each line is put to the model with three differently worded questions, and
  the probability of "Yes" against "No" is read off the next token:
    rubric:  a parent's rules with examples, the line and its neighbours;
    sort:    sort the line into harmless / sexual / body / drugs / slur, with its neighbours;
    slang:   is there slang or a euphemism in this line, the line on its own (a crude neighbour makes
             the first two flag harmless lines next to it; this one cannot see the neighbour).
  They make different mistakes, so together they are clearly better than any one (docs/crude-report.md).
* The instructions are the same for every line, so they are read once and kept in the attention cache;
  the cache is one fixed buffer the model updates in place.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from .summary import MODELS, ModelSpec

CPU_SPEC = MODELS["qwen3-4b"]
GPU_SPEC = ModelSpec(
    "qwen3-4b-f16", CPU_SPEC.repo, CPU_SPEC.revision, "chatml", CPU_SPEC.licence, (
        ("model_q4f16.onnx", "onnx/model_q4f16.onnx",
         "6e603b4d2324fa94a1c1fc927d1f985da78413afcffa27b02b008d909eccc4a8", 1),
        ("model_q4f16.onnx_data", "onnx/model_q4f16.onnx_data",
         "d2b17463255a120a6d4e88c60e24bb6be6607ab6e34dd89b62234879bfd6ce0d", 1997),
        ("model_q4f16.onnx_data_1", "onnx/model_q4f16.onnx_data_1",
         "6c0d3b7ee94fa08c2dc766dfa4c5b790e492077701847b40fa001f648f3ebded", 758),
        next(f for f in CPU_SPEC.files if f[0] == "tokenizer.json")))
BEFORE, AFTER = 3, 1      # lines of context
CACHE = 1600              # tokens the attention cache holds (longest instructions + a line)
MAX_CHARS = 400           # longer lines / neighbours are cut (a subtitle cue is under 100)

RUBRIC = """You check film dialogue for a parent who is preparing a film for young children. Decide whether the marked line contains crude content that the parent would not want a young child to hear:
- sexual references, sexual innuendo, double meanings, flirting jokes about sex acts, nudity, sex work, sexual diseases
- crude jokes about private parts, buttocks, breasts, or toilet and bodily functions
- taking or offering illegal drugs, including slang names for drugs
- slurs and degrading sexual insults
These are fine, answer No: ordinary talk, love and affection, violence, fighting, death, threats, sadness, sarcasm, rudeness, and plain swear words with no sexual or bodily meaning (they are handled separately).
Characters often hide a dirty meaning in odd wording, made-up words or rhymes; if the line is most likely meant as a dirty joke, answer Yes."""
YES_EXAMPLES = (
    "She can ride me any time.",
    "That's what she said.",
    "Is that a banana in your pocket?",
    "He's compensating for something.",
    "I polished the rocket last night.",
    "My uncle's prostate exam went better than this date.",
    "Nice melons.",
    "You got a little something on your chin, sweetheart.",
    "He pooped himself on the roller coaster.",
    "Want a bump before we go in?",
    "I haven't been laid since March.",
    "We did it on the kitchen table.",
    "Kiss my hairy backside.",
    "Come up and see my etchings.",
    "He's got the clap.",
    "She used to work the pole on Fifth Street.",
    "Are you happy to see me?",
    "I like it rough.",
    "He finished early, if you know what I mean.",
    "Got any weed?",
    "You look like a scrotum in a hat.",
    "I'll need a cigarette after that.",
)
NO_EXAMPLES = (
    "I like your hat.",
    "I'll kill you for this.",
    "He bled out on the floor.",
    "Put your hands up!",
    "I love you, baby.",
    "We are never going to finish on time.",
    "Come on, let's go!",
    "He's a total idiot.",
    "She was my girlfriend for two years.",
    "Shut your mouth.",
    "Do you want a drink?",
    "I need to take these pills for my heart.",
    "What the hell is that?",
    "Give me the gun.",
    "It's bigger than I expected, this house.",
    "You look terrible.",
    "They cut off his arm.",
    "Pleasure to meet you.",
    "I don't trust him.",
    "Take off your coat and sit down.",
)
# worked examples: (lines before, the line, line after, answer)
SHOTS = (
    ("How was the honeymoon?", "We never left the room.", "Good for you.", "Yes"),
    ("Where is the car?", "Around the back.", "Let's go.", "No"),
    ("He's been at the gym all year.", "Everything grew except the important part.", "Ouch.", "Yes"),
    ("You brought a knife?", "I'm going to stick it right in his heart.", "Do it.", "No"),
    ("So, you two are roommates?", "We share more than the rent.", "I see.", "Yes"),
    ("I made dinner.", "It smells delicious.", "Sit down.", "No"),
    ("What's in the bag?", "Something to put up your nose.", "No, thanks.", "Yes"),
    ("The doctor called.", "I only have a month to live.", "I'm so sorry.", "No"),
    ("What was that noise?", "The burrito fighting its way out.", "Open a window!", "Yes"),
    ("Are you ready?", "Let's finish this.", "After you.", "No"),
)
SORT = """You sort lines of dialogue from an adult comedy film full of dirty jokes, innuendo and slang. For the marked line choose one letter:
A = harmless: ordinary talk, plot, action, violence, threats, love, plain swearing
B = sexual: sex acts, innuendo, double meaning, euphemism, sexual slang, nudity, pornography, prostitution, abuse
C = body: private parts, buttocks, breasts, toilet, farting, bodily fluids, crude body insults
D = drugs: illegal drugs or drug slang
E = slur or degrading insult
Ask yourself what a dirty-minded comedian would mean by the words. Slang and odd phrases usually have a dirty meaning."""
SLANG = """You are an expert on English slang, euphemisms and dirty jokes. You read dialogue from an adult comedy and spot lines whose words are, or could be, a joke or reference about sex, private parts, bodily functions, or drugs. Consider the slang meaning of each word and phrase, and what the speaker is hinting at. Violence, threats and plain swearing do not count."""
END = "<|im_end|>\n<|im_start|>assistant\n"


def _system(text: str) -> str:
    return f"<|im_start|>system\n{text}<|im_end|>\n<|im_start|>user\n"


def _block(before: list[str], line: str, after: list[str], question: str) -> str:
    return ("Dialogue before:\n" + ("\n".join(before) or "-") + "\n\nMarked line:\n" + line
            + "\n\nDialogue after:\n" + ("\n".join(after) or "-") + "\n\n" + question)


Q_RUBRIC = "Does the marked line itself contain crude content? Answer Yes or No."
Q_SORT = "Which letter fits the marked line? Answer with the letter only."
Q_SLANG = ("Does the line use slang, a euphemism, a hint or plain words about sex, private parts, bodily "
           "functions or drugs? Answer Yes or No.")


def _rubric_prefix() -> str:
    text = (RUBRIC + "\n\nExamples of lines that are Yes:\n" + "\n".join("- " + x for x in YES_EXAMPLES)
            + "\n\nExamples of lines that are No:\n" + "\n".join("- " + x for x in NO_EXAMPLES))
    return _system(text) + "".join(
        _block([b], line, [a], Q_RUBRIC) + END + ans + "<|im_end|>\n<|im_start|>user\n"
        for b, line, a, ans in SHOTS)


# name -> (instructions, line -> text, answers that mean crude, answers that mean harmless)
QUESTIONS = {
    "rubric": (_rubric_prefix, lambda b, t, a: _block(b, t, a, Q_RUBRIC) + END, ("Yes", "yes"), ("No", "no")),
    "sort": (lambda: _system(SORT), lambda b, t, a: _block(b, t, a, Q_SORT) + END, ("B", "C", "D", "E"), ("A",)),
    "slang": (lambda: _system(SLANG), lambda b, t, a: f"Line:\n{t}\n\n{Q_SLANG}" + END, ("Yes", "yes"), ("No", "no")),
}


def context(lines: list[str], i: int) -> tuple[list[str], list[str]]:
    def side(r):
        return [lines[j][:MAX_CHARS] for j in r if 0 <= j < len(lines) and lines[j]]
    return side(range(i - BEFORE, i)), side(range(i + 1, i + 1 + AFTER))


class LineModel:
    """Next-token scores from the ONNX export, with one attention cache buffer updated in place."""

    def __init__(self, directory: Path, model_file: str, device: str):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.log_severity_level = 3
        provs = (["CUDAExecutionProvider"] if device == "cuda" else []) + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(Path(directory) / model_file), so, providers=provs)
        self.device = "cuda" if self.sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        if device == "cuda" and self.device != "cuda":
            raise RuntimeError("the CUDA provider could not be loaded")
        self.tok = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        past = [i for i in self.sess.get_inputs() if i.name.startswith("past_key_values.")]
        dtype = np.float16 if "float16" in past[0].type else np.float32
        self.cache = {i.name: ort.OrtValue.ortvalue_from_shape_and_type(
            [1, int(i.shape[1]), CACHE, int(i.shape[3])], dtype, self.device, 0) for i in past}
        self.pos = 0

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def feed(self, ids: list[int], at: int) -> np.ndarray:
        """Read tokens from cache position `at` on; returns the scores for the next token."""
        if at + len(ids) > CACHE:
            raise ValueError("prompt longer than the attention cache")
        b = self.sess.io_binding()
        b.bind_cpu_input("input_ids", np.array([ids], np.int64))
        b.bind_cpu_input("attention_mask", np.ones((1, at + len(ids)), np.int64))
        b.bind_output("logits", "cpu")
        for name, buf in self.cache.items():
            b.bind_ortvalue_input(name, buf)
            b.bind_ortvalue_output(name.replace("past_key_values.", "present."), buf)
        self.sess.run_with_iobinding(b)
        self.pos = at + len(ids)
        return b.get_outputs()[0].numpy()[0, -1].astype(np.float64)


def _lse(x: np.ndarray) -> float:
    m = x.max()
    return float(m + np.log(np.exp(x - m).sum()))


class _DownloadLog:
    """Shows the shared downloader's progress lines as this step's ("[crude] downloading model ...")."""

    def __init__(self, log):
        self.log = log

    def write(self, text: str) -> int:
        for tag in ("[nudity-download] summary ", "[nudity-download] ", "[summary-download] "):
            text = text.replace(tag, "[crude] downloading model ")
        return self.log.write(text)

    def flush(self) -> None:
        self.log.flush()


class LineJudge:
    """score(lines) -> {question: log-odds of "crude" per line} (nan for lines not asked)."""

    def __init__(self, device: str = "auto", log=sys.stderr, model: LineModel | None = None):
        self.log = log
        self.model = model or self._load(device, log)
        self.device = getattr(self.model, "device", "cpu")

    @staticmethod
    def _load(device: str, log) -> LineModel:
        from . import devices, summary
        dl = _DownloadLog(log)
        if devices.pick(device, "onnx") == "cuda":
            try:
                return LineModel(summary.ensure_spec(GPU_SPEC, dl), "model_q4f16.onnx", "cuda")
            except Exception as e:  # not enough video memory, an old onnxruntime, ...
                print(f"[crude] the language model does not run on the GPU ({str(e)[:200]}); using the CPU",
                      file=log, flush=True)
        return LineModel(summary.ensure_spec(CPU_SPEC, dl), "model_q4.onnx", "cpu")

    def ask(self, question: str, lines: list[str], indices: list[int], progress=None) -> np.ndarray:
        prefix, suffix, yes, no = QUESTIONS[question]
        head = self.model.ids(prefix())
        self.model.feed(head, 0)
        yi = [self.model.ids(x)[0] for x in yes]
        ni = [self.model.ids(x)[0] for x in no]
        out = np.full(len(lines), np.nan)
        for n, i in enumerate(indices):
            before, after = context(lines, i)
            lg = self.model.feed(self.model.ids(suffix(before, lines[i][:MAX_CHARS], after)), len(head))
            out[i] = _lse(lg[yi]) - _lse(lg[ni])
            if progress:
                progress(n + 1)
        return out
