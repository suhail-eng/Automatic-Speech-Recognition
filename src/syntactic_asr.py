"""
syntactic_asr.py  --  APPROACH 3: Syntactic (grammar-constrained) ASR
-----------------------------------------------------------------------
Architecture
    Audio -> [1] phoneme recogniser -> phoneme sequence
          -> [2] lexicon (word -> phonemes) + [3] context-free grammar (valid sentences)
          -> [4] phoneme edit distance between heard phonemes and every VALID sentence
          -> [5] best valid sentence (or REJECT) -> [6] parse tree

HONEST DOCUMENTATION OF PRETRAINED PARTS
  * [1] is a *pretrained neural acoustic model* (vitouphy/wav2vec2-xls-r-300m-timit-phoneme:
        wav2vec2 XLS-R 300M fine-tuned with CTC on TIMIT to output IPA phonemes).
        It outputs ONLY phonemes - never words. It is the "front end".
  * [2] lexicon  = CMU Pronouncing Dictionary (NLTK) converted from ARPAbet to the IPA symbols
        of the phoneme model.
  * [3]-[6] (grammar, candidate generation, edit-distance decoding, rejection, parse tree) are
        written by us in this file. This is what makes the system "syntactic".
"""
from __future__ import annotations
import time
import numpy as np
import torch
import nltk
from nltk import CFG
from nltk.parse import ChartParser
from nltk.parse.generate import generate
from nltk.tree import Tree

PHONEME_MODEL = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"

# ----------------------------------------------------------------------------
# [1] Phoneme recogniser (pretrained front end)
# ----------------------------------------------------------------------------
_pcache = {}


def load_phoneme_model(device="cpu"):
    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    if "m" not in _pcache:
        proc = Wav2Vec2Processor.from_pretrained(PHONEME_MODEL)
        model = Wav2Vec2ForCTC.from_pretrained(PHONEME_MODEL).to(device).eval()
        _pcache["m"] = (proc, model, device)
    return _pcache["m"]


@torch.no_grad()
def recognise_phonemes(y: np.ndarray, device="cpu"):
    """Waveform -> list of IPA phonemes (greedy CTC decoding; word boundaries are ignored)."""
    proc, model, dev = load_phoneme_model(device)
    inp = proc(y, sampling_rate=16000, return_tensors="pt")
    logits = model(inp.input_values.to(dev)).logits[0]
    probs = torch.softmax(logits, -1)
    best = probs.argmax(-1).tolist()
    id2tok = {v: k for k, v in proc.tokenizer.get_vocab().items()}
    blank = proc.tokenizer.pad_token_id
    out, prev = [], None
    for t in best:
        if t != prev and t != blank:
            tok = id2tok[t]
            if tok not in (" ", "|", "[UNK]", "[PAD]"):
                out.append(tok)
        prev = t
    return out, probs.cpu()


# ----------------------------------------------------------------------------
# [2] Lexicon  (CMUdict ARPAbet -> IPA symbols used by the phoneme model)
# ----------------------------------------------------------------------------
ARPA2IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ə", "AO": "ɑ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "ʧ", "D": "d",
    "DH": "ð", "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "g", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "ʤ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʃ",
}
# the phoneme model also emits "ɾ" (flap) for d/t between vowels and "ʊ" ~ "u"; we treat them as the
# same symbol as /d/ or /t/ when comparing:
FOLD = {"ɾ": "t"}


def _strip_stress(ph: str) -> str:
    return "".join(c for c in ph if not c.isdigit())


_cmu = None


def cmudict():
    global _cmu
    if _cmu is None:
        try:
            from nltk.corpus import cmudict as c
            _cmu = c.dict()
        except LookupError:
            nltk.download("cmudict", quiet=True)
            from nltk.corpus import cmudict as c
            _cmu = c.dict()
    return _cmu


def word_to_phonemes(word: str, all_variants=False):
    d = cmudict()
    prons = d.get(word.lower())
    if not prons:
        return None
    conv = [[ARPA2IPA[_strip_stress(p)] for p in pr] for pr in prons]
    return conv if all_variants else conv[0]


# ----------------------------------------------------------------------------
# [3] Context-free grammar
# ----------------------------------------------------------------------------
COMMAND_GRAMMAR = CFG.fromstring("""
S    -> CMD | MOVE
MOVE -> GO DIR
CMD  -> YES | NO | UP | DOWN | LEFT | RIGHT | STOP | GO
DIR  -> UP | DOWN | LEFT | RIGHT
GO   -> 'go'
YES  -> 'yes'
NO   -> 'no'
UP   -> 'up'
DOWN -> 'down'
LEFT -> 'left'
RIGHT -> 'right'
STOP -> 'stop'
""")

# a stricter grammar used for the "how grammar constrains recognition" experiment:
# only full commands "go <dir>", "stop", "yes", "no" are legal (isolated 'up'/'left'... are NOT)
STRICT_GRAMMAR = CFG.fromstring("""
S    -> MOVE | 'stop' | 'yes' | 'no'
MOVE -> 'go' DIR
DIR  -> 'up' | 'down' | 'left' | 'right'
""")


def generate_sentences(grammar: CFG, depth=6):
    """All sentences the grammar can produce (finite grammar -> finite language)."""
    sents = []
    for s in generate(grammar, depth=depth):
        if s not in sents:
            sents.append(s)
    return sents


def parse_sentence(grammar: CFG, tokens):
    parser = ChartParser(grammar)
    trees = list(parser.parse(tokens))
    return trees[0] if trees else None


# ----------------------------------------------------------------------------
# [4] Phoneme edit distance
# ----------------------------------------------------------------------------
_VOWELS = set("ɑæəɛɝɪiʊuaʊaɪeɪoʊɔɪ") | {"aʊ", "aɪ", "eɪ", "oʊ", "ɔɪ"}
_CLASSES = {
    "vowel": {"ɑ", "æ", "ə", "ɛ", "ɝ", "ɪ", "i", "ʊ", "u", "aʊ", "aɪ", "eɪ", "oʊ", "ɔɪ"},
    "stop": {"p", "b", "t", "d", "k", "g"},
    "fric": {"f", "v", "θ", "ð", "s", "z", "ʃ", "h"},
    "affr": {"ʧ", "ʤ"},
    "nasal": {"m", "n", "ŋ"},
    "liquid": {"l", "ɹ", "w", "j"},
}
_PH2CLASS = {p: c for c, ps in _CLASSES.items() for p in ps}


def _sub_cost(a: str, b: str, weighted: bool) -> float:
    if a == b:
        return 0.0
    if weighted and _PH2CLASS.get(a) is not None and _PH2CLASS.get(a) == _PH2CLASS.get(b):
        return 0.5                      # confusing two phonemes of the same broad class is a smaller error
    return 1.0


def phoneme_edit_distance(a, b, weighted: bool = False) -> float:
    """Levenshtein distance between two phoneme lists (insert = delete = 1, substitute = 1 or 0.5)."""
    a = [FOLD.get(x, x) for x in a]
    b = [FOLD.get(x, x) for x in b]
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + _sub_cost(a[i - 1], b[j - 1], weighted))
    return float(D[n, m])


# ----------------------------------------------------------------------------
# [5] Grammar-constrained decoder
# ----------------------------------------------------------------------------
class SyntacticDecoder:
    def __init__(self, grammar: CFG = COMMAND_GRAMMAR, weighted: bool = False, reject_threshold: float | None = 0.6):
        self.grammar = grammar
        self.weighted = weighted
        self.reject_threshold = reject_threshold
        self.sentences = generate_sentences(grammar)
        # candidate -> phoneme sequence (concatenation of word pronunciations)
        self.candidates = []
        for s in self.sentences:
            phones = []
            for w in s:
                phones += word_to_phonemes(w)
            self.candidates.append((s, phones))

    def score_all(self, heard):
        rows = []
        for s, ph in self.candidates:
            d = phoneme_edit_distance(heard, ph, self.weighted)
            rows.append(dict(sentence=" ".join(s), tokens=s, phonemes=ph, distance=d,
                             norm=d / max(len(ph), len(heard), 1)))
        rows.sort(key=lambda r: (r["distance"], len(r["phonemes"])))
        return rows

    def decode(self, heard):
        rows = self.score_all(heard)
        best = rows[0]
        rejected = self.reject_threshold is not None and best["norm"] > self.reject_threshold
        tree = None if rejected else parse_sentence(self.grammar, best["tokens"])
        return dict(sentence=None if rejected else best["sentence"], best_guess=best["sentence"],
                    distance=best["distance"], norm=best["norm"], rejected=rejected,
                    tree=tree, ranking=rows, heard=heard)

    def recognise(self, y: np.ndarray):
        t0 = time.perf_counter()
        heard, _ = recognise_phonemes(y)
        res = self.decode(heard)
        res["seconds"] = time.perf_counter() - t0
        return res


# ----------------------------------------------------------------------------
# Baseline without grammar: nearest word in a big lexicon
# ----------------------------------------------------------------------------
class UnconstrainedLexiconDecoder:
    """Phonemes -> closest word in a large lexicon (no grammar). Used to show what grammar constraints buy us."""

    def __init__(self, words=None, max_words=None):
        from rapidfuzz import process, distance  # noqa
        d = cmudict()
        words = words or sorted(w for w in d if w.isalpha())
        if max_words:
            words = words[:max_words]
        self.words = words
        self.symbols = {}
        self.encoded = []
        for w in words:
            self.encoded.append(self._enc(word_to_phonemes(w)))

    def _enc(self, phones):
        out = []
        for p in phones:
            p = FOLD.get(p, p)
            if p not in self.symbols:
                self.symbols[p] = chr(0x4E00 + len(self.symbols))
            out.append(self.symbols[p])
        return "".join(out)

    def decode(self, heard):
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein
        q = self._enc(heard)
        res = process.extractOne(q, self.encoded, scorer=Levenshtein.distance)
        return self.words[res[2]], res[1]


# ----------------------------------------------------------------------------
# [6] Parse-tree drawing (matplotlib, no Tk / Ghostscript needed)
# ----------------------------------------------------------------------------
def draw_tree(tree: Tree, title: str = "Parse tree"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if tree is None:
        fig, ax = plt.subplots(figsize=(5, 1.6)); ax.axis("off")
        ax.text(0.5, 0.5, "No parse (sentence rejected - outside the grammar)", ha="center", va="center", fontsize=11)
        return fig

    pos, counter = {}, [0]

    def layout(t, depth):
        if not isinstance(t, Tree):
            x = counter[0]; counter[0] += 1
            pos[id(t)] = (x, -depth)
            return x
        xs = [layout(c, depth + 1) for c in t]
        x = float(np.mean(xs))
        pos[id(t)] = (x, -depth)
        return x

    layout(tree, 0)
    depth_max = max(-y for _, y in pos.values())
    fig, ax = plt.subplots(figsize=(max(4, counter[0] * 1.6), 1.0 + 0.9 * depth_max))

    def draw(t):
        x, y = pos[id(t)]
        if isinstance(t, Tree):
            ax.text(x, y, t.label(), ha="center", va="center", fontsize=11, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#dbeafe", ec="#2563eb"))
            for c in t:
                cx, cy = pos[id(c)]
                ax.plot([x, cx], [y - 0.18, cy + 0.2], color="#64748b", linewidth=1)
                draw(c)
        else:
            ax.text(x, y, f"'{t}'", ha="center", va="center", fontsize=11, style="italic",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#dcfce7", ec="#16a34a"))

    draw(tree)
    ax.set_xlim(-0.7, counter[0] - 0.3); ax.set_ylim(-depth_max - 0.6, 0.6); ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    return fig
