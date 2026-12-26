"""
neural_asr.py  --  APPROACH 2: Neural ASR (Wav2Vec2 + CTC)
-----------------------------------------------------------
* Pretrained component (NOT trained by us): facebook/wav2vec2-base-960h
  (Baevski et al., 2020) - self-supervised pre-training on LibriSpeech-960h audio,
  then fine-tuned with CTC loss on the 960 h transcribed LibriSpeech data.
* Input  : raw 16 kHz waveform (no hand-made features)
* Output : per-frame (20 ms) probabilities over 32 characters (a-z, ', |, <pad>=blank ...)
* Decode : greedy CTC (argmax per frame -> collapse repeats -> remove blank) - implemented
           by hand in `greedy_ctc_decode` and checked against the HF tokenizer.
* Optional bonus: a small CNN trained on the 8-word dataset (`CommandCNN`).
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = "facebook/wav2vec2-base-960h"

_cache = {}


def load_wav2vec2(model_name: str = MODEL_NAME, device: str | None = None):
    """Load (and cache) the pretrained processor + CTC model."""
    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    key = (model_name, device)
    if key not in _cache:
        dev = device or "cpu"
        proc = Wav2Vec2Processor.from_pretrained(model_name)
        model = Wav2Vec2ForCTC.from_pretrained(model_name).to(dev).eval()
        _cache[key] = (proc, model, dev)
    return _cache[key]


@torch.no_grad()
def wav2vec2_logits(y: np.ndarray, model_name: str = MODEL_NAME, device: str | None = None):
    """Waveform -> (frames, vocab) log-probabilities."""
    proc, model, dev = load_wav2vec2(model_name, device)
    inputs = proc(y, sampling_rate=16000, return_tensors="pt")   # zero-mean / unit-variance normalisation
    logits = model(inputs.input_values.to(dev)).logits[0]        # (T, V)
    return torch.log_softmax(logits, dim=-1).cpu()


def greedy_ctc_decode(log_probs: torch.Tensor, id2token: dict, blank_id: int, word_delim: str = "|"):
    """
    Greedy (best-path) CTC decoding, written out explicitly:
        1. pick the most probable token in every frame           (argmax)
        2. merge consecutive identical tokens                    (collapse repeats)
        3. delete the blank token                                (remove blanks)
        4. turn the word-delimiter '|' into a space
    Returns (text, mean_confidence_of_chosen_frames, frame_ids)
    """
    probs = log_probs.exp()
    best = probs.argmax(dim=-1)
    conf = probs.max(dim=-1).values
    out, prev = [], None
    kept_conf = []
    for i, t in enumerate(best.tolist()):
        if t != prev and t != blank_id:
            out.append(id2token[t])
            kept_conf.append(float(conf[i]))
        prev = t
    text = "".join(out).replace(word_delim, " ").strip()
    return text, (float(np.mean(kept_conf)) if kept_conf else 0.0), best.tolist()


def transcribe(y: np.ndarray, model_name: str = MODEL_NAME, device: str | None = None):
    """Full pipeline. Returns dict(text, confidence, seconds, frames)."""
    t0 = time.perf_counter()
    proc, model, dev = load_wav2vec2(model_name, device)
    lp = wav2vec2_logits(y, model_name, device)
    vocab = proc.tokenizer.get_vocab()
    id2tok = {v: k for k, v in vocab.items()}
    text, conf, ids = greedy_ctc_decode(lp, id2tok, proc.tokenizer.pad_token_id)
    return dict(text=text.lower(), confidence=conf, seconds=time.perf_counter() - t0,
                frames=len(ids), log_probs=lp)


def transcribe_hf(y, model_name: str = MODEL_NAME, device=None):
    """Reference decode through the Hugging Face tokenizer (used to verify our greedy decoder)."""
    proc, model, dev = load_wav2vec2(model_name, device)
    lp = wav2vec2_logits(y, model_name, device)
    ids = torch.argmax(lp, dim=-1)
    return proc.batch_decode(ids.unsqueeze(0))[0].lower()


# ----------------------------------------------------------------------------
# Optional bonus: small CNN trained from scratch on the 8 command words
# ----------------------------------------------------------------------------
class CommandCNN(nn.Module):
    """Tiny CNN on 40-band log-mel spectrograms (1 s clip -> 40 x 101)."""

    def __init__(self, n_classes=8):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm2d(16), nn.BatchNorm2d(32), nn.BatchNorm2d(64)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):                       # x: (B, 1, 40, 101)
        x = F.max_pool2d(F.relu(self.bn1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.c2(x))), 2)
        x = F.relu(self.bn3(self.c3(x)))
        x = x.mean(dim=(2, 3))                  # global average pooling
        return self.fc(self.drop(x))


def logmel(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    import librosa
    from audio_processing import fix_length
    y = fix_length(y, sr)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=40)
    S = librosa.power_to_db(S, ref=1.0, top_db=80)
    return ((S - S.mean()) / (S.std() + 1e-8)).astype(np.float32)
