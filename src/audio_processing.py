"""
audio_processing.py
-------------------
Shared audio utilities used by all three ASR approaches and by the Gradio app.

* load_audio      : load any audio file (wav/flac/ogg/mp3...) -> mono float32 @ 16 kHz
* fix_length      : pad / crop to a fixed length (used for the 1-second command clips)
* extract_mfcc    : 13 MFCC + delta + delta-delta  = 39-dim features (+ per-utterance CMVN)
* plotting helpers: waveform, spectrogram, MFCC figures (used by notebooks and the app)
"""
from __future__ import annotations

import os
import numpy as np
import librosa
import soundfile as sf

SR = 16000          # every model in this project works at 16 kHz
N_MFCC = 13
N_FFT = 400         # 25 ms window
HOP = 160           # 10 ms hop
N_MELS = 40


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Load an audio file, convert to mono and resample to 16 kHz."""
    try:
        y, file_sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except Exception:
        # fall back to librosa (audioread) for formats libsndfile cannot read
        y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def prepare_array(audio, sample_rate: int, sr: int = SR) -> np.ndarray:
    """Convert (numpy array, sample_rate) as delivered by Gradio into 16 kHz mono float32."""
    y = np.asarray(audio)
    if y.dtype.kind == "i":                       # int16 -> float32 in [-1, 1]
        y = y.astype(np.float32) / np.iinfo(y.dtype).max
    else:
        y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sample_rate != sr:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=sr)
    return y


def fix_length(y: np.ndarray, length: int = SR) -> np.ndarray:
    """Pad with zeros (centre) or crop to `length` samples."""
    if len(y) >= length:
        return y[:length]
    pad = length - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def trim_silence(y: np.ndarray, top_db: float = 30) -> np.ndarray:
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt if len(yt) > 0 else y


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def extract_mfcc(y: np.ndarray, sr: int = SR, cmvn: bool = True,
                 with_deltas: bool = True) -> np.ndarray:
    """
    Return a (T, 39) matrix: [13 MFCC | 13 delta | 13 delta-delta] per 10 ms frame.
    CMVN = cepstral mean and variance normalisation per utterance (removes
    channel / microphone effects).
    """
    y = np.asarray(y, dtype=np.float32)
    if len(y) < N_FFT * 2:
        y = np.pad(y, (0, N_FFT * 2 - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT,
                                hop_length=HOP, n_mels=N_MELS)          # (13, T)
    if not with_deltas:
        feats = mfcc
    else:
        d1 = librosa.feature.delta(mfcc, order=1, width=5)
        d2 = librosa.feature.delta(mfcc, order=2, width=5)
        feats = np.vstack([mfcc, d1, d2])                               # (39, T)
    feats = feats.T                                                      # (T, 39)
    if cmvn:
        feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-8)
    return feats.astype(np.float64)


# ----------------------------------------------------------------------------
# Plot helpers (matplotlib figures -> used by notebooks and Gradio)
# ----------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_waveform(y, sr=SR, title="Waveform"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 2.4))
    t = np.arange(len(y)) / sr
    ax.plot(t, y, color="#1f77b4", linewidth=0.7)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.set_title(title)
    ax.set_xlim(0, max(t[-1], 1e-3))
    fig.tight_layout()
    return fig


def plot_spectrogram(y, sr=SR, title="Log-Mel spectrogram"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 2.8))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=HOP, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_db, sr=sr, hop_length=HOP, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_mfcc(y, sr=SR, title="MFCC (13) + delta + delta-delta (39 features)"):
    plt = _plt()
    feats = extract_mfcc(y, sr)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    img = ax.imshow(feats.T, aspect="auto", origin="lower", cmap="coolwarm",
                    extent=[0, feats.shape[0] * HOP / sr, 0, 39])
    for b in (13, 26):
        ax.axhline(b, color="k", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Coefficient index")
    ax.set_title(title)
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig


import librosa.display  # noqa: E402  (needed for specshow)
