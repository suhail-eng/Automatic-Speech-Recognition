"""
evaluation.py - metrics and plots shared by notebooks, experiment scripts and the Gradio app.
  * accuracy, WER (jiwer), confusion matrices, bar-chart comparisons, results I/O
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import jiwer
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WORDS = ["yes", "no", "up", "down", "left", "right", "stop", "go"]
COLORS = {"Statistical (GMM-HMM)": "#2563eb", "Neural (Wav2Vec2-CTC)": "#16a34a",
          "Syntactic (Phoneme+CFG)": "#ea580c", "CNN (bonus)": "#7c3aed"}


def wer(refs, hyps) -> float:
    """Corpus-level word error rate = (S + D + I) / N, via jiwer. Empty hypotheses are allowed."""
    refs = [r.strip().lower() for r in refs]
    hyps = [(h or "").strip().lower() for h in hyps]
    return float(jiwer.wer(refs, hyps))


def accuracy(refs, hyps) -> float:
    return float(accuracy_score([r.lower() for r in refs], [(h or "").lower() for h in hyps]))


def confusion(refs, hyps, labels=WORDS, extra="<other>"):
    """Confusion matrix; any prediction outside `labels` (open-vocab output, reject) is put in an extra column."""
    hyps2 = [h if h in labels else extra for h in hyps]
    cols = list(labels) + [extra]
    cm = confusion_matrix(refs, hyps2, labels=cols)
    return cm[:len(labels)], cols


def plot_confusion(cm, cols, title, path=None, rows=WORDS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True word"); ax.set_title(title)
    thr = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_comparison(metrics: dict, path=None):
    """metrics: {approach: dict(accuracy=, wer=, ms_per_clip=)} -> 3-panel bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(metrics)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    spec = [("accuracy", "Accuracy (%)", 100, True), ("wer", "Word Error Rate (%)", 100, False),
            ("ms_per_clip", "Inference time per clip (ms, log scale)", 1, False)]
    for ax, (k, lab, mult, _) in zip(axs, spec):
        vals = [metrics[n][k] * mult for n in names]
        bars = ax.bar(range(len(names)), vals, color=[COLORS.get(n, "#888") for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
        ax.set_title(lab)
        if k == "ms_per_clip":
            ax.set_yscale("log")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Shared 8-word test set (800 clips, unseen speakers)", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def save_json(obj, name="experiment_results.json"):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(name="experiment_results.json"):
    p = os.path.join(RESULTS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
