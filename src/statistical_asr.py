"""
statistical_asr.py  --  APPROACH 1: Statistical ASR (GMM-HMM isolated-word recogniser)
------------------------------------------------------------------------------------
* Features : 13 MFCC + delta + delta-delta (39-dim) with per-utterance CMVN
* Model    : one LEFT-TO-RIGHT HMM per word; every state emits with a Gaussian Mixture
             (hmmlearn.hmm.GMMHMM, diagonal covariances)
* Training : Baum-Welch (Expectation-Maximisation) -> hmmlearn's GMMHMM.fit()
* Decoding : forward-algorithm log-likelihood log P(O | word-model); the word whose
             model gives the highest likelihood wins (Viterbi alignment also available).

Nothing is hand-assigned: all parameters (transition probs, mixture weights, means,
covariances) are learned from the training clips by EM.
"""
from __future__ import annotations
import os, time, pickle, warnings
import numpy as np
from hmmlearn.hmm import GMMHMM
from sklearn.metrics import accuracy_score, confusion_matrix

from audio_processing import extract_mfcc, load_audio, fix_length, trim_silence, SR

warnings.filterwarnings("ignore")
import logging
logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)

WORDS = ["yes", "no", "up", "down", "left", "right", "stop", "go"]


# ----------------------------------------------------------------------------
# Left-to-right topology
# ----------------------------------------------------------------------------
def left_to_right_matrices(n_states: int, max_jump: int = 1):
    """
    Start in state 0. From state i you may stay (self-loop) or move forward to
    i+1 (.. i+max_jump). No backward transitions -> 'left-to-right' (Bakis) model.
    Zero entries stay zero during Baum-Welch re-estimation, so the topology is kept.
    """
    startprob = np.zeros(n_states); startprob[0] = 1.0
    trans = np.zeros((n_states, n_states))
    for i in range(n_states):
        nxt = list(range(i, min(i + max_jump, n_states - 1) + 1))
        trans[i, nxt] = 1.0 / len(nxt)
    return startprob, trans


class WordHMM:
    """One left-to-right GMM-HMM for a single word."""

    def __init__(self, n_states=5, n_mix=2, n_iter=15, seed=0, max_jump=1, min_covar=5e-2):
        self.n_states, self.n_mix, self.n_iter, self.seed, self.max_jump = n_states, n_mix, n_iter, seed, max_jump
        self.min_covar = min_covar
        self.model: GMMHMM | None = None

    def fit(self, seqs):
        X = np.vstack(seqs)
        lengths = [len(s) for s in seqs]
        sp, tm = left_to_right_matrices(self.n_states, self.max_jump)
        m = GMMHMM(n_components=self.n_states, n_mix=self.n_mix, covariance_type="diag",
                   n_iter=self.n_iter, tol=1e-2, random_state=self.seed,
                   init_params="mcw",          # init means / covars / mixture weights (not start/trans)
                   params="stmcw",             # re-estimate EVERYTHING with Baum-Welch
                   min_covar=self.min_covar, verbose=False)
        for attempt in range(4):                       # EM can rarely collapse a mixture -> retry with new seed
            m.random_state = self.seed + attempt
            m.startprob_ = sp.copy()
            m.transmat_ = tm.copy()
            m.fit(X, lengths)
            if np.isfinite(m.startprob_).all() and np.isfinite(m.transmat_).all() and np.isfinite(m.score(seqs[0])):
                break
        self.model = m
        return self

    def score(self, seq) -> float:
        """Forward algorithm: log P(observations | model)."""
        return float(self.model.score(seq))

    def viterbi(self, seq):
        """Most likely state path and its log-probability."""
        lp, path = self.model.decode(seq, algorithm="viterbi")
        return float(lp), path


class GMMHMMRecognizer:
    """Isolated-word recogniser = one WordHMM per vocabulary word."""

    def __init__(self, words=WORDS, n_states=5, n_mix=2, n_iter=15, seed=0, max_jump=1):
        self.words = list(words)
        self.cfg = dict(n_states=n_states, n_mix=n_mix, n_iter=n_iter, seed=seed, max_jump=max_jump)
        self.models: dict[str, WordHMM] = {}

    # ---- training -----------------------------------------------------------
    def fit(self, feats_by_word: dict, n_jobs: int = 8):
        from joblib import Parallel, delayed      # the 8 word-models are independent -> train in parallel
        fitted = Parallel(n_jobs=n_jobs)(
            delayed(lambda w: WordHMM(**self.cfg).fit(feats_by_word[w]))(w) for w in self.words)
        self.models = dict(zip(self.words, fitted))
        return self

    # ---- recognition --------------------------------------------------------
    def log_likelihoods(self, feats) -> np.ndarray:
        return np.array([self.models[w].score(feats) for w in self.words])

    def predict_feats(self, feats):
        ll = self.log_likelihoods(feats)
        return self.words[int(np.argmax(ll))], ll

    def predict_audio(self, y: np.ndarray):
        """y: 16 kHz mono waveform -> (word, per-word log-likelihoods, softmax-confidence)."""
        feats = frontend(y)
        word, ll = self.predict_feats(feats)
        conf = softmax_conf(ll, feats.shape[0])
        return word, ll, conf

    def predict_many(self, feats_list):
        preds, lls = [], []
        for f in feats_list:
            w, ll = self.predict_feats(f)
            preds.append(w); lls.append(ll)
        return preds, np.array(lls)

    # ---- persistence --------------------------------------------------------
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "GMMHMMRecognizer":
        with open(path, "rb") as f:
            return pickle.load(f)


def frontend(y: np.ndarray) -> np.ndarray:
    """Waveform -> end-point detection (trim leading/trailing silence, 25 dB) -> 39-dim MFCC features."""
    return extract_mfcc(trim_silence(y, top_db=25))


def softmax_conf(ll: np.ndarray, n_frames: int) -> float:
    """
    Posterior of the winning word, assuming equal priors:  P(w|O) = exp(ll_w) / sum exp(ll).
    Log-likelihoods are scaled by the number of frames so the numbers stay interpretable.
    """
    z = (ll - ll.max()) / max(n_frames, 1) * 10.0
    p = np.exp(z); p /= p.sum()
    return float(p.max())


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def featurise_paths(paths, root):
    feats = []
    for p in paths:
        feats.append(frontend(load_audio(os.path.join(root, p))))
    return feats


def group_by_word(feats, words_of_clip, words=WORDS):
    d = {w: [] for w in words}
    for f, w in zip(feats, words_of_clip):
        d[w].append(f)
    return d


def evaluate(rec: GMMHMMRecognizer, feats, labels):
    t0 = time.perf_counter()
    preds, lls = rec.predict_many(feats)
    dt = time.perf_counter() - t0
    acc = accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds, labels=rec.words)
    return dict(accuracy=acc, preds=preds, cm=cm, ms_per_clip=1000 * dt / len(labels), loglik=lls)
