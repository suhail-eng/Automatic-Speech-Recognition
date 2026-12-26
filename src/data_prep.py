"""
data_prep.py
------------
Dataset preparation for the CAT-2 ASR project.

1. Google Speech Commands v0.02 (8 command words)  -> data/speech_commands/ + data/manifest.csv
   * Speaker-independent split: the official validation_list.txt / testing_list.txt of the
     dataset assign *speakers* (by hash of speaker id) to a split, so no speaker is shared.
   * 300 train / 60 val / 100 test clips per word (random, seed = 180).
   * Extra out-of-vocabulary (OOV) words (on, off, cat, dog, ...) for the grammar-rejection test.
2. Synthetic joined sentences ("go left", ...) built from real test-speaker word clips.
3. LibriSpeech test-clean sample (open-vocabulary evaluation of Wav2Vec2).

Run:  python src/data_prep.py            (expects data/raw/speech_commands_v0.02.tar.gz
                                           and data/raw/libri/test-clean.tar.gz;
                                           downloads them if they are missing)
"""
from __future__ import annotations
import os, io, sys, csv, random, tarfile, shutil, urllib.request
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
SC_TAR = os.path.join(RAW, "speech_commands_v0.02.tar.gz")
LIBRI_TAR = os.path.join(RAW, "libri", "test-clean.tar.gz")
SC_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"

WORDS = ["yes", "no", "up", "down", "left", "right", "stop", "go"]
OOV_WORDS = ["on", "off", "cat", "dog", "happy", "bed", "bird", "tree"]
N_TRAIN, N_VAL, N_TEST = 300, 60, 100
N_OOV_VAL, N_OOV_TEST = 12, 12          # per OOV word
SEED = 180
SR = 16000


def _download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        print("Downloading", url)
        urllib.request.urlretrieve(url, dest)


def _speaker(fname):          # "0a2b400e_nohash_0.wav" -> "0a2b400e"
    return os.path.basename(fname).split("_nohash_")[0]


def prepare_speech_commands():
    _download(SC_URL, SC_TAR)
    out_dir = os.path.join(DATA, "speech_commands")
    manifest = os.path.join(DATA, "manifest.csv")
    if os.path.exists(manifest):
        print("manifest exists - skipping Speech Commands extraction")
        return pd.read_csv(manifest)

    wanted = set(WORDS + OOV_WORDS)
    # ---- pass 1: read file lists ------------------------------------------------
    by_word, val_list, test_list = {w: [] for w in wanted}, set(), set()
    with tarfile.open(SC_TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            n = m.name.replace("\\", "/")
            if n.endswith("validation_list.txt"):
                val_list = set(tf.extractfile(m).read().decode().split())
            elif n.endswith("testing_list.txt"):
                test_list = set(tf.extractfile(m).read().decode().split())
            elif n.endswith(".wav"):
                parts = n.split("/")
                w = parts[-2]
                if w in wanted:
                    by_word[w].append("/".join(parts[-2:]))
    print("lists:", len(val_list), len(test_list))

    rng = random.Random(SEED)
    rows = []
    for w in WORDS + OOV_WORDS:
        files = sorted(by_word[w])
        tr = [f for f in files if f not in val_list and f not in test_list]
        va = [f for f in files if f in val_list]
        te = [f for f in files if f in test_list]
        for lst in (tr, va, te):
            rng.shuffle(lst)
        if w in WORDS:
            sel = [("train", f) for f in tr[:N_TRAIN]] + [("val", f) for f in va[:N_VAL]] + \
                  [("test", f) for f in te[:N_TEST]]
        else:
            sel = [("oov_val", f) for f in va[:N_OOV_VAL]] + [("oov_test", f) for f in te[:N_OOV_TEST]]
        for split, f in sel:
            rows.append(dict(path=f"speech_commands/{f}", word=w, split=split, speaker=_speaker(f), member=f))
    df = pd.DataFrame(rows)

    # ---- pass 2: extract only the selected files --------------------------------
    need = {r["member"] for r in rows}
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(SC_TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            n = m.name.replace("\\", "/")
            key = "/".join(n.split("/")[-2:])
            if key in need:
                dest = os.path.join(out_dir, key)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as fh:
                    fh.write(tf.extractfile(m).read())
    df = df.drop(columns=["member"])
    df.to_csv(manifest, index=False)
    return df


def check_speaker_independence(df):
    sp = {s: set(df[df.split == s].speaker) for s in ["train", "val", "test"]}
    overlap = {f"{a}&{b}": len(sp[a] & sp[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    return overlap, {k: len(v) for k, v in sp.items()}


def _trim(y, thr=0.02):
    idx = np.where(np.abs(y) > thr * np.abs(y).max())[0]
    return y[idx[0]: idx[-1] + 1] if len(idx) else y


def build_sentence_set(df, n_per_sentence=25):
    """Synthetic joined sentences made from REAL test-split word recordings."""
    out_dir = os.path.join(DATA, "sentences")
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(SEED)
    test = df[df.split == "test"]
    pool = {w: list(test[test.word == w].path) for w in WORDS}
    gap = np.zeros(int(0.08 * SR), dtype=np.float32)
    specs = [("go left", True), ("go right", True), ("go up", True), ("go down", True),
             ("left go", False), ("up down", False), ("stop go", False), ("yes no", False)]
    rows = []
    for text, in_grammar in specs:
        for i in range(n_per_sentence):
            parts = []
            for w in text.split():
                p = rng.choice(pool[w])
                y, sr = sf.read(os.path.join(DATA, p), dtype="float32")
                parts.append(_trim(y))
            y = np.concatenate([x for p in parts for x in (p, gap)][:-1])
            fn = f"sentences/{text.replace(' ', '_')}_{i:02d}.wav"
            sf.write(os.path.join(DATA, fn), y, SR)
            rows.append(dict(path=fn, text=text, in_grammar=in_grammar,
                             kind="SYNTHETIC joined from real word recordings"))
    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(DATA, "sentences.csv"), index=False)
    return sdf


def prepare_librispeech(n_utts=20, max_sec=14.0):
    out_dir = os.path.join(DATA, "librispeech")
    csv_path = os.path.join(DATA, "librispeech.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    _download(LIBRI_URL, LIBRI_TAR)
    os.makedirs(out_dir, exist_ok=True)
    trans, flacs = {}, {}
    with tarfile.open(LIBRI_TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if m.name.endswith(".trans.txt"):
                for line in tf.extractfile(m).read().decode().splitlines():
                    uid, txt = line.split(" ", 1)
                    trans[uid] = txt.lower()
        # second pass for audio of chosen utterances
    rng = random.Random(SEED)
    uids = sorted(trans)
    # one utterance per speaker, spread across speakers
    by_spk = {}
    for u in uids:
        by_spk.setdefault(u.split("-")[0], []).append(u)
    chosen = []
    for spk in sorted(by_spk):
        chosen.append(rng.choice(by_spk[spk]))
    rng.shuffle(chosen)
    rows = []
    with tarfile.open(LIBRI_TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".flac"):
                continue
            uid = os.path.basename(m.name)[:-5]
            if uid not in chosen or len(rows) >= n_utts:
                continue
            y, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
            if len(y) / sr > max_sec:
                continue
            fn = f"librispeech/{uid}.wav"
            sf.write(os.path.join(DATA, fn), y, sr)
            rows.append(dict(path=fn, id=uid, reference=trans[uid], seconds=round(len(y) / sr, 2)))
    ldf = pd.DataFrame(rows)
    ldf.to_csv(csv_path, index=False)
    return ldf


if __name__ == "__main__":
    df = prepare_speech_commands()
    print(df.groupby(["split", "word"]).size().unstack(0))
    print("speaker overlap:", check_speaker_independence(df))
    s = build_sentence_set(df)
    print("sentences:", len(s))
    l = prepare_librispeech()
    print("librispeech:", len(l), "utterances")
