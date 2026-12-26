"""
ASR_CAT2_RRN180 - integrated Gradio demo of three ASR approaches
    1. Statistical  : MFCC(+delta,+delta-delta) -> left-to-right GMM-HMM word models (Baum-Welch trained)
    2. Neural       : Wav2Vec2 (pretrained) + CTC greedy decoding
    3. Syntactic    : pretrained phoneme recogniser -> CMU lexicon -> CFG -> phoneme edit distance -> parse tree

Run:   python app/app.py          then open  http://127.0.0.1:7860
"""
import os, sys, time, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audio_processing import load_audio, plot_waveform, plot_spectrogram, plot_mfcc, SR
import statistical_asr as stat
import neural_asr as neural
import syntactic_asr as syn
from evaluation import wer as corpus_wer, load_json

RESULTS = os.path.join(ROOT, "results")
METHODS = ["Statistical (GMM-HMM)", "Neural (Wav2Vec2-CTC)", "Syntactic (Phoneme + CFG)"]

_state = {}


def get_gmm():
    if "gmm" not in _state:
        path = os.path.join(ROOT, "models", "gmm_hmm.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError("models/gmm_hmm.pkl not found - run scripts/stage1_statistical.py first")
        _state["gmm"] = stat.GMMHMMRecognizer.load(path)
    return _state["gmm"]


def get_syntactic():
    if "syn" not in _state:
        thr = load_json("stage3_syntactic.json").get("reject_threshold", 0.6)
        weighted = load_json("stage3_syntactic.json").get("val_accuracy_plain_vs_weighted", {}).get("chosen") == "weighted"
        _state["syn"] = syn.SyntacticDecoder(syn.COMMAND_GRAMMAR, weighted=weighted, reject_threshold=thr)
    return _state["syn"]


# ----------------------------------------------------------------------------
# individual recognisers -> dict(text, seconds, score_label, score, detail_md, figure)
# ----------------------------------------------------------------------------
def run_statistical(y):
    t0 = time.perf_counter()
    rec = get_gmm()
    word, ll, conf = rec.predict_audio(y)
    dt = time.perf_counter() - t0
    fig, ax = plt.subplots(figsize=(6, 2.8))
    order = np.argsort(ll)
    ax.barh([rec.words[i] for i in order], ll[order], color=["#2563eb" if rec.words[i] == word else "#cbd5e1" for i in order])
    ax.set_xlabel("log P(O | word model)  (forward algorithm)"); ax.set_title("Likelihood of each word model")
    lo = ll.min(); hi = ll.max(); ax.set_xlim(lo - 0.05 * abs(hi - lo), hi + 0.05 * abs(hi - lo))
    fig.tight_layout()
    md = (f"**Predicted word:** `{word}`  \nThe forward algorithm scores the MFCC sequence under all 8 word HMMs; "
          f"the highest log-likelihood wins.  \nThis is an *isolated-word* recogniser: it always answers with one of its 8 words "
          f"(even for sentences or other words).")
    return dict(text=word, seconds=dt, score_label="posterior (equal priors)", score=conf, detail=md, fig=fig)


def run_neural(y):
    r = neural.transcribe(y)
    lp = r["log_probs"]
    proc, _, _ = neural.load_wav2vec2()
    id2 = {v: k for k, v in proc.tokenizer.get_vocab().items()}
    best = lp.argmax(-1).tolist()
    raw = " ".join(id2[i] if i != proc.tokenizer.pad_token_id else "_" for i in best)
    md = (f"**Transcript:** `{r['text']}`  \nGreedy CTC: argmax per 20 ms frame -> merge repeats -> drop blank. "
          f"Frames: {r['frames']}.  \n<details><summary>Frame-by-frame best path (`_` = blank)</summary>\n\n`{raw[:600]}`\n\n</details>")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.imshow(lp.exp().T.numpy(), aspect="auto", origin="lower", cmap="viridis")
    ax.set_xlabel("frame (20 ms)"); ax.set_ylabel("token id"); ax.set_title("Wav2Vec2 token probabilities per frame (CTC output)")
    fig.tight_layout()
    return dict(text=r["text"], seconds=r["seconds"], score_label="mean char probability", score=r["confidence"], detail=md, fig=fig)


def run_syntactic(y):
    dec = get_syntactic()
    r = dec.recognise(y)
    heard = " ".join(r["heard"])
    top = r["ranking"][:5]
    rows = "\n".join(f"| {i+1} | {x['sentence']} | {' '.join(x['phonemes'])} | {x['distance']:.1f} | {x['norm']:.2f} |"
                     for i, x in enumerate(top))
    status = (f"**REJECTED** - nothing in the grammar is close enough (best guess `{r['best_guess']}`, "
              f"normalised distance {r['norm']:.2f} > threshold {dec.reject_threshold:.2f})") if r["rejected"] \
        else f"**Recognised sentence:** `{r['sentence']}`"
    md = (f"{status}  \n**Phonemes heard** (pretrained wav2vec2 phoneme front end): `{heard}`  \n\n"
          f"| rank | valid sentence (from CFG) | its phonemes (lexicon) | edit distance | normalised |\n|---|---|---|---|---|\n{rows}")
    fig = syn.draw_tree(r["tree"], f"Parse tree: '{r['sentence']}'" if r["tree"] is not None else "Parse tree")
    text = r["sentence"] if r["sentence"] else "<REJECTED: outside grammar>"
    return dict(text=text, seconds=r["seconds"], score_label="1 - normalised distance", score=max(0.0, 1 - r["norm"]),
                detail=md, fig=fig)


RUNNERS = {METHODS[0]: run_statistical, METHODS[1]: run_neural, METHODS[2]: run_syntactic}


# ----------------------------------------------------------------------------
# main callback
# ----------------------------------------------------------------------------
def recognise(audio_path, methods, reference):
    empty = (pd.DataFrame(), "", None, None, None, None, None, None, "")
    if audio_path is None:
        return (pd.DataFrame(columns=["Method", "Prediction", "Time (ms)", "Score", "WER"]),
                "Please upload or record audio first.", None, None, None, None, None, None, "")
    y = load_audio(audio_path)                                    # mono, 16 kHz
    if len(y) < 800:
        return (pd.DataFrame(), "Audio is too short.", None, None, None, None, None, None, "")
    dur = len(y) / SR
    rows, details, figs = [], {}, {}
    ref = (reference or "").strip().lower()
    for m in methods:
        try:
            r = RUNNERS[m](y)
        except Exception as e:                                    # keep the demo alive
            rows.append(dict(Method=m, Prediction=f"ERROR: {e}", **{"Time (ms)": 0, "Score": "-", "WER": "-"}))
            continue
        hyp = r["text"] if not r["text"].startswith("<REJECTED") else ""
        w = f"{100 * corpus_wer([ref], [hyp]):.0f}%" if ref else "-"
        rows.append({"Method": m, "Prediction": r["text"], "Time (ms)": round(1000 * r["seconds"], 1),
                     "Score": f"{r['score']:.2f} ({r['score_label']})", "WER": w})
        details[m] = r["detail"]; figs[m] = r["fig"]
    table = pd.DataFrame(rows)
    preds = [x["Prediction"] for x in rows if not str(x["Prediction"]).startswith("ERROR")]
    if len(set(p.lower() for p in preds)) == 1 and preds:
        cmp_md = f"### Comparison\nAll selected methods **agree**: `{preds[0]}`  (audio length {dur:.2f} s)"
    else:
        cmp_md = "### Comparison\n" + "\n".join(f"- **{x['Method']}** -> `{x['Prediction']}`" for x in rows) + \
                 f"\n\nThe outputs **differ** because the approaches model speech differently (see *About* tab). Audio length {dur:.2f} s."
    return (table, cmp_md,
            plot_waveform(y), plot_spectrogram(y), plot_mfcc(y),
            figs.get(METHODS[0]), figs.get(METHODS[2]),
            figs.get(METHODS[1]),
            "\n\n---\n\n".join(f"#### {m}\n{details[m]}" for m in methods if m in details))


# ----------------------------------------------------------------------------
# results tab
# ----------------------------------------------------------------------------
def results_markdown():
    p = os.path.join(RESULTS, "metrics.csv")
    if not os.path.exists(p):
        return "Results not generated yet - run `python scripts/stage4_summary.py`."
    return pd.read_csv(p).to_markdown(index=False)


def img(name):
    p = os.path.join(RESULTS, name)
    return p if os.path.exists(p) else None


def example_files():
    ex = []
    dem = os.path.join(ROOT, "app", "examples")
    if os.path.isdir(dem):
        for f in sorted(glob.glob(os.path.join(dem, "*.wav"))):
            ref = os.path.basename(f).rsplit(".", 1)[0].split("__")[-1].replace("_", " ")
            ex.append([f, ref])
    return ex


CSS = """
.gradio-container {max-width: 1250px !important}
#title h1 {margin-bottom: 0}
.small-note {font-size: 0.9em; color: #475569}
"""


def build():
    with gr.Blocks(title="ASR CAT-2 | RRN 180 | Three Approaches to Speech Recognition") as demo:
        gr.Markdown("# Automatic Speech Recognition - Three Approaches\n"
                    "**CAT-2 case study | RRN 180** &nbsp;|&nbsp; Statistical (GMM-HMM) &nbsp;•&nbsp; Neural (Wav2Vec2 + CTC) "
                    "&nbsp;•&nbsp; Syntactic (Phonemes + Lexicon + CFG)", elem_id="title")
        with gr.Tabs():
            with gr.Tab("Recognise speech"):
                with gr.Row():
                    with gr.Column(scale=1):
                        audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                         label="Upload audio (wav / flac / mp3 / ogg) or record from microphone")
                        methods = gr.CheckboxGroup(METHODS, value=METHODS, label="Recognition methods")
                        ref = gr.Textbox(label="Reference transcript (optional - enables Word Error Rate)",
                                         placeholder="e.g. go left")
                        btn = gr.Button("Recognise", variant="primary", size="lg")
                        ex = example_files()
                        if ex:
                            gr.Examples(examples=ex, inputs=[audio, ref], label="Real example clips (from the test set)")
                        gr.Markdown("<div class='small-note'>Audio is converted to mono 16 kHz automatically. "
                                    "The GMM-HMM knows 8 words; the syntactic recogniser knows the grammar "
                                    "<i>go + direction / stop / yes / no / up / down / left / right</i>; "
                                    "Wav2Vec2 is open-vocabulary English.</div>")
                    with gr.Column(scale=2):
                        table = gr.Dataframe(label="Results (prediction, execution time, confidence/likelihood score, WER)",
                                             interactive=False, wrap=True)
                        cmp_md = gr.Markdown()
                with gr.Row():
                    wf = gr.Plot(label="Waveform")
                    sp = gr.Plot(label="Spectrogram")
                    mf = gr.Plot(label="MFCC features")
                with gr.Row():
                    f_stat = gr.Plot(label="Statistical: word-model likelihoods")
                    f_neu = gr.Plot(label="Neural: CTC token probabilities")
                    f_syn = gr.Plot(label="Syntactic: parse tree")
                details = gr.Markdown()
                btn.click(recognise, [audio, methods, ref],
                          [table, cmp_md, wf, sp, mf, f_stat, f_syn, f_neu, details])
            with gr.Tab("Experiment results"):
                gr.Markdown("### Measured results (all numbers come from real runs - see `results/experiment_results.json`)")
                gr.Markdown(results_markdown())
                with gr.Row():
                    gr.Image(img("comparison.png"), label="Accuracy / WER / time comparison", show_label=True)
                with gr.Row():
                    gr.Image(img("confusion_matrix.png"), label="Confusion matrices (3 approaches)")
                with gr.Row():
                    gr.Image(img("grammar_ablation.png"), label="Effect of the grammar constraint")
                    gr.Image(img("parse_tree_go_left.png"), label="Example parse tree")
            with gr.Tab("About"):
                gr.Markdown(open(os.path.join(ROOT, "app", "about.md"), encoding="utf-8").read()
                            if os.path.exists(os.path.join(ROOT, "app", "about.md")) else "")
    return demo


def warm_up():
    """Load all models once so the first demo click is fast and timings are honest."""
    y = load_audio(os.path.join(ROOT, "app", "examples", sorted(os.listdir(os.path.join(ROOT, "app", "examples")))[1]))
    for r in RUNNERS.values():
        try:
            r(y)
        except Exception as e:
            print("warm-up failed:", e)


if __name__ == "__main__":
    demo = build()

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="blue"),
        css=CSS,
        allowed_paths=[RESULTS, os.path.join(ROOT, "app")]
    )
