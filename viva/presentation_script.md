# Presentation scripts - ASR Case Study (RRN 180)

## 1. Two-minute introduction (memorise this)

"Good morning. My project is **Automatic Speech Recognition** - teaching a computer to turn speech into text.

Instead of building just one recogniser, I built **three different kinds** and compared them fairly on the same recordings.

**First, a statistical one.** It converts sound into MFCC numbers and uses a Hidden Markov Model with Gaussian mixtures for each of eight command words. It is trained with the Baum-Welch algorithm and recognises a word by picking the model with the highest likelihood.

**Second, a neural one.** It uses the pretrained Wav2Vec2 model with CTC. It reads raw audio and writes letters, so it can recognise any English sentence.

**Third, a syntactic one.** A pretrained network first writes only phonemes. Then I use a pronunciation dictionary and a context-free grammar, and choose the valid sentence whose phonemes are closest, using edit distance. It can also reject speech that is not in the grammar, and it draws a parse tree.

I tested everything on 800 clips from people the system had never heard. The syntactic system scored 91 percent, the GMM-HMM 85.75 percent, and Wav2Vec2 70.9 percent on these one-second words. But on long English sentences from LibriSpeech Wav2Vec2 had only 1.84 percent word error rate, which the other two cannot even attempt.

Finally, I built a Gradio web application where you can upload or record speech and see all three answers with their times and visualisations."

---

## 2. Five-minute presentation script (about one minute per block)

**Slides 1-4 - Introduction (45 s)**
"My topic is Automatic Speech Recognition. ASR is used in voice assistants, subtitles and call centres. The problem: given a short recording, give the right text. My objectives were to implement three paradigms - statistical, neural and syntactic - and evaluate them honestly on the same data."

**Slides 5-6 - How ASR works and architecture (30 s)**
"Every recogniser follows the same chain: sound, features, an acoustic model, then a decoder. My three systems differ in the model and in how much knowledge the decoder has. This diagram shows the common input and three separate paths."

**Slides 7-8 - Statistical (60 s)**
"Features: 13 MFCCs plus delta and delta-delta - 39 numbers every 10 milliseconds. For each word there is a left-to-right HMM with 8 states, and each state uses a mixture of 3 Gaussians. Training is Baum-Welch, which is Expectation-Maximisation. I chose the number of states and mixtures using the validation set only. For recognition I use the forward algorithm to get the likelihood of the clip under all 8 models and pick the biggest. Test accuracy: 85.75 percent in 6 milliseconds per clip."

**Slides 9-10 - Neural (50 s)**
"Wav2Vec2 is a pretrained transformer; I did not train it. It outputs character probabilities every 20 milliseconds. CTC adds a blank symbol so repeated frames collapse into letters. I wrote my own greedy CTC decoder - argmax, merge repeats, remove blanks - and it matches the Hugging Face decoder. On isolated one-second words it got 70.9 percent, because it needs context; on LibriSpeech sentences its word error rate is 1.84 percent."

**Slides 11-12 - Syntactic (60 s)**
"Here a pretrained model produces only phonemes. I convert dictionary words to phonemes with the CMU lexicon, write a context-free grammar, generate all 12 valid sentences, and measure phoneme edit distance between what was heard and each sentence. The closest wins, and if it is too far, the system rejects. Accuracy 91 percent. Without the grammar - nearest word in a 5,000-word dictionary - the same front end only gets 69.5 percent. 97.9 percent of out-of-vocabulary words were rejected."

**Slides 13-15 - Demo and comparison (45 s)**
"The Gradio app lets you upload or record audio, choose methods, give a reference to get WER, and shows waveform, spectrogram, MFCC, likelihoods, CTC probabilities and the parse tree. In the comparison: statistical is fast and small, neural is flexible, syntactic is controllable and explainable."

**Slides 16-18 - Limits and conclusion (30 s)**
"Limits: the HMM and grammar are closed; Wav2Vec2 is weak on isolated words; the syntactic one depends on the phoneme model. Also my samples are small, and sentence clips are synthetic. Conclusion: prior knowledge helps on closed tasks; big pretrained models give flexibility. Thank you."

---

## 3. Step-by-step live demonstration script

**Before the demo (once):** open a terminal in the project folder and run

```
python app/app.py
```

Wait for "Running on local URL: http://127.0.0.1:7860" (about 30-60 s, it loads the models), then open that address in the browser.

**Demo steps**
1. Point out the three tabs: *Recognise speech*, *Experiment results*, *About*.
2. **Example 1 - a normal word.** Under "Real example clips" click `real1__yes.wav`, press **Recognise**. Show: all three say "yes"; table shows time (GMM-HMM fastest), score, WER 0%. Show waveform, spectrogram, MFCC.
3. **Example 2 - a sentence.** Click `synthetic_sentence__go_left.wav` (reference "go left"), press Recognise. Say: *"The GMM-HMM only knows single words so it fails; Wav2Vec2 and the syntactic system get 'go left'."* Show the parse tree (S -> MOVE -> GO DIR) and the ranking table of grammar sentences with edit distances.
4. **Example 3 - the grammar's limit.** Click `synthetic_out_of_grammar__left_go.wav`. Explain: the three methods disagree; the syntactic one maps it to a legal neighbour (honest limitation).
5. **Example 4 - open vocabulary.** Click the `librispeech_open_vocab...` example. Wav2Vec2 transcribes the sentence; the syntactic system rejects it (outside grammar); GMM-HMM is forced to answer with one of 8 words. Say why.
6. **Your own voice.** Click the microphone icon, record "stop", press Recognise.
7. Open **Experiment results** tab: show the comparison chart, confusion matrices, grammar ablation.

**If something goes wrong:** refresh the page; if the app is not running, run `python app/app.py` again. Screenshots of every step are in `screenshots/`.

---

## 4. Likely faculty questions about the implementation (short answers)

| Question | Answer |
|---|---|
| Did you train all models? | GMM-HMM and the small CNN yes. Wav2Vec2 and the phoneme recogniser are pretrained (documented). |
| How many training clips? | 300 per word = 2,400; 60 validation per word; 100 test per word. |
| Why no overlap of speakers? | The dataset's official lists assign speakers to splits; I verified overlap = 0. |
| Why does the statistical model beat Wav2Vec2 here? | It is trained on this exact data and must choose one of 8 words; Wav2Vec2 is open vocabulary and must spell the word exactly. |
| How is the syntactic system different from Wav2Vec2? | Its acoustic model outputs only phonemes; words/sentences come from lexicon + grammar. |
| What if a user says a word outside the grammar? | It should be rejected (97.9% of OOV words were). |
| How do you compute accuracy for Wav2Vec2? | Exact match between its transcript and the reference word; empty/other outputs count as wrong. |
| Why is WER 30% but accuracy 70.9%? | WER counts all errors including deletions and extra words; for single-word references 1 - accuracy is close but not identical when the model outputs several words. |
| What is the time per clip? | GMM-HMM 6.4 ms, Wav2Vec2 62 ms, syntactic 149 ms on CPU (model loading excluded). |
| What are the limitations of your work? | Small test samples, one run, synthetic sentences, different pretrained models in neural vs syntactic. |
