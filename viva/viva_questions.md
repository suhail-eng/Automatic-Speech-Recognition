# Viva Preparation - ASR Case Study (RRN 180)

> Numbers quoted here are the real results from this project (800-clip test set, unseen speakers):
> **GMM-HMM 85.75%**, **Wav2Vec2 70.88%** (WER 30.0%), **Syntactic 91.0%**, CNN bonus 82.75%.
> Wav2Vec2 on LibriSpeech (20 utterances): **WER 1.84%**. Out-of-vocabulary words rejected by the syntactic system: **97.9%**.

---

## Part A - The whole project in simple words

We were asked to study **Automatic Speech Recognition (ASR)** - computers turning speech into text. We built **three different recognisers** and tested them on the **same recordings**:

1. **Statistical (GMM-HMM)** - turns sound into numbers (MFCCs), and has one small probability model per word (8 words). It *learns* from 2,400 recordings. Whichever word's model gives the highest probability wins.
2. **Neural (Wav2Vec2 + CTC)** - a big pretrained neural network that reads the raw sound and writes letters. We did not train it; we run it and decode its output ourselves.
3. **Syntactic (grammar-based)** - first a pretrained network writes down *sounds* (phonemes) only. Then we use a **dictionary (lexicon)** and a **grammar (CFG)** to find which allowed sentence sounds most similar (phoneme edit distance). If nothing is similar enough, we reject.

We also built a **Gradio web app** where you upload or record audio and see all three answers with time, scores, WER, spectrogram, MFCC, and a parse tree.

**Main findings (all measured):** on the 8 command words the syntactic system was best (91.0%), GMM-HMM next (85.75%), Wav2Vec2 lowest (70.88%) because it is built for sentences, not 1-second single words. But on long English sentences (LibriSpeech) Wav2Vec2 gets only 1.84% WER while the other two cannot do it at all. The grammar makes the syntactic system accurate and able to reject junk, but it can only say what the grammar allows.

---

## Part B - 50 viva questions with simple answers

### Basics
**1. What is ASR?**
Automatic Speech Recognition converts spoken audio into text by computer.

**2. How does speech recognition work (in short)?**
Audio -> features (numbers describing the sound every 10-25 ms) -> an acoustic model that says which sounds/letters are likely -> a decoder that combines this with vocabulary/grammar to give text.

**3. Why is ASR difficult?**
Different speakers, accents, speeds, noise, microphones, and many words sound alike (e.g. "no" and "go").

**4. What are the three approaches you implemented?**
Statistical (GMM-HMM), neural (Wav2Vec2 + CTC), syntactic (phonemes + lexicon + CFG).

**5. Why did you choose these 8 words?**
They were assigned: yes, no, up, down, left, right, stop, go. They are real command words from the Google Speech Commands dataset.

**6. What is the dataset and how did you split it?**
Google Speech Commands v0.02. 300 train / 60 validation / 100 test clips per word = 2,400 / 480 / 800. The split is speaker-independent: the dataset's official lists put each *speaker* in only one split, and I checked that the overlap is 0 speakers.

**7. Why speaker-independent?**
So that the test measures how well the system works for new people, not whether it memorised voices.

### MFCC and features
**8. What are MFCCs?**
Mel-Frequency Cepstral Coefficients: a compact set of numbers (13 per frame) describing the *shape of the sound spectrum* in a way similar to how human hearing works (mel scale).

**9. Why are MFCCs used?**
They keep the information about the vocal-tract shape (which tells which sound is spoken) and throw away most speaker pitch and unneeded detail. They are small (13 numbers instead of hundreds).

**10. What are delta and delta-delta?**
Delta = how MFCCs change over time (speed); delta-delta = how that change changes (acceleration). They capture movement, which matters in speech. 13 + 13 + 13 = 39 features.

**11. What is CMVN?**
Cepstral Mean and Variance Normalisation: subtract the average and divide by the spread of each feature in each clip, so different microphones/volumes look alike.

**12. Why did you trim silence?**
The clips are 1 s, but the word is shorter; silence confuses the HMM. In an early run trimming improved validation accuracy from about 70% to about 81%.

### HMM / GMM
**13. What is an HMM?**
Hidden Markov Model: a system that moves through hidden states over time; at every step it emits an observation (a feature frame). We only see the observations. It has start probabilities, transition probabilities and emission probabilities.

**14. What is a left-to-right HMM and why for speech?**
States can only stay or move forward, never back. Speech goes forward in time (start of word -> middle -> end), so this matches.

**15. What is a GMM?**
Gaussian Mixture Model: a probability distribution made from several bell curves (Gaussians) added together; it can describe complicated shapes. In our model every HMM state uses a GMM (3 Gaussians) to say how likely a frame is in that state.

**16. What is Baum-Welch?**
The training algorithm for HMMs. It is Expectation-Maximisation: E-step uses the forward-backward algorithm to compute how likely each state is for each frame; M-step re-estimates transition probabilities, mixture weights, means and covariances. Repeat until the likelihood stops improving. (In code: `hmmlearn GMMHMM.fit()`.)

**17. What is the forward algorithm?**
It computes the total probability of the observed frames under a given HMM by summing over all state paths efficiently (dynamic programming). We compute it for each of the 8 word models.

**18. What is the Viterbi algorithm?**
Like the forward algorithm but takes the single *best* state path (max instead of sum). Used to see which frame belongs to which state. Our code can show the Viterbi path; recognition uses the forward likelihood.

**19. How does the GMM-HMM decide the word?**
Compute log-likelihood of the clip under each word's HMM; choose the largest.

**20. How did you choose the number of states and mixtures?**
Grid search on the **validation** set (4/6/8 states x 2/3 mixtures). Best: 8 states, 3 mixtures. The test set was used only once at the end.

**21. Is your training genuine?**
Yes. Nothing is hand-set. All HMM parameters are learned by Baum-Welch from 300 clips per word.

**22. Where does the GMM-HMM make mistakes?**
Mostly 'go' (59% correct, often confused with 'no') and 'down' (73%, confused with 'no'). The words are acoustically similar.

### Neural / Wav2Vec2 / CTC
**23. What is Wav2Vec2?**
A neural network by Facebook/Meta that takes the raw waveform, uses a CNN to get 20 ms frames and a transformer to add context. It was first pre-trained on a lot of unlabelled speech, then fine-tuned for transcription with CTC.

**24. Did you train Wav2Vec2?**
No. I used the pretrained `facebook/wav2vec2-base-960h` (fine-tuned on 960 h of LibriSpeech). I wrote the decoding code and evaluated it.

**25. What is CTC?**
Connectionist Temporal Classification. The network outputs a letter (or a special blank) for every 20 ms frame. CTC training sums over all alignments between frames and the transcript so no manual alignment is needed.

**26. What is greedy CTC decoding?**
Pick the most probable symbol in every frame, merge repeated symbols, remove blanks. Example: `h h _ e e _ l l _ l o` -> `hello`. The blank between the two l's keeps "ll".

**27. Why does Wav2Vec2 do worse on your 8 words than on LibriSpeech?**
The clips are 1 second with no context; the model is trained on long read sentences, so a word like "up" may come out as "ah". Also we count correct only if the text is exactly the word. On LibriSpeech sentences it reaches 1.84% WER.

**28. What is Word Error Rate?**
WER = (Substitutions + Deletions + Insertions) / number of words in the reference. Lower is better. Computed with `jiwer`.

**29. Can WER be above 100%?**
Yes, if the system inserts many extra words.

**30. Why can't GMM-HMM or the syntactic system be tested on LibriSpeech?**
They have a closed vocabulary (8 words / grammar sentences). Evaluating them there would be meaningless, so open-vocabulary is evaluated only for Wav2Vec2.

### Syntactic approach
**31. What is a phoneme?**
The smallest sound unit that can change a word's meaning, e.g. /g/ /oʊ/ in "go".

**32. What is a lexicon?**
A pronunciation dictionary: word -> its phonemes. I used the CMU Pronouncing Dictionary through NLTK (converted ARPAbet to IPA symbols).

**33. What is a CFG?**
Context-Free Grammar: rules that describe valid sentences, e.g. `S -> GO DIR`, `DIR -> left | right | up | down`. A grammar can generate every valid sentence.

**34. What is a parse tree?**
A tree showing how a sentence is built from grammar rules, e.g. S -> MOVE -> (GO 'go') (DIR -> LEFT 'left'). NLTK's chart parser builds it.

**35. What is phoneme edit distance?**
The smallest number of insertions, deletions and substitutions to turn one phoneme sequence into another (Levenshtein distance). Small distance = similar sounds.

**36. Explain your syntactic pipeline.**
Audio -> pretrained phoneme recogniser (phonemes only) -> list of heard phonemes -> compare with the phonemes of every sentence the CFG can generate -> choose the closest -> if too far, reject -> parse tree.

**37. Is the syntactic approach just speech-to-text with a filter?**
No. The acoustic model outputs only phonemes, never words. Words/sentences are chosen by our lexicon + grammar + edit distance. (But the phoneme recogniser *is* a pretrained neural network - I state that honestly.)

**38. Which parts are pretrained in the syntactic system?**
Only the phoneme recogniser (`vitouphy/wav2vec2-xls-r-300m-timit-phoneme`) and the CMU dictionary. The grammar, search, rejection and parse tree are my code.

**39. How does the grammar constrain recognition?**
The decoder may only output sentences the grammar allows. Same phoneme front end, no grammar (nearest word in a 5,000-word list) gives 69.5%; with the 8-word grammar it gives 91.0%. A stricter grammar that bans single words "up/down/left/right/go" drops accuracy on isolated words to 36.6% because those words are forced into other sentences.

**40. Why can grammar-based recognition reject sentences outside its grammar?**
It only knows the sentences in its grammar. If the heard phonemes are far from all of them (normalised distance above 0.65, chosen on validation data), the system refuses to answer. That avoids confident wrong commands. It rejected 97.9% of out-of-vocabulary words (on, off, cat, ...).

**41. What are the weaknesses of your syntactic system?**
Depends on the quality of the phoneme recogniser, only handles the fixed grammar, slowest (about 149 ms/clip), and it rejected 74 of 800 correct words; also it rejected only 16% of out-of-grammar re-ordered sentences like "left go" because they use the same sounds.

### Comparison
**42. Why do the three approaches produce different results?**
They use different knowledge and have different output spaces: HMM = statistics of 8 words and must pick one; Wav2Vec2 = English letters and may write anything; syntactic = phonemes + grammar and snaps to the nearest legal sentence.

**43. Which approach is best?**
Depends on the task. Closed 8-word commands: syntactic (91.0%). Fast and tiny: GMM-HMM (6 ms). Open English speech: Wav2Vec2. The comparison is not completely fair (grammar contains exactly the test words), and I say so in the report.

**44. What are the limitations of each approach?**
GMM-HMM: fixed vocabulary, no rejection, no sentences. Wav2Vec2: large, weak on isolated short words, can output non-words. Syntactic: fixed grammar, needs a phoneme recogniser, can mis-snap similar sounds.

**45. What is the optional CNN?**
A small CNN (24,040 parameters) on log-mel spectrograms trained from scratch: 82.75% accuracy, 0.35 ms per clip. It is a bonus.

### Evaluation and honesty
**46. What is a confusion matrix?**
A table where rows are the true word and columns the predicted word; the diagonal is correct answers. It shows which words are confused.

**47. Which words are most confused?**
GMM-HMM: go->no, down->no. Syntactic: many words -> 'no'. Wav2Vec2: 'up' -> 'ah', 'left' -> 'laughed'.

**48. Are all your results real?**
Yes. They come from the scripts in `scripts/` and are stored in `results/experiment_results.json`. Nothing was typed in by hand.

**49. What are the limitations of your experiments?**
Small data (800 test clips, only 20 LibriSpeech utterances), one random seed, sentences are *synthetic* (real word recordings joined), and no microphone tests of the app were done automatically.

**50. What would you do next?**
Fine-tune Wav2Vec2 on the commands, add a language model to CTC decoding, record real sentences, enlarge the grammar, use weighted FST decoding.

---

## Part C - Likely implementation questions (code)

**C1. Where is Baum-Welch in your code?**
`src/statistical_asr.py`, class `WordHMM.fit()` calls `hmmlearn.hmm.GMMHMM.fit()`, which runs EM (Baum-Welch). I set `params="stmcw"` so start, transitions, mixture weights, means and covariances are all re-estimated.

**C2. How did you make the HMM left-to-right?**
`left_to_right_matrices()`: start probability = [1,0,0...]; transition matrix has only self-loop and next-state entries; zeros stay zero in EM, so the topology is kept.

**C3. How do you do recognition?**
`GMMHMMRecognizer.predict_feats()` computes `model.score(features)` (forward log-likelihood) for each word and takes `argmax`.

**C4. Why did training sometimes give NaN?**
With too many states a mixture can collapse. I raised `min_covar`, and the code retries with a different seed if parameters become non-finite.

**C5. Show me your greedy CTC decoder.**
`src/neural_asr.py: greedy_ctc_decode()` - loop over frames: take argmax token; append it if it differs from the previous token and is not the blank; replace `|` by a space. It matches the Hugging Face decoder on 50/50 test clips.

**C6. What does Wav2Vec2 output shape look like?**
(frames, 32): about 50 frames per second of audio (20 ms each) and 32 tokens (letters, apostrophe, word delimiter, blank).

**C7. Where is the grammar?**
`src/syntactic_asr.py`: `COMMAND_GRAMMAR = CFG.fromstring(...)`. `generate_sentences()` uses NLTK to list the 12 valid sentences.

**C8. Where is the edit distance?**
`phoneme_edit_distance()` - dynamic-programming table; insert/delete cost 1, substitute cost 1.

**C9. How is the best sentence chosen?**
`SyntacticDecoder.decode()` scores every candidate sentence, sorts by distance, picks the first; if normalised distance (distance / max(length of heard, length of candidate)) is above the threshold -> rejected.

**C10. How did you choose the rejection threshold?**
On the validation set: sweep thresholds, balance accepted-correct in-vocabulary words and rejected out-of-vocabulary words. Result: 0.65.

**C11. How is the app built?**
`app/app.py` (Gradio). Audio -> `load_audio()` (mono, 16 kHz) -> three runner functions -> table + plots. Models are warmed up at start so timings are honest.

**C12. How can I run it?**
`python app/app.py` then open http://127.0.0.1:7860.

**C13. What is "synthetic" in your data?**
The 200 sentence clips like "go left" were made by joining two real single-word recordings with a short gap. They are not natural continuous speech, and the report labels them SYNTHETIC.

**C14. Why is the neural accuracy lower than the statistical model on the shared test set?**
Different training: the HMM is trained on exactly this kind of data (Speech Commands), Wav2Vec2 is trained on audiobooks and has to output arbitrary text. Exact string match is required, so 'rit' or 'ah' counts as wrong.
