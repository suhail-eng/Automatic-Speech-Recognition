# Speaker guide - ASR_CAT2_Visual_Presentation.pptx

What to say on each slide (about 1 minute per slide; skip slides 7-8 or 16 if short of time). The example word is **STOP** throughout.

> Numbers on the slides are real results from `results/`. The log-likelihood scores, CTC heatmap, phoneme string and edit distances for STOP are the **real outputs** for one correctly recognised test clip (`app/examples/real2__stop.wav`). Pure concept drawings (speaker/microphone, GMM+HMM concept, pre-emphasis) are labelled as concept.

## Slide 1 - Title: How does a computer understand STOP?
Open with the question: when you say STOP into a microphone, what does the computer actually get? We follow this one word through three different recognisers.

## Slide 2 - Our running example: someone says “STOP”
Speech is air pressure. The microphone turns it into voltage and the computer samples it 16,000 times per second. The result is just a long list of numbers; nothing in it says 'stop' yet. All three recognisers start from this same list of numbers.

## Slide 3 - Three different ways to recognise the same word
This is the map of the whole project. Statistical: hand-designed features plus one probability model per word. Neural: a big pretrained network that reads raw audio and writes letters. Syntactic: a network that only writes down sounds (phonemes), then a dictionary and a grammar decide the sentence. These are three different mechanisms - they are not the same method with different names.

## Slide 4 - What we tested on
Google Speech Commands, eight words. 300 training, 60 validation and 100 test clips per word. The split is speaker-independent: the dataset's official lists place each speaker in only one split and we checked that no speaker appears in two splits. Wav2Vec2 is additionally tested on 20 LibriSpeech sentences. The sentence clips are synthetic, made by joining real single-word recordings.

## Slide 5 - Statistical flowchart (1/2): from sound to 39 numbers
Walk down the chain. Audio input: the STOP recording. Preprocessing: convert to mono 16 kHz. Silence trimming removes the quiet start and end. MFCC feature extraction converts each 25 ms slice of sound into 13 numbers that describe its spectral shape. Then we add delta and delta-delta, which describe how those numbers change over time, so every 10 ms frame becomes 39 numbers. On the right are real pictures from our STOP recording for each stage.

## Slide 6 - Statistical flowchart (2/2): choose the best word model
Now the 39 features of the STOP clip are compared with eight trained word models, one per word. Each model is a GMM-HMM and returns a log-likelihood: how well it explains this sound. The numbers in the boxes are the real scores from our trained models for this exact STOP recording. The highest score wins, so the output is STOP.

## Slide 7 - What the computer really receives: numbers
Zoom into 2.5 milliseconds of the STOP recording: that is 40 numbers. The computer has no idea this is a word. Speech recognition is the problem of turning these numbers back into the word.

## Slide 8 - Preprocessing: get every recording into the same shape
Sampling rate means how many measurements per second; speech models use 16,000. Our code loads any file, converts to mono and resamples to 16 kHz so all recordings look alike. Pre-emphasis is a classic step that boosts the high frequencies - I show it as a concept; our implementation does not apply it separately, MFCC extraction uses a mel filter bank instead. Per-clip normalisation (CMVN) is applied after the MFCCs.

## Slide 9 - Silence trimming: keep only the speech
The recording is one second but the word STOP lasts less than half of that. The quiet parts at the start and end carry no information and confuse the models. We trim anything more than 25 dB below the peak. In an early test this raised validation accuracy from about 70 percent to about 81 percent. In this clip 0.42 seconds of speech remain.

## Slide 10 - MFCC: a compact “fingerprint” of each 25 ms of sound
MFCC stands for Mel-Frequency Cepstral Coefficients. We cut the sound into 25 ms windows every 10 ms, compute the spectrum, group it with filters spaced like human hearing (the mel scale), take the logarithm and apply a DCT. The result is 13 numbers per window. Left is the spectrogram, right are the 13 MFCC rows over time for our STOP recording; each row is rescaled so the pattern is visible.

## Slide 11 - Delta and Delta-Delta: adding movement
A single frame is a snapshot. Speech is movement, so we add the delta, which says how fast each MFCC is changing, and the delta-delta, which says how that change is changing. Thirteen plus thirteen plus thirteen gives 39 numbers for every 10 ms frame. The curves on the left are real, for coefficient c1 of the STOP recording.

## Slide 12 - GMM: the probability of a sound, as a mixture of bell curves
A Gaussian is a bell curve. Real feature values are not shaped like one bell, so a Gaussian Mixture Model adds several bell curves with different weights. Here we fitted three Gaussians to real values of one MFCC feature taken from 300 STOP training clips; the gold curve is their sum. In the real system each HMM state has a mixture of three Gaussians over all 39 dimensions with diagonal covariance, and the parameters are learned automatically.

## Slide 13 - HMM: speech moves through hidden stages
An HMM has hidden states and probabilities of staying in a state or moving to the next. Ours is left-to-right: it can only stay or move forward, because speech only moves forward in time. Our STOP model has eight states. They are not letters; they are internal stages of the sound, learned automatically. The probabilities on the arrows are the real learned values of the trained STOP model.

## Slide 14 - Watching the hidden states follow the word “STOP”
This is the Viterbi alignment of the trained STOP model on our recording: which hidden state best explains each moment. The states move forward in order as the sound changes from the s hiss through the t burst and the vowel to the final p. This clip used the first five of the eight states because it is short. The states are not individual letters; they are learned stages of the sound.

## Slide 15 - GMM + HMM = the statistical recogniser
Put them together. The HMM handles the sequence of hidden states over time. The GMM inside every state handles the probability of the features we observe there. GMM-HMM gives one number for how well the whole recording fits one word, the likelihood. Training uses the Baum-Welch algorithm, which is Expectation-Maximisation, and scoring uses the forward algorithm.

## Slide 16 - How the word models are trained: Baum-Welch (EM)
Nobody types the probabilities in. We start with a rough guess, then repeat two steps: the E-step uses the forward-backward algorithm to estimate how likely each state is for each frame, the M-step updates transitions, mixture weights, means and variances. We repeat up to 15 times, stopping early if the likelihood stops improving. We chose 8 states and 3 Gaussians by trying 4, 6 and 8 states with 2 or 3 mixtures on the validation set only. Training all 8 models took about 23 seconds on CPU.

## Slide 17 - Choosing the word: compare the eight likelihood scores
These are the real scores of our eight trained word models for the STOP recording. Each bar says how well that word's model explains the sound. STOP has the highest log-likelihood so the output is STOP. The other models are clearly worse for this clip. NO, GO and UP are the closest competitors, which matches the confusions we see on the test set.

## Slide 18 - Statistical results on 800 unseen-speaker clips
Test accuracy 85.75%, about 6 milliseconds per clip. The confusion matrix shows the problem words: GO is often mistaken for NO (20 of 100) and DOWN for NO (14 of 100) because they share similar vowel and nasal sounds. UP, LEFT and YES are recognised very well.

## Slide 19 - Neural approach – flowchart: Wav2Vec2 + CTC
The neural approach is completely different. It receives the raw waveform, no MFCCs. A convolutional encoder turns it into 20 millisecond frames, a transformer lets each frame look at the whole utterance, and a linear layer gives a probability for each character or the CTC blank in every frame. Greedy CTC decoding then picks the best symbol per frame, merges repeats and removes blanks to get the text. We did not train this model; it is the pretrained facebook/wav2vec2-base-960h. We wrote the decoder.

## Slide 20 - CTC in action on our STOP recording
This heatmap is the real output of Wav2Vec2 for our STOP clip: for each 20 ms frame, the probability of each character. Most frames are 'blank' which means nothing new is being said. Around frame 10 the model hears S, then T, then O, then P. Greedy CTC takes the best symbol in each frame, merges repeats and deletes blanks and the result is the word stop. Notice that this model spells letters; it never uses a list of eight words.

## Slide 21 - Neural results: great on sentences, weak on isolated words
On the eight isolated words Wav2Vec2 reached 70.88% with exact string matching, WER 30 percent. Typical failures: UP written as 'ah', LEFT as 'laughed', NO as 'now', plus 17 empty outputs. A one-second word gives it no context and the model is trained on audiobooks. On 20 LibriSpeech sentences, evaluated separately, it reaches 1.84% word error rate. That is a small sample, so treat it as indicative.

## Slide 22 - Syntactic flowchart: phonemes → lexicon → grammar
This is not speech-to-text. The acoustic model here, a pretrained wav2vec2-style phoneme recogniser, outputs only phonemes: for our STOP clip it wrote s, t, ɑ, p. It never outputs words. We then use our own components: a lexicon that maps words to phonemes, a context-free grammar that lists the valid sentences, and phoneme edit distance to find which valid sentence is closest. If nothing is close enough the system rejects. Finally we build a parse tree. The orange outline marks the one pretrained part; everything else is our code.

## Slide 23 - Lexicon and grammar: what the system may say
The lexicon is the CMU Pronouncing Dictionary converted to the IPA symbols used by the phoneme model; for example STOP is s t ɑ p. The context-free grammar defines which sentences are legal: any of the eight words alone, or the word GO followed by a direction. NLTK generates exactly twelve valid sentences from it. Anything that is not close to one of these twelve sentences is rejected.

## Slide 24 - Parse tree: how a sentence is built from the grammar
A parse tree shows how the recognised sentence is built from grammar rules. For STOP the tree is S, then CMD, then STOP, then the word. For the two-word sentence 'go left' it is S, MOVE, then GO and DIR, each ending in its word. The trees are built by the NLTK chart parser from our grammar, and a sentence that is not in the grammar has no parse tree, which is another way of seeing why it is rejected.

## Slide 25 - Choosing the sentence: phoneme edit distance
Edit distance counts the minimum insertions, deletions and substitutions needed to turn one phoneme sequence into another. We compare what was heard, s t ɑ p, with every valid sentence. 'stop' needs 0 edits; 'up' needs 3; the others need 4. So the grammar picks stop, which is also the correct answer. This is real output for our STOP recording.

## Slide 26 - Syntactic results: the grammar makes a big difference
On the shared eight-word test set the syntactic recogniser reaches 91.0% when forced to choose, and 89.1% if rejections count as errors. With the same phoneme front end but no grammar, picking the nearest word of a 5,000-word dictionary gives only 69.5% and with the full dictionary 66.6%. Out-of-vocabulary words such as on, off, cat and dog were rejected 97.9% of the time. Fairness note: the grammar contains exactly the test words, which the neural system is not told.

## Slide 27 - Syntactic: strengths and honest limitations
Strengths: valid output only, rejection of unknown words, human-readable evidence in the form of phonemes, edit distances and a parse tree. Limitations we measured: a stricter grammar that makes bare up, down, left, right and go illegal drops isolated-word accuracy to 36.6%, which shows how strongly the grammar shapes the answer. On 200 synthetic sentence clips it recognised 72% of in-grammar sentences exactly but rejected only 16% of re-ordered, out-of-grammar ones such as 'left go', because they sound like legal commands. It also depends on a pretrained phoneme model.

## Slide 28 - Head-to-head on the same 800 test clips
Accuracy: syntactic 91.00%, statistical 85.75%, neural 70.88%; the optional CNN trained on the same data reaches 82.75% in 0.35 ms. The statistical model is very fast and the syntactic one slowest because it runs a large phoneme network. Important: these are three different mechanisms with different prior knowledge, so the ranking is specific to this closed eight-word task. Wav2Vec2's strength shows on open-vocabulary speech: 1.84 percent word error rate on 20 LibriSpeech sentences, which the other two cannot attempt.

## Slide 29 - Three mechanisms, side by side
Use this table to make clear that the approaches are fundamentally different. What each sees as input, what it learned from, what it can output, and how it decides. The ticks and crosses summarise what we measured and what follows from the design.

## Slide 30 - Live application: all three recognisers at once
Run python app/app.py and open http://127.0.0.1:7860. Upload a clip or record from the microphone, tick the methods and optionally type a reference to see the WER. The table gives each prediction, its time and score. This is a real screenshot of our application on a synthetic 'go left' clip: the statistical model is forced to pick one single word, while Wav2Vec2 and the syntactic recogniser both output go left.

## Slide 31 - Live application: what is happening inside
Below the results table the application shows what each method sees: the waveform, the spectrogram and the MFCC features; the likelihood of each of the eight word models; the Wav2Vec2 token probabilities frame by frame; and the parse tree from the syntactic recogniser. These are real screenshots of the running application.

## Slide 32 - Honest limitations of this study
Be upfront: samples are small; one run with one random seed, so no confidence intervals; sentence clips are synthetic joined recordings; the neural and syntactic systems use different pretrained networks so their comparison also reflects what those networks were trained on; and the grammar contains exactly the test words. Microphone recording in the app was not tested automatically, only file upload.

## Slide 33 - Conclusion: three ways to turn “STOP” into text
Summarise: statistical models learn word probabilities from MFCC features; neural models learn to write letters directly from audio; syntactic models recognise sounds and let a dictionary and grammar decide. On our closed eight-word task they scored 91.0% (syntactic), 85.75% (statistical) and 70.88% (neural); on open English only the neural model works, at 1.84% WER. The lesson is that prior knowledge helps on closed tasks while large pretrained models give flexibility.

