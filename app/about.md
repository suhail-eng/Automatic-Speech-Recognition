### How the three recognisers work

| | Statistical | Neural | Syntactic |
|---|---|---|---|
| **Input** | MFCC + delta + delta-delta (39 numbers / 10 ms) | raw waveform | raw waveform -> phonemes |
| **Model** | one left-to-right HMM per word, GMM emissions | Wav2Vec2 transformer, CTC output layer | pretrained phoneme recogniser + lexicon + CFG |
| **Training** | Baum-Welch (EM) on our 2,400 clips | **pretrained** (LibriSpeech 960 h) - not trained by us | phoneme model **pretrained** (TIMIT); grammar written by us |
| **Decoding** | forward-algorithm likelihood, pick best word | greedy CTC (argmax, merge repeats, drop blanks) | phoneme edit distance to every sentence the CFG can generate |
| **Vocabulary** | 8 words | open (any English) | only what the grammar allows (else REJECT) |

### Why can the outputs differ?
* **GMM-HMM** must pick one of its 8 words - it never says "I don't know", and it has no notion of sentences.
* **Wav2Vec2** writes whatever characters sound likely. For a 1-second clip with no context it may write `ah` instead of `up`.
* **Syntactic** can only answer with a sentence the grammar allows, so a slightly wrong phoneme string still snaps to the nearest legal command; sounds far from every command are rejected.

### Notes
* Scores are *not* comparable across methods: posterior (statistical), mean character probability (neural), 1 - normalised phoneme distance (syntactic).
* Reference transcript -> Word Error Rate = (substitutions + deletions + insertions) / reference words.
* Synthetic joined sentences are built from real recordings of single words; they are labelled SYNTHETIC in the report.
