# The accurate model: Whisper large-v3-turbo, run 2

`urdu-whisper-turbo` is run 2 of a full fine-tune of Whisper large-v3-turbo on 762 hours of Urdu.
Run 1 used the plain recipe; run 2 changed the training, not the network. The exact commands are in
[REPRODUCE.md](REPRODUCE.md).

## Why the network stays as it is

The recipe was derived from 72 arXiv papers of 2026 about which layers of a speech network matter.
None offered a change of architecture that improves accuracy and still ships as a plain Whisper
file, and every scheme that trains only some layers (frozen layers, low-rank adapters) lost to
training all of them once there were more than a few tens of hours of data:

| Question | Evidence (arXiv) | Decision |
|---|---|---|
| Which weights to train | Low-rank adapters 40.4–42.5 % against full fine-tuning 36.5 % at 411 h (2603.02464); full fine-tuning best on five languages (2609.29800) | All of them |
| Encoder or decoder | Freezing the decoder was worse in a matched control (2611.41510); a frozen decoder caused repetitions (2606.06211) | Both |
| Learning rate | 1e-4 collapsed into repetition loops (2610.18192); 1e-5 cut damage to other domains by 47–78 % (2611.41510) | 1e-5 |
| Hallucination | Stock large-v3 lets 86.9 % of speech-free clips through its own filter (2606.07473); fixed by data, not by inference tricks | Real noise and speech-free windows |
| Removing layers | Six turbo encoder layers removed cost 1.9 points for an 8 % speed-up (2609.27980) | Not done |
| Extra losses on middle layers | Helped only in models trained from scratch (2606.24147, 2609.20104) | Not done |

Most supported gains in these papers are 0.3 to 2 points, about the size of seed-to-seed noise,
and none was measured on Urdu or on turbo at this data size. So run 2 bundles only low-risk
changes.

## What both runs share

| Item | Setting |
|---|---|
| Network | `openai/whisper-large-v3-turbo`, 32 encoder and 4 decoder layers, all trained |
| Optimiser | 8-bit AdamW, learning rate 1e-5, 500 warm-up steps, linear decay, weight decay 0.05 |
| Batch | 4 windows × 8 accumulation steps; two passes over the data, about 12 hours |
| Input | Utterances packed into 30-second windows, half with timestamp tokens, 30 % single utterances |
| Augmentation | Speed 0.9/1.0/1.1, reverberation, 8 kHz band-limiting, gain, SpecAugment 0.05 |

Packing with timestamps matters because Handy's engine decodes long audio in 30-second windows and
continues from the last timestamp the model writes; a model trained only on short clips without
timestamps fails there.

## The changes in run 2

1. **Real noise.** Run 1 had only synthetic hiss. Run 2 mixes MUSAN (CC BY 4.0) and DEMAND
   (CC BY-SA 3.0) noise into half of the augmented windows at 5–30 dB, and 5 % of windows are noise
   alone with the `<|nospeech|>` target.
2. **Label filter.** Run 1 transcribed UrduSpeech, whose labels are machine-made, and each clip
   was kept, down-weighted or dropped by its disagreement with that transcript (character error up
   to 25 % kept; 25–35 % kept with probability 0.5; 35–45 % with 0.25; above dropped;
   `scripts/filter_labels.py`, thresholds from 2610.28673). Empty and runaway labels were dropped
   everywhere. UrduSpeech went from 107 to 95 effective hours.
3. **More read speech.** Unvalidated Common Voice clips were added where run 1's transcript is
   within 10 % of the prompt (33 of 42 hours).
4. **Corpus balance.** Corpora are sampled in proportion to hours^0.7, because run 1 gained less on
   the read sets than on IndicVoices (IndicVoices from 70 % to 56 % of the audio seen).
5. **End-of-text weight** 1.5 in the loss, against text that runs on after the speech ends.
6. **Windows cut mid-sentence.** On recordings of about 100 seconds, run 1 repeated passages in
   Handy's engine (FLEURS long 28.0 % WER against 14.7 % on the same clips one by one): every
   training window had ended with a complete utterance, while in a long recording the window edge
   cuts sentences. In run 2 a quarter of the windows end with an utterance cut by the edge, labelled
   with its start time only, as Whisper was originally trained (`--p-cut-tail 0.25`).

Run 1 also showed what did not need changing: English stayed close to stock (6.1 against 4.9 %
WER), and the 5-bit file scored the same as the 8-bit one.

## Result

| Measure | Run 1 | Run 2 |
|---|---|---|
| Benchmark, mean WER of the seven core sets | 13.2 | 12.9 |
| Mean of the four sets with a clear licence | 12.7 | 12.4 |
| Long recordings in Handy's engine: FLEURS long / CSaLT long | 28.0 / 25.2 | 14.6 / 12.0 |
| The same clips one at a time: FLEURS / CSaLT | 14.7 / 12.2 | 14.1 / 11.7 |
| Speech-free clips whose text passes the engine's filter | 99.3 % | 67.3 % |
| English (FLEURS), WER; stock 4.9 | 6.1 | 6.4 |

- Long recordings now score as their clips do. They need Handy's default, timestamps on; with them
  off run 2 scores 21.3 % on both.
- The released weights are the last checkpoint, which was also the best on the dev set. Averaging
  the last three checkpoints and blending with the stock weights (90/10 to 70/30) were tried; the
  blends improved English but let more speech-free clips through, so none was taken.
- **Not solved:** two thirds of speech-free clips still produce text that the engine keeps.

## Rights-clear variant

The same recipe without UrduSpeech: 661 of the 762 hours. On the four public sets it is level
(12.6 against 12.4; only Common Voice is significantly worse, by 0.8). It lost English, though
(21.9 % WER on FLEURS English), because all of run 2's English speech came from UrduSpeech.

English was restored by training 1,500 more steps with FLEURS English added (7.4 h, CC BY 4.0;
`scripts/add_english.py`), which cost 0.4 points of Urdu, and then averaging the weights before and
after that step half and half, which kept both:

| Model | Mean WER, four public sets | English, FLEURS | English, LibriSpeech |
|---|---|---|---|
| Without UrduSpeech | 12.6 | 21.9 | 27.5 |
| After the English step | 13.0 | 5.4 | 3.2 |
| Average of the two (released in `rights-clear/`) | 12.6 | 6.3 | 5.4 |
| Run 2, all data | 12.4 | 6.4 | 3.6 |

LibriSpeech (500 clips of test-clean, `scripts/english_check.py`) is outside every training corpus.
On Pakistani speech the variant is worse: CSaLT 12.9 against 11.7, UrduSpeech broadcast 16.4
against 13.9, and 40.0 against 15.1 on the code-switched set, where English words are expected in
Latin letters and the variant writes them in Urdu script. That is why run 2 is the released model.

The unvalidated Common Voice clips in the variant's list were chosen by run 1's label filter, and
run 1 had seen UrduSpeech; the audio and labels themselves are rights-clear.

## Limits

- No paper tests this case directly: none uses Urdu or turbo at 500 hours or more.
- The speech-free share, the 0.7 sampling exponent and the Common Voice threshold are our own
  choices.
- The papers were read by language-model readers working from the full text; numbers read off
  figures are approximate.
