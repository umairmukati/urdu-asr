# Design of the accurate model (Whisper large-v3-turbo, run 2)

This is the recipe of run 2, the released accurate model (`urdu-whisper-turbo`), and its results.
It was derived by reading in full 72 arXiv papers of 2026 (each makes a claim about which layers
of a speech recognition network matter; the verdict on each is in the appendix) and keeping only
what is supported for our case: Whisper large-v3-turbo, about 735 hours of Urdu (run 1's training
list; run 2's is 762 hours after the changes below), one 16 GB GPU, and a result that must run as
a plain Whisper file in Handy. Run 1 was the first full fine-tune, with the plain recipe; the exact
commands of both runs are in [REPRODUCE.md](REPRODUCE.md).

## The answer in brief

**The network does not change. The training does.**

No paper offers a rearrangement of layers that both improves accuracy and can still be shipped as a
plain Whisper file. Every scheme that trains only some layers (frozen layers, low-rank adapters,
adapters placed by depth) loses to training all of them once the data is beyond a few tens of
hours. So run 2 keeps the model and the "train everything" rule of run 1 and changes the training
around it: five changes planned before run 1 was measured (below), and a sixth added after
(section 3.6).

| # | Change from run 1 | What it targets | Confidence |
|---|---|---|---|
| 1 | Real recorded noise, both mixed into speech and as speech-free training windows (3 % of windows planned, 5 % in the run, up from 1 % synthetic) | Invented text on silence and noise | Medium to high |
| 2 | Drop or down-weight training clips whose label disagrees with what the run-1 model hears; drop empty and repetitive labels | Repetition loops, run-on text, the machine-labelled UrduSpeech corpus | Medium |
| 3 | Add the not-yet-validated Common Voice clips that pass the same agreement check (about 43 h) | Read Urdu, where SeamlessM4T leads | Medium |
| 4 | Weight the end-of-text token 1.5 times in the loss | Text that continues after the speech has ended | Low |
| 5 | Choose the final weights by decoding quality, not loss: average the last checkpoints, then test a blend with the stock weights | Stability of turbo, retention of English | Medium |

Two further changes are **conditional** on what the run-1 checkpoint shows (rules in
[section 4](#4-changes-that-depend-on-run-1)): rebalancing the corpora towards read speech, and
adding English audio to protect code-switching.

Section 5 lists what was considered and rejected; section 6 what is worth a later single-factor
experiment; the appendix gives the verdict on each of the 72 papers.

## 1. What the papers say, decision by decision

"pp" means WER points. Paper ids are arXiv numbers.

### Which weights to train: all of them

| Evidence | Setting | Result |
|---|---|---|
| 2603.02464 | Encoder-decoder, 411 h (the only comparison at hundreds of hours) | Low-rank adapters 40.4–42.5 vs full fine-tuning 36.5 |
| 2609.29800 | Whisper medium, 5 languages, learning rate searched per method | Full fine-tuning best on all five; adapters 0.1–2.3 pp behind at rank 128, 0.7–8.8 at rank 8 |
| 2611.32455 | Whisper-small encoder, 2 corpora, 3 seeds | Adapting all encoder blocks beats any third of them; 1.5 pp differences between thirds were seed noise |
| 2608.01865 | Whisper-small, 133 h | All encoder layers 64.4; the top three alone 77.5–80.4 (the worst place) |
| 2608.00186 | Whisper-small | All encoder blocks 24.6; encoder frozen 36.9; top four only 33.5 |
| 2604.06507 | Whisper base, Pashto, 58 h | Full 21.2; bottom third of encoder frozen 36.0; adapters 54.6 (arms not perfectly matched) |
| 2604.00489, 2606.10231 | Language-model decoders, 48,000–64,000 h | Full fine-tuning far ahead of adapters; every partial freeze worse than none |

The opposite result appears only where the "train everything" baseline was run at a learning rate
of 3e-3 (2602.09043) or on ten hours or less per language (2602.01008).

### Encoder versus decoder: both must move

- Freezing the decoder was worse in a matched three-seed control (2611.41510: 11.3 vs 10.7).
- With the decoder frozen, an adapted encoder provoked repetitions that training the decoder
  removed (2606.06211: 20.0 vs 11.0). Decoder-only adaptation was useless (2610.24572).
- Under noise, the damage in turbo itself shows up in the decoder's cross-attention and
  feed-forward blocks (2604.08591), and new output behaviour is carried by a few decoder
  cross-attention heads that weight-anchoring methods fail to change (2606.14391).

### Learning rate: stay at 1e-5

- With a language-model decoder, 1e-4 collapsed into repetition loops within five updates and
  ended with the same target accuracy but four to six times worse accuracy on the original
  language; the evaluation loss did not show the collapse (2610.18192).
- 1e-5 against 1e-4 cut the damage to other domains by 47–78 % (2611.41510).
- Turbo at 2e-5 had validation WER swinging 3–6 pp between checkpoints (2604.06507).
- No paper tests different learning rates per layer on a Whisper model. The indirect evidence
  points both ways: the upper half of a 32-layer Whisper-style encoder carried the adaptation in
  one study (2606.00460), the lower and middle layers in two others (2608.01865, 2608.00186).

### Hallucination and repetition: fix by data, measure by decoding

- Stock Whisper large-v3 lets 86.9 % of speech-free clips through its own silence filter
  (2606.07473). The fixes that need no training either need an extra network at inference or
  double the error rate, and the one that works took Chinese error from 9.3 to 42.9 %. The
  fine-tuned comparison quoted there reaches 15.5 % with no loss of accuracy.
- Whisper's own confidence signals detect hallucination poorly (F1 23.6 %); the inserted-word rate
  and CER against a reference do it well (2606.23060).
- "Clamped WER" caps each clip's errors at its length; the gap to WER isolates runaway output
  (2604.06871). 26 pp of one baseline's error was a decoding artefact (2611.32455).
- Run-on text after the speech ends is a failure to stop; a model trained on clean synthetic speech
  showed it at its worst (24.8 inserted words per 100) (2607.08409).

### Removing or compressing layers: not in this run

- On turbo itself, removing the six cheapest encoder layers (5, 6, 7, 9, 11, 12) costs 3.8 pp
  untrained and 1.9 pp after recovery, for an 8 % end-to-end speed-up; a seventh layer costs 17 pp.
  Layers 0 and 31 cannot be removed, and late layers matter several times more for the
  lower-resource language (2609.27980).
- 8-bit weights are lossless (2609.30846). 4-bit costs little on large models and a lot on small
  ones, and the decoder is the sensitive side (2601.02455, 2610.37833). Nobody measured 5-bit,
  turbo, or a language other than English or Chinese.
- Training with randomly dropped layers lowered full-depth accuracy (2601.16117).

### Extra training-only losses on middle layers: unproven for a pre-trained Whisper

- A CTC loss on a middle encoder layer gave 1.6–1.8 pp, but in models trained from scratch that
  have no cross-attention (2606.24147, 2609.20104).
- On pre-trained encoders the nearest tests were negative or small: CTC as the first-stage loss was
  worse than the normal loss (2609.17981); feeding middle encoder layers forward hurt speech
  content slightly (2606.01802); clean/noisy consistency did not help (2609.20104) or gave 0.2 pp
  (2606.19203); speaker-adversarial heads changed nothing (2604.18249, 2606.10654).

## 2. What stays exactly as in run 1

| Item | Setting |
|---|---|
| Network | `openai/whisper-large-v3-turbo`, 32 encoder and 4 decoder layers, nothing added or removed |
| Weights trained | All |
| Optimiser | 8-bit AdamW, learning rate 1e-5 for every weight, 500 warm-up steps, linear decay, weight decay 0.05 |
| Batch | 4 windows × 8 accumulation steps |
| Input | 30-second packed windows, half with timestamp tokens, 30 % single utterances |
| Augmentation | Speed 0.9/1.0/1.1, reverberation, 8 kHz band-limiting, gain, SpecAugment 0.05 |
| Length | 2 passes, about 12 hours |
| Start | Stock weights, so that run 1 and run 2 differ only by the recipe |

A further pass from the run-2 weights at half the learning rate was planned as a cheap way to the
last gains, but not run.

## 3. The six changes

### 3.1 Real noise, and more speech-free windows

Run 1 had no recorded noise: the log line reads `noise files: 0`, so every noisy window and every
speech-free window used synthetic hiss or rumble.

- **Training noise:** MUSAN noise (about 6 h, CC BY 4.0) and DEMAND room, street and café
  recordings (CC BY-SA 3.0), passed with `--noise-dir`. The same files feed both uses below.
- **Mixed into speech:** unchanged probability (half of the augmented windows) and range
  (5–30 dB signal-to-noise).
- **Speech-free windows:** 3 % of windows (`--nospeech-share 0.03`), target
  `<|nospeech|>`. No paper tests the share; 3 % is our choice. It is raised to 5 % if the run-1
  model passes more than 30 % of the probe clips (section 7).
- **Held out for testing:** ESC-50 environmental sounds, never used in training.

### 3.2 Label agreement filter

The run-1 model transcribes the training audio of the machine-labelled corpus (UrduSpeech,
107 h). Each clip is then treated by the character error rate between that transcript and its
label, with the thresholds of 2610.28673:

| Disagreement (CER, spaces ignored) | Treatment |
|---|---|
| up to 25 % | kept |
| 25–35 % | kept with probability 0.5 |
| 35–45 % | kept with probability 0.25 |
| above 45 % | dropped |

Labels are filtered, never replaced: replacing labels with a model's output was worse than plain
fine-tuning (2606.11429). In all corpora a clip is dropped when its label is empty after cleaning or
is a runaway repetition (a phrase of two or more words four times in a row, or one word six times
in a row; ordinary spoken repetition such as جی جی جی stays).

One risk to check before use: the run-1 model was itself trained on these labels, so it may agree
with wrong ones, and where it writes an English word in Urdu script the clip looks like a
disagreement. `scripts/filter_labels.py` prints how many hours each threshold removes; if more
than a fifth of the code-switched audio would go, the thresholds are loosened.

### 3.3 More read speech

The Common Voice clips that volunteers have not yet validated (about 43 h after removing benchmark
speakers and sentences) are added where the run-1 transcript is within 10 % CER of the sentence
the speaker was asked to read.

### 3.4 End-of-text weight

The loss on the end-of-text token is multiplied by 1.5 (`--eos-weight 1.5`), following 2610.28673,
which did not test it in isolation. It is watched on the dev set through the deleted-word rate and
the count of empty outputs; if either rises against run 1, the weight returns to 1.

### 3.5 Choosing the final weights

1. Dev evaluation every 1,000 steps reports inserted-word rate and clamped WER next to CER. A
   checkpoint whose inserted-word rate is more than 1.5 times the best seen is not eligible.
2. The last three eligible checkpoints are averaged (`scripts/average_checkpoints.py`).
3. The average is blended with the stock weights at 100/0, 90/10, 80/20 and 70/30, and each blend is
   scored on the benchmark and the probes. A blend is taken only if it does not raise the mean core
   WER by more than 0.3 pp and improves the English or speech-free probe (2606.14391, 2609.20104).

### 3.6 Windows that end in the middle of a sentence (added after run 1 was measured)

This change comes from a measurement, not from the papers. In Handy's engine, on recordings of about
100 seconds built from the benchmark's own test clips, the run-1 model repeats passages:

| file, engine setting | FLEURS long WER | inserted / 100 | CSaLT long WER | inserted / 100 |
|---|---|---|---|---|
| stock turbo, timestamps on (engine default) | 22.6 | 3.1 | 19.5 | 1.6 |
| run 1, timestamps on (engine default) | 28.0 | 16.1 | 25.2 | 14.9 |
| run 1, timestamps off | 21.8 | 9.5 | 16.1 | 5.4 |
| stock turbo, timestamps off | 28.7 | 2.5 | 39.2 | 0.7 |

On the same clips one at a time, run 1 scores 14.7 and 12.2. The engine walks through a long recording
in 30 s windows and starts the next window at the last timestamp the model wrote. Every run-1 training
window ended with a complete utterance, so the model never saw a window whose last sentence is cut off
by the window edge, which is the normal case in a long recording.

`--p-cut-tail 0.25`: a quarter of the training windows are filled to 30 s with further utterances of
the same corpus until one crosses the edge. That one is heard only in part and its label is its start
timestamp alone, the form Whisper itself was trained on; the engine then resumes exactly there. These
windows always carry timestamp targets. The share 0.25 is a working choice. The long-recording test above is
the measure of success: run 2 should be at or below its own short-clip scores plus a few points, and
well below stock.

## 4. Changes that depend on run 1

| Question the run-1 checkpoint answers | Measurement | If yes, run 2 does this |
|---|---|---|
| Did the read sets gain less than the conversational ones? | Benchmark: gain over stock on `fleurs`, `cv23`, `kathbath` against `indicvoices` | Sample corpora in proportion to hours^0.7 (IndicVoices from 70 % to 56 % of the audio seen, FLEURS from 1 % to 3 %) |
| Did English get worse? | FLEURS English test: WER more than 1.5 times stock | 5 % of windows are English read speech with the English language token (2602.12746, 2611.41510) |
| Are the lowest encoder layers functionally unchanged? | Swap stock weights back into encoder layers 0..k and decode the dev set; unchanged means within 0.3 pp for some k ≥ 8 | Freeze layers 0..k. It saves time only; default is no freezing |
| Is the 5-bit file worse than the 8-bit one? | Both files in Handy's engine on `fleurs`, `csalt`, `urduspeech_cs`; worse means more than 0.5 pp | Ship 8-bit, or 5-bit encoder with 8-bit decoder if the converter allows it |

The link between retained English and code-switched accuracy is our inference; no paper tests it.

### 4.1 What run 1 showed, and the settings run 2 was started with (2 December 2026)

| Question | Measurement on run 1 | Decision |
|---|---|---|
| Read sets gained less? | WER fell against stock turbo by 35 % on `fleurs`, 48 % on `cv23`, 46 % on `kathbath`, 65 % on `indicvoices` (relative) | Yes: `--corpus-exponent 0.7` |
| English worse? | 6.09 % against 4.93 % for stock, 1.24 times | No English windows |
| Lowest encoder layers unchanged? | Stock weights in layers 0..18 give 13.40 % against 13.35 % on dev; from layer 19 it rises, to 23.7 % with all 32 | Layers 0..18 could be frozen. Not frozen, so that run 2 differs from run 1 only in data and loss |
| 5-bit file worse? | 14.7 / 10.0 / 12.2 against 14.7 / 9.9 / 12.2 for 8-bit (`fleurs`, `indicvoices`, `csalt`) | No: the 5-bit file can ship |
| Speech-free probe (section 3.1) | Run 1 writes text on every speech-free clip and 99.3 % pass the engine's filter (stock: 100 %) | `--nospeech-share 0.05` |
| Label filter (section 3.2) | UrduSpeech 107.3 h to 95.3 h effective; code-switched part 66.0 h to 59.5 h (10 % removed, under the limit of a fifth). Unvalidated Common Voice 42.3 h to 33.3 h. 345 runaway labels dropped | Thresholds unchanged |

Other diagnostics (`scripts/layer_diagnostics.py` on run 1): the tuned encoder with the stock
decoder scores 15.1 % and the stock encoder with the tuned decoder 23.8 %, so most of the gain is in
the encoder, and in its layers 19 to 31.

### 4.2 Result of run 2 (3 December 2026)

| Measure | Run 1 | Run 2 |
|---|---|---|
| Dev WER / CER | 12.92 / 4.80 | 12.26 / 4.66 |
| Benchmark, mean WER of the core sets | 13.2 | 12.9 |
| Long recordings in Handy's engine, timestamps on: FLEURS long / CSaLT long | 28.0 / 25.2 | 14.6 / 12.0 |
| The same clips one at a time: `fleurs` / `csalt` | 14.7 / 12.2 | 14.1 / 11.7 |
| Speech-free probe: text that passes the engine's filter | 99.3 % | 67.3 % |
| English probe, WER (stock 4.93) | 6.09 | 6.41 |

- **Long recordings:** the cut-off windows of section 3.6 remove the repeated passages; long recordings
  now score as their clips do. With timestamps off the engine cannot resume at the right place and
  run 2 scores 21.3 / 21.3, so Handy's default (timestamps on) must be kept.
- **Final weights (section 3.5):** the last checkpoint (dev WER 12.29 with `scripts/evaluate.py`; the 12.26 in
  the table is the trainer's own evaluation of the same weights). The average of the last three
  scored 12.51. Blends of the average with stock weights scored 12.54, 12.59 and 13.17 at 90/10,
  80/20 and 70/30; English improved (5.81, 5.49, 5.27) but the speech-free probe got worse (77, 86,
  95 % passing), so no blend was taken.
- **Not solved:** two thirds of speech-free clips still produce text that the engine keeps.

## 5. Considered and rejected

| Idea | Why not |
|---|---|
| Low-rank adapters in place of full fine-tuning | 4–6 pp worse at 411 h; behind on every Whisper comparison with a tuned baseline |
| Freezing the encoder, the decoder, or the top or bottom encoder layers by rule | Worse in every Whisper test; the one confounded exception is noted above |
| Different learning rates by depth | No direct test; indirect evidence contradicts itself |
| Choosing layers from a probe | Probe-chosen layers cost 2.3–9.6 pp against the best choice (2611.32455) |
| Steering vectors or sparse autoencoders against hallucination | Need a module at inference; the mergeable form fails; damage outside English |
| Speaker-adversarial heads | No effect on accent or group gaps |
| Random layer dropping during training | Lowers full-depth accuracy |
| Removing encoder layers, narrower layers, shared layers | 1.9 pp for 8 % speed; width pruning breaks Whisper at 10 % |
| Clean/noisy consistency loss | No gain where tested at scale |
| Attention-based hallucination detector | Engine change; no better than existing confidence thresholds on noisy speech |
| A language model as decoder | Cannot ship; dedicated recognisers still win on new languages (2601.05707, 2609.18516) |

## 6. Worth a later single-factor experiment

Each needs its own run to be judged, so none is mixed into run 2.

1. **Throw-away CTC head** on encoder layer 22, character targets, weight 0.1, head at a higher
   learning rate (2606.24147, 2609.20104).
2. **Short reward stage after training:** sample four transcripts per clip, reward 1 − WER, stay
   close to the trained weights (2607.08409: inserted words 3.0 → 2.0 per 100, deleted 2.1 → 2.5).
3. **Encoder pre-adaptation on unlabelled Urdu audio** (2606.11429: 0.5–0.8 pp on English domain
   shift).
4. **26-layer encoder** for speed: re-rank layers on Urdu, remove six, align, then the normal
   fine-tune as recovery (2609.27980, 2609.11412). Loading it in Handy's engine is unverified.
5. **Synthetic code-switched speech**, convolved with real room responses and added to, never
   substituted for, real speech (2606.29031, 2607.08409).

## 7. New measurements

These are computed for every system and do not alter the frozen `urdu-v1` test sets.

| Measurement | Definition | Source |
|---|---|---|
| Clamped WER | Each clip's errors capped at its reference length; WER minus this is runaway output | 2604.06871 |
| Inserted-word rate | Inserted words per 100 reference words | 2606.23060, 2607.08409 |
| Short-clip WER | Clips under 3.5 s | 2610.24572 |
| Speech-free pass rate (probe) | Share of ESC-50, silence and low-noise clips that produce any text | 2606.07473, 2602.05027 |
| English retention (probe) | WER on FLEURS English test | 2611.41510, 2602.01008 |
| 5-bit against 8-bit | Same benchmark sets, both files, Handy's engine | 2601.02455, 2609.30846 |

## 8. Limits of this design

- **No paper tests our case directly.** None compares these choices on Whisper turbo at 500 hours
  or more, and none uses Urdu. The nearest are 411 h on another encoder-decoder and 113 h of
  Pashto on turbo.
- **Effects in the papers are small.** Most supported gains are 0.3–2 pp, the same size as
  differences between seeds, and one 12-hour run cannot separate them. That is why run 2 bundles
  only low-risk changes and the rest are kept for single-factor runs.
- **Three settings are our own choices**, not taken from a paper: the speech-free share (5 % in the
  run), the 0.7 sampling exponent and the 10 % threshold for Common Voice.
- **The papers were read by seven language-model readers working in parallel** from the full
  text, each reporting to one editor; numbers read off figures are approximate, and two papers'
  details differ between their text and tables.

## 9. Rights-clear variant (5 to 6 December)

Run 2's recipe (Whisper large-v3-turbo, full fine-tune, two epochs) on run 2's filtered training
list minus its UrduSpeech lines: 661 of 762 hours, 10,634 steps instead of 11,829. Training took
12 hours (5 December, 17:19, to 6 December, 05:37), export and tests 40 minutes more. The weights
are the trainer's best checkpoint (step 10,000); the last checkpoint and the average of the last
three score within 0.2 points of it on the validation set (12.65, 12.81, 12.86).

Test on the rights-clear sets (WER %; long recordings and speed from the 8-bit file in Handy's
engine):

| Model | Mean of the four core sets | FLEURS | Common Voice 23 | Kathbath | IndicVoices | SVQ | FLEURS long | Speed, clips | Speed, long |
|---|---|---|---|---|---|---|---|---|---|
| `ours-turbo-clean` | 12.6 | 14.1 | 14.6 | 11.4 | 10.4 | 23.0 | 13.9 | 3.8 | 8.4 |
| `ours-turbo-v2` (all data) | 12.4 | 14.1 | 13.8 | 11.3 | 10.3 | 23.2 | 14.6 | 3.4 | 7.5 |

Paired test over utterances (`benchmark.py compare`): Common Voice 23 is 0.78 points worse without
UrduSpeech (95 % interval 0.55 to 1.01); the other four sets show no significant difference. The
long recordings are level (intervals 12.8 to 14.9 and 13.3 to 16.0). File:
`export/urdu-turbo-clean-Q8_0.gguf` (886 MB), also `-Q5_K_M` and the two legacy GGML files.

What it lost is English. On the English probe (FLEURS en_us, English language token) the model
has 21.9 % WER against 6.4 % for run 2 and 4.9 % for the stock model. Run 2's list held 4.6 hours
of UrduSpeech segments labelled as English; the rights-clear list has no English at all. A
dictation user who switches to an English sentence would get worse text from it. The speech-free
probe is unchanged (90.5 % flagged silent against 87.3 %).

**English restored.** The model was trained for 1,500 more steps (learning rate 5e-6) on the same
list plus the train split of FLEURS English (7.4 h, CC BY 4.0, about 7 % of the audio;
`scripts/add_english.py`). English came back, but Urdu lost 0.4 points, significantly on four of
five sets. Averaging the weights before and after that step, half and half, kept both:

| Model | Mean WER, four rights-clear sets | English, FLEURS | English, LibriSpeech (500 clips) |
|---|---|---|---|
| Without UrduSpeech (step 10,000) | 12.6 | 21.9 | 27.5 |
| After the English step | 13.0 | 5.4 | 3.2 |
| Average of the two (released as `rights-clear/`) | 12.6 | 6.3 | 5.4 |
| Run 2, all data | 12.4 | 6.4 | 3.6 |

LibriSpeech test-clean (`scripts/english_check.py`) is an English check outside every training
corpus; the FLEURS English probe is the same kind of recording as the English training data. On
the paired test the average shows no significant Urdu difference from the model before the English
step on any set.

**Pakistani speech** (run later, local testing only; WER %):

| Model | CSaLT | UrduSpeech | UrduSpeech code-switched | CSaLT long |
|---|---|---|---|---|
| Rights-clear variant (the average) | 12.9 | 16.4 | 40.0 | 13.0 |
| Run 2, all data | 11.7 | 13.9 | 15.1 | 12.0 |

The rights-clear variant writes English words in Urdu script, as its corpora do, so it scores 40 %
on the code-switched set, which expects them in Latin letters. This is why the released model is
run 2, with the variant in `rights-clear/`.

Two faults in `scripts/train.py` came out under the 8 GB memory limit and are fixed:

* A checkpoint save copied every weight to the host at once (3.2 GB). It now writes one tensor at
  a time; the file is byte-identical.
* Memory grew from 5.0 to 6.6 GB in 75 minutes and would have reached the limit. Each dataloader
  worker was copying the row list (reading a Python object writes its reference count; 760 MB per
  worker over a run), and the workers inherited 3 GB of heap the trainer had freed after moving
  the weights to the GPU. The rows are now held in numpy blocks (`RowStore`, `GroupStore` in
  `urdu_asr/packing.py`) and freed heap is given back before the workers start. The run then held
  2.9 to 4.1 GB. The two restarts this took repeated steps 1,000 to 1,133; loss and learning rate
  at the same steps match the uninterrupted attempt.

The unvalidated Common Voice clips in the list were selected by run 1's label filter, and run 1
had been trained with UrduSpeech. The audio and labels are rights-clear; only the choice of clips
was made by that model.

## Appendix: verdict on each of the 72 papers

"Supports" means the paper is evidence for keeping that part of the recipe.

### Which layers to fine-tune or adapt (19)

| arXiv | Setting | Finding that matters to us | Use |
|---|---|---|---|
| 2602.01008 | Whisper large-v2, ≤ 10 h per language | Adapter ranks shaped by decoder depth gain 0.5; English WER 11 → 105 after tuning on one language | English retention probe |
| 2606.11429 | Whisper small/medium, 133–137 h | Self-supervised encoder stage before fine-tuning: 9.3 → 8.5 | Later experiment 3 |
| 2611.32455 | Whisper-small encoder, 3 seeds | All blocks best; probe-chosen layers cost 2.3–9.6 pp | Supports training all; score two decodings |
| 2610.24572 | Whisper tiny to medium, 22 min | Decoder-only adaptation useless; both sides best | Supports training all |
| 2611.41510 | Whisper small to large-v2, Cantonese | Full fine-tuning best; costs 2.1–2.6 pp on an untrained language; frozen decoder worse | Supports training all, 1e-5; checkpoint rule |
| 2604.06507 | Whisper base/small/turbo, Pashto | Full 21.2, partly frozen 36.0, adapters 54.6; turbo unstable between checkpoints | Supports training all; averaging |
| 2608.00186 | Whisper-small, ~300 clips | All encoder blocks best | Supports training all |
| 2602.12746 | HuBERT-large | 100 h of old-language audio prevented forgetting | Conditional English audio |
| 2603.02464 | Encoder-decoder, 411 h | Adapters 4–6 pp worse than full fine-tuning | Supports training all |
| 2606.06211 | Whisper-large-v3 encoder + language model | Frozen decoder leaves repetitions | Supports training all |
| 2609.05281 | WavLM, XLS-R classification | Full fine-tuning is the upper bound | Not applicable |
| 2609.17981 | 32-layer encoder + language model, 22–137 h | Adapter warm-up gain shrinks to 0.3 pp at 133 h | Rejected; layer-drift diagnostic |
| 2609.29800 | Whisper medium, ~10 h per language | Full fine-tuning beats rank-128 adapters on all 5 | Supports training all |
| 2602.09043 | Self-supervised encoders | "All layers worse" at learning rate 3e-3 | Not applicable |
| 2606.00460 | Whisper-style 32-layer encoder, frozen | Upper 16 layers carry the adaptation; code-switch error 73 → 40 with 2,000 clips | Keep upper encoder trainable |
| 2601.09050 | XLS-R, 1.7 h | Fully fine-tuned model has the best WER | Not applicable |
| 2608.18825 | Whisper small, 8.5 h | Change concentrates in upper encoder | Diagnostic |
| 2610.28673 | Frozen encoder + reader, Arabic | End-of-text weight 1.5; agreement thresholds | Changes 3.2 and 3.4 |
| 2606.19203 | Parakeet 110 M | Clean/noisy multi-layer distillation: 0.2 pp | Rejected |

### What each layer encodes (20)

| arXiv | Setting | Finding that matters to us | Use |
|---|---|---|---|
| 2602.10350 | wav2vec 2.0, 48 clips | A middle layer beats the last by 1.3 | Not applicable |
| 2602.05027 | Whisper-small | False speech on non-speech 0.37 → 0.11, but with an inference module | Speech-free probe |
| 2604.02043 | Self-supervised, Dutch 831 h | Layer roles are set early | Not applicable |
| 2604.18249 | 8 encoders incl. Whisper-medium | Speaker heads do not change group gaps | Rejected |
| 2606.10654 | Self-supervised encoders | Same | Rejected |
| 2606.23948 | wav2vec 2.0 vs Whisper-small | Whisper keeps phonetic detail to its last layer | Keep all layers |
| 2607.06392 | Self-supervised encoders | Label-free per-layer measures | Optional diagnostic |
| 2608.01865 | Whisper-small, 133 h | All encoder layers best; top three worst | Supports training all |
| 2608.30853 | Whisper small/large | Accent separates in the upper half | Not applicable |
| 2609.10434 | HuBERT, wav2vec 2.0 | Words encoded in upper layers | Not applicable |
| 2611.02602 | Zipformer, Whisper-small | Prosody discarded at the top | Not applicable |
| 2611.11249 | Self-supervised pre-training | Phoneme identity built mid-to-upper | Not applicable |
| 2610.16196 | HuBERT | Speaker memorisation mid-encoder | Not applicable |
| 2603.05813 | Whisper-style encoder + language model | Layers 15–19 steerable; last layer fragile | Not applicable |
| 2604.08591 | Whisper turbo | Under stress the decoder degrades | Keep decoder trainable |
| 2606.07473 | Whisper small, large-v3 | 86.9 % of non-speech passes; training-free fixes break other languages | Change 3.1; probe |
| 2606.23060 | Whisper large-v3 | Own confidence signals weak; inserted-word rate strong | Measurements |
| 2606.14391 | whisper-small.en | Anchoring to stock blocks new behaviour; weight averaging helps retention | Supports training all; change 3.5 |
| 2609.36951 | Speech codec | Shallow layers phonetic, deep layers syllabic | Not applicable |
| 2611.34256 | Language-model decoder | Fillers suppressed in the upper decoder | Not applicable |

### Which layers can be removed, shared or compressed (13)

| arXiv | Setting | Finding that matters to us | Use |
|---|---|---|---|
| 2609.27980 | Whisper turbo | Six encoder layers removable at 1.9 pp; cost per layer listed | Diagnostic; later experiment 4 |
| 2603.27981 | Whisper encoder + language model | Top-down pruning with a retrained interface | Not applicable |
| 2601.16117 | Conformer, WavLM | Layer dropping costs full-depth accuracy | Rejected |
| 2603.16922 | wav2vec 2.0 | Replaces attention with a new module | Not applicable |
| 2606.09357 | Trained from scratch | Shared middle layers | Not applicable |
| 2610.37833 | FastConformer | 4-bit encoder mild on 0.6 B; 3-bit collapses | 5-bit against 8-bit test |
| 2606.11766 | HuBERT distillation | Growing a student | Not applicable |
| 2609.11412 | 18-layer encoder + language model | Supervised fine-tuning is the real recovery after pruning | Later experiment 4 |
| 2606.11836 | Whisper-large-v3 | 10 % width pruning: 2 % → 70 % WER | Rejected |
| 2611.38714 | Self-supervised encoders | Unstructured sparsity | Not applicable |
| 2601.02455 | Whisper tiny to small | Decoder the sensitive side at low bits | 5-bit against 8-bit test |
| 2609.30846 | Parakeet 0.6 B | 8-bit weights lossless | 8-bit is safe |
| 2610.24424 | Self-supervised front ends | Replaces the waveform front end | Not applicable |

### Architecture (4)

| arXiv | Setting | Finding that matters to us | Use |
|---|---|---|---|
| 2606.24147 | Trained from scratch, no cross-attention | Middle-layer CTC: 5.0/7.8 → 3.4/6.0 | Later experiment 1 |
| 2611.15087 | Same family | Temporary alignment mask | Not applicable |
| 2609.20104 | CTC encoder, 60,000 h | Blend of old and new weights; consistency loss no help | Change 3.5 |
| 2609.37611 | Streaming | Commit only text two passes agree on | Engine-side note |

### Speech models joined to a language model (16)

| arXiv | Setting | Finding that matters to us | Use |
|---|---|---|---|
| 2603.05121 | Language-model layers | Adaptation makes layers harder to remove | Not applicable |
| 2604.06871 | Two speech-language models | Clamped WER | Measurement |
| 2604.00489 | Text model taught speech, 48,000 h | Full fine-tuning far ahead of adapters | Supports training all |
| 2606.10231 | No speech encoder | Every partial freeze worse | Supports training all |
| 2606.22473 | Speech-text model | Latent text in middle layers | Not applicable |
| 2606.29031 | 54 h real + synthetic | Synthetic speech helps only with real room responses, added | Later experiment 5 |
| 2606.29632 | Audio-visual | Bottleneck inside the language model | Not applicable |
| 2603.01502 | Four speech-language models | Similar representations can behave differently | Caution for diagnostics |
| 2601.05707 | Endangered languages | Dedicated recogniser beats the language model | Not applicable |
| 2604.19565 | Attention-based detector | No better than confidence on noisy speech | Rejected |
| 2609.18516 | Frozen encoder and language model | Distillation into one layer | Not applicable |
| 2611.20954 | No speech encoder | Probing protocol | Not applicable |
| 2611.36942 | Frozen Whisper encoder + one linear layer | The encoder already carries the words | Not applicable |
| 2606.01802 | New 32-layer encoder | Agreement filtering; square-root sampling; middle layers hurt speech | Change 3.2; conditional sampling |
| 2610.18192 | Three models, 387 h | 1e-5 safe; loss hides collapse; forgetting is gradual | Supports 1e-5; decode-based checks |
| 2607.08409 | 54 h, adapters | Reward stage cuts inserted words | Later experiment 2 |
