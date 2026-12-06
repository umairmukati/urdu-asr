# Design of the fast Urdu model, from a full reading of 24 papers

The goal is a second model beside the accurate Whisper one: at least as fast as NVIDIA
`parakeet-unified-en-0.6b` in Handy's engine on a CPU, good on short clips and on recordings of
several minutes, and loadable by Handy as a GGUF file. It was found by an unattended search on one 16 GB GPU, run
from 3 to 5 December 2026: 33.5 hours, against a plan of up to 58. The results are in the sections after "The search".

The papers were chosen from 2025 and 2026 work on speech recognition in any language: about 250
candidates from a citation index and web search, ranked by abstract and citation count, 18 kept,
plus 6 older papers they build on. All 24 were read in full; they are listed at the end of
this document.

## The answer in brief

**An encoder taken from a pre-trained checkpoint, new Urdu output units, and layers removed by
trial until the validation score starts to fall.** The papers point to FastConformer; the
search also screened two other architectures that Handy's engine can run, so the family was decided
by measurement on Urdu, not by the papers alone.

| Decision | Choice | Main evidence |
|---|---|---|
| Family | Screened: FastConformer (the Parakeet family) at two sizes, GigaAM Conformer, Granite TurboCTC | All run in Handy's engine with any layer count (checked by dry runs, below). FastConformer is 17 times faster than Whisper turbo on GPU at better English accuracy (2510.06961) |
| Start from | A pre-trained encoder, never random weights | Random encoder at 100 h gives 100 % WER (2606.24169); 240M model without pre-training gets 21 % at 200 h (2506.01192) |
| Which checkpoint | Decided by screening | At 500 to 1,000 h the choice is worth under 1 point for Latin-script languages (2606.24169); nothing is known for a new script |
| Where speed comes from | Fewer and narrower encoder layers | Encoder is 97 % of parameters and 80 % of run time (2611.36848); quantisation gives 7 % (2604.14493); the decoder type gives well under 2 times |
| Output head | FastConformer: trained with a TDT head and a CTC head, TDT shipped. GigaAM and Granite: CTC | TDT is 2 to 3 points better on long audio, CTC 3 to 4 times faster on GPU (2510.06961); CR-CTC closes the gap on short audio (2410.05101) |
| Tokenizer | New subword vocabulary of 1,024 pieces, Urdu and Latin letters (characters for GigaAM, whose frames are 40 ms) | 80 ms frames need subword units for CTC (2305.05084); Thai was added the same way (2601.13044) |
| Long recordings | Training clips joined up to 30 to 40 s, then a short fine-tune with random chunk sizes | 2503.20212, 2502.14673, 2604.19079 |
| Extra training labels | None; labelling more audio with the Whisper model as teacher is left for later | Unfiltered teacher labels gave 30 % WER, filtered ones 15 % (2409.13499) |

## What to expect

No paper trains this family on under 960 hours, on one GPU, or on a new script. The nearest case is
Thai: a 114M FastConformer fine-tuned on 11,000 hours was about 40 % worse, relatively, than Whisper
turbo fine-tuned on the same data (2601.13044). On that ratio a small fast Urdu model would land
near 18 to 19 % mean WER where the first accurate model (run 1) had 13.2 %. The 600M starting point should be
closer and slower. The search measures where the trade-off actually lies.

## Rejected

| Idea | Why not |
|---|---|
| Compressing our Whisper file by low-rank factors | Turbo's encoder is fragile: 10.1 to 12.6 % WER at a 40 % cut, 1.4 times faster at best (2502.20583) |
| Zipformer | Good accuracy per FLOP, but needs many layer types Handy's engine lacks (2310.11230) |
| Mamba layers | No speed gain over attention, new operator needed (2405.12609) |
| Moonshine v2 | Fast, but trained on 300,000 hours with no route for a new language (2602.12241) |
| Language-model decoders (Qwen3-ASR, Omnilingual 7B) | Too slow on CPU; Qwen3-ASR has no Urdu (2601.21337, 2511.09690) |
| Whisper small, Whisper base | Too slow in Handy's engine on this CPU: 12 and 39 times real time on clips against 53 for the target (measured, table below); the 30-second window cannot be cut away |
| Canary-180m-flash, Moonshine base, SenseVoice | Survey of the engine's code: Canary needs prompt and tokenizer changes the converter does not support cleanly, Moonshine caps output at 194 tokens and has a low ceiling, SenseVoice cannot take a new vocabulary |
| Existing Urdu fast models | Only a Common Voice fine-tune at 25.5 % WER exists; Dolphin's Urdu numbers are disputed (2503.20212) |

## The search

Every choice is made on the **validation sets**: 600 clips (`data/fast/dev.jsonl`) and 42 joined
recordings of 1 to 2 minutes from the same dev speakers (`data/longform/dev_long.jsonl`). The
selection figure is the mean of the two WERs. The frozen benchmark `urdu-v1` and its long
recordings are used once, on the final models.

Candidates are trained in three different frameworks, so they are compared only as exported 8-bit
GGUF files run by Handy's engine on the CPU (`scripts/fast/score_gguf.py`): the same file, engine
and normaliser a user gets. Speed is seconds of audio per second with 8 threads, relative to
`parakeet-unified-en-0.6b` timed on the same audio in the same session.

| Stage | What runs | Decision rule | Budget, h |
|---|---|---|---|
| 1. Screen | Every candidate that passed its dry run, each with the same amount of training audio (600 h, four passes over a 150 h subset) | Finalists: the lowest validation WER, and the lowest among candidates at least twice as fast as the target. A candidate under 0.6 times the target speed is not a finalist | 15 |
| 2. Train | Both finalists on all the data (641 h of distinct audio, 757 h after re-weighting the corpora), continuing from their screening models; 65 % of the time to the accurate one | Two reference points: accurate, and fast | 22 |
| 3. Cut | In turn on both finalists: score the validation clips with each encoder layer left out, remove the least useful (an eighth of the layers per round), train 300 h of audio to recover, export, score | A cut is kept while validation WER stays within 0.5 points of the uncut model. After a failed cut a smaller one is tried; two failures in a row end the cutting for that model | 17 |
| 4. Finish | Long-recording fine-tune (joined clips up to 40 s), only where long recordings are more than 2 points worse than clips | Kept if the mean validation WER improves | 4 |
| 5. Test | Frozen benchmark, long recordings, CPU speed, for the uncut and the cut model of each finalist | None: reported as measured | 4 |

One script runs all of it: `scripts/fast/search.py --plan weekend`. Stage ends are fixed hours after the start, and time left
over by one stage goes to the next. Every job goes through `scripts/capped.sh`; a job that is
stopped (memory guard, GPU error) is retried and training continues from its last saved state. The
search saves its own state after every step and writes a report,
`runs/fast/search/weekend/REPORT.md` (on the machine that runs it; not in the repository).

Screening ran first, on its own (`--until-stage screen`), so that a recipe that failed could be
repaired before the remaining stages started.

The thresholds (0.5 points, 2 points, twice the target speed) are working choices.

### Candidates and their dry runs

Each candidate had to pass, before the search: fine-tune on 10 h with Urdu output units, export to
GGUF, same text from Handy's engine as from PyTorch, continue an interrupted run, remove layers and
still load in the engine. Figures are from those short runs on the RTX 5080.

| Candidate | Starts from | Parameters | Output | Training speed | Dry-run result |
|---|---|---|---|---|---|
| `fc110` | `parakeet-tdt_ctc-110m`, English | 114M, 17 layers | subword TDT (and CTC) | 975 h of audio per hour | Engine text identical to PyTorch. Reference run on the 150 h subset: validation WER 41 % after 108 h of training audio, 24 % after 546 h, 21.1 % after 1,090 h |
| `fc600` | `parakeet-tdt-0.6b-v3`, 25 European languages | 619M, 24 layers | subword TDT (and CTC) | 260 | Trains, exports and loads. Slow to start: almost no text yet after 57 h of training audio, where `fc110` was at about 60 % |
| `fc600hi` | `nemotron-3.5-asr-streaming-0.6b`, 40 languages with Hindi, streaming encoder | 619M, 24 layers | subword TDT (and CTC) | 190 | Trains, exports and loads; no text yet after 7 h, so engine and PyTorch text could not be compared. Custom licence (OpenMDW-1.1) |
| `gigaam` | `GigaAM-Multilingual`, revision `ssl`, self-supervised, MIT | 220M, 16 layers | character CTC | 920 | Engine text identical on 8 of 8 clips unquantised, 7 of 8 at 8 bits. Validation WER 39 % after 12 h of training audio. Long recordings 42 % against 39 % on clips |
| `granite` | `granite-speech-5.0-470m-turboctc`, English, Apache-2.0 | 442M, 16 layers | subword CTC | 930 | Engine text identical on 8 of 8 clips unquantised, 7 of 8 at 8 bits. Validation WER 65 % after 12 h. Long recordings 68 % against 65 % |

Batches in screening: `fc110` 300 s of audio, `gigaam` and `granite` 120 s, the 600M FastConformers
30 s with five accumulated per step. Learning rates are each family's published fine-tuning value
and were not tuned, except for the 600M models (next section).

### Screening results (3 to 4 December)

600 h of training audio each from the 150 h subset (580 h for the two 600M models), scored as 8-bit
files in Handy's engine on the validation sets. Speed is relative to the target timed next to each
candidate (55 to 56 times real time on clips, 46 to 47 on long recordings).

| Candidate | WER, clips | WER, long recordings | Mean | Speed, clips | Speed, long | File |
|---|---|---|---|---|---|---|
| `gigaam` | 16.44 | 19.68 | 18.06 | 67 (1.2 times the target) | 53 (1.1) | 272 MB |
| `granite` | 18.41 | 20.60 | 19.51 | 70 (1.3) | 80 (1.7) | 472 MB |
| `fc600hi` | 22.98 | 24.99 | 23.98 | 55 (1.0) | 61 (1.3) | 730 MB |
| `fc110` | 25.31 | 28.58 | 26.95 | 176 (3.2) | 180 (3.9) | 135 MB |
| `fc600` | 28.77 | 36.51 | 32.64 | 56 (1.0) | 57 (1.2) | 730 MB |

By the stage-1 rule the finalists are `gigaam` (lowest WER, and at the target speed) and `fc110`
(the only candidate at least twice as fast as the target). The Hindi-capable 600M checkpoint beat
the European one by 9 points, but both 600M models ended behind the 220M GigaAM at three times
its file size.

The first 600M attempts failed and the recipe was changed before the runs above:

- **Learning rate 2e-4 to 1e-4.** At 2e-4 one run ended with every weight NaN shortly after the
  rate reached its peak. Mixed precision in bfloat16 has no gradient scaler, so
  `scripts/fast/train_nemo.py` now drops a step whose gradient is not finite, skips a batch whose loss
  is not finite, and refuses to save a model with non-finite values. In the two runs at 1e-4 no
  step had to be dropped; gradient norms of 100,000 and more before clipping occurred at both
  rates, so the lower rate is a precaution, not a proven cause.
- **GPU memory.** Two runs stopped on GPU errors (`cuFFT` internal error, a watchdog timeout)
  because training filled the 16 GB card that the desktop shares. For the 600M models, weights,
  gradients and optimizer state hold 9.3 GB, an ordinary batch adds 2.3 GB, and one clip of 25 to
  30 s adds up to 3.9 GB whatever the batch size. They now train on clips of at most 20 s (94 % of
  the audio) under a 13 GB limit; every trainer can take such a limit (`--gpu-mem-gb`; 12.5 GB was
  used for the others), and in later stages `fc110` uses 250 s batches and `granite` 100 s to stay under it.
- **No long-recording fine-tune for the 600M models:** joined clips of 40 s do not fit.

Feed-forward width and attention-head cuts (2611.36848) are left for later: the three frameworks
would each need their own implementation, and layer removal is the larger lever.

### Full training, layer cutting and test (4 to 5 December)

Both finalists were trained on all the data (757 h after re-weighting) for ten passes (7,570 h of audio). Validation sets, 8-bit
files in Handy's engine:

| Model | WER, clips | WER, long recordings | Mean | Speed, clips | Speed, long | File |
|---|---|---|---|---|---|---|
| `gigaam`, 16 layers | 12.92 | 17.33 | 15.12 | 67 (1.2 times the target) | 53 (1.1) | 272 MB |
| `fc110`, 17 layers | 15.37 | 19.33 | 17.35 | 179 (3.2) | 180 (3.9) | 135 MB |
| `fc110` after the long-recording fine-tune | 15.60 | 18.96 | 17.28 | 177 (3.2) | 176 (3.8) | 135 MB |

**No layer could be removed.** A cut was kept only within 0.5 points of the uncut mean, after a
recovery training of about 290 h of audio:

| Model | Layers removed | Mean after recovery | Limit | Speed gained on clips |
|---|---|---|---|---|
| `gigaam` | 2 of 16 (layers 2, 6) | 15.71 | 15.62 | 67 to 74 |
| `gigaam` | 1 of 16 (layer 2) | 15.70 | 15.62 | 67 to 70 |
| `fc110` | 2 of 17 (layers 4, 10) | 18.36 | 17.85 | 179 to 194 |
| `fc110` | 1 of 17 (layer 4) | 18.06 | 17.85 | 179 to 186 |

GigaAM missed the limit by 0.1 points both times, for 5 to 10 % more speed; a longer recovery
training might have brought it inside, which was not tried.

The long-recording fine-tune (clips joined up to 40 s, 290 h of audio) was kept for `fc110`: 0.4
points better on long recordings, 0.2 worse on clips. GigaAM's trainer cannot join clips, so its
gap of 4.4 points between clips and long recordings stays.

**Test, once, on the frozen benchmark** (`benchmark/urdu-v1-results.md`; WER %, speed in seconds
of audio per second on the CPU):

| Model | Mean of core sets | Mean of rights-clear core sets | FLEURS long | CSaLT long | Speed, clips | Speed, long | File |
|---|---|---|---|---|---|---|---|
| Accurate model (Whisper turbo, run 2) | 12.9 | 12.4 | 14.6 | 12.0 | 3.4 | 7.5 | 886 MB |
| `urdu-fast-gigaam` | 16.1 | 14.0 | 16.6 | 15.4 | 68 | 54 | 272 MB |
| `urdu-fast-fc110-long` | 18.2 | 16.0 | 19.3 | 17.9 | 183 | 177 | 135 MB |
| Best public model (`urdu-asr/whisper-large-v3-ur`) | 21.1 | 16.9 | – | – | – | – | – |
| `parakeet-unified-en-0.6b` (the speed target) | – | – | – | – | 53 | 42 | – |

Both fast models are ahead of every public Urdu model on the benchmark and faster than the target;
GigaAM is 3.2 points behind our accurate model at 20 times its speed on clips. Their weak set is
code-switched Pakistani speech (`urduspeech_cs`: 24.5 and 24.6 against 15.1 for the accurate
model).

Faults found in `scripts/fast/train_nemo.py` during the `fc110` run, all fixed:

- A batch that does not fit under the GPU limit is skipped. NeMo switches its loss to one value per
  clip for the length of a call, and the failed call left it that way; the setting is put back.
- A batch with a non-finite loss is skipped, but its forward pass had already written non-finite
  values into the batch-normalisation statistics; they are put back as well.
- After a restart, NeMo sized the learning-rate schedule from the steps left in that attempt, so
  the rate fell too early. In the `fc110` run it reached its floor at step 122,500 of 166,272;
  the last 26,000 steps ran on the corrected schedule and brought nothing further (best save:
  step 131,265). The run had seven restarts (GPU watchdog errors, the faults above, one pause).

## The speed target, measured

Handy's engine on an AMD Ryzen 9 9950X3D, 8 threads, 8-bit files, 3 December 2026 (a GPU job was
running at the same time, so the figures are approximate). Seconds of audio per second:

| Model | 100 short clips | 10 recordings of about 100 s |
|---|---|---|
| `parakeet-unified-en-0.6b` (the target) | 53 | 42 |
| `parakeet-tdt-0.6b-v3` | 53 | 49 |
| `parakeet-tdt_ctc-110m` | 173 | 154 |
| Accurate model (run 2), 8-bit | 3.4 | 7.5 |
| Accurate model (run 2), 5-bit | 5.1 | 11.2 |
| Whisper base, stock | 39 | 55 |
| Whisper small, stock | 12 | 20 |

Reproduce with `scripts/speed_test.py`. The Parakeet rows were timed on 100 English clips, the others on
100 Urdu benchmark clips; all rows are in the summary table of `benchmark/urdu-v1-results.md`.

## Rights-clear models (5 December)

For a release on data with no open rights question, the two finalists were trained a second
time without UrduSpeech. Its audio is television and YouTube recordings, and its CC-BY-4.0 label
comes from the dataset's authors, who state no permission from the broadcasters. The other corpora
were recorded for the purpose and released by their makers: Common Voice and Kathbath under CC0,
IndicVoices and FLEURS under CC-BY-4.0 (credit in the model card; Kathbath's card says CC0 in its
text and CC BY 4.0 in its licence tag).

`scripts/fast/search.py --plan clean --after-plan weekend` does this, starting once the weekend
search has finished:

- Training data: `data/fast/train.jsonl` without UrduSpeech: 544 h of distinct audio, 635 h after re-weighting (against 641 and 757 h); screening subset 126 h.
- Nothing learned from UrduSpeech is carried over. Both models start again from the public
  checkpoints, and the subword vocabulary and GigaAM's character set are made from the reduced text.
- Same amounts and rules as the weekend: 600 h of screening audio, up to ten passes over the data,
  layers cut by the same rule down to the layer count the weekend model ended with, the same rule
  for the long-recording fine-tune.
- Test: the four core benchmark sets with a clear licence (FLEURS, Common Voice 23, Kathbath,
  IndicVoices), SVQ, and the FLEURS long recordings; CSaLT and the two UrduSpeech sets were run
  afterwards (below). `benchmark/urdu-v1-results.md` has a mean over those four sets for every system, so
  the models trained on all data can be compared on the same audio.

### Result

The run took 16 hours (5 December, 01:16 to 17:02). Layer cutting was skipped, because the weekend
models kept all their layers. Validation sets, 8-bit files in Handy's engine:

| Model | Training data | WER, clips | WER, long recordings | Speed, clips | Speed, long |
|---|---|---|---|---|---|
| `gigaam` | 544 h, no UrduSpeech | 12.84 | 17.04 | 69 | 53 |
| `gigaam` | 641 h | 12.92 | 17.33 | 67 | 53 |
| `fc110` + long-recording fine-tune | 544 h, no UrduSpeech | 14.84 | 18.53 | 180 | 179 |
| `fc110` + long-recording fine-tune | 641 h | 15.60 | 18.96 | 177 | 176 |

Test on the rights-clear sets (`benchmark/urdu-v1-results.md`; WER %):

| Model | Mean of the four core sets | FLEURS | Common Voice 23 | Kathbath | IndicVoices | SVQ | FLEURS long |
|---|---|---|---|---|---|---|---|
| `urdu-fast-clean-gigaam` | 14.1 | 15.9 | 17.1 | 12.4 | 11.1 | 25.6 | 16.3 |
| `urdu-fast-gigaam` (all data) | 14.0 | 16.0 | 16.7 | 12.1 | 11.2 | 26.0 | 16.6 |
| `urdu-fast-clean-fc110-long` | 16.1 | 19.3 | 18.8 | 13.3 | 12.9 | 27.9 | 19.5 |
| `urdu-fast-fc110-long` (all data) | 16.0 | 19.2 | 18.2 | 13.6 | 12.9 | 27.9 | 19.3 |
| Accurate model (run 2, all data) | 12.4 | 14.1 | 13.8 | 11.3 | 10.3 | 23.2 | 14.6 |
| Best public model | 16.9 | – | – | – | – | – | – |

On these sets, leaving out UrduSpeech costs nothing: each pair is within 0.1 points on the mean,
inside the confidence intervals of the single sets. Files: `export/fast/urdu-fast-clean-gigaam-Q8_0.gguf`
(272 MB) and `export/fast/urdu-fast-clean-fc110-long-Q8_0.gguf` (135 MB).

The rights-clear `fc110` trained in one piece, while the all-data run had seven restarts and the
learning-rate fault described above. On the validation sets it is 0.4 to 0.8 points better than
the all-data model, on the test sets it is level. So the all-data `fc110` may have lost a little
to its restarts, but the test does not confirm it.

Run afterwards on the Pakistani sets (local testing only; WER %):

| Model | CSaLT | UrduSpeech | UrduSpeech code-switched | CSaLT long |
|---|---|---|---|---|
| `urdu-fast-clean-gigaam` | 15.8 | 23.1 | 45.1 | 16.9 |
| `urdu-fast-gigaam` (all data) | 13.9 | 18.2 | 24.5 | 15.4 |
| `urdu-fast-clean-fc110-long` | 17.9 | 25.2 | 46.0 | 18.4 |
| `urdu-fast-fc110-long` (all data) | 17.2 | 21.7 | 24.6 | 17.9 |

Without UrduSpeech the models lose 0.7 to 1.9 points on Pakistani conversational speech (CSaLT)
and 3.5 to 4.9 on broadcast speech, which is in-domain for the all-data models. On the
code-switched set the error rate nearly doubles: that set writes English words in Latin letters,
and no rights-clear corpus does. This is why the released models are the ones trained on all data,
with these as `rights-clear/` variants. The validation sets never contained UrduSpeech.

Starting weights: GigaAM is MIT. `parakeet-tdt_ctc-110m` is CC-BY-4.0, so a model built on it has
to credit NVIDIA whatever licence our own changes carry.

## Limits

- The accuracy estimate above rests on one Thai paper and a different data size.
- Layer cutting by leave-one-out assumes layers can be judged one at a time; pairs of layers that
  matter only together are missed.
- Screening gives every candidate the same 600 h of training audio. A candidate that starts slowly
  and would win with more training (the 600M FastConformers are the likely case) can lose there.
  The 600M models also had 3 % less audio, no clips over 20 s and a learning rate changed once;
  `fc600hi` gained 0.4 points over its last 116 h as its learning rate ran out, and stopped
  6 points behind.
- The comparison is between whole recipes (architecture, starting weights, output units, published
  learning rate), not between architectures alone.
- The cut models get 300 h of extra training per round that the uncut reference does not, so the
  0.5-point rule slightly favours cutting.
- At 8 bits the two CTC candidates differed from PyTorch by one word piece on 1 clip of 8; the
  unquantised files were identical.
- The speed target is measured on the validation audio in the same session, on a desktop in use;
  differences under about 10 % are not meaningful.

## The papers

| arXiv | Paper | Used for |
|---|---|---|
| 2305.05084 | Fast Conformer (foundation) | Sizes, 8x subsampling, long-audio attention |
| 2304.06795 | TDT decoder (foundation) | Head choice |
| 2310.11230 | Zipformer (foundation) | Rejected: engine |
| 2509.14128 | Canary-1B-v2 and Parakeet-TDT-0.6B-v3 | Recipe, non-speech data, long-audio chunking |
| 2604.19079 | Unified transducer (Parakeet Unified) | The speed target; chunk-consistent training |
| 2611.36848 | Accelerating Parakeet TDT 0.6B | Where time goes; head and feed-forward pruning |
| 2503.05931 | Canary Flash | Batching by duration; label filter by tokens per second |
| 2609.20104 | IBM Granite 5.0 TurboCTC | Later candidates |
| 2510.06961 | Open ASR Leaderboard | Speed against accuracy by family |
| 2602.12241 | Moonshine v2 | Rejected: no new-language route |
| 2604.14493 | On-device streaming ASR on CPU | Quantisation gives size, not speed |
| 2410.05101 | CR-CTC | Loss for the CTC head |
| 2601.13044 | Typhoon: Thai FastConformer | New script on a 114M model; accuracy expectation |
| 2606.24169 | Cross-lingual encoder transfer | Pre-trained encoder needed; checkpoint choice matters little by 500 h |
| 2409.13499 | Whisper as teacher for a transducer | Label filtering for the later teacher stage |
| 2511.09690 | Omnilingual ASR | Possible second teacher |
| 2503.20212 | Dolphin | Joining clips up to 30 s |
| 2506.01192 | GigaAM | Cost of no pre-training; chunked attention is cheap |
| 2601.21337 | Qwen3-ASR | Rejected: no Urdu, slow on CPU |
| 2502.10373 | OWLS scaling laws | Small models spell worse; more data helps only with diversity |
| 2502.14673 | ChunkFormer | Long-recording fine-tune |
| 2502.20583 | LiteASR | Rejected: Whisper turbo compresses badly |
| 2405.12609 | Mamba in Speech | Rejected |
| 2506.14434 | Unified Zipformer | Random chunk sizes in training |
