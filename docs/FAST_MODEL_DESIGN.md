# The fast models: GigaAM and FastConformer

`urdu-gigaam` and `urdu-fastconformer` are the result of an unattended search for an Urdu model at
least as fast as NVIDIA's `parakeet-unified-en-0.6b` in Handy's engine on a CPU, good on short clips
and on long recordings, and loadable by Handy as a GGUF file. The search ran on one 16 GB GPU from
3 to 5 December 2026 and took 33.5 hours. The commands are in [REPRODUCE.md](REPRODUCE.md).

## Approach

The design comes from 24 papers (listed at the end), read in full:

- **Start from a pre-trained encoder.** A randomly initialised encoder reached 100 % WER at 100 h
  (2606.24169); a 240M model without pre-training reached 21 % at 200 h (2506.01192).
- **New Urdu output units.** A vocabulary of 1,024 subword pieces for the FastConformer, whose
  frames are 80 ms long (2305.05084); characters for GigaAM, whose frames are 40 ms.
- **Speed comes from the encoder,** which is 97 % of the parameters and 80 % of the run time
  (2611.36848); quantisation adds only 7 % (2604.14493). So the plan was to remove encoder layers by
  trial while validation WER holds.
- **Long recordings:** a short fine-tune on clips joined up to 40 s (2503.20212, 2502.14673).

Left out: compressing the Whisper model (its encoder degrades quickly, 2502.20583); Zipformer and
Mamba (operators Handy's engine lacks); Moonshine, Canary and SenseVoice (no clean route to a new
vocabulary in the engine); Whisper small and base (12 and 39 times real time here, too slow).

## The search

Every choice is made on the validation sets: 600 clips and 42 joined recordings of 1 to 2 minutes
from the same dev speakers; the selection figure is the mean of the two WERs. The frozen benchmark
is used once, on the final models. Candidates come from three frameworks, so they are compared only
as exported 8-bit GGUF files in Handy's engine on the CPU, with speed relative to the target timed
on the same audio.

| Stage | What runs | Decision rule |
|---|---|---|
| 1. Screen | Each candidate gets 600 h of training audio (four passes over a 150 h subset) | Finalists: the lowest WER, and the lowest among candidates at least twice as fast as the target |
| 2. Train | Both finalists on all the data (641 h of distinct audio, 757 h after re-weighting the corpora), ten passes | – |
| 3. Cut | Score with each encoder layer left out, remove the least useful, retrain about 300 h of audio | Kept while validation WER stays within 0.5 points of the uncut model |
| 4. Finish | Long-recording fine-tune where long recordings are more than 2 points worse than clips | Kept if the mean improves |
| 5. Test | Frozen benchmark, long recordings, CPU speed | Reported as measured |

`scripts/fast/search.py --plan weekend` runs all of it, retries a job that stops (memory guard, GPU
error) from its last save, and keeps its state, so the same command continues an interrupted
search. The thresholds are working choices.

## Screening

Five candidates passed a dry run (fine-tune with Urdu units, export, same text in the engine as in
PyTorch, resume, remove layers). Validation WER after 600 h of training audio each (580 h for the
600M models), 8-bit files in Handy's engine; speed in seconds of audio per second, the target runs
at 55 to 56 on clips and 46 to 47 on long recordings:

| Candidate (starting checkpoint) | Size | WER, clips | WER, long | Speed, clips | Speed, long | File |
|---|---|---|---|---|---|---|
| `gigaam` (GigaAM-Multilingual, self-supervised) | 220M | 16.4 | 19.7 | 67 | 53 | 272 MB |
| `granite` (Granite Speech 5.0 TurboCTC, English) | 442M | 18.4 | 20.6 | 70 | 80 | 472 MB |
| `fc600hi` (Nemotron streaming 0.6B, with Hindi) | 619M | 23.0 | 25.0 | 55 | 61 | 730 MB |
| `fc110` (Parakeet TDT-CTC 110M, English) | 114M | 25.3 | 28.6 | 176 | 180 | 135 MB |
| `fc600` (Parakeet TDT 0.6B v3, European) | 619M | 28.8 | 36.5 | 56 | 57 | 730 MB |

The finalists were `gigaam` (lowest WER, at the target speed) and `fc110` (the only candidate at
least twice as fast). Both 600M models ended behind the 220M GigaAM at three times its size; they
also needed a lower learning rate (1e-4; a run at 2e-4 diverged), clips of at most 20 s and a 13 GB
memory limit to train on a 16 GB card shared with a desktop.

## Full training, layer cutting, test

Validation WER after full training (8-bit, Handy's engine):

| Model | WER, clips | WER, long | Speed, clips | Speed, long |
|---|---|---|---|---|
| `gigaam`, 16 layers | 12.9 | 17.3 | 67 | 53 |
| `fc110`, 17 layers | 15.4 | 19.3 | 179 | 180 |
| `fc110` after the long-recording fine-tune (kept) | 15.6 | 19.0 | 177 | 176 |

**No layer could be removed.** Removing one or two layers ended 0.1 to 0.5 point above the
0.5-point limit after recovery training (GigaAM missed it by 0.1 point for 5 to 10 % more speed; a
longer recovery was not tried). GigaAM's trainer cannot join clips, so it got no long-recording
fine-tune.

On the frozen benchmark, once:

| Model | Mean, seven core sets | Mean, four public sets | FLEURS long | CSaLT long | Speed, clips | Speed, long |
|---|---|---|---|---|---|---|
| Accurate model (Whisper turbo, run 2) | 12.9 | 12.4 | 14.6 | 12.0 | 3.4 | 7.5 |
| `urdu-fast-gigaam` | 16.1 | 14.0 | 16.6 | 15.4 | 68 | 54 |
| `urdu-fast-fc110-long` | 18.2 | 16.0 | 19.3 | 17.9 | 183 | 177 |
| Best other public model | 21.1 | 16.9 | – | – | – | – |
| `parakeet-unified-en-0.6b` (the speed target) | – | – | – | – | 53 | 42 |

Both fast models beat every public Urdu model and the speed target. GigaAM is 3.2 points behind the
accurate model at 20 times its speed on clips. Their weak set is code-switched Pakistani speech
(24.5 and 24.6 against 15.1 for the accurate model).

Three faults in the NeMo trainer were found and fixed during the FastConformer run: a skipped batch
left NeMo's loss in the wrong mode, a skipped batch had already written non-finite values into the
batch-normalisation statistics, and after a restart the learning-rate schedule was sized from the
remaining steps only. The run had seven restarts; the last 26,000 steps, on the corrected schedule,
brought nothing further.

## Rights-clear variants

The two finalists were trained again without UrduSpeech (544 h of distinct audio, 635 h after
re-weighting), from the public checkpoints, with a vocabulary made from the reduced text; the run
took 16 hours (`--plan clean`).

| Model | Mean, four public sets | CSaLT | UrduSpeech | UrduSpeech code-switched |
|---|---|---|---|---|
| `urdu-fast-clean-gigaam` | 14.1 | 15.8 | 23.1 | 45.1 |
| `urdu-fast-gigaam` (all data) | 14.0 | 13.9 | 18.2 | 24.5 |
| `urdu-fast-clean-fc110-long` | 16.1 | 17.9 | 25.2 | 46.0 |
| `urdu-fast-fc110-long` (all data) | 16.0 | 17.2 | 21.7 | 24.6 |

Leaving out UrduSpeech costs nothing on the four public sets, 0.7 to 1.9 points on Pakistani
conversational speech, and 3.5 to 4.9 on broadcast speech (in-domain for the all-data models). On
the code-switched set the error nearly doubles: it writes English words in Latin letters, which no
rights-clear corpus does. So the all-data models are the release, with these in `rights-clear/`.

## Limits

- No paper trains these models on under 960 hours, on one GPU or on a new script; the nearest case
  is a Thai FastConformer (2601.13044).
- Screening gives every candidate the same 600 h; a candidate that starts slowly (the 600M models)
  can lose there and win with more training.
- Leave-one-out layer scoring misses layers that matter only together.
- At 8 bits the two CTC candidates differed from PyTorch by one word piece on 1 clip of 8.
- Speeds were measured on a desktop in use; differences under about 10 % are not meaningful.

## The papers

arXiv: 2304.06795 (TDT decoder), 2305.05084 (Fast Conformer), 2310.11230 (Zipformer), 2405.12609
(Mamba in speech), 2409.13499 (Whisper as teacher), 2410.05101 (CR-CTC), 2502.10373 (OWLS scaling),
2502.14673 (ChunkFormer), 2502.20583 (LiteASR), 2503.05931 (Canary Flash), 2503.20212 (Dolphin),
2506.01192 (GigaAM), 2506.14434 (Unified Zipformer), 2509.14128 (Canary-1B-v2 and Parakeet v3),
2510.06961 (Open ASR Leaderboard), 2511.09690 (Omnilingual ASR), 2601.13044 (Thai FastConformer),
2601.21337 (Qwen3-ASR), 2602.12241 (Moonshine v2), 2604.14493 (on-device CPU ASR), 2604.19079
(Parakeet Unified), 2606.24169 (cross-lingual encoder transfer), 2609.20104 (Granite TurboCTC),
2611.36848 (accelerating Parakeet TDT).
