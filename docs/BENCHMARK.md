# The Urdu ASR benchmark `urdu-v1`

One fixed set of utterances, one scoring procedure, one command, so that a number for our model and
a number for anyone else's model mean the same thing. Results:
[`benchmark/urdu-v1-results.md`](../benchmark/urdu-v1-results.md).

```bash
python scripts/fetch_corpora.py kathbath && python scripts/fetch_corpora.py cv23
python scripts/fetch_corpora.py indicvoices && python scripts/fetch_corpora.py evalsets
python scripts/build_benchmark.py                           # builds data/benchmark/urdu-v1, verifies checksums
python scripts/benchmark.py run --model <hf id | checkpoint folder | .gguf>
python scripts/benchmark.py compare <system A> <system B>   # is the difference real?
```

## Why

Published Urdu numbers cannot be compared. The same stock Whisper large-v3-turbo is reported at
21.0 % and at 24.1 % WER on FLEURS by two model cards; text normalisation alone moves Urdu WER by
0.4 to 2.5 points; Common Voice test sets change between releases; plain greedy decoding lets
Whisper fall into repetition loops (stock turbo scores 121 % on code-switched speech that way); and
some public checkpoints were trained on test data. Before this project, the best independently
measured results were SeamlessM4T-Large at 16.3 % on FLEURS and 17.1 % on Common Voice
(non-commercial licence), and Whisper large-v3 at 21.6 % and 21.2 % (Azeemi et al., "Dissecting ASR
Failures in Low-Resource South Asian Languages", Interspeech 2026).

## The test sets

Eight sets, 23.5 hours, 14,631 utterances, pinned by checksum in `benchmark/urdu-v1.json`.

| Set | What it tells you | Tier |
|---|---|---|
| `fleurs` | Read formal Urdu; the set most papers report (299 utterances, so ±1.2 points is noise) | core |
| `cv23` | Read speech from volunteers on everyday microphones | core |
| `kathbath` | Read speech, Indian speakers never seen in training | core |
| `indicvoices` | Spontaneous and conversational speech, 60 Indian speakers moved out of training to form it | core |
| `csalt` | Conversational Pakistani Urdu over internet calls; no evaluated model has matching training data | core |
| `urduspeech_std` | Pakistani TV and YouTube speech | core |
| `urduspeech_cs` | The same with English code-switching, English written in Latin script | core |
| `svq` | Short questions recorded in traffic, media and babble noise | secondary |

**The headline is the mean WER over the seven core sets**, each set weighing the same, so the 5,087
Common Voice clips do not drown the 464 conversational ones. The results also give the **mean over
the four core sets with a clear licence** (FLEURS, Common Voice, Kathbath, IndicVoices): some
systems are run on those only (OpenAI's service, and our rights-clear variants at first), so it is
the one mean every system has, and the README and model cards lead with it.

Long recordings sit beside the table: `scripts/make_longform.py` joins test clips of one speaker
into recordings of 80 to 120 s (`fleurs_long`, 31; `csalt_long`, 48), transcribed in Handy's
engine by `scripts/evaluate_ggml.py`. CPU speed (`scripts/speed_test.py`) is seconds of audio per
second with 8 threads of an AMD Ryzen 9 9950X3D.

Stated rather than hidden:

- References are never edited. Kathbath joins words that are normally written apart, and SVQ
  misspells ہے in 9 % of its questions; those sets carry a caveat and the CER that ignores word
  boundaries is reported. The only exclusions are clips outside 0.4–30 s and 5 references in
  another script.
- `urduspeech_*` comes from the same programmes as the UrduSpeech training corpus, and its
  references are corrected output of a Google model. Duplicates and clips sharing an 8-word run
  with a reference are removed from our training data, but speakers and conditions still overlap:
  treat it as in-domain for any model trained on UrduSpeech, ours included.
- No set is dictation at a laptop by Pakistani speakers, the actual use; `csalt` is the closest.

## Scoring and decoding

- **Strict WER, the ranking metric:** Unicode composition, Arabic look-alike letters mapped to Urdu
  (ي→ی, ك→ک, ه→ہ), optional vowel marks, punctuation and zero-width characters removed, digits
  unified, Latin lower-cased (`urdu_asr/normalize.py`).
- **Lenient WER:** also folds accepted spelling variants (لئے / لیے, ہوگا / ہو گا) and numbers
  written as words. It shows how many strict errors are spelling conventions.
- **CER**, CER ignoring word boundaries, and a 95 % bootstrap interval on every score; `compare`
  runs a paired bootstrap, and a difference whose interval includes zero counts as no difference.
- Hypotheses are stored and every score is recomputed from them, for all systems at once.

Every model is told the language and run the way its authors intend: Whisper checkpoints greedy
with Whisper's temperature fallback; SeamlessM4T with beam 5; GGUF files in Handy's engine with its
defaults (greedy with fallback, timestamps on). Plain greedy Whisper is kept as a separate row.

## Keeping our own models honest

`scripts/prepare_data.py --benchmark data/benchmark/urdu-v1` removes from training every benchmark
clip, every clip of a benchmark speaker (Common Voice, Kathbath, IndicVoices), every sentence of
four or more words that is a benchmark reference, and every UrduSpeech clip sharing an 8-word run
with a benchmark reference. `tests/test_benchmark.py` checks this on the built manifests.
Checkpoints are chosen on a separate dev set; the benchmark is never used to pick one. The
benchmark itself changes only by a new version (`urdu-v2`), never in place.

## Which system is which file

| Published (Hugging Face) | System in the results |
|---|---|
| `umairmukati/urdu-whisper-turbo` | `ours-turbo-v2` |
| `umairmukati/urdu-gigaam` | `urdu-fast-gigaam` |
| `umairmukati/urdu-fastconformer` | `urdu-fast-fc110-long` |
| `rights-clear/` of each, in the same order | `ours-turbo-rights-clear`, `urdu-fast-clean-gigaam`, `urdu-fast-clean-fc110-long` |

`ours-turbo-v1`, `ours-turbo-clean` and `ours-turbo-clean-en` are intermediate models
([ACCURATE_MODEL_DESIGN.md](ACCURATE_MODEL_DESIGN.md)); rows named after a `.gguf` file are exported
files scored in Handy's engine.

## Notes on the compared systems

- `urdu-asr/whisper-large-v3-ur` scores 13.2 % on FLEURS, its best set by far. Its card does not
  state its training data, and a public checkpoint trained on "Common Voice + FLEURS, 90/10 split"
  was reported at 13 % on FLEURS test, so its FLEURS score may include training on test sentences.
- OpenAI `gpt-transcribe` (6 December 2026, $4.62 for 15.7 hours, `benchmark.py run --kind openai`)
  was told the language and nothing else. It wrote 12 % of the FLEURS clips, 13 % of IndicVoices,
  2 % of Kathbath and 11 of the 31 FLEURS long recordings in Devanagari (Hindi script); these count
  as errors, as they would for a user. On the clips it answered in Urdu script its mean over the
  four public sets is 12.7 %. FLEURS and Common Voice are public, so it may have been trained on
  them. CSaLT and UrduSpeech audio was not sent.
- The probes (`benchmark/urdu-v1-probes.md`): on 2,200 speech-free clips, the share a model flags
  as silent, the share for which it writes text, and the share whose text passes Handy's engine's
  filter; and WER on English FLEURS.
