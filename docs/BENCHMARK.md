# The Urdu ASR benchmark `urdu-v1`

One fixed set of utterances, one scoring procedure, one command — so that a number for our model
and a number for anyone else's model mean the same thing. Results:
[`benchmark/urdu-v1-results.md`](../benchmark/urdu-v1-results.md).

```bash
python scripts/fetch_corpora.py kathbath && python scripts/fetch_corpora.py cv23      # sources (no login needed)
python scripts/fetch_corpora.py indicvoices && python scripts/fetch_corpora.py evalsets
python scripts/build_benchmark.py                           # builds data/benchmark/urdu-v1, verifies checksums
python scripts/benchmark.py run --model <hf id | checkpoint folder | .gguf>
python scripts/benchmark.py compare <system A> <system B>   # is the difference real?
```

## Why published Urdu numbers cannot be compared

The same zero-shot Whisper large-v3-turbo is reported at 21.0 % and at 24.1 % on FLEURS by two model
cards. The causes, each of which this benchmark pins down:

| Cause | Size of the effect | What `urdu-v1` fixes |
|---|---|---|
| Text normalisation | 0.4 points for code-point unification, about 2.5 for accepting spelling variants (RESEARCH.md [2], [5]) | One published normaliser, two levels, both always reported |
| Which utterances | Common Voice test sets change between releases; cards score subsets of 200–1,000 clips | Utterance list and references pinned by SHA-256 |
| Decoding | Plain greedy decoding lets Whisper fall into repetition loops: stock turbo scores 121 % WER on code-switched speech that way | One decoding rule per model family (below) |
| Training on the test set | A public checkpoint fine-tuned on "Common Voice + FLEURS, 90/10 split" scores 13 % on FLEURS test | Test speakers, clips and sentences are removed from our training data by code; what is known about other models is under "Notes on the compared systems" |
| Small test sets read too finely | FLEURS test is 299 utterances; ±1.2 points is noise | Bootstrap interval on every score; paired test for A-versus-B |

## The test sets

Eight sets, 23.5 hours, 14,631 utterances. `benchmark/urdu-v1.json` holds the exact counts,
checksums and caveats; the table in the results file repeats them.

| Set | What it tells you | Tier |
|---|---|---|
| `fleurs` | Read formal Urdu. The set most papers report. | core |
| `cv23` | Read speech from volunteers on everyday microphones. | core |
| `kathbath` | Read speech, Indian speakers never seen in training. | core |
| `indicvoices` | Spontaneous and conversational speech, 60 speakers never seen in training. | core |
| `csalt` | Conversational Pakistani Urdu. No evaluated model has matching training data. | core |
| `urduspeech_std` | Pakistani TV and YouTube speech. | core |
| `urduspeech_cs` | The same, with English code-switching written in Latin script. | core |
| `svq` | Short questions recorded in traffic, media and babble noise. | secondary |

**The headline number is the mean WER over the seven core sets**, each set weighing the same.
A plain mean rather than pooling all utterances, so the 5,087 Common Voice clips do not drown the
464 conversational ones.

The results also give a **mean over the four core sets with a clear licence** (FLEURS, Common
Voice 23, Kathbath, IndicVoices). It exists because some systems are run on those four only: the
variants trained without UrduSpeech were at first tested only on audio with a clear licence, and
audio is sent to a paid service only from those sets (CSaLT has no licence that allows passing it
on). The model cards and the README lead with this mean, since it is the one every system has.

What is deliberately *not* done:

- **References are never edited.** Kathbath references join words that are normally written apart;
  SVQ misspells ہے in 9 % of its questions. Fixing references by hand would make the benchmark ours
  rather than the community's. Instead the affected sets carry a caveat, SVQ is secondary, and the
  CER that ignores word boundaries is reported next to WER.
- **No utterance is dropped for being hard.** The only exclusions are clips outside 0.4–30 s (179,
  mostly UrduSpeech) and references that cannot be scored (5 with letters of another script). The
  index counts both per set.

Known weaknesses, stated rather than hidden:

- `urduspeech_*` was cut from the same programmes as the UrduSpeech training corpus. Exact
  duplicates and every training clip sharing an 8-word run with a reference are removed from our
  training data, but speakers and recording conditions still overlap. Treat it as in-domain for any
  model trained on UrduSpeech — including ours.
- `indicvoices` exists only here: the corpus publishes no test set and 452 of its 460 validation
  speakers also occur in its training data. The 60 speakers costing the least training audio (7 h
  of 519) were moved out of training to form it.
- No set is read speech by Pakistani speakers with verified metadata, and none is dictation at a
  laptop, the actual use. `csalt` is the closest proxy.
- Long recordings are not part of the WER table. `scripts/make_longform.py` joins test clips of
  one speaker into recordings of about 80 to 120 s (`fleurs_long`, 31 recordings; `csalt_long`, 48),
  and `scripts/evaluate_ggml.py` transcribes them in Handy's engine; the summary table reports them
  next to CPU speed (`scripts/speed_test.py`, 8 threads of an AMD Ryzen 9 9950X3D).

## Scoring

Hypotheses are stored; scores are always recomputed from them (`benchmark.py table`), for all
systems at once.

1. **Strict WER — the ranking metric.** `normalize_for_eval`: Unicode composition, Arabic look-alike
   letters mapped to their Urdu code points (ي→ی, ك→ک, ه→ہ), presentation forms expanded, optional
   vowel marks and zero-width characters removed, punctuation removed, digits unified to ASCII,
   Latin lower-cased. Nothing that changes which word was written.
2. **Lenient WER.** Additionally folds accepted spelling variants (لئے / لیے, ہوگا / ہو گا, کردیا / کر دیا)
   and writes numbers as words on both sides (70 / ستر). It answers "how many of the strict errors
   are conventions?" — it is not a way to get a better headline.
3. **CER** and **CER ignoring word boundaries.**
4. **95 % interval** by bootstrap over utterances (1,000 resamples), and for two systems a paired
   bootstrap of the WER difference (`benchmark.py compare`). A difference whose interval includes
   zero is reported as no difference.

## Decoding

Every model gets the language (Urdu) and is run the way its authors intend it to be used:

| Model family | Decoding |
|---|---|
| Whisper checkpoints (stock or fine-tuned) | greedy, with Whisper's temperature fallback (retry when the output is a repetition loop or improbable), no timestamps, clips ≤ 30 s |
| SeamlessM4T | beam 5, target language `urd` |
| GGUF / GGML files | Handy's engine (transcribe.cpp) with its defaults: greedy with fallback, timestamps on |

Plain greedy Whisper (`--decoding greedy`) is kept as a separate system because most model cards
report it; the difference between the two rows of one model is the cost of repetition loops.

## Keeping our own model honest

`scripts/prepare_data.py --benchmark data/benchmark/urdu-v1` removes from the training data, and
logs how many of each:

- every benchmark clip;
- every clip of a benchmark speaker in Common Voice, Kathbath and IndicVoices;
- every sentence of four or more words that is a benchmark reference (shorter ones, such as جی ہاں,
  occur in any conversation and stay);
- every UrduSpeech clip sharing an 8-word run with an UrduSpeech benchmark reference.

`tests/test_benchmark.py` checks these properties on the built manifests whenever they are present.
The dev set used for checkpoint selection comes from the corpora's validation splits and shares no
clip with the benchmark, so the benchmark is never used to pick a checkpoint.

## Adding a model or a version

- Another model: `benchmark.py run --model …`; add `--name` for a readable label. If its training
  data may include a test set, add it to the notes below.
- OpenAI's service: `benchmark.py run --kind openai` prints the cost; `--send-audio` runs it.
- The benchmark itself changes only by a new version (`urdu-v2`), never in place.

## Which system is which file

The results tables name systems by the folder their transcripts are stored in. The published
models:

| Published file (Hugging Face) | System in the results |
|---|---|
| `umairmukati/urdu-whisper-turbo` | `ours-turbo-v2` (run 2) |
| `umairmukati/urdu-gigaam` | `urdu-fast-gigaam` |
| `umairmukati/urdu-fastconformer` | `urdu-fast-fc110-long` |
| `rights-clear/` of each, in the same order | `ours-turbo-rights-clear`, `urdu-fast-clean-gigaam`, `urdu-fast-clean-fc110-long` |

`ours-turbo-v1` (run 1), `ours-turbo-clean` and `ours-turbo-clean-en` are intermediate models
described in [ACCURATE_MODEL_DESIGN.md](ACCURATE_MODEL_DESIGN.md); the rows named after a `.gguf`
file are exported files scored in Handy's engine.

## Notes on the compared systems

- `urdu-asr/whisper-large-v3-ur` scores 13.2 % on FLEURS, its best set by far. Its card does not
  state its training data, and a public checkpoint trained on "Common Voice + FLEURS, 90/10 split"
  was reported at 13 % on FLEURS test, so its FLEURS score may include training on test sentences.
- OpenAI `gpt-transcribe` (run on 6 December 2026, $4.62 for 15.7 hours of audio) was told the
  language and nothing else. It wrote 12 % of the FLEURS clips, 13 % of IndicVoices, 2 % of
  Kathbath and 11 of the 31 FLEURS long recordings in Devanagari (Hindi script); these count as
  errors, as they would for a user. On the clips it answered in Urdu script its mean over the four
  sets with a clear licence is 12.7 %. FLEURS and Common Voice are public, so the service may have
  been trained on them.
- `urduspeech_*` is in-domain for every model trained on UrduSpeech, ours included (see above).
- The probes beside the benchmark (`benchmark/urdu-v1-probes.md`, `scripts/probes.py`): on 2,200
  speech-free clips, the share the model flags as silent, the share for which it writes text, and
  the share whose text passes the filter Handy's engine applies; and WER on English FLEURS.
