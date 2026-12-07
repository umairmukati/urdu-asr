# Urdu speech-to-text that runs on your own computer

Three open Urdu speech recognition models, the frozen benchmark they were evaluated on, and the
code that trained them. The models run offline on an ordinary laptop, inside the free dictation app
[Handy](https://handy.computer) or on their own; nothing you say leaves your machine.

**Try it in your browser:** https://umairmukati.github.io/urdu-asr/ (the two fast models,
running on your own device; the FastConformer is quicker than speech there, GigaAM a little
slower).

## Models

| Model | Size | Word error rate, four public sets | Pakistani conversational (CSaLT) | Code-switched | Speed on a desktop CPU | Licence |
|---|---|---|---|---|---|---|
| [urdu-whisper-turbo](https://huggingface.co/umairmukati/urdu-whisper-turbo) | 886 MB | 12.4 % | 11.7 % | 15.1 % | 3.4 × real time | CC BY-SA 4.0 |
| [urdu-gigaam](https://huggingface.co/umairmukati/urdu-gigaam) | 272 MB | 14.0 % | 13.9 % | 24.5 % | 68 × real time | MIT |
| [urdu-fastconformer](https://huggingface.co/umairmukati/urdu-fastconformer) | 135 MB | 16.0 % | 17.2 % | 24.6 % | 183 × real time | CC BY 4.0 |

For comparison, on the same clips:

| System | Four public sets | Pakistani conversational (CSaLT) | Code-switched |
|---|---|---|---|
| OpenAI `gpt-transcribe` (paid service, December 2026) | 23.0 % | not sent | not sent |
| Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`)¹ | 16.9 % | 15.7 % | 45.3 % |
| Whisper large-v3-turbo as published | 25.0 % | 19.6 % | 52.9 % |

"Four public sets" is the mean word error rate (WER, lower is better) of FLEURS, Common Voice 23
and Kathbath (read speech) and IndicVoices (Indian conversational speech): the test sets whose
audio has a clear licence. OpenAI's service wrote part of these clips in Hindi (Devanagari) script
although it was told the language (12 % of FLEURS, 13 % of IndicVoices, 2 % of Kathbath); on the
clips it answered in Urdu script its mean is 12.7 %. The code-switched set (UrduSpeech, English
words in Latin letters) comes from the same kind of programmes as part of our training data, so it
flatters our models; CSaLT is the independent test of Pakistani speech. Speed is seconds of audio
transcribed per second with 8 threads of an AMD Ryzen 9 9950X3D, measured on the 8-bit files in
Handy's engine. All numbers, per set and with confidence intervals:
[benchmark/urdu-v1-results.md](benchmark/urdu-v1-results.md).

¹ Its card does not say what it was trained on, so it may have seen some of these test sets.

Each model repository also holds a **rights-clear variant** in `rights-clear/`, trained only on
speech released under CC0 or CC BY (without UrduSpeech, whose audio comes from television and
YouTube). It is level on the four public sets, up to 2 points worse on Pakistani conversational
speech and 2.5 to 5 worse on broadcast speech, and writes English words in Urdu script.

### Use a model in Handy

Download the `.gguf` file from a model repository, put it in Handy's models folder and restart
Handy; it appears under "Custom Models".

- macOS: `~/Library/Application Support/com.pais.handy/models/`
- Windows: `%APPDATA%\com.pais.handy\models\`
- Linux: `~/.local/share/com.pais.handy/models/`

## How the models were made

- **Accurate model:** Whisper large-v3-turbo, fully fine-tuned on 762 hours of Urdu in 30-second
  windows with timestamps, recorded noise, a label filter and a heavier end-of-text token, so it
  works on long recordings in Handy. Design and evidence: [docs/ACCURATE_MODEL_DESIGN.md](docs/ACCURATE_MODEL_DESIGN.md).
- **Fast models:** an unattended search over five candidates from three model families on one
  16 GB GPU, timed in Handy's engine rather than in PyTorch; GigaAM (220M parameters) and Parakeet
  FastConformer (114M) won. They train on 641 hours of distinct audio from the same list (757 hours
  after re-weighting the corpora). Design, decision rules and results:
  [docs/FAST_MODEL_DESIGN.md](docs/FAST_MODEL_DESIGN.md).
- **Benchmark:** eight test sets frozen before any model was trained, one text normaliser and one
  decoding protocol for every system: [docs/BENCHMARK.md](docs/BENCHMARK.md).
- **Every command that produced the released files:** [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Not done yet

Experiments that were designed but not run, each expected to help a little: a short reward stage
after fine-tuning that scores sampled transcripts by WER (against inserted words); a temporary CTC
head on a middle encoder layer during training; adapting the encoder on unlabelled Pakistani Urdu
audio first; synthetic Urdu-English code-switched speech; the fast models trained on labels from the
accurate one; a long-recording fine-tune for GigaAM.

## Repository layout

| Path | Contents |
|---|---|
| `urdu_asr/` | Library: Urdu text normalisation, metrics, manifests, audio and augmentation, 30-second window packing, decoding, the OpenAI adapter |
| `scripts/` | Data download and preparation, Whisper training, benchmark and other evaluations, export to Handy's formats, model cards and upload |
| `scripts/fast/` | The fast-model search and its trainers, exporters and layer scans for each architecture |
| `benchmark/` | The frozen benchmark definition (`urdu-v1.json`) and the generated results tables |
| `release/` | Model cards, generated from the results by `scripts/make_release.py` |
| `web/` | The browser demo: Handy's engine compiled to WebAssembly |
| `docs/` | Design notes, benchmark protocol, background research, reproduction guide |
| `tests/` | Unit tests and an end-to-end CPU test with a tiny model |

## Your own recordings

`scripts/prepare_data.py --folder own:CC-BY-4.0:/path/to/folder` adds a folder of audio files with
a `metadata.tsv` (tab-separated: `file`, `text`, `split`, `speaker`; `split` is `train`,
`validation` or `test`). Keep each speaker's test recordings out of training. Write Urdu words in
Urdu script and English words in Latin script (`کل meeting تین بجے ہے`), and write what was said,
not a corrected version.

## Tests

`pytest -q tests` runs the unit tests and an end-to-end test on the CPU: synthetic audio, data
preparation (checks that no test sentence leaks into training), a few training steps, evaluation,
saving and reloading, and the files whisper.cpp needs. It uses a tiny random Whisper with the real
tokenizer (`tests/make_tiny_model.py`, which needs `pip install openai-whisper tiktoken`), so it
needs no GPU and no network. Tests that need the downloaded benchmark, or those two packages, are
skipped when they are absent.

## Licences and credits

Code: MIT ([LICENSE](LICENSE)). Models: as in the table above. The Whisper model is CC BY-SA 4.0
because part of its training audio was mixed with noise from DEMAND (CC BY-SA 3.0); the
FastConformer is CC BY 4.0 because its starting weights, NVIDIA's `parakeet-tdt_ctc-110m`, are.

Training data (hours in the accurate model's list):

| Corpus | Hours | Speech | Licence |
|---|---|---|---|
| IndicVoices (AI4Bharat) | 511 | spontaneous and read, Indian speakers | CC BY 4.0 |
| UrduSpeech | 101 | Pakistani television and YouTube, often code-switched; machine-made labels | CC BY 4.0 as labelled by its authors |
| Kathbath (AI4Bharat) | 74 | read, Indian speakers | CC0 in its card's text, CC BY 4.0 in its tag |
| Common Voice 23 (Mozilla) | 69 | read, volunteers | CC0 |
| FLEURS (Google) | 7 | read | CC BY 4.0 |

Noise for augmentation: MUSAN (CC BY 4.0) and DEMAND (CC BY-SA 3.0), Whisper model only. Starting
weights: Whisper large-v3-turbo (MIT, OpenAI), GigaAM (MIT, SaluteDevices), Parakeet TDT-CTC 110M
(CC BY 4.0, NVIDIA). Engine: transcribe.cpp and whisper.cpp.

If you hold rights to any of the training data and object to its use, please open an issue.
