---
language:
- ur
license: mit
library_name: transcribe.cpp
pipeline_tag: automatic-speech-recognition
tags:
- urdu
- speech-recognition
- gguf
- handy
- ctc
datasets:
- ai4bharat/IndicVoices
- ASLP-lab/UrduSpeech
- ai4bharat/Kathbath
- google/fleurs
base_model: ai-sage/GigaAM-Multilingual
base_model_relation: finetune
thumbnail: https://huggingface.co/umairmukati/urdu-gigaam/resolve/main/logo.png
---

<p align="center"><img src="logo.png" alt="" width="140"></p>

# Urdu GigaAM

A Conformer encoder with a CTC head, started from the self-supervised GigaAM checkpoint and trained for Urdu. About 20 times faster than the Whisper model on a CPU, for about 1.5 points more errors on read speech and 2 more on Pakistani conversational speech. Plain text without punctuation.

- **Word error rate:** 14.0 % on average over four public Urdu test sets (tables below)
- **Speed:** 68 seconds of audio per second on a desktop CPU (AMD Ryzen 9 9950X3D) with 8 threads
- **Size:** 220M parameters; the 8-bit file is 272 MB
- **Trained on:** 641 hours of distinct Urdu speech (757 hours after re-weighting the corpora)

## Use it in Handy

[Handy](https://handy.computer) is a free dictation app that runs on your own computer; nothing you say leaves it.

1. Download `urdu-gigaam-Q8_0.gguf` from this repository.
2. Put it in Handy's models folder:
   - macOS: `~/Library/Application Support/com.pais.handy/models/`
   - Windows: `%APPDATA%\com.pais.handy\models\`
   - Linux: `~/.local/share/com.pais.handy/models/`
3. Restart Handy and pick the model under "Custom Models".

The same file runs in [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), the engine Handy uses.

## Results

Word error rate in %, lower is better, on the frozen benchmark `urdu-v1` of the [project repository](https://github.com/umairmukati/urdu-asr): the same clips and the same text normalisation for every model, with the language given.

Public test sets with a clear licence: read speech (FLEURS, Common Voice, Kathbath), Indian conversational speech (IndicVoices) and short questions in noise (SVQ):

| Model | Mean of first four | FLEURS | Common Voice 23 | Kathbath | IndicVoices | SVQ (noisy) |
|---|---|---|---|---|---|---|
| **This model** (`umairmukati/urdu-gigaam`) | **14.0** | 16.0 | 16.7 | 12.1 | 11.2 | 26.0 |
| This model, rights-clear variant | **14.1** | 15.9 | 17.1 | 12.4 | 11.1 | 25.6 |
| OpenAI `gpt-transcribe` (paid service, December 2026) | **23.0** | 26.1 | 13.1 | 13.3 | 39.6 | 22.7 |
| Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`) | **16.9** | 13.2 | 15.6 | 16.0 | 22.7 | 25.2 |
| Whisper large-v3-turbo as published | **25.0** | 22.6 | 27.5 | 21.3 | 28.6 | 36.9 |

`urdu-asr/whisper-large-v3-ur` does not say what it was trained on, so it may have seen some of these test sets.

OpenAI's service wrote part of the Urdu speech in Hindi (Devanagari) script although it was told the language (FLEURS 12 %, Common Voice 23 0 %, Kathbath 2 %, IndicVoices 13 % of the clips). Those answers count as errors here, as they would for a user. On the clips it answered in Urdu script its mean WER over the first four sets is 12.7 %.

Pakistani conversational, broadcast and code-switched speech (not sent to the paid service):

| Model | CSaLT (conversational) | UrduSpeech (broadcast) | UrduSpeech (code-switched) |
|---|---|---|---|
| **This model** (`umairmukati/urdu-gigaam`) | 13.9 | 18.2 | 24.5 |
| This model, rights-clear variant | 15.8 | 23.1 | 45.1 |
| Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`) | 15.7 | 19.3 | 45.3 |
| Whisper large-v3-turbo as published | 19.6 | 24.5 | 52.9 |

The two UrduSpeech sets come from the same kind of programmes as part of this model's training data, so they flatter it; CSaLT is the independent one. The code-switched set expects English words in Latin letters.

| | This model | Rights-clear variant |
|---|---|---|
| Recordings of about 100 seconds (FLEURS test clips joined), WER % | 16.6 | 16.3 |
| Conversations of about 100 seconds (CSaLT test clips joined), WER % | 15.4 | 16.9 |
| Speed on short clips, times real time | 68.0 | 68.3 |
| Speed on long recordings, times real time | 54.3 | 54.7 |

Long-recording WER and speed were measured on the 8-bit file in Handy's engine.

## Training data

| Corpus | Licence | Credit |
|---|---|---|
| IndicVoices (Urdu) | CC BY 4.0 | AI4Bharat |
| UrduSpeech | CC BY 4.0 as labelled by its authors; the audio is television and YouTube recordings | the UrduSpeech authors |
| Kathbath (Urdu) | CC0 in the dataset card's text, CC BY 4.0 in its licence tag; credited either way | AI4Bharat |
| Common Voice (Urdu) | CC0 | Mozilla and its volunteers |
| FLEURS (Urdu) | CC BY 4.0 | Google |

Starting weights: `ai-sage/GigaAM-Multilingual` (self-supervised checkpoint, revision ssl) (MIT).

## Rights-clear variant

The folder `rights-clear/` holds the same model trained without UrduSpeech, on 544 hours of speech that was recorded for its corpus and released under CC0 or CC BY. Use it if broadcast-derived training data is a problem for you. It is about as good on read speech, up to 2 points worse on Pakistani conversational speech and 2.5 to 5 points worse on broadcast speech, and it writes English words in Urdu script.

## Limits

- Most of the training speech is read or prompted, and most of its speakers are from India. Pakistani conversational speech is harder for it; CSaLT in the second table is the honest measure.
- Numbers, names and rare words are the most common errors.
- Urdu only, and no reliable punctuation.

## Files

`urdu-gigaam-Q8_0.gguf` (8-bit) is the file for Handy and transcribe.cpp.

PyTorch checkpoint for further training, in `checkpoint/` (and `rights-clear/checkpoint/`). It loads with `gigaam.load_model(path)` of the `gigaam` package at commit 7447938 and converts to GGUF with `scripts/fast/export_gigaam.py` of the project repository.

## Licence

MIT. The corpora above are credited as their licences ask.

If you hold rights to any of the training data and object to its use here, please open an issue at https://github.com/umairmukati/urdu-asr/issues; it will be answered.

## How it was made

Code, the frozen benchmark, all scores and a short description of each model: https://github.com/umairmukati/urdu-asr

The other two models: [urdu-whisper-turbo](https://huggingface.co/umairmukati/urdu-whisper-turbo), [urdu-fastconformer](https://huggingface.co/umairmukati/urdu-fastconformer). Try the two fast ones in your browser, nothing is uploaded: [demo](https://umairmukati.github.io/urdu-asr/).
