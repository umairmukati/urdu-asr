---
language:
- ur
license: cc-by-sa-4.0
library_name: transformers
pipeline_tag: automatic-speech-recognition
tags:
- urdu
- speech-recognition
- gguf
- handy
- whisper.cpp
datasets:
- ai4bharat/IndicVoices
- ASLP-lab/UrduSpeech
- ai4bharat/Kathbath
- google/fleurs
base_model: openai/whisper-large-v3-turbo
base_model_relation: finetune
thumbnail: https://huggingface.co/umairmukati/urdu-whisper-turbo/resolve/main/logo.png
---

<p align="center"><img src="logo.png" alt="" width="140"></p>

# Urdu Whisper turbo

OpenAI's Whisper large-v3-turbo, fully fine-tuned for Urdu dictation. The most accurate of three models released together. It writes punctuation, keeps English words in Latin letters, and handles long recordings (tested on recordings of about 100 seconds).

- **Word error rate:** 12.4 % on average over four public Urdu test sets (tables below)
- **Speed:** 3.4 seconds of audio per second on a desktop CPU (AMD Ryzen 9 9950X3D) with 8 threads
- **Size:** 809M parameters; the 8-bit file is 886 MB
- **Trained on:** 762 hours of Urdu speech

## Use it in Handy

[Handy](https://handy.computer) is a free dictation app that runs on your own computer; nothing you say leaves it.

1. Download `urdu-whisper-turbo-Q8_0.gguf` from this repository.
2. Put it in Handy's models folder:
   - macOS: `~/Library/Application Support/com.pais.handy/models/`
   - Windows: `%APPDATA%\com.pais.handy\models\`
   - Linux: `~/.local/share/com.pais.handy/models/`
3. Restart Handy and pick the model under "Custom Models".

The same file runs in [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), the engine Handy uses. The `ggml-*.bin` files are for whisper.cpp.

## Results

Word error rate in %, lower is better, on the frozen benchmark `urdu-v1` of the [project repository](https://github.com/umairmukati/urdu-asr): the same clips and the same text normalisation for every model, with the language given.

Public test sets with a clear licence: read speech (FLEURS, Common Voice, Kathbath), Indian conversational speech (IndicVoices) and short questions in noise (SVQ):

| Model | Mean of first four | FLEURS | Common Voice 23 | Kathbath | IndicVoices | SVQ (noisy) |
|---|---|---|---|---|---|---|
| **This model** (`umairmukati/urdu-whisper-turbo`) | **12.4** | 14.1 | 13.8 | 11.3 | 10.3 | 23.2 |
| This model, rights-clear variant | **12.6** | 13.9 | 14.6 | 11.3 | 10.5 | 23.3 |
| OpenAI `gpt-transcribe` (paid service, December 2026) | **23.0** | 26.1 | 13.1 | 13.3 | 39.6 | 22.7 |
| Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`) | **16.9** | 13.2 | 15.6 | 16.0 | 22.7 | 25.2 |
| Whisper large-v3-turbo as published | **25.0** | 22.6 | 27.5 | 21.3 | 28.6 | 36.9 |

`urdu-asr/whisper-large-v3-ur` does not say what it was trained on, so it may have seen some of these test sets.

OpenAI's service wrote part of the Urdu speech in Hindi (Devanagari) script although it was told the language (FLEURS 12 %, Common Voice 23 0 %, Kathbath 2 %, IndicVoices 13 % of the clips). Those answers count as errors here, as they would for a user. On the clips it answered in Urdu script its mean WER over the first four sets is 12.7 %.

Pakistani conversational, broadcast and code-switched speech (not sent to the paid service):

| Model | CSaLT (conversational) | UrduSpeech (broadcast) | UrduSpeech (code-switched) |
|---|---|---|---|
| **This model** (`umairmukati/urdu-whisper-turbo`) | 11.7 | 13.9 | 15.1 |
| This model, rights-clear variant | 12.9 | 16.4 | 40.0 |
| Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`) | 15.7 | 19.3 | 45.3 |
| Whisper large-v3-turbo as published | 19.6 | 24.5 | 52.9 |

The two UrduSpeech sets come from the same kind of programmes as part of this model's training data, so they flatter it; CSaLT is the independent one. The code-switched set expects English words in Latin letters.

| | This model | Rights-clear variant |
|---|---|---|
| Recordings of about 100 seconds (FLEURS test clips joined), WER % | 14.6 | 13.8 |
| Conversations of about 100 seconds (CSaLT test clips joined), WER % | 12.0 | 13.0 |
| Speed on short clips, times real time | 3.4 | 3.8 |
| Speed on long recordings, times real time | 7.5 | 8.4 |
| English (FLEURS en_us), WER % | 6.4 | 6.3 |

Long-recording WER and speed were measured on the 8-bit file in Handy's engine.

## Training data

| Corpus | Licence | Credit |
|---|---|---|
| IndicVoices (Urdu) | CC BY 4.0 | AI4Bharat |
| UrduSpeech | CC BY 4.0 as labelled by its authors; the audio is television and YouTube recordings | the UrduSpeech authors |
| Kathbath (Urdu) | CC0 in the dataset card's text, CC BY 4.0 in its licence tag; credited either way | AI4Bharat |
| Common Voice (Urdu) | CC0 | Mozilla and its volunteers |
| FLEURS (Urdu) | CC BY 4.0 | Google |

Starting weights: `openai/whisper-large-v3-turbo` (MIT). Background noise from MUSAN (CC BY 4.0) and DEMAND (CC BY-SA 3.0) was mixed into part of the training audio.

## Rights-clear variant

The folder `rights-clear/` holds the same model trained without UrduSpeech, on 661 hours of speech that was recorded for its corpus and released under CC0 or CC BY, plus 7 hours of FLEURS English so that it keeps its English. Use it if broadcast-derived training data is a problem for you. It is about as good on read speech, up to 2 points worse on Pakistani conversational speech and 2.5 to 5 points worse on broadcast speech, and it writes English words in Urdu script.

## Limits

- Most of the training speech is read or prompted, and most of its speakers are from India. Pakistani conversational speech is harder for it; CSaLT in the second table is the honest measure.
- Numbers, names and rare words are the most common errors.
- On silence or background noise it can still write text: of 2,200 speech-free test clips, two thirds produced text that Handy's engine kept. Stop the recording when you stop speaking.

## Files

`urdu-whisper-turbo-Q8_0.gguf` (8-bit) is the file for Handy and transcribe.cpp; `-Q5_K_M` is smaller and slightly less accurate, and the `ggml-*.bin` files are for whisper.cpp.

Transformers weights (safetensors, float16), for running in Python or training further: the files at the top level, and the rights-clear variant in `rights-clear/`.

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="umairmukati/urdu-whisper-turbo")
print(asr("clip.wav", generate_kwargs={"language": "urdu", "task": "transcribe"})["text"])
```

## Licence

CC BY-SA 4.0. Part of the training audio was mixed with background noise from DEMAND, which is licensed CC BY-SA 3.0; to respect its share-alike condition the model is released under the later version of that licence. You may use, change and sell it, including in commercial products; if you publish a changed version of the model itself, share it under the same licence and credit this project. Text the model writes for you is yours.

If you hold rights to any of the training data and object to its use here, please open an issue at https://github.com/umairmukati/urdu-asr/issues; it will be answered.

## How it was made

Code, the frozen benchmark, all scores and a short description of each model: https://github.com/umairmukati/urdu-asr

The other two models: [urdu-gigaam](https://huggingface.co/umairmukati/urdu-gigaam), [urdu-fastconformer](https://huggingface.co/umairmukati/urdu-fastconformer). Try the two fast ones in your browser, nothing is uploaded: [demo](https://umairmukati.github.io/urdu-asr/).
