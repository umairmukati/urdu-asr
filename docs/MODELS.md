# The models

Three Urdu speech recognition models, all as GGUF files for Handy's engine (transcribe.cpp), on
Hugging Face. Results are on the frozen benchmark ([BENCHMARK.md](BENCHMARK.md)); training commands
are in [REPRODUCE.md](REPRODUCE.md).

| | urdu-whisper-turbo | urdu-gigaam | urdu-fastconformer |
|---|---|---|---|
| Starting weights | Whisper large-v3-turbo (OpenAI) | GigaAM-Multilingual, self-supervised (SaluteDevices) | Parakeet TDT-CTC 110M (NVIDIA) |
| Size | 809M parameters, 886 MB | 220M, 272 MB | 114M, 135 MB |
| Output | Urdu text with punctuation; English words in Latin letters | Urdu text, unreliable punctuation; English words in Urdu script | Urdu text, unreliable punctuation; English words in Urdu script |
| WER, four public sets | 12.4 % | 14.0 % | 16.0 % |
| WER, Pakistani conversational (CSaLT) | 11.7 % | 13.9 % | 17.2 % |
| WER, recordings of about 100 s | 14.6 % | 16.6 % | 19.3 % |
| Speed, desktop CPU, 8 threads | 3.4 × real time | 68 × | 183 × |
| Licence | CC BY-SA 4.0 | MIT | CC BY 4.0 |

## Training data

762 hours of Urdu from five corpora (listed with their licences in the README): IndicVoices,
UrduSpeech, Kathbath, Common Voice 23 and FLEURS. Every clip, speaker and sentence of the benchmark
test sets is removed from training. UrduSpeech's labels are machine-made, so its clips were checked
against a first Whisper fine-tune and dropped or down-weighted where they disagreed. Corpora are
sampled in proportion to hours^0.7, so the large IndicVoices does not dominate. The fast models use
the same list (641 hours of distinct audio).

## urdu-whisper-turbo

A full fine-tune of every weight of Whisper large-v3-turbo, at learning rate 1e-5 for two passes
over the data (about 13 hours on one 16 GB GPU). Training examples are utterances packed into
30-second windows, half with timestamp tokens and some cut off by the window edge, because Handy
decodes long audio in 30-second windows and continues from the last timestamp the model writes.
Recorded noise (MUSAN, DEMAND) is mixed into part of the audio, and 5 % of windows are noise alone
labelled as no speech, to reduce text invented on silence.

It works on long recordings as well as on clips, provided Handy's default (timestamps on) is kept.
Its weakness: on silence or background noise it can still write text (two thirds of 2,200
speech-free test clips produced text that the engine kept).

## urdu-gigaam and urdu-fastconformer

Chosen by an automated search over several architectures, all compared as exported files in
Handy's engine: GigaAM was the most accurate, the FastConformer the fastest. Both start from their
pre-trained encoder with a new Urdu output layer and were trained on all the data for ten passes.
The FastConformer then had a short fine-tune on clips joined up to 40 seconds, for long recordings.
Removing encoder layers for more speed was tried and cost too much accuracy, so both keep all their
layers.

Both are faster than NVIDIA's English `parakeet-unified-en-0.6b` (53 × real time on the same CPU)
and more accurate than any other public Urdu model on the benchmark. They write English words in
Urdu script, and their weakest set is code-switched Pakistani speech (24.5 and 24.6 %).

## Rights-clear variants

Each repository has a `rights-clear/` folder with the same model trained without UrduSpeech, whose
audio comes from television and YouTube. The Whisper variant also had FLEURS English added and was
averaged with the version before that, because without UrduSpeech it had lost its English.

| Variant | Four public sets | CSaLT | UrduSpeech | Code-switched |
|---|---|---|---|---|
| urdu-whisper-turbo, rights-clear | 12.6 | 12.9 | 16.4 | 40.0 |
| urdu-gigaam, rights-clear | 14.1 | 15.8 | 23.1 | 45.1 |
| urdu-fastconformer, rights-clear | 16.1 | 17.9 | 25.2 | 46.0 |

They are level on the four public sets, up to 2 points worse on Pakistani conversational speech
and 2.5 to 5 worse on broadcast speech, and much worse on code-switched speech, because no
rights-clear corpus writes English words in Latin letters.

## Limits

- Most training speech is read or prompted, and most speakers are from India; no public test set
  is dictation by Pakistani speakers, the actual use.
- Numbers, names and rare words are the most common errors.
- The code-switched and UrduSpeech test sets come from the same kind of programmes as part of the
  training data, so they flatter the main models.
