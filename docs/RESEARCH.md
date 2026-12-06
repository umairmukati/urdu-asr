# Research notes: what the literature says and what this repository does about it

Survey date: 1 December 2026, before any model was trained; sections 2 to 4 record the plan as it
stood then, and what was built afterwards is in [ACCURATE_MODEL_DESIGN.md](ACCURATE_MODEL_DESIGN.md)
and [FAST_MODEL_DESIGN.md](FAST_MODEL_DESIGN.md). Each claim cites the paper or page it comes from. Numbers measured
in this repository are marked **(measured here)**; everything else is as reported by its authors.

## 1. Where Urdu speech recognition stands

### The numbers a new model has to beat

| Test set | Best independently measured | Best permissive-licence baseline | Best self-reported fine-tune |
|---|---|---|---|
| FLEURS ur_pk test (299 utterances) | SeamlessM4T-Large 16.3 % WER [2] (CC-BY-NC) | Whisper large-v3 21.6 % [2] | Urdu Sukhan v1 16.2 % [13] (gated, non-commercial); Awaaz se Alfaaz 16.86 % [14] |
| Common Voice 22 Urdu test (5,082 clips) | SeamlessM4T-Large 17.1 % [2] | Whisper large-v3 21.2 % [2] | 24.6 – 26 % (several model cards) |
| Kathbath Urdu test, unseen speakers | IndicWhisper (medium) 11.9 % [8] | — | — |
| UrduSpeech benchmark, plain / code-switched | Gemini 2.5 Pro 2.3 / 2.8 % (references are corrected Gemini output) [3] | Whisper large-v3 28.9 / 53.2 % [3] | — |

These numbers are **not comparable with each other**: the same zero-shot Whisper turbo is reported
at 21.0 % and at 24.07 % on FLEURS by two model cards, and text normalisation alone moves Urdu WER by
0.4 points (code-point unification [2]) to about 2.5 points (accepting spelling variants [5]). The
only fair comparison is to score every model with one published normaliser on the same audio, which
is what `scripts/benchmark.py` does ([BENCHMARK.md](BENCHMARK.md)). Results are in
`benchmark/urdu-v1-results.md`.

### Papers

**Benchmarks of existing models**

1. **WER We Stand: Benchmarking Urdu ASR Models.** Arif, Khan, Abbas, Raza, Athar. COLING 2025.
   <https://aclanthology.org/2025.coling-main.397/> · arXiv 2409.11252.
   Whisper, MMS and SeamlessM4T on read (ARL, CSaLT) and conversational Pakistani Urdu, before and
   after fine-tuning on Common Voice + FLEURS. Whisper large-v3 is the best zero-shot model on
   conversation (18.3 %); Seamless translates or paraphrases code-switched English instead of
   transcribing it. *What it changes here:* inconsistent training text is learned — 155 spellings of
   چاہیے in CV + FLEURS, ہوگا and ہو گا about equally often — and fine-tuned models then emit either at
   random. → one spelling per word in training labels (`urdu_asr/normalize.py: house_style`).
2. **Dissecting ASR Failures in Low-Resource South Asian Languages.** Azeemi, Qazi, Mustafa, Raza
   (LUMS). Interspeech 2026.
   <https://aghaaliraza.com/publications/2026--Interspeech--Dissecting_ASR_Failures_in_Low-Resource_South_Asian_Languages.pdf>
   Source of the independent FLEURS / CV22 table above. Rare words are recognised 30–45 points
   worse than common ones; one-to-five-word utterances average ~76 % WER; Whisper drops 21–27 % of
   numerals; Latin-script loanwords in references are mostly deleted or transliterated.
   *Changes here:* short utterances get their own training treatment (single-utterance windows with
   silence around them) and scoring reports a variant that treats digits and number words alike.
3. **UrduSpeech: A 156-Hour Urdu Speech Corpus.** Haq, Zhu, Hu, He, Xie (ASLP@NPU). arXiv 2605.17846.
   Pakistani YouTube / PTV speech, 89 h of it Urdu–English code-switched, transcribed by Gemini 2.5
   Pro; a 9 h benchmark was corrected by hand. Whisper large-v3's WER roughly doubles with
   code-switching (28.9 → 53.2 %). *Changes here:* the only large Pakistani and code-switched source;
   used for training, with its benchmark held out.
4. **BuzzASR: A Swarm of 100+ Monolingual Speech Recognition Models.** Singh, Yadavalli, Arnett,
   Warstadt. arXiv 2609.09554. Whisper large-v3 fine-tuned on FLEURS alone got **worse** than
   zero-shot on a combined CV25 + FLEURS Urdu test (26.77 vs 22.81 %). *Changes here:* never train on
   one read corpus only; judge on several independent test sets.
5. **Voice of India** (Bhogale et al., arXiv 2604.19151) and **OIWER** (Bhogale, Javed et al., arXiv
   2603.00941). Indian telephone Urdu; a metric that accepts a lattice of valid spellings. Spelling
   variation alone is worth about 2.5 points at a 5 % error level. *Changes here:* the lenient WER.
6. **Script collapse in multilingual ASR.** Hanif Rahman. arXiv 2604.08786. Whisper keeps 99–100 %
   Perso-Arabic script on Urdu once the language token is forced; audio-LLMs without a script hint
   write Urdu in Devanagari. *Changes here:* every score reports the share of Urdu-script output.
7. **Whisper** (Radford et al., arXiv 2212.04356): 104 h of Urdu transcription and 1,990 h of
   Urdu→English translation in the training data; FLEURS Urdu 22.6 % (large-v2). Appendix F gives
   the training recipe that fine-tuning recipes descend from (AdamW, weight decay 0.1, clipping at
   1.0, linear decay; timestamps and previous-text conditioning in the targets; large-v2 added
   SpecAugment, stochastic depth and BPE dropout).
8. **Vistaar / IndicWhisper** (Bhogale et al., arXiv 2305.15386): Whisper-medium fine-tuned on 320 h
   of Urdu (Shrutilipi 193, Kathbath 74, Common Voice 46, FLEURS 7) → Kathbath 11.9, Kathbath-hard
   14.7, CommonVoice 31.7, FLEURS 19.2. **IndicVoices** (Javed et al., arXiv 2403.01926): the large
   spontaneous Indian corpus used here. **SeamlessM4T** (arXiv 2312.05187), **MMS** (arXiv
   2305.13516), **Omnilingual ASR** (arXiv 2511.09690), **FLEURS** (arXiv 2205.12446).

**Fine-tuning Whisper on Urdu and its neighbours**

9. **Benchmarking Whisper … N-Shot Evaluation on Pashto, Punjabi, and Urdu.** Sehar, Khalid, Adeeba,
   Hussain. CHiPSAL 2025. <https://aclanthology.org/2025.chipsal-1.20/> — 15 h of in-domain data lets
   whisper-small beat zero-shot large on broadcast Urdu, but not on telephone speech.
10. **Bridging the Bandwidth Gap: Mixed Band Telephonic Urdu ASR.** Khalid et al. CHiPSAL 2025.
    <https://aclanthology.org/2025.chipsal-1.17/> — narrow-band Urdu needs narrow-band training data.
    *Changes here:* 8 kHz band-limiting is one of the augmentations.
11. **Efficient ASR for Low-Resource Languages.** Bandarupalli et al. arXiv 2512.07277 — after
    fine-tuning on 60 h of mostly IndicVoices Urdu, Whisper large-v3 (17.2 %) beats Seamless large v2
    (31.9 %) and wav2vec2 variants.
12. **Fine-tuning Whisper for Pashto ASR: strategies and scale.** Hanif Rahman. arXiv 2604.06507 —
    full fine-tuning beat LoRA (r = 64) by 33 points and a partly frozen encoder by 15; online speed
    and noise augmentation was worth 7 points.
13. **Urdu Sukhan ASR v1.** Loudness.ai technical report LA-RB-2026-004 (not peer reviewed).
    <https://huggingface.co/Loudness-ai/urdu-sukhan-asr-v1> — the closest prior work: a full
    fine-tune of large-v3-turbo on ~110 h (IndicVoices, CV, UrduSpeech, FLEURS, audiobooks, pseudo-
    labels), learning rate 5e-6, 30 % timestamped clips, 2,800 no-speech clips, one spelling house
    style. FLEURS 21.0 → 16.2 %; one-or-two-word replies 88.9 → 23.6 %.
14. **Awaaz se Alfaaz.** Ahmed, Inayat, Aqib (IBA).
    <https://huggingface.co/awaaz-se-alfaaz/whisper-turbo-v3-urdu> — LoRA on turbo; in-domain gains
    of 7–11 points shrank to 1.1 on real two-speaker audio. LLM post-correction helped only with a
    12 B corrector (−2.5 points) and hurt with a 4 B one.

**Method papers behind the training recipe**

15. **Full fine-tuning versus LoRA / adapters.** Besides [12]: arXiv 2407.06800 (large-v3, 8–12 h:
    full 43.7 / 11.4 / 32.9 vs LoRA 54.8 / 14.0 / 41.3), arXiv 2609.29800 (medium, ~10 h: full ahead
    of LoRA-128 by a little and of LoRA-8 by a lot), arXiv 2606.07608 (Swiss German, 1,100 h: full
    25.60 vs best LoRA 26.28), arXiv 2307.07280 (encoder-only tuning is poor). Full fine-tuning
    forgets other languages more (arXiv 2603.06310, 2407.06800). After fine-tuning on 230 h, turbo
    reaches 18.7 % where large-v3 reaches 17.1 % (arXiv 2506.08836).
16. **Timestamps and long audio.** arXiv 2412.15726: a large-v2 fine-tuned on sentences "fails to
    predict timestamps and performs worse than the original" on long audio; concatenating sentences
    into ≤ 30 s examples with timestamps on half of them fixes it. Distil-Whisper (arXiv 2311.00430):
    the short-clip distil-large-v2 scores 15.6 % long-form against 10.8 % for the 30 s-packed
    distil-large-v3. KB-Whisper (arXiv 2505.17538), CrisperWhisper (arXiv 2408.16589).
17. **Hallucination on silence.** arXiv 2501.11378 (large-v3 invents text on 40 % of non-speech
    clips), arXiv 2606.07608 (fine-tuning cut the `<|nospeech|>` probability on silence from > 90 % to
    8.8 %; training clips had 0.04 s of leading silence, real recordings 1.9 s), CrisperWhisper (1 %
    noise-only samples with an empty target), Calm-Whisper (arXiv 2505.12969).
18. **Checkpoint averaging.** arXiv 2611.18653: averaging three checkpoints of one run beat the best
    single checkpoint; interpolating towards the base model did not help. The same paper found that
    the unmodified base beat every fine-tune on an independent test grid that in-house test sets had
    hidden — the reason for the independent test sets here.

## 2. Findings that decided the design

| Finding | Source | What the repository does |
|---|---|---|
| Handy decodes every Whisper model in **timestamp mode** and walks long recordings with the timestamps the model predicts; whisper.cpp does the same by default. A fine-tune on short `<|notimestamps|>` clips is out of distribution exactly there. | Handy / transcribe.cpp / whisper.cpp source; [16] | `urdu_asr/packing.py`: utterances are packed into 30 s windows and half of the targets carry timestamp tokens. `scripts/evaluate_ggml.py` scores the exported file in Handy's engine, on sentences and on joined recordings of 1 to 2 minutes (`scripts/make_longform.py`). |
| Full fine-tuning beats LoRA and frozen encoders for a language shift. | [12], [15] | Full fine-tuning. On a 16 GB GPU this needs the 8-bit optimiser and gradient checkpointing (the float32 Adam state of turbo alone is 6.5 GB). |
| Training on CV + FLEURS alone does not generalise. | [4], [14] | About 700 h from five corpora with different speakers, styles and countries (735 h in run 1, 762 h in run 2); eight held-out test sets. |
| Fine-tuned models reproduce inconsistent spelling. | [1], [13] | One spelling per word in labels; lenient WER so the choice is not counted as errors. |
| Fine-tuning erodes silence handling. | [17] | Noise-only windows with the `<|nospeech|>` target (1 % planned, 5 % in the released model); random silence around single utterances. |
| Online augmentation is worth several points on a neighbouring language. | [12] | Speed 0.9 / 1.1, reverberation, 8 kHz band-limiting, level, coloured or recorded noise, SpecAugment. |
| Small test sets are over-read. | [2]; FLEURS test is 299 utterances | Every WER comes with a bootstrap 95 % interval. |
| Whisper is the only family in Handy's catalogue that lists Urdu. | Handy `catalog.json` | Whisper large-v3-turbo became the accurate model's base. The fast models found later (GigaAM, FastConformer) also run in Handy's engine, as custom models. |

## 3. Data

All of it downloads without an account (`scripts/fetch_corpora.py`). Hugging Face gating was checked
through the API on the survey date.

| Corpus | Hours in run 2 | Speech | Licence | Notes |
|---|---|---|---|---|
| IndicVoices Urdu [8] | 511 | spontaneous, conversational and read; Indian Urdu speakers (UP, Delhi, Bihar, Telangana …) | CC-BY-4.0 | From AI4Bharat's object store (the Hugging Face copy is gated). Long recordings with segment times, so windows contain consecutive segments. No punctuation. Noise tags removed; English words kept in Urdu script (their glosses are stored as `text_latin`). |
| UrduSpeech [3] | 101 | Pakistani YouTube / TV: drama, news, podcasts, vlogs; 60 % code-switched with English in Latin script | CC-BY-4.0 per its card | **Transcripts are Gemini 2.5 Pro output, not human.** The audio is third-party broadcast content, so treat it as a rights risk for a commercial release; `--exclude-source urduspeech` or `--allow-license` leaves it out. Rows with Devanagari fragments and clips over 30 s are dropped. |
| Kathbath Urdu [8] | 74 | read, Indian speakers | CC0 in its card's text, CC BY 4.0 in its tag | Fetched by byte range from the all-language tar. No punctuation, numbers spelled out. |
| Common Voice 23.0 Urdu | 69 (36 validated, 33 unvalidated after the label filter) | read, volunteers | CC0 | Official split kept for dev/test; training grown from `validated.tsv` minus every dev/test speaker and sentence. |
| FLEURS ur_pk | 7 | read | CC-BY-4.0 | 299-utterance test set used by most papers. |

Held out and never trained on: FLEURS test, Common Voice 23 test, Kathbath test (unseen speakers),
IndicVoices validation speakers that do not occur in training, the UrduSpeech benchmark (plain and
code-switched), Google SVQ ur_pk (short questions in real noise), CSaLT conversational Pakistani
Urdu (the conversational set of [1]).

Known limits of these test sets:
- The UrduSpeech benchmark shares programmes with the UrduSpeech corpus (6 % of its plain-Urdu
  transcripts are exact duplicates of corpus rows, which are removed from training; a quarter share
  an 8-word run). Its numbers are in-domain, and its references favour Gemini's spelling.
- Common Voice test sets differ between releases (v22 and v23 share 4,985 of 5,088 clips).
- No public test set is verified to be Pakistani read speech; CSaLT and UrduSpeech are the Pakistani
  ones, Kathbath and IndicVoices are Indian.

Not used: Shrutilipi Urdu (gated; an unlicensed mirror exists but its text has dropped letters and
broken spacing), IndicVoices-R and Rasa (subset / single-speaker TTS), YODAS (41 % of captions are
not Urdu script), Mozilla Data Collective releases after CV 23 (account needed), all pseudo-labelled
TTS sets.

## 4. Open questions and next experiments

Ordered by expected gain per GPU-hour.

1. **Punctuation.** IndicVoices and Kathbath have none, the other corpora do, so the model
   punctuates inconsistently. Transfer punctuation onto the unpunctuated transcripts with a first
   model (align its output to the human text, copy only the marks) and retrain.
2. **Teacher-agreement filtering** of labels (drop utterances whose transcript disagrees badly with
   a strong model), especially for the unvalidated Common Voice `other` clips (43 h after speaker
   and sentence exclusion) and UrduSpeech. Done in run 2 (`scripts/filter_labels.py`).
3. **Pakistani dictation data.** The target use is a Pakistani speaker dictating at a laptop;
   nothing public matches it. Even 2–3 h of voice notes from such speakers, upsampled
   (`--upsample own=4`), is likely worth more than another 100 h of read speech ([9]).
4. **large-v3 as the base** (the ceiling in [15]) and then pseudo-labelling unlabelled Urdu audio
   with it for the turbo model.
5. **English in Latin script.** IndicVoices marks every English word; `text_latin` allows a model
   that writes `meeting` rather than میٹنگ. It costs measured WER on test sets that use Urdu script.
