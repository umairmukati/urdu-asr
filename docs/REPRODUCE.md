# Reproducing the released models

These are the commands that produced the files published on Hugging Face. They were run on one
Linux desktop with a 16 GB GPU (RTX 5080), an AMD Ryzen 9 9950X3D and 62 GB of RAM; times are for
that machine. Because the GPU also drove the desktop, each training job ran through
`scripts/capped.sh` (memory limit, one GPU job at a time; needs systemd user sessions) with
`--gpu-mem-gb 12.5`. On a dedicated GPU leave both out (for the fast-model search: `CAPPED=0` and
no `GPU_MEM_GB`).

## 1. Set-up

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
export HF_TOKEN=hf_...      # optional: every download works without it; a token raises rate limits
```

`scripts/export_for_handy.sh` fetches and builds whisper.cpp and transcribe.cpp 0.5.2 (Handy's
engine), at the commits the published files were made with, in `~/.cache/urdu-asr-tools` (or
`$TOOLS_DIR`) on first use. Run it once before the fast-model steps; they use the same checkout.

The fast models train in three separate environments (versions as used):

```bash
T=~/.cache/urdu-asr-tools
# NeMo, for FastConformer: transcribe.cpp's own Parakeet environment (NeMo 2.8.0rc0, Lightning 2.4.0,
# PyTorch 2.11.0 with CUDA 12.9), plus the CUDA compiler package the transducer loss needs
(cd $T/transcribe.cpp/scripts/envs/parakeet && uv sync && uv pip install nvidia-cuda-nvcc-cu12==12.9.86)
export NEMO_PY=$T/transcribe.cpp/scripts/envs/parakeet/.venv/bin/python
# GigaAM: see the top of scripts/fast/train_gigaam.py (pinned gigaam commit)
export GIGA_PY=$T/envs/gigaam/.venv/bin/python
# Granite (a screening candidate only)
uv venv --python 3.12 $T/envs/granite && VIRTUAL_ENV=$T/envs/granite uv pip install \
    --extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0+cu129 torchaudio==2.11.0+cu129 \
    transformers==5.17.0 tokenizers==0.23.2 accelerate==1.16.0 safetensors soundfile librosa jiwer gguf
export GRANITE_PY=$T/envs/granite/bin/python
```

## 2. Data and the frozen benchmark

```bash
for c in kathbath cv23 evalsets indicvoices urduspeech noise probes; do
  python scripts/fetch_corpora.py "$c"
done
python scripts/build_benchmark.py          # stops if the test sets differ from benchmark/urdu-v1.json
python scripts/make_longform.py --test data/benchmark/urdu-v1/fleurs.jsonl --out data/longform/fleurs_long.jsonl
python scripts/make_longform.py --test data/benchmark/urdu-v1/csalt.jsonl --out data/longform/csalt_long.jsonl
```

Common Voice 23 is read from the official release tarball (CC0); FLEURS comes from the
`google/fleurs` repository. Every training set is checked against the benchmark: its clips, its
speakers and its sentences are removed from training (`urdu_asr.data.exclude_benchmark`).

## 3. Accurate model: Whisper large-v3-turbo (`urdu-whisper-turbo`)

Run 1 trains on the plain training list; its transcripts then decide which of the unvalidated
Common Voice clips and doubtful UrduSpeech segments go into run 2. The design and the evidence for
each setting are in [ACCURATE_MODEL_DESIGN.md](ACCURATE_MODEL_DESIGN.md).

```bash
# run 1 (12 h)
python scripts/prepare_data.py --fleurs --cv data/raw/cv23/ur \
    --manifest data/raw/kathbath/manifest.jsonl --manifest data/raw/indicvoices/manifest.jsonl \
    --manifest data/raw/urduspeech/manifest.jsonl --benchmark data/benchmark/urdu-v1 --out data/manifests
python scripts/train.py --base openai/whisper-large-v3-turbo --out runs/turbo-ur-v1 \
    --train data/manifests/train.jsonl --dev data/manifests/dev.jsonl --resume \
    --epochs 2 --batch 4 --grad-accum 8 --lr 1e-5 --warmup 500 --weight-decay 0.05 \
    --eval-steps 1000 --save-total-limit 3 --optim adamw_bnb_8bit

# run-2 training list: unvalidated Common Voice added, then filtered by agreement with run 1
python scripts/prepare_data.py --fleurs --cv data/raw/cv23/ur --cv-other \
    --manifest data/raw/kathbath/manifest.jsonl --manifest data/raw/indicvoices/manifest.jsonl \
    --manifest data/raw/urduspeech/manifest.jsonl --benchmark data/benchmark/urdu-v1 --out data/manifests_v2
python scripts/filter_labels.py --model runs/turbo-ur-v1/best --manifest data/manifests_v2/train.jsonl \
    --rule urduspeech=0.25:1,0.35:0.5,0.45:0.25 --rule cv_other=0.10:1 \
    --out data/manifests_v2/train_filtered.jsonl

# run 2 (13 h): the released model is its last checkpoint, which is also its best (runs/turbo-ur-v2/best)
python scripts/train.py --base openai/whisper-large-v3-turbo --out runs/turbo-ur-v2 \
    --train data/manifests_v2/train_filtered.jsonl --dev data/manifests/dev.jsonl --resume \
    --epochs 2 --batch 4 --grad-accum 8 --lr 1e-5 --warmup 500 --weight-decay 0.05 \
    --optim adamw_bnb_8bit --eval-steps 1000 --save-total-limit 3 --workers 10 \
    --noise-dir data/raw/noise --nospeech-share 0.05 --eos-weight 1.5 --p-cut-tail 0.25 \
    --corpus-exponent 0.7
bash scripts/export_for_handy.sh runs/turbo-ur-v2/checkpoint-11829 export urdu-turbo-v2-last
```

## 4. Fast models: GigaAM and FastConformer (`urdu-gigaam`, `urdu-fastconformer`)

One unattended script screens five architectures on the same 150-hour subset, trains the two
finalists on all data, tries removing encoder layers, fine-tunes on joined recordings where long
audio is clearly worse, and tests once on the frozen benchmark. Decision rules and results:
[FAST_MODEL_DESIGN.md](FAST_MODEL_DESIGN.md).

```bash
python scripts/fast/prepare_nemo.py --manifest data/manifests_v2/train_filtered.jsonl \
    --out data/fast/train.jsonl --corpus-exponent 0.7
python scripts/fast/prepare_nemo.py --manifest data/manifests_v2/train_filtered.jsonl \
    --out data/fast/train_150h.jsonl --corpus-exponent 0.7 --hours 150
python scripts/fast/prepare_nemo.py --manifest data/manifests/dev.jsonl --out data/fast/dev.jsonl
python scripts/make_longform.py --test data/manifests/dev.jsonl --out data/longform/dev_long.jsonl
$NEMO_PY scripts/fast/make_tokenizer_nemo.py --manifest data/fast/train.jsonl --out data/fast/tokenizer_bpe1024
$GRANITE_PY scripts/fast/make_tokenizer_granite.py --manifest data/fast/train.jsonl --out data/fast/tokenizer_granite_bpe1024
GPU_MEM_GB=12.5 python scripts/fast/search.py --plan weekend   # 33.5 h here; continues after an interruption
```

The search also expects the starting checkpoints in `data/raw/fast/ckpt/` (from Hugging Face:
`nvidia/parakeet-tdt_ctc-110m`, `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/nemotron-3.5-asr-streaming-0.6b`,
`ai-sage/GigaAM-Multilingual` at revision `ac7c6db08133f83478451a659f8470ee8ab47a2d`, and
`ibm-granite/granite-speech-5.0-470m-turboctc`; the folder names are in `FAMILIES` in
`scripts/fast/search.py`) and the speed target, `parakeet-unified-en-0.6b` as an 8-bit GGUF from
Handy's model list, at `data/raw/fast/gguf/parakeet-unified-en-0.6b/`. `CAPPED=0` runs the jobs
without `scripts/capped.sh`.

The final files are `export/fast/urdu-fast-gigaam-Q8_0.gguf` and
`export/fast/urdu-fast-fc110-long-Q8_0.gguf`; the search writes its report to
`runs/fast/search/weekend/REPORT.md`.

## 5. Rights-clear variants (`rights-clear/` in each repository)

The same recipes without UrduSpeech.

```bash
# fast models: the two finalists again from their public checkpoints (16 h)
GPU_MEM_GB=12.5 python scripts/fast/search.py --plan clean --after-plan weekend

# accurate model: run 2's list without UrduSpeech, then 1,500 steps with FLEURS English added,
# then the two blended 50/50 so that Urdu stays as before and English comes back
mkdir -p data/manifests_clean
grep -v '"source": "urduspeech"' data/manifests_v2/train_filtered.jsonl > data/manifests_clean/train_filtered.jsonl
python scripts/train.py --base openai/whisper-large-v3-turbo --out runs/turbo-ur-clean \
    --train data/manifests_clean/train_filtered.jsonl --dev data/manifests/dev.jsonl --resume \
    --epochs 2 --batch 4 --grad-accum 8 --lr 1e-5 --warmup 500 --weight-decay 0.05 \
    --optim adamw_bnb_8bit --eval-steps 1000 --save-total-limit 3 --workers 4 \
    --noise-dir data/raw/noise --nospeech-share 0.05 --eos-weight 1.5 --p-cut-tail 0.25 \
    --corpus-exponent 0.7
python scripts/add_english.py --train data/manifests_clean/train_filtered.jsonl \
    --out data/manifests_clean/train_filtered_en.jsonl
python scripts/train.py --base runs/turbo-ur-clean/checkpoint-10634 --out runs/turbo-ur-clean-en \
    --train data/manifests_clean/train_filtered_en.jsonl --dev data/manifests/dev.jsonl --resume \
    --epochs 1 --max-steps 1500 --batch 4 --grad-accum 8 --lr 5e-6 --warmup 100 --weight-decay 0.05 \
    --optim adamw_bnb_8bit --eval-steps 500 --save-total-limit 3 --workers 4 \
    --noise-dir data/raw/noise --nospeech-share 0.05 --eos-weight 1.5 --p-cut-tail 0.25 \
    --corpus-exponent 0.7 --upsample fleurs_en=2.5
# the average uses the last checkpoint of the first run (the run's own best, step 10,000, scored 12.81 on
# the dev set against 12.65 for the last)
python scripts/average_checkpoints.py runs/turbo-ur-clean/checkpoint-10634 runs/turbo-ur-clean-en/best \
    --weights 0.5 0.5 --out runs/turbo-ur-clean-en/blend50 --processor runs/turbo-ur-clean-en/best
bash scripts/export_for_handy.sh runs/turbo-ur-clean-en/blend50 export urdu-whisper-turbo-rights-clear
python scripts/english_check.py --model runs/turbo-ur-clean-en/blend50 --name rights-clear-blend   # English on LibriSpeech
```

LibriSpeech test-clean for that check: `data/raw/eval/librispeech/` (from openslr.org/12).

## 6. Tests and release

```bash
python scripts/benchmark.py run --model runs/turbo-ur-v2/checkpoint-11829 --name ours-turbo-v2
python scripts/benchmark.py run --model export/fast/urdu-fast-gigaam-Q8_0.gguf --name urdu-fast-gigaam --kind gguf
python scripts/evaluate_ggml.py --ggml export/urdu-turbo-v2-last-Q8_0.gguf \
    --test data/longform/fleurs_long.jsonl --test data/longform/csalt_long.jsonl --out results/longform/urdu-turbo-v2-last-Q8_0
python scripts/speed_test.py --model export/urdu-turbo-v2-last-Q8_0.gguf --repeat 2 \
    --manifest data/benchmark/urdu-v1/fleurs.jsonl --limit 100 --threads 8 --language ur | grep '^{' >> results/speed_cpu.jsonl
python scripts/speed_test.py --model export/urdu-turbo-v2-last-Q8_0.gguf --repeat 2 \
    --manifest data/longform/fleurs_long.jsonl --limit 10 --threads 8 --language ur | grep '^{' >> results/speed_cpu.jsonl
python scripts/probes.py run --model runs/turbo-ur-v2/checkpoint-11829 --name ours-turbo-v2
# the same four steps for every other system, for example the rights-clear Whisper:
python scripts/benchmark.py run --model runs/turbo-ur-clean-en/blend50 --name ours-turbo-rights-clear
python scripts/benchmark.py run --kind openai --long data/longform/fleurs_long.jsonl   # prints the cost;
                                                       # add --send-audio to run it
python scripts/benchmark.py table                      # -> benchmark/urdu-v1-results.md

python scripts/make_release.py --files                 # model cards in release/, upload plan
python scripts/publish_hf.py                           # dry run; --go uploads
```
