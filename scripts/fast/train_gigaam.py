#!/usr/bin/env python3
"""Fine-tune the GigaAM Multilingual self-supervised encoder on Urdu with a new CTC head.

Runs in its own environment (the pre-v4 `gigaam` package; later commits rename the model keys to
the Zapformer models, which Handy's engine cannot load):

  uv venv --python 3.12 ~/.cache/urdu-asr-tools/envs/gigaam/.venv
  uv pip install --python ~/.cache/urdu-asr-tools/envs/gigaam/.venv/bin/python \
      --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu129 \
      torch==2.11.0+cu129 torchaudio==2.11.0 \
      "gigaam @ git+https://github.com/salute-developers/GigaAM@7447938" jiwer soundfile librosa gguf huggingface-hub
  hf download ai-sage/GigaAM-Multilingual config.json pytorch_model.bin \
      --revision ac7c6db08133f83478451a659f8470ee8ab47a2d --local-dir data/raw/fast/ckpt/gigaam-multilingual-ssl

  GIGA_PY=~/.cache/urdu-asr-tools/envs/gigaam/.venv/bin/python
  LOCK_WAIT=14400 scripts/capped.sh $GIGA_PY scripts/fast/train_gigaam.py \
      --init data/raw/fast/ckpt/gigaam-multilingual-ssl --train data/fast/train_150h.jsonl \
      --dev data/fast/dev.jsonl --out runs/fast/gigaam-220m --max-steps 6000

What it does
* Builds the 16-layer, 768-wide Conformer of the `ssl` revision (220M parameters, one output frame
  per 40 ms), copies the pre-trained encoder into it and adds a new CTC layer over the characters
  of the training labels, the way the official `train_utils/train.py --model_name multilingual_ssl
  --head ctc --build_vocab_from_manifest` does. Labels are used as written (punctuation, Latin
  letters and case are output classes).
* Trains with the official recipe: AdamW, linear warm-up then cosine decay to zero, gradient
  clipping at 1, SpecAugment (2 frequency masks of up to 27 bins, 2 time masks of up to 20 frames),
  the mean over utterances of the CTC loss. Batches are filled up to ``--batch-duration`` seconds
  of padded audio from clips of similar length (the official script uses a fixed batch size).
* Every ``--eval-every`` steps the dev set is transcribed and scored with the benchmark's own
  normalisation. One JSON line per evaluation goes to ``<out>/dev_log.jsonl``; ``last.ckpt`` is
  always written and ``best.ckpt`` follows the dev WER. Both load with ``gigaam.load_model(path)``
  and convert with scripts/fast/export_gigaam.py.
* ``--init`` may also be a checkpoint this script wrote; its vocabulary and head are then kept.
* ``--drop-layers 3,7`` removes those encoder layers before training (layer cutting; the numbers
  come from scripts/fast/layer_scan_gigaam.py). The checkpoints record the smaller layer count.
* ``--init <out>/last.ckpt --start-step N --max-steps TOTAL`` continues an interrupted run: the
  learning-rate schedule goes on from step N of TOTAL (the optimizer state starts fresh), the dev
  log is appended and ``best.ckpt`` keeps following the best WER of the whole log.

Measured on the RTX 5080 with the defaults (bf16, 120 s batches, two data workers), 400 steps on
data/fast/train_10h.jsonl: about 900 hours of audio per hour of training, 7.1 GiB of GPU memory
allocated at the peak (8.2 GiB reserved), 5.4 GB of host memory for the whole job.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import multiprocessing
import os
import random
import shutil
import sys
import time
import traceback

# Memory the allocator holds but does not use counts against the limit set by --gpu-mem-gb.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torchaudio.transforms import FrequencyMasking, TimeMasking

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

import gigaam  # noqa: E402
from gigaam.model import GigaAM, GigaAMASR  # noqa: E402

# Class named in the Hugging Face config.json -> module of the gigaam package that defines it.
_AUTHOR_MODULES = {"FeatureExtractor": "gigaam.preprocess", "ConformerEncoder": "gigaam.encoder"}


def load_ssl(folder: str) -> GigaAM:
    """The pre-trained encoder from a Hugging Face snapshot (config.json + pytorch_model.bin)."""
    hf = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    cfg = hf["cfg"]["model"]["cfg"]
    for section in ("preprocessor", "encoder"):
        name = cfg[section]["_target_"].rpartition(".")[2]
        cfg[section]["_target_"] = f"{_AUTHOR_MODULES[name]}.{name}"
    model = GigaAM(OmegaConf.create(cfg))
    state = torch.load(Path(folder) / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
    state = {k.removeprefix("model."): v for k, v in state.items()}
    model.load_state_dict(state)          # strict: every tensor of the snapshot must find its place
    return model


def build_vocab(args) -> list[str]:
    """Characters of the training labels in a fixed order, the space always included."""
    if args.vocab:
        chars = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
        return sorted(set(chars) | {" "})
    counts: collections.Counter = collections.Counter()
    for line in open(args.vocab_manifest or args.train, encoding="utf-8"):
        counts.update(json.loads(line)["text"])
    return sorted({c for c, n in counts.items() if n >= args.min_char_count} | {" "})


def build_model(args) -> GigaAMASR:
    if os.path.isfile(args.init):
        return gigaam.load_model(args.init, fp16_encoder=False, device="cpu")
    ssl = load_ssl(args.init)
    vocab = build_vocab(args)
    d_model = int(ssl.cfg.encoder.d_model)
    cfg = OmegaConf.create({
        "model_name": ssl.cfg.model_name.replace("_ssl", "") + "_ctc_ft",
        "raw_text": False,
        "preprocessor": OmegaConf.to_container(ssl.cfg.preprocessor, resolve=True),
        "encoder": OmegaConf.to_container(ssl.cfg.encoder, resolve=True),
        "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": d_model, "num_classes": len(vocab) + 1},
        "decoding": {"_target_": "gigaam.decoding.CTCGreedyDecoding", "vocabulary": vocab, "model_path": None},
    })
    model = GigaAMASR(cfg)
    model.encoder.load_state_dict(ssl.encoder.state_dict())
    model.preprocessor.load_state_dict(ssl.preprocessor.state_dict())
    return model


def drop_layers(model: GigaAMASR, spec: str) -> None:
    """Remove encoder layers; the numbers refer to the model as loaded."""
    drop = sorted({int(x) for x in spec.split(",")})
    n = len(model.encoder.layers)
    if drop[0] < 0 or drop[-1] >= n:
        raise SystemExit(f"--drop-layers {spec}: the encoder has layers 0 to {n - 1}")
    keep = [i for i in range(n) if i not in drop]
    model.encoder.layers = torch.nn.ModuleList([model.encoder.layers[i] for i in keep])
    model.cfg.encoder.n_layers = len(keep)       # saved with the checkpoint, read by the loader and the export
    print(f"encoder layers: {n} -> {len(keep)} (removed {drop})", flush=True)


def encode(model: GigaAMASR, wavs, wav_len, amp, augment=None):
    """Encoder output in 32-bit floats and its lengths; the encoder itself runs in ``amp`` precision."""
    dev = wavs.device.type
    with torch.autocast(dev, enabled=False):
        feats, feat_len = model.preprocessor(wavs.float(), wav_len)
    if augment is not None:
        for aug in augment:
            feats = aug(feats)
    with torch.autocast(dev, dtype=amp, enabled=amp is not None):
        enc, enc_len = model.encoder(feats, feat_len)
    return enc.float(), enc_len


@torch.inference_mode()
def transcribe(model: GigaAMASR, wavs: list, batch: int, amp) -> list[str]:
    """Greedy CTC text of each waveform, decoded in batches of similar length."""
    dev = next(model.encoder.parameters()).device
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    texts = [""] * len(wavs)
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        n = torch.tensor([len(wavs[i]) for i in idx])
        x = torch.zeros(len(idx), int(n.max()))
        for j, i in enumerate(idx):
            x[j, : len(wavs[i])] = wavs[i]
        enc, enc_len = encode(model, x.to(dev), n.to(dev), amp)
        for i, (text, _, _) in zip(idx, model.decoding.decode(model.head, enc, enc_len)):
            texts[i] = text
    return texts


def encoder_frames(seconds: float, model: GigaAMASR) -> int:
    """Output frames of the encoder for a clip of this length."""
    n = torch.tensor([int(seconds * 16000)])
    return int(model.encoder.pre_encode.calc_output_length(model.preprocessor.out_len(n))[0])


class Clips(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], c2i: dict[str, int]):
        self.rows, self.c2i = rows, c2i

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        try:
            wav = torch.from_numpy(load_audio(r["audio_filepath"]))
        except Exception as e:  # one unreadable file must not end a run
            print(f"skipped {r['audio_filepath']}: {e}", flush=True)
            return None
        return wav, torch.tensor([self.c2i[c] for c in r["text"] if c in self.c2i], dtype=torch.long)


def collate(items):
    items = [x for x in items if x is not None and len(x[0]) >= 1600]
    if not items:
        return None
    wav_len = torch.tensor([len(w) for w, _ in items])
    tok_len = torch.tensor([len(t) for _, t in items])
    wavs = torch.zeros(len(items), int(wav_len.max()))
    toks = torch.zeros(len(items), int(tok_len.max()), dtype=torch.long)
    for i, (w, t) in enumerate(items):
        wavs[i, : len(w)] = w
        toks[i, : len(t)] = t
    return wavs, wav_len, toks, tok_len


class DurationBatches(torch.utils.data.Sampler):
    """Endless batches of clips of similar length, each at most ``budget`` seconds once padded."""

    def __init__(self, durations: list[float], budget: float, max_clips: int, seed: int):
        self.durations, self.budget, self.max_clips = durations, budget, max_clips
        self.rng = random.Random(seed)

    def __iter__(self):
        while True:
            order = sorted(range(len(self.durations)), key=lambda i: self.durations[i] * self.rng.uniform(0.9, 1.1))
            batches, cur, longest = [], [], 0.0
            for i in order:
                d = max(longest, self.durations[i])
                if cur and (d * (len(cur) + 1) > self.budget or len(cur) >= self.max_clips):
                    batches.append(cur)
                    cur, d = [], self.durations[i]
                cur.append(i)
                longest = d
            if cur:
                batches.append(cur)
            self.rng.shuffle(batches)
            yield from batches


def host_memory_gb(loader_iter) -> dict:
    """Peak resident memory of this process and its data workers, and the job's cgroup peak."""
    def hwm(pid) -> float:
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1e6
        except OSError:
            pass
        return 0.0
    out = {"main_peak_gb": round(hwm(os.getpid()), 2),
           "workers_peak_gb": round(sum(hwm(w.pid) for w in getattr(loader_iter, "_workers", [])), 2)}
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
        out["cgroup_peak_gb"] = round(int(open(f"/sys/fs/cgroup{cg}/memory.peak").read()) / 1e9, 2)
    except (OSError, IndexError, ValueError):
        pass
    return out


class Run:
    def __init__(self, args, model: GigaAMASR, dev_rows: list[dict]):
        self.args, self.model, self.dev_rows = args, model, dev_rows
        self.out = Path(args.out)
        self.best = None
        log = self.out / "dev_log.jsonl"
        if args.start_step and log.exists():      # a resumed run keeps the best model found before the stop
            wers = [r["wer"] if "wer" in r else r["ctc"]["wer"] for r in map(json.loads, filter(str.strip, open(log)))]
            self.best = min(wers) if wers else None
        self.dev = torch.device(args.device)
        self.amp = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16, "32": None}[args.precision]
        if self.dev.type != "cuda":
            self.amp = None
        self.model_cfg = OmegaConf.to_container(model.cfg, resolve=True)

    def save(self, path: Path, step: int, rec: dict) -> None:
        state = {k: v.detach().float().cpu() for k, v in self.model.state_dict().items()}
        # The layout of a Lightning checkpoint from the official train.py, which gigaam.load_model reads.
        # Written beside and renamed, so a job stopped while saving leaves the previous file whole.
        tmp = path.with_suffix(".tmp")
        torch.save({"state_dict": state, "global_step": step, "dev": rec,
                    "hyper_parameters": {"model_name": self.model_cfg["model_name"], "model_cfg": self.model_cfg}},
                   tmp)
        os.replace(tmp, path)

    def evaluate(self, step: int, minutes: float, audio_s: float, train_loss: float) -> dict:
        model = self.model
        model.eval()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()      # training leaves the GPU nearly full; decoding needs room
        t = time.time()
        wavs = [torch.from_numpy(load_audio(r["audio_filepath"])) for r in self.dev_rows]
        hyps = transcribe(model, wavs, self.args.eval_batch, self.amp)
        del wavs
        s = score([r["text"] for r in self.dev_rows], hyps, n_boot=0)
        rec = {"step": step, "minutes": round(minutes, 1), "audio_h": round(audio_s / 3600, 2),
               "train_loss": round(train_loss, 3), "wer": s["wer"],
               "ctc": {k: s[k] for k in ("wer", "cer", "wer_clamped", "ins", "del")}}
        if self.args.start_step:
            rec["resumed_from"] = self.args.start_step
        with open(self.out / "dev_pred_ctc.jsonl", "w", encoding="utf-8") as f:
            for r, h in zip(self.dev_rows, hyps):
                f.write(json.dumps({"audio": r["audio_filepath"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
        rec["eval_s"] = round(time.time() - t)
        t = time.time()
        self.save(self.out / "last.ckpt", step, rec)
        if self.best is None or rec["wer"] < self.best or not (self.out / "best.ckpt").exists():
            self.best = rec["wer"] if self.best is None else min(self.best, rec["wer"])
            shutil.copyfile(self.out / "last.ckpt", self.out / "best.tmp")
            os.replace(self.out / "best.tmp", self.out / "best.ckpt")
            rec["best"] = True
        rec["save_s"] = round(time.time() - t)
        gc.collect()
        with open(self.out / "dev_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("DEV", json.dumps(rec), flush=True)
        model.train()
        model.preprocessor.eval()
        return rec


def train(args) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.gpu_mem_gb:     # optional cap, for a card shared with a desktop
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total))
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    start = args.start_step
    if start and not os.path.isfile(args.init):
        raise SystemExit("--start-step needs --init to be the last.ckpt of the interrupted run")
    model = build_model(args)
    if args.drop_layers:
        drop_layers(model, args.drop_layers)
    vocab = list(model.cfg.decoding.vocabulary)
    blank = model.decoding.blank_id
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    model.encoder.activation_checkpointing = args.activation_checkpointing
    # Weights go to the GPU before the data workers start, so the workers do not each carry a copy.
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    model = model.to(dev)
    gc.collect()
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_head = sum(p.numel() for p in model.head.parameters())
    print(f"parameters: encoder {n_enc/1e6:.1f}M ({len(model.encoder.layers)} layers), head {n_head/1e3:.0f}K; "
          f"vocabulary {len(vocab)} characters + blank; {encoder_frames(1.0, model)} frames per second", flush=True)

    c2i = {c: i for i, c in enumerate(vocab)}
    rows, dropped = [], collections.Counter()
    for line in open(args.train, encoding="utf-8"):
        r = json.loads(line)
        ids = [c2i[c] for c in r["text"] if c in c2i]
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))   # CTC needs a blank between repeats
        if not args.min_duration <= r["duration"] <= args.max_duration:
            dropped["duration"] += 1
        elif not ids:
            dropped["empty label"] += 1
        elif need > encoder_frames(r["duration"], model):
            dropped["more characters than frames"] += 1
        else:
            rows.append(r)
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"train: {len(rows)} clips, {hours:.1f} h; dropped {dict(dropped)}", flush=True)
    dev_rows = [json.loads(l) for l in open(args.dev, encoding="utf-8")][: args.limit_dev]

    sampler = DurationBatches([r["duration"] for r in rows], args.batch_duration, args.max_batch, args.seed + start)
    workers = args.workers
    loader = torch.utils.data.DataLoader(Clips(rows, c2i), batch_sampler=sampler, collate_fn=collate,
                                         num_workers=workers, pin_memory=cuda, prefetch_factor=2 if workers else None,
                                         persistent_workers=bool(workers))
    batches = iter(loader)

    for p in model.preprocessor.parameters():
        p.requires_grad_(False)
    groups = [{"params": list(model.encoder.parameters()), "lr": args.lr},
              {"params": list(model.head.parameters()), "lr": args.lr * args.head_lr_mult}]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    updates = args.max_steps
    warmup = args.warmup if args.warmup is not None else max(1, int(0.1 * updates))


    def lr_factor(s: int) -> float:
        s += start                        # a resumed run continues the schedule of the whole run
        return s / warmup if s < warmup else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, updates - warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if start:
        print(f"resumed at step {start}, learning rate {sched.get_last_lr()[0]:.2e}", flush=True)
    run = Run(args, model, dev_rows)
    scaler = torch.amp.GradScaler(dev.type, enabled=cuda and args.precision == "16-mixed")
    ctc = torch.nn.CTCLoss(blank=blank, reduction="none", zero_infinity=True)
    augment = None
    if not args.no_spec_augment:
        augment = [FrequencyMasking(27), FrequencyMasking(27), TimeMasking(20), TimeMasking(20)]

    model.train()
    model.preprocessor.eval()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    audio_s = train_s = eval_s = 0.0
    recent: list[float] = []
    last_loss = float("nan")
    step = start
    bad_row = oom = 0
    opt.zero_grad(set_to_none=True)
    while step < args.max_steps:
        t_step = time.time()
        for _ in range(args.grad_accum):
            batch = next(batches)
            if batch is None:
                continue
            wavs, wav_len, toks, tok_len = (x.to(dev, non_blocking=True) for x in batch)
            try:
                enc, enc_len = encode(model, wavs, wav_len, run.amp, augment)
                loss = ctc(model.head(enc).transpose(0, 1), toks, enc_len.long(), tok_len).mean()
                if not torch.isfinite(loss):
                    bad_row += 1
                    if bad_row >= 50:
                        raise RuntimeError(f"the loss was not finite for 50 batches in a row, at step {step}")
                    print(f"SKIPPED a batch at step {step}: loss {loss.item()}", flush=True)
                    continue
                bad_row = 0
                scaler.scale(loss / args.grad_accum).backward()
            except torch.OutOfMemoryError:
                # A batch that does not fit under the GPU limit is left out; the gradients gathered
                # for this step are dropped with it.
                oom += 1
                if oom > 200:
                    raise
                enc = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"SKIPPED a batch that did not fit on the GPU at step {step}: {wav_len.numel()} clips, "
                      f"longest {float(wav_len.max()) / 16000:.1f} s ({oom} so far)", flush=True)
                continue
            recent.append(loss.item())
            audio_s += float(wav_len.sum()) / 16000
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        train_s += time.time() - t_step
        if step % args.log_every == 0 or step == start + 1:
            print(f"step {step} loss {sum(recent)/max(len(recent),1):.2f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"elapsed {(time.time()-t0)/60:.1f} min, {audio_s/3600:.2f} h of audio, "
                  f"{audio_s/max(train_s,1e-9):.0f} audio-h per training hour, "
                  f"GPU peak {torch.cuda.max_memory_allocated()/2**30 if cuda else 0:.1f} GiB", flush=True)
            if step % args.log_every == 0:
                last_loss, recent = sum(recent) / max(len(recent), 1), []
        if step % args.eval_every == 0 or step >= args.max_steps:
            t_eval = time.time()
            loss_now = sum(recent) / len(recent) if recent else last_loss
            run.evaluate(step, (time.time() - t0) / 60, audio_s, loss_now)
            eval_s += time.time() - t_eval

    summary = {"steps": step - start, "resumed_from": start, "train_minutes": round(train_s / 60, 2), "eval_minutes": round(eval_s / 60, 2),
               "audio_h": round(audio_s / 3600, 3),
               "audio_h_per_training_hour": round(audio_s / max(train_s, 1e-9), 1),
               "audio_h_per_hour_with_eval": round(audio_s / (time.time() - t0), 1),
               "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
               "gpu_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
               "host": host_memory_gb(batches), "best_dev_wer": run.best,
               "args": {k: v for k, v in vars(args).items()}}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="folder with the pre-trained config.json and pytorch_model.bin, "
                                                  "or a .ckpt written by this script")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="the new head's learning rate, times --lr")
    ap.add_argument("--warmup", type=int, default=None, help="steps; default a tenth of --max-steps")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-duration", type=float, default=120.0,
                    help="seconds of padded audio per batch; 120 peaked at 8.2 GiB of GPU memory, 200 at 12.9")
    ap.add_argument("--max-batch", type=int, default=64, help="most clips in one batch")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--min-duration", type=float, default=0.4)
    ap.add_argument("--max-duration", type=float, default=30.0)
    ap.add_argument("--precision", default="bf16-mixed", choices=["bf16-mixed", "16-mixed", "32"])
    ap.add_argument("--activation-checkpointing", action="store_true", help="less GPU memory, slower")
    ap.add_argument("--no-spec-augment", action="store_true")
    ap.add_argument("--vocab", default=None, help="JSON list of characters; default: read from the labels")
    ap.add_argument("--vocab-manifest", default=None, help="manifest to read the characters from; default --train")
    ap.add_argument("--min-char-count", type=int, default=1, help="leave out characters seen fewer times")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit-dev", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="cap on this process's GPU memory, for a card that also drives a desktop (default: no cap)")
    ap.add_argument("--device", default="cuda", help="'cpu' only to try the script without the GPU")
    ap.add_argument("--drop-layers", default=None, help="comma-separated encoder layers to remove, e.g. 3,7")
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume: --init is the last.ckpt of an interrupted run that had reached this step; "
                         "the learning-rate schedule continues from there (optimizer state starts fresh)")
    args = ap.parse_args()

    # A failure can leave the data workers alive and the process hanging while it holds GPU and
    # host memory. Leave hard, whatever happened.
    code = 1
    try:
        train(args)
        print("TRAINING_DONE", flush=True)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for child in multiprocessing.active_children():   # the data workers of this process only
            child.kill()
        os._exit(code)


if __name__ == "__main__":
    main()
