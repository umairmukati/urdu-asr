#!/usr/bin/env python3
"""Fine-tune IBM Granite Speech 5.0 TurboCTC (Conformer encoder + CTC head) on Urdu.

Runs in its own environment (docs/REPRODUCE.md), here through scripts/capped.sh:

  GRANITE_PY=~/.cache/urdu-asr-tools/envs/granite/bin/python
  LOCK_WAIT=10800 scripts/capped.sh $GRANITE_PY scripts/fast/train_granite.py \
      --init data/raw/fast/ckpt/granite-speech-5.0-470m-turboctc --tokenizer data/fast/tokenizer_granite_bpe1024 \
      --train data/fast/train_10h.jsonl --dev data/fast/dev.jsonl --out runs/fast/granite-smoke --max-steps 300

What it does
* Loads the pre-trained checkpoint with the Urdu vocabulary (scripts/fast/make_tokenizer_granite.py).
  Every tensor is copied except the three that depend on the vocabulary, which start from random
  values: `encoder.out` (hidden -> vocabulary; the CTC head is the same tensor) and
  `encoder.out_mid.weight` (vocabulary -> hidden, the self-conditioning path after the middle
  layer). With ``--tokenizer`` omitted, ``--init`` is a folder this script wrote and is continued.
* Loss: CTC on the final layer plus ``--inter-ctc`` times CTC on the middle layer, the layer whose
  posterior is fed back into the encoder. The transformers class computes the final loss only.
* ``--drop-layers 3,7`` removes those encoder layers before training (layer cutting, numbers as
  scripts/fast/layer_scan_granite.py prints them). The saved config records the reduced count, so the
  folder reloads, continues and exports as it is. The self-conditioning step is not tied to a layer
  of the original model: transformers and the engine both place it after layer ``n // 2 - 1`` of
  however many layers the model has, so after a cut it moves to the middle of the remaining stack
  and the middle-layer loss moves with it. The two subsampling layers (0 and 1) cannot be removed.
* ``--start-step N`` resumes an interrupted run from its ``last`` folder: the learning-rate schedule
  continues at step N of ``--max-steps``, the log is appended, ``best`` keeps following the best WER
  of the whole log. The optimizer state starts fresh.
* SpecAugment on the training features (``--no-spec-augment`` switches it off): per utterance 2
  frequency masks of up to 27 of 80 mel bins and 10 time masks of up to 5 % of the utterance each.
  The masks are put on the normalised log-mel spectrogram, before the checkpoint's extractor adds
  deltas and stacks frame pairs, and are filled with the utterance's floor value (what silence
  looks like to this model). Evaluation and export use the extractor unchanged.
* Batch-norm running statistics are kept as they are (``--bn-train`` updates them); batches are
  padded and padding would leak into the statistics the engine later uses at inference.
* Every ``--eval-every`` steps the dev set is decoded greedily and scored with the benchmark's own
  normalisation. ``<out>/last`` is always written, ``<out>/best`` follows the WER; both are complete
  transformers folders (weights, config, tokenizer, feature settings) that
  scripts/fast/export_granite.py turns into a GGUF file. One JSON line per evaluation goes to
  ``<out>/dev_log.jsonl``.
"""
from __future__ import annotations

import argparse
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

from transformers import (  # noqa: E402
    GraniteSpeech5CTCConfig,
    GraniteSpeech5FeatureExtractor,
    GraniteSpeech5ForCTC,
)

SR = 16000
HOP = 160           # samples per mel frame; the encoder then stacks 2 frames and halves twice
VOCAB_BOUND = ("encoder.out.", "encoder.out_mid.", "ctc_head.")


def encoder_frames(n_samples: int, n_halvings: int = 2) -> int:
    """Output frames of the encoder for a clip (12.5 per second with the stock settings)."""
    frames = -(-(n_samples // HOP) // 2)
    for _ in range(n_halvings):
        frames //= 2
    return frames


def ctc_fits(ids: list[int], frames: int) -> bool:
    """CTC needs one frame per label and one more between equal neighbours."""
    repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return 0 < len(ids) and len(ids) + repeats <= frames


def load_feature_extractor(folder) -> GraniteSpeech5FeatureExtractor:
    """The checkpoint's log-mel settings, read from `processor_config.json` (transformers' own file).

    The pinned upstream revision also ships a `preprocessor_config.json` of its older custom-code
    release with other key names, so the file to read is named here rather than left to transformers.
    """
    p = Path(folder) / "processor_config.json"
    fe = (json.loads(p.read_text()).get("feature_extractor") or {}) if p.exists() else {}
    keys = ("num_mel_bins", "sampling_rate", "n_fft", "win_length", "hop_length", "delta_win_length",
            "logmel_floor_db", "padding_value")
    return GraniteSpeech5FeatureExtractor(**{k: fe[k] for k in keys if k in fe})


def greedy_text(tok: Tokenizer, frame_ids: torch.Tensor, blank: int = 0) -> str:
    """CTC greedy text of one clip: merge equal neighbours, drop the blank, join the pieces."""
    ids = torch.unique_consecutive(frame_ids).tolist()
    return " ".join(tok.decode([t for t in ids if t != blank]).split())


def spec_augment(logmel: torch.Tensor, frames: torch.Tensor, floor: torch.Tensor, freq_masks: int = 2,
                 freq_width: int = 27, time_masks: int = 10, time_fraction: float = 0.05) -> torch.Tensor:
    """SpecAugment on log-mel spectrograms [batch, mel bins, frames], each utterance on its own.

    ``frames`` is the true length of each utterance; nothing is masked beyond it. Frequency masks
    are up to ``freq_width`` of 80 bins wide (scaled to the number of bins), time masks up to
    ``time_fraction`` of the utterance. Masked cells get ``floor`` [batch, 1, 1].
    """
    b, n_mels, t = logmel.shape
    dev = logmel.device
    max_f = max(1, round(freq_width * n_mels / 80))
    f_w = (torch.rand(b, freq_masks, device=dev) * (max_f + 1)).floor()
    f_0 = (torch.rand(b, freq_masks, device=dev) * (n_mels - f_w + 1)).floor()
    bins = torch.arange(n_mels, device=dev)[None, None, :]
    f_mask = ((bins >= f_0[..., None]) & (bins < (f_0 + f_w)[..., None])).any(1)             # [b, mel bins]
    length = frames.to(dev).float()[:, None]
    t_w = (torch.rand(b, time_masks, device=dev) * ((time_fraction * length).floor() + 1)).floor()
    t_0 = (torch.rand(b, time_masks, device=dev) * (length - t_w + 1)).floor()
    pos = torch.arange(t, device=dev)[None, None, :]
    t_mask = ((pos >= t_0[..., None]) & (pos < (t_0 + t_w)[..., None])).any(1)               # [b, frames]
    inside = torch.arange(t, device=dev)[None, :] < length                                   # [b, frames]
    mask = (f_mask[:, :, None] | t_mask[:, None, :]) & inside[:, None, :]
    return torch.where(mask, floor.to(logmel.dtype), logmel)


def train_features(fe, wavs: list, augment: bool):
    """Features and frame mask on the GPU, as the checkpoint's extractor computes them, with
    SpecAugment between its two halves: after the log-mel normalisation, before deltas and stacking.

    The steps are those of GraniteSpeech5FeatureExtractor.__call__ / _extract_features
    (transformers 5.17); the first training batch is compared with the extractor's own output.
    """
    audio, lengths = fe._pad_clips(fe._as_mono_clips(wavs), padding="longest", max_length=None, truncation=False,
                                   pad_to_multiple_of=None)
    audio = audio.cuda()
    mel_filters = fe.mel_filters.to("cuda")
    with torch.no_grad():
        mel_frames = audio.shape[1] // fe.hop_length
        n_frames = fe.frame_stacking * -(-mel_frames // fe.frame_stacking)
        needed = (n_frames - 1) * fe.hop_length + 1
        if audio.shape[1] < needed:
            audio = F.pad(audio, (0, needed - audio.shape[1]))
        logmel = mel_filters(audio)[..., :n_frames].clamp_min_(1e-10).log10_()
        top = logmel.amax(dim=(-2, -1), keepdim=True)
        logmel = torch.maximum(logmel, top - fe.logmel_floor_db).div_(4).add_(1)
        clip_frames = torch.tensor(lengths, device="cuda") // fe.hop_length
        if augment:
            logmel = spec_augment(logmel, clip_frames, (top - fe.logmel_floor_db) / 4 + 1)
        deltas = torchaudio.functional.compute_deltas(logmel, win_length=fe.delta_win_length)
        logmel = torch.cat((logmel, deltas), dim=-2).transpose(-1, -2)
        feats = logmel.reshape(audio.shape[0], -1, fe.frame_stacking * logmel.shape[-1])
        stacked = -(-clip_frames // fe.frame_stacking)
        mask = (torch.arange(feats.shape[1], device="cuda")[None, :] < stacked[:, None]).long()
    return feats, mask


STATE_FILE = "training_state.json"       # in every saved folder: what a resumed run has to repeat


def side_files(init: str, tok_file: str) -> dict[str, bytes]:
    """Everything a model folder holds besides weights and config: tokenizer and log-mel settings.

    Read once at the start, so a run resumed into its own output folder still has them after `last`
    is replaced.
    """
    files = {"tokenizer.json": Path(tok_file).read_bytes(),
             "tokenizer_config.json": Path(tok_file).with_name("tokenizer_config.json").read_bytes()}
    for name in ("processor_config.json", "preprocessor_config.json"):
        if (Path(init) / name).exists():
            files[name] = (Path(init) / name).read_bytes()
    return files


def swap_in(tmp: Path, folder: Path) -> None:
    """Put a finished folder in place; the old one stays until the new one is there."""
    old = folder.with_name(folder.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if folder.exists():
        folder.rename(old)
    tmp.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def save_folder(model, files: dict[str, bytes], folder: Path) -> None:
    """A complete transformers folder."""
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    for name, data in files.items():
        (tmp / name).write_bytes(data)
    swap_in(tmp, folder)


def keep_layers(model, layers: list, keep: list[int], subsampling: set[int]) -> None:
    """Make the encoder run the blocks ``keep`` (positions in ``layers``) and nothing else.

    The config is updated with them, because the forward pass reads from it which blocks halve the
    frame rate and, as ``num_hidden_layers // 2``, where the self-conditioning step sits. The engine
    derives that position from the layer count in the same way.
    """
    enc = model.encoder
    enc.layers = torch.nn.ModuleList([layers[i] for i in keep])
    for cfg in (model.config.encoder_config, enc.config):
        cfg.num_hidden_layers = len(keep)
        cfg.subsample_layers = [k for k, i in enumerate(keep) if i in subsampling]


@torch.no_grad()
def greedy_batch(model, fe, tok: Tokenizer, wavs: list, amp: bool) -> list[str]:
    """Greedy CTC text of a few clips in one padded batch on the GPU."""
    f = fe(wavs, sampling_rate=SR, return_tensors="pt", device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(input_features=f["input_features"], attention_mask=f["attention_mask"]).logits
    lens = model._get_subsampling_output_length(f["attention_mask"].sum(-1)).tolist()
    best = logits.argmax(-1).cpu()
    return [greedy_text(tok, row[:n], model.config.pad_token_id) for n, row in zip(lens, best)]


class Batches(IterableDataset):
    """Endless stream of training batches, each at most ``batch_duration`` seconds after padding.

    Clips are shuffled, cut into pools, sorted by length inside a pool and packed, so a batch holds
    clips of similar length. Audio is decoded and labels are encoded in the data workers; features
    are computed on the GPU by the main process.
    """

    def __init__(self, rows, tokenizer_json, batch_duration, max_batch, seed, n_halvings, pool=2000):
        self.rows, self.tokenizer_json = rows, tokenizer_json
        self.batch_duration, self.max_batch, self.seed, self.pool = batch_duration, max_batch, seed, pool
        self.n_halvings = n_halvings
        self.tok = None

    def plan(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed * 1000003 + epoch)
        idx = list(range(len(self.rows)))
        rng.shuffle(idx)
        batches = []
        for s in range(0, len(idx), self.pool):
            cur: list[int] = []
            for i in sorted(idx[s:s + self.pool], key=lambda j: self.rows[j]["duration"]):
                d = self.rows[i]["duration"]          # ascending, so d is the longest clip of the batch
                if cur and (d * (len(cur) + 1) > self.batch_duration or len(cur) >= self.max_batch):
                    batches.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                batches.append(cur)
        rng.shuffle(batches)
        return batches

    def load(self, batch: list[int]):
        if self.tok is None:
            self.tok = Tokenizer.from_str(self.tokenizer_json)
        wavs, labels, skipped = [], [], 0
        for i in batch:
            r = self.rows[i]
            try:
                wav = load_audio(r["audio_filepath"])
            except Exception as e:                      # one unreadable file must not stop the run
                print(f"skipping {r['audio_filepath']}: {e}", flush=True)
                skipped += 1
                continue
            ids = [t for t in self.tok.encode(r["text"]).ids if t != 0]      # 0 = blank = unknown piece
            if not ctc_fits(ids, encoder_frames(len(wav), self.n_halvings)):
                skipped += 1
                continue
            wavs.append(torch.from_numpy(wav))
            labels.append(torch.tensor(ids, dtype=torch.long))
        return wavs, labels, skipped

    def __iter__(self):
        info = get_worker_info()
        wid, n = (info.id, info.num_workers) if info else (0, 1)
        epoch = 0
        while True:
            for k, batch in enumerate(self.plan(epoch)):
                if k % n == wid:
                    yield self.load(batch)
            epoch += 1


def _identity(x):
    return x


def build_model(args):
    cfg = GraniteSpeech5CTCConfig.from_pretrained(args.init)
    if args.tokenizer is None:
        tok_file = Path(args.init) / "tokenizer.json"
        model = GraniteSpeech5ForCTC.from_pretrained(args.init, config=cfg, dtype=torch.float32)
        fresh = []
    else:
        tok_file = Path(args.tokenizer) / "tokenizer.json"
        n_vocab = Tokenizer.from_file(str(tok_file)).get_vocab_size()
        cfg.vocab_size = n_vocab
        cfg.encoder_config.vocab_size = n_vocab
        model, info = GraniteSpeech5ForCTC.from_pretrained(
            args.init, config=cfg, dtype=torch.float32, ignore_mismatched_sizes=True, output_loading_info=True)
        fresh = sorted(k for k, _, _ in info["mismatched_keys"])
        other = [k for k in list(info["missing_keys"]) + list(info["unexpected_keys"]) + fresh
                 if not k.startswith(VOCAB_BOUND)]
        if other or not fresh:
            raise SystemExit(f"the starting checkpoint does not fit: {other or 'no vocabulary tensor was replaced'}")
        print(f"vocabulary {n_vocab}; new weights in: {fresh}", flush=True)
    if args.drop_layers:
        enc_cfg = model.config.encoder_config
        drop = sorted({int(x) for x in args.drop_layers.split(",")})
        n = enc_cfg.num_hidden_layers
        subsampling = set(enc_cfg.subsample_layers)
        if any(i < 0 or i >= n for i in drop) or subsampling & set(drop):
            raise SystemExit(f"cannot remove {drop}: layers are 0..{n - 1} and {sorted(subsampling)} halve the frame rate")
        keep = [i for i in range(n) if i not in drop]
        keep_layers(model, list(model.encoder.layers), keep, subsampling)
        print(f"encoder layers: {n} -> {len(keep)} (removed {drop}); self-conditioning after layer "
              f"{len(keep) // 2 - 1} of the new stack, which was layer {keep[len(keep) // 2 - 1]}", flush=True)
    if model.ctc_head.weight is not model.encoder.out.weight:
        raise SystemExit("the CTC head is not tied to encoder.out; the engine expects one tensor")
    if model.config.pad_token_id != 0:
        raise SystemExit("blank / padding id must be 0")
    return model, str(tok_file), bool(fresh)


class Runner:
    def __init__(self, args, model, tok_file, dev_rows):
        self.args, self.model, self.dev_rows = args, model, dev_rows
        self.out = Path(args.out)
        self.tok_file = tok_file
        self.tok = Tokenizer.from_file(tok_file)
        self.files = side_files(args.init, tok_file)
        self.fe = load_feature_extractor(args.init)
        enc_cfg = model.config.encoder_config
        self.mid = enc_cfg.num_hidden_layers // 2 - 1        # block whose output is self-conditioned
        self.n_halvings = len(enc_cfg.subsample_layers)
        if args.inter_ctc > 0 and self.mid < max(enc_cfg.subsample_layers):
            raise SystemExit("the middle layer comes before the last subsampling layer; use --inter-ctc 0")
        self.mid_hidden = None
        model.encoder.layers[self.mid].register_forward_hook(self._keep_mid)
        self.amp = args.precision.startswith("bf16")
        self.best = None
        log = self.out / "dev_log.jsonl"
        if args.start_step and log.exists():       # a resumed run keeps the best model found before the stop
            wers = [json.loads(l)["ctc"]["wer"] for l in open(log) if l.strip()]
            self.best = min(wers) if wers else None
        self.checked = False
        self.audio_s = 0.0
        self.train_s = 0.0
        self.skipped = 0

    def _keep_mid(self, module, inputs, output):
        self.mid_hidden = output

    def features(self, wavs):
        """Log-mel features and frame mask on the GPU, exactly as the checkpoint's own extractor makes them."""
        f = self.fe(wavs, sampling_rate=SR, return_tensors="pt", device="cuda")
        return f["input_features"], f["attention_mask"]

    def ctc(self, logits, frame_lens, targets, target_lens):
        cfg = self.model.config
        log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
        with torch.backends.cudnn.flags(enabled=False):
            return F.ctc_loss(log_probs, targets, frame_lens, target_lens, blank=cfg.pad_token_id,
                              reduction=cfg.ctc_loss_reduction, zero_infinity=cfg.ctc_zero_infinity)

    def loss(self, wavs, labels):
        if not self.checked:           # once: the features built here equal the extractor's own
            self.checked = True
            (a, am), (b, bm) = train_features(self.fe, wavs, augment=False), self.features(wavs)
            if a.shape != b.shape or not torch.equal(am, bm) or (a - b).abs().max().item() > 1e-4:
                raise SystemExit("train_features no longer matches the checkpoint's feature extractor")
        feats, mask = train_features(self.fe, wavs, augment=self.args.spec_augment)
        frame_lens = self.model._get_subsampling_output_length(mask.sum(-1))
        target_lens = torch.tensor([len(l) for l in labels], device="cuda")
        targets = torch.cat(labels).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits = self.model(input_features=feats, attention_mask=mask).logits
            final = self.ctc(logits, frame_lens, targets, target_lens)
            if self.args.inter_ctc > 0:
                inter = self.ctc(self.model.encoder.out(self.mid_hidden), frame_lens, targets, target_lens)
                total = final + self.args.inter_ctc * inter
            else:
                inter, total = None, final
        self.mid_hidden = None
        return total, final, inter

    def set_train(self):
        self.model.train()
        if not self.args.bn_train:
            for m in self.model.modules():
                if isinstance(m, torch.nn.BatchNorm1d):
                    m.eval()

    def transcribe(self, rows):
        """Greedy CTC text of each row; batches of similar length."""
        self.model.eval()
        order = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])
        texts = [""] * len(rows)
        for s in range(0, len(order), self.args.eval_batch):
            idx = order[s:s + self.args.eval_batch]
            wavs = [load_audio(rows[i]["audio_filepath"]) for i in idx]
            for i, t in zip(idx, greedy_batch(self.model, self.fe, self.tok, wavs, self.amp)):
                texts[i] = t
        self.mid_hidden = None
        return texts

    def save(self, folder: Path):
        save_folder(self.model, self.files, folder)

    def evaluate(self, step, t0):
        rec = {"step": step, "minutes": round((time.time() - t0) / 60, 1), "audio_h": round(self.audio_s / 3600, 2)}
        if self.args.start_step:
            rec["resumed_from"] = self.args.start_step
        torch.cuda.empty_cache()
        t_eval = time.time()
        hyps = self.transcribe(self.dev_rows)
        s = score([r["text"] for r in self.dev_rows], hyps, n_boot=0)
        rec["ctc"] = {k: s[k] for k in ("wer", "cer", "wer_clamped", "ins", "del")}
        with open(self.out / "dev_pred_ctc.jsonl", "w", encoding="utf-8") as f:
            for r, t in zip(self.dev_rows, hyps):
                f.write(json.dumps({"audio": r["audio_filepath"], "ref": r["text"], "hyp": t}, ensure_ascii=False) + "\n")
        rec["eval_s"] = round(time.time() - t_eval)
        t_save = time.time()
        self.save(self.out / "last")
        if self.best is None or rec["ctc"]["wer"] < self.best:
            self.best = rec["ctc"]["wer"]
            shutil.rmtree(self.out / "best.tmp", ignore_errors=True)
            shutil.copytree(self.out / "last", self.out / "best.tmp")
            swap_in(self.out / "best.tmp", self.out / "best")
            rec["best"] = True
        rec["save_s"] = round(time.time() - t_save)
        gc.collect()
        torch.cuda.empty_cache()
        with open(self.out / "dev_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("DEV", json.dumps(rec), flush=True)
        self.set_train()


def scope_memory_peak() -> float | None:
    """Peak memory in GB of the systemd scope scripts/capped.sh put this job in (all its processes)."""
    try:
        path = [l.split("::", 1)[1].strip() for l in open("/proc/self/cgroup") if l.startswith("0::")][0]
        return int(open(f"/sys/fs/cgroup{path}/memory.peak").read()) / 2**30
    except Exception:
        return None


def train(args) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.gpu_mem_gb:     # optional cap, for a card shared with a desktop
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total))
    torch.set_float32_matmul_precision("high")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, tok_file, fresh_head = build_model(args)
    # Weights go to the GPU before the data workers are forked, so the workers do not each carry a
    # copy of the model in host memory.
    model = model.cuda()
    gc.collect()
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    n_all = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_all / 1e6:.1f}M, {model.config.encoder_config.num_hidden_layers} layers; "
          f"SpecAugment {'on' if args.spec_augment else 'off'}", flush=True)

    dev_rows = [json.loads(l) for l in open(args.dev, encoding="utf-8") if l.strip()][: args.limit_dev]
    rows = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    n_before = len(rows)
    rows = [{"audio_filepath": r["audio_filepath"], "duration": r["duration"], "text": r["text"]}
            for r in rows if 0.4 <= r["duration"] <= args.max_duration]
    print(f"training clips: {len(rows)} of {n_before} ({sum(r['duration'] for r in rows) / 3600:.1f} h)", flush=True)

    run = Runner(args, model, tok_file, dev_rows)
    data = Batches(rows, Path(tok_file).read_text(encoding="utf-8"), args.batch_duration, args.max_batch,
                   args.seed + args.start_step, run.n_halvings)
    loader = DataLoader(data, batch_size=None, num_workers=args.workers, collate_fn=_identity,
                        prefetch_factor=2 if args.workers else None, persistent_workers=False)

    head = [p for n, p in model.named_parameters() if n.startswith(VOCAB_BOUND)]
    body = [p for n, p in model.named_parameters() if not n.startswith(VOCAB_BOUND)]
    # The new vocabulary layers learn faster for the whole of the run that created them, also across
    # an interruption; a later run that continues the model treats them like every other layer.
    head_mult = args.head_lr_mult if fresh_head else 1.0
    state = Path(args.init) / STATE_FILE
    if args.start_step and state.exists():
        head_mult = json.loads(state.read_text())["head_lr_mult"]
    run.files[STATE_FILE] = json.dumps({"head_lr_mult": head_mult}).encode()
    head_lr = args.lr * head_mult
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": head_lr}],
                            betas=(0.9, 0.98), weight_decay=args.weight_decay, fused=True)

    def lr_scale(step: int) -> float:              # linear warm-up, then cosine down to 1/50
        if step < args.warmup:
            return (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

    run.set_train()
    torch.cuda.reset_peak_memory_stats()
    step = args.start_step
    if step:
        print(f"resumed at step {step}, learning rate {args.lr * lr_scale(step):.2e}, vocabulary layers x{head_mult:g} "
              f"(optimizer state starts fresh)", flush=True)
    t0 = time.time()
    t_mark = time.time()
    micro = 0
    opt.zero_grad(set_to_none=True)
    for wavs, labels, skipped in loader:
        run.skipped += skipped
        if not wavs:
            continue
        total, final, inter = run.loss(wavs, labels)
        if not torch.isfinite(total):
            raise RuntimeError(f"loss is {total.item()} at step {step}")
        (total / args.grad_accum).backward()
        run.audio_s += sum(len(w) for w in wavs) / SR
        micro += 1
        if micro % args.grad_accum:
            continue
        for g, base in zip(opt.param_groups, (args.lr, head_lr)):
            g["lr"] = base * lr_scale(step)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0 or step == args.start_step + 1:
            run.train_s += time.time() - t_mark
            t_mark = time.time()
            extra = f" (final {final.item():.3f}, middle {inter.item():.3f})" if inter is not None else ""
            print(f"step {step} loss {total.item():.3f}{extra} lr {opt.param_groups[0]['lr']:.2e} "
                  f"elapsed {(time.time() - t0) / 60:.1f} min, {run.audio_s / 3600:.2f} h of audio, "
                  f"{run.audio_s / max(run.train_s, 1e-9):.0f} audio-h per hour, "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step % args.eval_every == 0 or step >= args.max_steps:
            run.train_s += time.time() - t_mark
            run.evaluate(step, t0)
            t_mark = time.time()
        if step >= args.max_steps:
            break
    peak = scope_memory_peak()
    print("SUMMARY", json.dumps({
        "steps": step - args.start_step, "audio_h": round(run.audio_s / 3600, 3),
        "train_minutes_without_eval": round(run.train_s / 60, 2),
        "audio_h_per_hour": round(run.audio_s / max(run.train_s, 1e-9), 1),
        "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "host_peak_gb_scope": None if peak is None else round(peak, 2),
        "clips_skipped": run.skipped}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="folder of the checkpoint to start from")
    ap.add_argument("--tokenizer", default=None,
                    help="folder with the new tokenizer.json; omit to continue a model written by this script")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0,
                    help="learning-rate factor for the re-initialised vocabulary layers")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-duration", type=float, default=120.0, help="seconds of audio per batch, padding included")
    ap.add_argument("--max-batch", type=int, default=64, help="clips per batch at most")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-duration", type=float, default=30.0)
    ap.add_argument("--inter-ctc", type=float, default=0.3, help="weight of the CTC loss on the middle layer")
    ap.add_argument("--no-spec-augment", dest="spec_augment", action="store_false",
                    help="train on unmasked features (default: 2 frequency and 10 time masks per utterance)")
    ap.add_argument("--drop-layers", default=None, help="comma-separated encoder layers to remove, e.g. 3,7")
    ap.add_argument("--bn-train", action="store_true", help="update batch-norm running statistics")
    ap.add_argument("--grad-checkpointing", action="store_true", help="less GPU memory, slower")
    ap.add_argument("--precision", default="bf16-mixed", choices=["bf16-mixed", "32"])
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit-dev", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="cap on this process's GPU memory, for a card that also drives a desktop (default: no cap)")
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume: --init is the `last` folder of an interrupted run that had reached this step; "
                         "the learning-rate schedule continues from there (optimizer state starts fresh)")
    args = ap.parse_args()

    # A failure inside training can leave the data workers alive and the process hanging; a hung
    # process holds GPU and host memory while the next job starts. Leave hard, whatever happened.
    code = 1
    try:
        train(args)
        print("TRAINING_DONE", flush=True)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        for p in multiprocessing.active_children():
            p.terminate()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
