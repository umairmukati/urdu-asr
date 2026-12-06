#!/usr/bin/env python3
"""Fine-tune a pre-trained FastConformer (Parakeet family) on Urdu. Runs in the NeMo environment.

  NEMO_PY=~/.cache/urdu-asr-tools/transcribe.cpp/scripts/envs/parakeet/.venv/bin/python
  $NEMO_PY scripts/fast/train_nemo.py --init data/raw/fast/ckpt/parakeet-tdt_ctc-110m/parakeet-tdt_ctc-110m.nemo \
      --tokenizer data/fast/tokenizer_bpe1024 --train data/fast/train_150h.jsonl --dev data/fast/dev.jsonl \
      --out runs/fast/screen-110m --max-steps 6000

What it does
* Builds a hybrid model (TDT head + CTC head on one encoder) with the Urdu tokenizer and copies
  every tensor of the starting checkpoint whose name and shape still match: the whole encoder, and
  the parts of the decoder that do not depend on the vocabulary. With ``--tokenizer`` omitted the
  checkpoint is continued as it is (a model this script wrote).
* ``--drop-layers 3,7`` removes those encoder layers before training (layer cutting).
* Every ``--eval-every`` steps the dev set is transcribed with both heads and scored with the
  benchmark's own normalisation; ``best.nemo`` follows the TDT head's WER, ``last.nemo`` is always
  written. One JSON line per evaluation goes to ``<out>/dev_log.jsonl``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
import warnings
from pathlib import Path

# The transducer loss is compiled for the GPU by numba, which needs NVVM; the pip package
# nvidia-cuda-nvcc-cu12 ships it inside the environment.
_nvcc = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia/cuda_nvcc"
if _nvcc.is_dir():
    os.environ.setdefault("CUDA_HOME", str(_nvcc))
# Memory the allocator holds but does not use counts against the limit set by --gpu-mem-gb.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import lightning.pytorch as pl
import torch
from omegaconf import OmegaConf, open_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.metrics import score  # noqa: E402

from nemo.collections.asr.models import ASRModel, EncDecHybridRNNTCTCBPEModel  # noqa: E402


def read_nemo(path: str):
    """Config and weights of a .nemo archive without building the model it describes.

    The weights are memory-mapped from a temporary file on disk, so a 600M-parameter checkpoint
    does not sit in RAM twice (once as the old model, once as the new one).
    """
    tmp = tempfile.mkdtemp(prefix="urdu-fast-", dir=os.environ.get("TMPDIR_BIG", None))
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            name = os.path.basename(m.name)
            if name in ("model_config.yaml", "model_weights.ckpt"):
                m.name = name
                tar.extract(m, tmp, filter="data")
    cfg = OmegaConf.load(os.path.join(tmp, "model_config.yaml"))
    state = torch.load(os.path.join(tmp, "model_weights.ckpt"), map_location="cpu", mmap=True, weights_only=True)
    return cfg, state, tmp


def build_model(args) -> EncDecHybridRNNTCTCBPEModel:
    if args.tokenizer is None:
        model = ASRModel.restore_from(args.init, map_location="cpu")
    else:
        cfg, old, tmp = read_nemo(args.init)
        d_model = cfg.encoder.d_model
        with open_dict(cfg):
            cfg.tokenizer = {"dir": args.tokenizer, "type": "bpe"}
            for k in ("num_prompts", "variational_noise", "interctc"):
                cfg.pop(k, None)
            cfg.train_ds = None                                   # the checkpoint's own data settings
            cfg.test_ds = None
            cfg.validation_ds = {"manifest_filepath": None, "sample_rate": 16000, "batch_size": 16,
                                 "shuffle": False, "use_start_end_token": False}
            cfg.model_defaults = {"enc_hidden": d_model, "pred_hidden": cfg.decoder.prednet.pred_hidden,
                                  "joint_hidden": cfg.joint.jointnet.joint_hidden,
                                  "tdt_durations": [0, 1, 2, 3, 4], "num_tdt_durations": 5}
            cfg.joint.num_extra_outputs = 5
            cfg.joint.fused_batch_size = args.fused_batch
            cfg.loss = {"loss_name": "tdt", "tdt_kwargs": {"fastemit_lambda": 0.0, "clamp": -1.0,
                                                           "durations": [0, 1, 2, 3, 4], "sigma": 0.02, "omega": 0.1}}
            cfg.decoding = {"strategy": "greedy_batch", "model_type": "tdt", "durations": [0, 1, 2, 3, 4],
                            "greedy": {"max_symbols": 10}}
            cfg.aux_ctc = {"ctc_loss_weight": args.ctc_weight, "use_cer": False, "ctc_reduction": "mean_batch",
                           "decoder": {"_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                                       "feat_in": d_model, "num_classes": -1, "vocabulary": []},
                           "decoding": {"strategy": "greedy"}}
            cfg.target = "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel"
        model = EncDecHybridRNNTCTCBPEModel(cfg=cfg)
        new = model.state_dict()
        # Output layers belong to the old vocabulary even when the sizes happen to match.
        vocab_bound = ("decoder.prediction.embed.", "joint.joint_net.2.", "ctc_decoder.")
        copied = {k: v for k, v in old.items()
                  if k in new and new[k].shape == v.shape and not k.startswith(vocab_bound)}
        model.load_state_dict(copied, strict=False)
        fresh = sorted(k for k in new if k not in copied)
        enc_total = sum(1 for k in new if k.startswith("encoder."))
        enc_copied = sum(1 for k in copied if k.startswith("encoder."))
        print(f"copied {len(copied)}/{len(new)} tensors (encoder {enc_copied}/{enc_total}); new weights in: {fresh}",
              flush=True)
        del old, copied, new
        shutil.rmtree(tmp, ignore_errors=True)
        if enc_copied != enc_total:
            raise SystemExit("the encoder was not copied completely; the starting checkpoint does not fit")

    if args.drop_layers:
        drop = sorted({int(x) for x in args.drop_layers.split(",")})
        n = len(model.encoder.layers)
        keep = [i for i in range(n) if i not in drop]
        model.encoder.layers = torch.nn.ModuleList([model.encoder.layers[i] for i in keep])
        if getattr(model.encoder, "layer_drop_probs", None):
            model.encoder.layer_drop_probs = [model.encoder.layer_drop_probs[i] for i in keep]
        with open_dict(model.cfg):
            model.cfg.encoder.n_layers = len(keep)
        print(f"encoder layers: {n} -> {len(keep)} (removed {drop})", flush=True)
    return model


class DevEval(pl.Callback):
    def __init__(self, args, rows):
        self.args, self.rows = args, rows
        self.out = Path(args.out)
        self.best = None
        log = self.out / "dev_log.jsonl"
        if args.start_step and log.exists():      # a resumed run keeps the best model found before the stop
            wers = [json.loads(l)["tdt"]["wer"] for l in open(log) if l.strip()]
            self.best = min(wers) if wers else None
        self.t0 = time.time()
        self.audio_s = 0.0
        self.last_eval = -1
        self.bad_steps = 0          # optimizer steps skipped because a gradient was not finite
        self.grad_peak = 0.0        # largest gradient norm since the last log line, before clipping

    def on_train_start(self, trainer, model):
        if self.args.start_step:                  # Lightning has just built a fresh schedule
            sched = trainer.lr_scheduler_configs[0].scheduler
            # NeMo sizes the schedule from the trainer's step limit, which here is only the rest of
            # the run; the decay has to end at the last step of the whole run.
            sched.max_steps = self.args.max_steps
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(self.args.start_step):
                    sched.step()
            print(f"resumed at step {self.args.start_step}, learning rate {sched.get_last_lr()[0]:.2e}", flush=True)

    def on_before_optimizer_step(self, trainer, model, optimizer):
        # Mixed precision in bfloat16 runs without a gradient scaler, so nothing stops one
        # non-finite gradient from turning every weight into NaN. Such a step is dropped here,
        # before Lightning clips the gradients.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:      # the batch was skipped (it did not fit, or its loss was not finite)
            return
        norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])))
        if math.isfinite(norm):
            self.grad_peak = max(self.grad_peak, norm)
            return
        for g in grads:
            g.zero_()
        self.bad_steps += 1
        if self.bad_steps <= 20:
            print(f"SKIPPED the optimizer step at {trainer.global_step + self.args.start_step}: "
                  f"gradient norm {norm}", flush=True)

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        step = trainer.global_step + self.args.start_step
        self.audio_s += float(batch[1].sum()) / 16000
        if step % self.args.log_every == 0 and batch_idx % trainer.accumulate_grad_batches == 0:
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            loss = float("nan") if loss is None else float(loss)
            el = time.time() - self.t0
            print(f"step {step} loss {loss:.3f} lr {trainer.optimizers[0].param_groups[0]['lr']:.2e} "
                  f"elapsed {el/60:.1f} min, {self.audio_s/3600:.1f} h of audio, "
                  f"{self.audio_s/3600/(el/3600):.0f} audio-h per hour, "
                  f"GPU peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB, "
                  f"gradient norm up to {self.grad_peak:.1f}, skipped steps {self.bad_steps}", flush=True)
            self.grad_peak = 0.0
        if step > 0 and step != self.last_eval and (step % self.args.eval_every == 0 or step >= self.args.max_steps):
            self.last_eval = step
            self.evaluate(trainer, model, step)
            if step >= self.args.max_steps:
                # Leave here. Lightning's own shutdown copies the model and the optimizer state
                # back to host memory (about 7 GB for the 600M model) only to discard them.
                print("TRAINING_DONE", flush=True)
                sys.stderr.flush()
                os._exit(0)

    def evaluate(self, trainer, model, step):
        # A model with a non-finite weight or running statistic is neither scored nor saved: the
        # run stops, and the search continues it from the last good save.
        broken = [n for n, t in list(model.named_parameters()) + list(model.named_buffers())
                  if t.is_floating_point() and not bool(torch.isfinite(t).all())]
        if broken:
            raise RuntimeError(f"step {step}: non-finite values in {len(broken)} tensors, first {broken[:3]}; not saved")
        refs = [r["text"] for r in self.rows]
        paths = [r["audio_filepath"] for r in self.rows]
        rec = {"step": step, "minutes": round((time.time() - self.t0) / 60, 1), "audio_h": round(self.audio_s / 3600, 1)}
        if self.args.start_step:
            rec["resumed_from"] = self.args.start_step
        was_training = model.training
        torch.cuda.empty_cache()          # training leaves the GPU nearly full; decoding needs room
        t_eval = time.time()
        for head in ("rnnt", "ctc"):
            model.cur_decoder = head
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.precision.startswith("bf16")):
                hyps = model.transcribe(paths, batch_size=self.args.eval_batch, verbose=False, num_workers=2)
            if isinstance(hyps, tuple):
                hyps = hyps[0]
            texts = [h.text if hasattr(h, "text") else h for h in hyps]
            s = score(refs, texts, n_boot=0)
            name = "tdt" if head == "rnnt" else "ctc"
            rec[name] = {k: s[k] for k in ("wer", "cer", "wer_clamped", "ins", "del")}
            with open(self.out / f"dev_pred_{name}.jsonl", "w", encoding="utf-8") as f:
                for r, t in zip(self.rows, texts):
                    f.write(json.dumps({"audio": r["audio_filepath"], "ref": r["text"], "hyp": t}, ensure_ascii=False) + "\n")
        model.cur_decoder = "rnnt"
        model.train(was_training)
        for p in model.parameters():
            p.requires_grad_(True)
        rec["eval_s"] = round(time.time() - t_eval)
        t_save = time.time()
        model.save_to(str(self.out / "last.nemo"))
        if self.best is None or rec["tdt"]["wer"] < self.best:
            self.best = rec["tdt"]["wer"]
            shutil.copyfile(self.out / "last.nemo", self.out / "best.nemo")
            rec["best"] = True
        rec["save_s"] = round(time.time() - t_save)
        gc.collect()
        torch.cuda.empty_cache()
        with open(self.out / "dev_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("DEV", json.dumps(rec), flush=True)


def guard_loss(model) -> None:
    """Leave out a batch whose loss is not finite or that does not fit on the GPU; stop the run
    when 50 losses in a row are not finite."""
    inner = model.training_step
    seen = {"total": 0, "row": 0, "oom": 0}
    # NeMo's joint and loss switch their reduction off (and remap the blank) for the length of one
    # call and switch it back afterwards. A batch that fails in between leaves it off, and every
    # later batch then returns one loss per clip, which stops the run. The settings are put back.
    settings = [(m, k, getattr(m, k)) for m in model.modules() for k in ("reduction", "blank")
                if isinstance(getattr(m, k, None), (str, int, type(None))) and hasattr(m, k)]
    # Batch normalisation updates its running statistics in the forward pass, so a batch with a
    # non-finite activation spoils them even though its loss is thrown away; the model could then
    # not be saved. They are copied before each batch (34 small tensors) and put back after a
    # batch that is left out.
    stats = [t for n, t in model.named_buffers() if n.endswith(("running_mean", "running_var"))]

    def restore(kept):
        with torch.no_grad():
            for t, v in zip(stats, kept):
                t.copy_(v)

    def training_step(*a, **kw):          # Lightning looks at the signature to decide what to pass
        batch = a[0] if a else kw["batch"]
        kept = [t.detach().clone() for t in stats]
        try:
            out = inner(*a, **kw)
        except torch.OutOfMemoryError:
            # One clip with very many tokens can need more than the GPU limit; the run goes on without it.
            seen["oom"] += 1
            if seen["oom"] > 200:
                raise
            for m, k, v in settings:
                setattr(m, k, v)
            restore(kept)
            torch.cuda.empty_cache()
            if seen["oom"] <= 20:
                print(f"SKIPPED a batch that did not fit on the GPU: {batch[1].numel()} clips, longest "
                      f"{float(batch[1].max()) / 16000:.1f} s, most tokens {int(batch[3].max())}", flush=True)
            return None
        loss = out["loss"] if isinstance(out, dict) else out
        if loss is None or bool(torch.isfinite(loss).all()):
            seen["row"] = 0
            return out
        seen["total"] += 1
        seen["row"] += 1
        restore(kept)
        if seen["total"] <= 20:
            sec = (batch[1].float() / 16000).tolist()
            tok = batch[3].tolist()
            tight = min(s * 12.5 / max(t, 1) for s, t in zip(sec, tok))
            print(f"SKIPPED a batch: loss {float(loss)}, {len(sec)} clips of {min(sec):.1f}-{max(sec):.1f} s, "
                  f"{min(tok)}-{max(tok)} tokens, fewest encoder frames per token {tight:.2f}", flush=True)
        if seen["row"] >= 50:
            raise RuntimeError("the loss was not finite for 50 batches in a row")
        return None

    model.training_step = training_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help=".nemo checkpoint to start from")
    ap.add_argument("--tokenizer", default=None, help="tokenizer folder; omit to continue a model written by this script")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-duration", type=float, default=300.0, help="seconds of audio per batch")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-duration", type=float, default=30.0)
    ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--fused-batch", type=int, default=4, help="joint network sub-batch (memory)")
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--drop-layers", default=None, help="comma-separated encoder layers to remove, e.g. 3,7")
    ap.add_argument("--concat", action="store_true", help="join clips into longer training examples")
    ap.add_argument("--noise", default=None, help="NeMo manifest of noise recordings to mix in")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-dev", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume: --init is the last.nemo of an interrupted run that had reached this step; "
                         "the learning-rate schedule continues from there (optimizer state starts fresh)")
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="cap on this process's GPU memory, for a card that also drives a desktop (default: no cap)")
    args = ap.parse_args()

    pl.seed_everything(args.seed)
    if args.gpu_mem_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total))
    torch.set_float32_matmul_precision("high")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model = build_model(args)
    # Weights go to the GPU before the data workers are forked, so the workers do not each carry a
    # copy of the model in host memory.
    model = model.cuda()
    gc.collect()
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_all/1e6:.1f}M (encoder {n_enc/1e6:.1f}M, {len(model.encoder.layers)} layers)", flush=True)

    train_ds = {
        "use_lhotse": True, "manifest_filepath": args.train, "sample_rate": 16000, "text_field": "text",
        "batch_duration": args.batch_duration, "quadratic_duration": 30.0, "batch_size": None,
        "use_bucketing": True, "num_buckets": 20, "bucket_buffer_size": 10000, "shuffle_buffer_size": 5000,
        "shuffle": True, "seed": "trng", "num_workers": args.workers, "pin_memory": True,
        "min_duration": 0.4, "max_duration": args.max_duration, "is_tarred": False,
    }
    if args.concat:
        # The clips' token lists are kept apart and joined when the batch is built; merging the
        # supervisions would turn the already tokenized labels into text.
        train_ds.update({"concatenate_samples": True, "concatenate_gap_seconds": 0.3,
                         "concatenate_duration_factor": 1.0, "concatenate_merge_supervisions": False})
    if args.noise:
        train_ds.update({"noise_path": args.noise, "noise_snr": [5.0, 30.0], "noise_mix_prob": 0.25})
    with open_dict(model.cfg):
        model.cfg.train_ds = OmegaConf.create(train_ds)
        model.cfg.optim = OmegaConf.create({
            "name": "adamw", "lr": args.lr, "betas": [0.9, 0.98], "weight_decay": args.weight_decay,
            # One tensor at a time: the default update builds temporaries the size of the whole
            # model on the GPU (2.4 GB for the 600M model).
            "foreach": False,
            "sched": {"name": "CosineAnnealing", "warmup_steps": args.warmup, "min_lr": args.lr / 50,
                      "max_steps": args.max_steps}})
    rows = [json.loads(l) for l in open(args.dev, encoding="utf-8")][: args.limit_dev]
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, max_steps=args.max_steps - args.start_step, precision=args.precision,
        accumulate_grad_batches=args.grad_accum, gradient_clip_val=1.0, enable_checkpointing=False, logger=False,
        use_distributed_sampler=False, enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=0,
        callbacks=[DevEval(args, rows)], max_epochs=-1)
    # After an error Lightning "tears down": it copies the model and the optimizer state back to
    # host memory (about 7 GB for the 600M model), which trips the memory limit and hides the
    # error. This process exits right after training either way, so the teardown is skipped.
    trainer._teardown = lambda: None
    model.set_trainer(trainer)
    guard_loss(model)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_optimization(model.cfg.optim)
    # A failure inside training can leave the data workers alive and the process hanging; a hung
    # process holds GPU and host memory while the next job starts. Leave hard, whatever happened.
    code = 1
    try:
        trainer.fit(model)
        print("TRAINING_DONE", flush=True)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
