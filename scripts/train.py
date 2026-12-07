#!/usr/bin/env python3
"""Full fine-tuning of Whisper on Urdu.

Full fine-tuning (not LoRA, not a frozen encoder) is used on purpose: it beat adapters and frozen
layers in every published comparison at this scale. Training windows are packed to 30 s and half of
them carry timestamp tokens
(``urdu_asr/packing.py``) so the result still works as a long-form whisper.cpp model.

  # turbo: the model that ships to Handy (fast on laptops)
  python scripts/train.py --base openai/whisper-large-v3-turbo --out runs/turbo-ur \
      --train data/manifests/train.jsonl --dev data/manifests/dev.jsonl \
      --upsample own=4 --lr 1e-5 --epochs 4 --batch 16 --grad-accum 2

  # large-v3: the most accurate 'teacher' (slower, ~1.5B params)
  python scripts/train.py --base openai/whisper-large-v3 --out runs/large-ur --lr 5e-6 ...

  # continue an interrupted run from its last checkpoint
  python scripts/train.py ... --out runs/turbo-ur --resume
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import AUDIO_EXT, corpus_factors, read_manifest  # noqa: E402
from urdu_asr.hostmem import release_freed_memory, save_file_streaming, trim_heap  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402
from urdu_asr.packing import PackConfig, PackedSpeechDataset, make_groups  # noqa: E402

MAX_LABEL_TOKENS = 448


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        # The model prepends <|startoftranscript|> itself; drop it from the labels.
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        if "attention_mask" in features[0]:
            batch["attention_mask"] = torch.tensor(np.stack([f["attention_mask"] for f in features]))
        return batch


def load_rows(path: str, upsample: dict[str, float], limit: int | None, seed: int = 0) -> list[dict]:
    """Read a manifest and repeat or thin its rows.

    A source factor (``own=4`` -> each own clip 4x; ``0.8`` -> 80 % of the clips) is multiplied by
    the row's own ``weight`` field when it has one (written by scripts/filter_labels.py: a clip
    whose label is doubtful is kept with that probability).
    """
    rows = read_manifest(path, limit=limit, seed=seed)
    rng = random.Random(seed)
    out = []
    for r in rows:
        k = upsample.get(r.get("source", ""), 1.0) * float(r.get("weight", 1.0))
        out += [r] * int(k) + ([r] if rng.random() < k - int(k) else [])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--schedule", default="linear", help="linear | cosine | constant_with_warmup")
    ap.add_argument("--spec-augment", type=float, default=0.05, help="time/feature mask probability (0 = off)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--p-single", type=float, default=0.3, help="share of windows holding one utterance")
    ap.add_argument("--p-timestamps", type=float, default=0.5, help="share of windows with timestamp targets")
    ap.add_argument("--p-cut-tail", type=float, default=0.0,
                    help="share of windows filled to 30 s with the last utterance cut off by the window edge "
                         "(teaches long-recording behaviour; forces timestamp targets for those windows)")
    ap.add_argument("--no-pack", action="store_true", help="one utterance per window, no timestamps (plain short-clip fine-tuning)")
    ap.add_argument("--p-augment", type=float, default=0.5)
    ap.add_argument("--nospeech-share", type=float, default=0.01, help="extra noise-only windows (target <|nospeech|>)")
    ap.add_argument("--noise-dir", default=None, help="folder of noise recordings mixed in as augmentation")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-workers", type=int, default=1,
                    help="data workers during validation; they run next to the training workers, "
                         "so each one adds to the memory in use")
    ap.add_argument("--upsample", action="append", default=[], help="source=factor, e.g. own=4")
    ap.add_argument("--corpus-exponent", type=float, default=1.0,
                    help="each source's share of the audio ~ hours**exponent (1 = natural mix, 0.5 = square root)")
    ap.add_argument("--eos-weight", type=float, default=1.0,
                    help="loss weight of the end-of-text token (>1 teaches the decoder to stop)")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-dev", type=int, default=None)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--optim", default="adamw_torch_fused", help="adamw_bnb_8bit saves memory on 16-24 GB GPUs")
    ap.add_argument("--push-to-hub", default=None, help="HF repo id to upload the best model to")
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="cap on this process's GPU memory, for a card that also drives a desktop (default: no cap)")
    args = ap.parse_args()

    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                              WhisperForConditionalGeneration, WhisperProcessor)

    class SlimOldCheckpoints(TrainerCallback):
        """Keep optimizer state (2 GB) only in the newest checkpoint; older ones keep their weights.

        Resuming needs the newest checkpoint only, while checkpoint averaging and best-model
        selection need just the weights of the older ones.
        """

        def on_save(self, args, state, control, **kwargs):
            ckpts = sorted(Path(args.output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
            for old in ckpts[:-1]:
                for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                    (old / name).unlink(missing_ok=True)

    class ReleaseBeforeWorkers(TrainerCallback):
        """Runs after the weights and a resumed checkpoint are loaded, just before the workers start.

        A validation pass and a checkpoint save each leave about 1 GB of freed blocks in the heap;
        those are given back as well.
        """

        def on_train_begin(self, args, state, control, **kwargs):
            release_freed_memory()

        def on_evaluate(self, args, state, control, **kwargs):
            trim_heap()

        def on_save(self, args, state, control, **kwargs):
            trim_heap()

    processor = WhisperProcessor.from_pretrained(args.base)
    processor.tokenizer.set_prefix_tokens(language="urdu", task="transcribe", predict_timestamps=False)
    # dtype must be explicit: transformers>=5 loads the checkpoint's stored dtype by default, and
    # large-v3-turbo is published in float16. Training float16 weights (no loss scaling) diverges
    # silently - the loss sits around 50 instead of ~1.
    model = WhisperForConditionalGeneration.from_pretrained(args.base, dtype=torch.float32)
    model.config.apply_spec_augment = args.spec_augment > 0
    model.config.mask_time_prob = args.spec_augment
    model.config.mask_feature_prob = args.spec_augment
    if args.dropout:
        model.config.dropout = args.dropout
        for m in model.modules():
            if hasattr(m, "dropout") and isinstance(m.dropout, float):
                m.dropout = args.dropout
    model.config.use_cache = False
    model.generation_config.language = "urdu"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config._from_model_config = False  # keep lang_to_id etc. when saved/reloaded
    assert getattr(model.generation_config, "lang_to_id", None), "base model's generation_config lacks lang_to_id"

    upsample = {k: float(v) for k, v in (s.split("=") for s in args.upsample)}
    if args.corpus_exponent != 1.0:
        hours: dict[str, float] = {}
        for r in read_manifest(args.train, limit=args.limit_train, seed=args.seed):
            hours[r.get("source", "")] = hours.get(r.get("source", ""), 0.0) + r["duration"] / 3600
        for src, k in corpus_factors(hours, args.corpus_exponent).items():
            upsample[src] = upsample.get(src, 1.0) * k
        print("corpus factors: " + ", ".join(f"{s}={upsample[s]:.2f}" for s in sorted(hours)))
    train_rows = load_rows(args.train, upsample, args.limit_train, seed=args.seed)
    dev_rows = read_manifest(args.dev, limit=args.limit_dev)
    cfg = PackConfig(p_single=args.p_single, p_timestamps=args.p_timestamps, p_augment=args.p_augment,
                     nospeech_share=args.nospeech_share, p_cut_tail=args.p_cut_tail)
    if args.no_pack:
        cfg.p_single, cfg.p_timestamps, cfg.p_edge_silence, cfg.nospeech_share, cfg.p_cut_tail = 1.0, 0.0, 0.0, 0.0, 0.0
    token_lens = [len(x) for x in processor.tokenizer([r["text"] for r in train_rows],
                                                      add_special_tokens=False).input_ids]
    # Every epoch is planned up front with a different packing, then run as one pass.
    n_epochs = max(1, math.ceil(args.epochs))
    groups = make_groups(train_rows, token_lens, cfg, epochs=n_epochs, seed=args.seed)
    if args.epochs < n_epochs:
        groups = groups[: int(len(groups) * args.epochs / n_epochs)]
    noise_files = sorted(str(p) for p in Path(args.noise_dir).rglob("*") if p.suffix.lower() in AUDIO_EXT) \
        if args.noise_dir else []
    hours = sum(r["duration"] for r in train_rows) / 3600
    print(f"train: {len(train_rows)} utterances ({hours:.1f} h, after upsampling) -> {len(groups)} windows over "
          f"{args.epochs:g} epochs ({len(groups) / max(len(train_rows) * args.epochs, 1):.2f} windows per utterance); "
          f"dev: {len(dev_rows)}; noise files: {len(noise_files)}")

    # The datasets keep their rows in numpy blocks (urdu_asr/packing.py). The lists they were built
    # from are dropped and the freed memory is given back before the data workers are forked;
    # otherwise the workers hold on to those pages for the whole run while the trainer reuses them.
    # ReleaseBeforeWorkers does the same once the weights are on the GPU.
    train_set = PackedSpeechDataset(train_rows, groups, processor, cfg, train=True, noise_files=noise_files)
    dev_set = PackedSpeechDataset(dev_rows, [[i] for i in range(len(dev_rows))], processor, cfg, train=False)
    del train_rows, dev_rows, groups, token_lens
    release_freed_memory()

    def compute_metrics(pred):
        pad = processor.tokenizer.pad_token_id
        ids = pred.label_ids
        ids[ids == -100] = pad
        preds = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        preds[preds == -100] = pad  # the Trainer pads generations from different batches with -100
        hyps = processor.tokenizer.batch_decode(preds, skip_special_tokens=True)
        refs = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        s = score(refs, hyps, n_boot=0)
        return {"wer": s["wer"], "cer": s["cer"], "cer_nospace": s["cer_nospace"], "wer_lenient": s["wer_lenient"],
                "wer_clamped": s["wer_clamped"], "ins": s["ins"], "del": s["del"],
                "empty": sum(1 for h in hyps if not h.strip())}

    cuda = torch.cuda.is_available()
    if cuda and args.gpu_mem_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total))
    bf16 = cuda and torch.cuda.is_bf16_supported()
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=args.schedule,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        num_train_epochs=1,  # the planned windows already cover every epoch
        seed=args.seed,
        max_steps=args.max_steps,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        bf16=bf16,
        fp16=cuda and not bf16,
        optim=args.optim if cuda else "adamw_torch",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=MAX_LABEL_TOKENS,
        logging_steps=25,
        report_to=["tensorboard"],
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        label_names=["labels"],
        push_to_hub=bool(args.push_to_hub),
        hub_model_id=args.push_to_hub,
        hub_private_repo=True,
    )
    eos_id, eos_weight = processor.tokenizer.eos_token_id, args.eos_weight

    class Trainer(Seq2SeqTrainer):
        """Cross-entropy with a heavier end-of-text token (training steps only, and only when asked)."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if eos_weight == 1.0 or not model.training:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            outputs = model(**inputs)
            labels = inputs["labels"].reshape(-1)
            ce = torch.nn.functional.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
                                                   labels, ignore_index=-100, reduction="none")
            w = torch.where(labels == eos_id, eos_weight, 1.0).to(ce.dtype) * (labels != -100)
            loss = (ce * w).sum() / w.sum().clamp(min=1.0)
            return (loss, outputs) if return_outputs else loss

        def get_eval_dataloader(self, eval_dataset=None):
            n, self.args.dataloader_num_workers = self.args.dataloader_num_workers, args.eval_workers
            try:
                return super().get_eval_dataloader(eval_dataset)
            finally:
                self.args.dataloader_num_workers = n

    import transformers.modeling_utils
    transformers.modeling_utils.safe_save_file = save_file_streaming   # checkpoints under the memory limit

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_set,
        eval_dataset=dev_set,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=[SlimOldCheckpoints(), ReleaseBeforeWorkers()],
    )
    trainer.train(resume_from_checkpoint=args.resume and any(Path(args.out).glob("checkpoint-*")))
    best = Path(args.out) / "best"
    model.config.use_cache = True
    trainer.save_model(best)
    processor.save_pretrained(best)
    metrics = trainer.evaluate()
    (best / "dev_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if args.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
