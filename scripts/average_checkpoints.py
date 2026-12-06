#!/usr/bin/env python3
"""Average the weights of several checkpoints of ONE training run into a single model.

Averaging the last few checkpoints of a run is a cheap, reliable gain for fine-tuned Whisper
(arXiv 2611.18653: three averaged checkpoints beat the best single one; averaging across
different runs or towards the base model did not help). Always compare the result with the single
best checkpoint on the dev set before shipping it.

  python scripts/average_checkpoints.py runs/turbo-ur/checkpoint-9000 runs/turbo-ur/checkpoint-10000 \
      runs/turbo-ur/checkpoint-11000 --out runs/turbo-ur/avg3
"""
from __future__ import annotations

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--processor", default=None, help="folder with tokenizer/processor files (default: <run>/best)")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="one weight per checkpoint (default: equal), e.g. --weights 0.5 0.5")
    args = ap.parse_args()
    n = len(args.checkpoints)
    weights = args.weights or [1.0 / n] * n
    if len(weights) != n or abs(sum(weights) - 1.0) > 1e-6:
        raise SystemExit("--weights needs one value per checkpoint, summing to 1")

    # One tensor at a time: whole checkpoints side by side (3.2 GB each, twice that in float64)
    # do not fit under the 8 GB limit of scripts/capped.sh.
    avg: dict[str, torch.Tensor] = {}
    with ExitStack() as stack:
        files = [stack.enter_context(safe_open(str(Path(c) / "model.safetensors"), "pt")) for c in args.checkpoints]
        keys = list(files[0].keys())
        for ckpt, f in zip(args.checkpoints, files):
            if set(f.keys()) != set(keys):
                raise SystemExit(f"{ckpt}: tensor names differ from the first checkpoint")
        for k in keys:
            v = files[0].get_tensor(k)
            if v.is_floating_point():
                acc = weights[0] * v.to(torch.float64)
                for f, w in zip(files[1:], weights[1:]):
                    acc += w * f.get_tensor(k).to(torch.float64)
                avg[k] = acc.to(torch.float32)
            else:
                avg[k] = v

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(avg, str(out / "model.safetensors"), metadata={"format": "pt"})
    first = Path(args.checkpoints[0])
    extras = Path(args.processor) if args.processor else first.parent / "best"
    for src in (first, extras):
        if not src.is_dir():
            continue
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                     "processor_config.json", "preprocessor_config.json"):
            if (src / name).exists() and not (out / name).exists():
                shutil.copy(src / name, out / name)
    print(f"combined {n} checkpoints with weights {weights} -> {out}")


if __name__ == "__main__":
    main()
