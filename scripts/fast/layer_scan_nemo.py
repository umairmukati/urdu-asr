#!/usr/bin/env python3
"""Which encoder layers can go? Score the dev set with each layer left out (NeMo environment).

  $NEMO_PY scripts/fast/layer_scan_nemo.py --model runs/fast/full-600m/best.nemo --dev data/fast/dev.jsonl \
      --remove 2 --out runs/fast/full-600m/scan.json

For every encoder layer the model is run without it and the dev WER recorded. With ``--remove N``
the layer whose absence hurts least is taken out and the scan repeated on what is left, N times,
because layers that are harmless alone can matter together. Nothing is trained here; the list of
layers to remove goes to scripts/fast/train_nemo.py --drop-layers for the recovery fine-tune.
Layer numbers always refer to the model as loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_nvcc = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia/cuda_nvcc"
if _nvcc.is_dir():
    os.environ.setdefault("CUDA_HOME", str(_nvcc))

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.metrics import score  # noqa: E402

from nemo.collections.asr.models import ASRModel  # noqa: E402


def dev_wer(model, rows, batch: int) -> float:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hyps = model.transcribe([r["audio_filepath"] for r in rows], batch_size=batch, verbose=False)
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    texts = [h.text if hasattr(h, "text") else h for h in hyps]
    return score([r["text"] for r in rows], texts, n_boot=0)["wer"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--remove", type=int, default=1, help="how many layers to pick, one at a time")
    ap.add_argument("--limit", type=int, default=300, help="dev clips used for the scan (evenly spaced)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = ASRModel.restore_from(args.model, map_location="cuda").eval()
    rows = [json.loads(l) for l in open(args.dev, encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    layers = list(model.encoder.layers)
    probs = getattr(model.encoder, "layer_drop_probs", None)

    def use(keep: list[int]) -> None:
        model.encoder.layers = torch.nn.ModuleList([layers[i] for i in keep])
        if probs:
            model.encoder.layer_drop_probs = [probs[i] for i in keep]

    keep = list(range(len(layers)))
    report = {"model": args.model, "dev_clips": len(rows), "full_wer": dev_wer(model, rows, args.batch), "rounds": []}
    print("all layers:", report["full_wer"], flush=True)
    removed: list[int] = []
    for _ in range(args.remove):
        scan = {}
        for i in keep:
            use([k for k in keep if k != i])
            scan[i] = dev_wer(model, rows, args.batch)
            print(f"  without layer {i}: {scan[i]}", flush=True)
        pick = min(scan, key=scan.get)
        keep.remove(pick)
        removed.append(pick)
        report["rounds"].append({"scan": scan, "removed": pick, "wer_after": scan[pick]})
        print(f"removed layer {pick}: dev WER {scan[pick]} with {len(keep)} layers", flush=True)
    report["remove"] = removed
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("DROP_LAYERS", ",".join(str(i) for i in sorted(removed)))


if __name__ == "__main__":
    main()
