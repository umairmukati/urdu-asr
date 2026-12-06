#!/usr/bin/env python3
"""Which encoder layers of a GigaAM model can go? Score the dev set with each layer left out.

  GIGA_PY=~/.cache/urdu-asr-tools/envs/gigaam/.venv/bin/python
  LOCK_WAIT=14400 scripts/capped.sh $GIGA_PY scripts/fast/layer_scan_gigaam.py \
      --model runs/fast/gigaam-220m/best.ckpt --dev data/fast/dev.jsonl --remove 2 --out runs/fast/gigaam-220m/scan.json

The counterpart of scripts/fast/layer_scan_nemo.py, with the same output. For every encoder layer the
model is run without it and the dev WER recorded. With ``--remove N`` the layer whose absence hurts
least is taken out and the scan repeated on what is left, N times, because layers that are
harmless alone can matter together. Nothing is trained here; the list of layers to remove goes to
scripts/fast/train_gigaam.py --drop-layers for the recovery fine-tune. Layer numbers always refer
to the model as loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

import gigaam  # noqa: E402
from train_gigaam import transcribe  # noqa: E402


def scan(args) -> None:
    model = gigaam.load_model(args.model, fp16_encoder=False, device=args.device).float().eval()
    amp = torch.bfloat16 if args.device == "cuda" else None
    rows = [json.loads(l) for l in open(args.dev, encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    wavs = [torch.from_numpy(load_audio(r["audio_filepath"])) for r in rows]     # read once, decoded many times
    refs = [r["text"] for r in rows]
    layers = list(model.encoder.layers)

    def dev_wer(keep: list[int]) -> float:
        model.encoder.layers = torch.nn.ModuleList([layers[i] for i in keep])
        return score(refs, transcribe(model, wavs, args.batch, amp), n_boot=0)["wer"]

    keep = list(range(len(layers)))
    report = {"model": args.model, "dev_clips": len(rows), "full_wer": dev_wer(keep), "rounds": []}
    print("all layers:", report["full_wer"], flush=True)
    removed: list[int] = []
    for _ in range(args.remove):
        result = {}
        for i in keep:
            result[i] = dev_wer([k for k in keep if k != i])
            print(f"  without layer {i}: {result[i]}", flush=True)
        pick = min(result, key=result.get)
        keep.remove(pick)
        removed.append(pick)
        report["rounds"].append({"scan": result, "removed": pick, "wer_after": result[pick]})
        print(f"removed layer {pick}: dev WER {result[pick]} with {len(keep)} layers", flush=True)
    report["remove"] = removed
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("DROP_LAYERS", ",".join(str(i) for i in sorted(removed)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".ckpt file written by train_gigaam.py")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--remove", type=int, default=1, help="how many layers to pick, one at a time")
    ap.add_argument("--limit", type=int, default=300, help="dev clips used for the scan (evenly spaced)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", help="'cpu' only to try the script without the GPU")
    args = ap.parse_args()

    code = 1                # leave hard, so nothing stays behind holding GPU memory
    try:
        scan(args)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
