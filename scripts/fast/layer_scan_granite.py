#!/usr/bin/env python3
"""Which encoder layers of a Granite TurboCTC model can go? Score the dev set with each layer left out.

  GRANITE_PY=~/.cache/urdu-asr-tools/envs/granite/bin/python
  LOCK_WAIT=10800 scripts/capped.sh $GRANITE_PY scripts/fast/layer_scan_granite.py \
      --model runs/fast/granite/best --dev data/fast/dev.jsonl --remove 2 --out runs/fast/granite/scan.json

The counterpart of scripts/fast/layer_scan_nemo.py, with the same output. For every encoder layer the
model is run without it and the dev WER recorded. With ``--remove N`` the layer whose absence hurts
least is taken out and the scan repeated on what is left, N times, because layers that are
harmless alone can matter together. Nothing is trained here; the list of layers to remove goes to
scripts/fast/train_granite.py --drop-layers for the recovery fine-tune. Layer numbers always refer
to the model as loaded.

Two things are particular to this model:

* Self-conditioning. After the middle layer the model adds its own CTC posterior to the hidden
  states. Neither transformers nor Handy's engine stores where: both use layer ``n // 2 - 1`` of
  the layers present. Every candidate is therefore scored with the step where a model of its size
  has it (14 layers: after the 7th remaining one), which is how the cut model will run after
  export. Removing a layer from the first half moves the step one original layer later.
* Layers 0 and 1 halve the frame rate. They are scored like the others (without one of them the
  model runs at twice the frame rate) but never picked: the result would be slower, not faster.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GraniteSpeech5ForCTC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

from train_granite import greedy_batch, keep_layers, load_feature_extractor  # noqa: E402


def scan(args) -> None:
    model = GraniteSpeech5ForCTC.from_pretrained(args.model, dtype=torch.float32).cuda().eval()
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    fe = load_feature_extractor(args.model)
    rows = [json.loads(l) for l in open(args.dev, encoding="utf-8") if l.strip()]
    rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    rows.sort(key=lambda r: r["duration"])                            # batches of similar length
    wavs = [load_audio(r["audio_filepath"]) for r in rows]            # read once, decoded many times
    refs = [r["text"] for r in rows]
    layers = list(model.encoder.layers)
    subsampling = set(model.config.encoder_config.subsample_layers)

    def dev_wer(keep: list[int]) -> float:
        keep_layers(model, layers, keep, subsampling)
        hyps: list[str] = []
        for s in range(0, len(wavs), args.batch):
            hyps += greedy_batch(model, fe, tok, wavs[s:s + args.batch], amp=True)
        return score(refs, hyps, n_boot=0)["wer"]

    keep = list(range(len(layers)))
    report = {"model": args.model, "dev_clips": len(rows), "full_wer": dev_wer(keep), "rounds": []}
    print("all layers:", report["full_wer"], flush=True)
    removed: list[int] = []
    for _ in range(args.remove):
        result = {}
        for i in keep:
            result[i] = dev_wer([k for k in keep if k != i])
            note = " (halves the frame rate, not a candidate)" if i in subsampling else ""
            print(f"  without layer {i}: {result[i]}{note}", flush=True)
        pick = min((i for i in result if i not in subsampling), key=result.get)
        keep.remove(pick)
        removed.append(pick)
        report["rounds"].append({"scan": result, "removed": pick, "wer_after": result[pick]})
        print(f"removed layer {pick}: dev WER {result[pick]} with {len(keep)} layers, self-conditioning after "
              f"layer {keep[len(keep) // 2 - 1]}", flush=True)
    report["remove"] = removed
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("DROP_LAYERS", ",".join(str(i) for i in sorted(removed)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model folder written by train_granite.py")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--remove", type=int, default=1, help="how many layers to pick, one at a time")
    ap.add_argument("--limit", type=int, default=300, help="dev clips used for the scan (evenly spaced)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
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
