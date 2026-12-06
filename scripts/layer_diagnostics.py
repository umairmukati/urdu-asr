#!/usr/bin/env python3
"""Where in the network did fine-tuning put its work? Three inference-only measurements.

  python scripts/layer_diagnostics.py --tuned runs/turbo-ur-v1/best --rows data/manifests/dev.jsonl

1. **Swap** (arXiv 2610.18192). Stock weights are put back into encoder layers 0..k of the
   fine-tuned model, for every k, and the dev set is decoded. If WER does not move until k = 10,
   the first ten layers are functionally unchanged and could be frozen in the next run. Stock
   encoder + tuned decoder and tuned encoder + stock decoder are scored too.
2. **Leave one layer out** (arXiv 2609.27980). Each encoder layer is skipped in turn. Layers whose
   removal costs nothing are candidates for a smaller model; layers whose removal is costly are
   where the Urdu-specific work sits.
3. **Drift** (arXiv 2609.17981). Linear CKA between the stock and the fine-tuned encoder's hidden
   states at every layer (1 = unchanged). A similarity score alone does not prove a layer behaves
   the same (arXiv 2603.01502), which is why 1 and 2 decode.

Decoding is plain greedy on purpose: a layer change that causes repetition loops should show, and
the gap between WER and clamped WER reports it. The dev set is used, never the benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.data import read_manifest  # noqa: E402
from urdu_asr.decode import load_whisper, transcribe_whisper  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return float((y.T @ x).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


def pooled_states(model, processor, rows: list[dict], batch: int) -> list[torch.Tensor]:
    """Time-mean of every encoder layer's output over the speech part of each clip: [layers+1] x (N, D)."""
    out = None
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        audios = [load_audio(r["audio"]) for r in chunk]
        feats = processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            hs = model.model.encoder(feats.input_features.to(model.device, model.dtype),
                                     output_hidden_states=True).hidden_states
        frames = [max(1, min(1500, len(a) // 320)) for a in audios]  # 20 ms per encoder frame
        pooled = [torch.stack([h[i, :n].float().mean(0) for i, n in enumerate(frames)]).cpu() for h in hs]
        out = pooled if out is None else [torch.cat([a, b]) for a, b in zip(out, pooled)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stock", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--rows", default="data/manifests/dev.jsonl")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--language", default="ur")
    ap.add_argument("--out", default=None, help="default: results/diagnostics/<tuned name>.json")
    ap.add_argument("--skip", default="", help="comma list of: swap, leave_one_out, drift")
    args = ap.parse_args()

    rows = read_manifest(args.rows, limit=args.limit, seed=0)
    refs = [r["text"] for r in rows]
    stock, processor = load_whisper(args.stock)
    tuned, _ = load_whisper(args.tuned)
    enc_t, enc_s = tuned.model.encoder, stock.model.encoder
    n = len(enc_t.layers)
    assert n == len(enc_s.layers), "stock and tuned models differ in depth"
    skip = set(filter(None, args.skip.split(",")))

    def wer(model) -> dict:
        s = score(refs, transcribe_whisper(model, processor, rows, batch=args.batch, language=args.language),
                  n_boot=0)
        return {"wer": s["wer"], "wer_clamped": s["wer_clamped"], "ins": s["ins"]}

    res = {"stock": args.stock, "tuned": args.tuned, "rows": args.rows, "n": len(rows), "encoder_layers": n,
           "full": {"tuned": wer(tuned), "stock": wer(stock)}}
    print(f"tuned {res['full']['tuned']}  stock {res['full']['stock']}", flush=True)

    if "swap" not in skip:
        # whole encoder / whole decoder first
        tuned.model.encoder, stock.model.encoder = enc_s, enc_t
        res["halves"] = {"stock_encoder_tuned_decoder": wer(tuned), "tuned_encoder_stock_decoder": wer(stock)}
        tuned.model.encoder, stock.model.encoder = enc_t, enc_s
        print(f"halves {res['halves']}", flush=True)
        original = list(enc_t.layers)
        res["swap"] = []
        for k in range(n):  # stock weights in layers 0..k, cumulatively
            enc_t.layers[k] = enc_s.layers[k]
            res["swap"].append({"stock_layers": f"0..{k}", **wer(tuned)})
            print(f"swap {res['swap'][-1]}", flush=True)
        for k in range(n):
            enc_t.layers[k] = original[k]

    if "leave_one_out" not in skip:
        res["leave_one_out"] = {}
        for name, enc in (("tuned", enc_t), ("stock", enc_s)):
            model, layers = (tuned if name == "tuned" else stock), list(enc.layers)
            res["leave_one_out"][name] = []
            for k in range(n):
                enc.layers = torch.nn.ModuleList(layers[:k] + layers[k + 1:])
                res["leave_one_out"][name].append({"removed": k, **wer(model)})
                print(f"leave-one-out {name} {res['leave_one_out'][name][-1]}", flush=True)
            enc.layers = torch.nn.ModuleList(layers)

    if "drift" not in skip:
        a = pooled_states(stock, processor, rows, args.batch)
        b = pooled_states(tuned, processor, rows, args.batch)
        res["drift_cka"] = [round(linear_cka(x, y), 4) for x, y in zip(a, b)]  # index 0 = input to layer 0
        print(f"CKA stock vs tuned per layer: {res['drift_cka']}", flush=True)

    out = Path(args.out or f"results/diagnostics/{Path(args.tuned).parent.name or Path(args.tuned).name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
