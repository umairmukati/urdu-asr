#!/usr/bin/env python3
"""Score one or more Whisper models on one or more Urdu test manifests (ad-hoc checks).

For numbers that are compared between models, use scripts/benchmark.py: it runs the frozen
benchmark with one fixed protocol.

  python scripts/evaluate.py \
     --model openai/whisper-large-v3 --model openai/whisper-large-v3-turbo \
     --model kingabzpro/whisper-large-v3-turbo-urdu --model runs/turbo-ur/best \
     --test data/manifests/test_fleurs.jsonl --test data/manifests/test_cv.jsonl

Writes predictions per (model, test set) and appends to results/results.md so
every model ever trained is compared on exactly the same audio.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import read_manifest  # noqa: E402
from urdu_asr.decode import load_whisper, transcribe_whisper  # noqa: E402
from urdu_asr.metrics import RESULT_COLUMNS, result_cells, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--test", action="append", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="random subset per test set (quick checks)")
    ap.add_argument("--no-lang-hint", action="store_true", help="let Whisper auto-detect the language")
    ap.add_argument("--fallback", action="store_true",
                    help="temperature fallback on repetition loops (default: plain greedy, like most papers)")
    ap.add_argument("--tag", default="", help="suffix for the model name in the results table")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "results.md"
    if not table.exists():
        cols = ["date", "model", "test set", *RESULT_COLUMNS, "lang hint", "beams", "sec"]
        table.write_text("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")

    for model_id in args.model:
        model, processor = load_whisper(model_id, device)
        for test in args.test:
            rows = read_manifest(test, limit=args.limit)
            t0 = time.time()
            hyps = transcribe_whisper(model, processor, rows, args.batch, args.beams,
                                      None if args.no_lang_hint else "ur", fallback=args.fallback)
            secs = round(time.time() - t0, 1)
            s = score([r["text"] for r in rows], hyps)
            name = model_id + (" +fallback" if args.fallback else "") + (f" {args.tag}" if args.tag else "")
            tag = f"{name.replace('/', '__').replace(' ', '_')}__{Path(test).stem}"
            with open(out_dir / f"pred_{tag}.jsonl", "w", encoding="utf-8") as f:
                for r, h in zip(rows, hyps):
                    f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
            cells = [str(dt.date.today()), name, Path(test).stem, *result_cells(s),
                     str(not args.no_lang_hint), str(args.beams), str(secs)]
            with open(table, "a", encoding="utf-8") as f:
                f.write("| " + " | ".join(cells) + " |\n")
            print(json.dumps({"model": name, "test": Path(test).stem, **s, "seconds": secs}, ensure_ascii=False))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
