#!/usr/bin/env python3
"""Convert this repo's manifests into NeMo manifests for the fast (FastConformer) model.

  python scripts/fast/prepare_nemo.py --manifest data/manifests_v2/train_filtered.jsonl \
      --out data/fast/train.jsonl --corpus-exponent 0.7
  python scripts/fast/prepare_nemo.py --manifest data/manifests_v2/train_filtered.jsonl \
      --out data/fast/train_150h.jsonl --corpus-exponent 0.7 --hours 150
  python scripts/fast/prepare_nemo.py --manifest data/manifests/dev.jsonl --out data/fast/dev.jsonl

Labels get the same clean-up as the Whisper training labels (punctuation and case kept). A row's
``weight`` (written by scripts/filter_labels.py) and the corpus factor (hours ** exponent, as in
scripts/train.py) decide how many times it appears: whole copies plus one more with the
fractional part as probability. ``--hours`` then draws a random subset of that size.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.data import corpus_factors  # noqa: E402
from urdu_asr.normalize import clean_label  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus-exponent", type=float, default=1.0)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--min-s", type=float, default=0.4)
    ap.add_argument("--max-s", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for line in open(args.manifest, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        text = clean_label(r.get("text", ""))
        if not text or not (args.min_s <= r["duration"] <= args.max_s):
            continue
        rows.append({"audio_filepath": r["audio"], "duration": round(r["duration"], 3), "text": text,
                     "source": r.get("source", ""), "_w": float(r.get("weight", 1.0))})
    hours = defaultdict(float)
    for r in rows:
        hours[r["source"]] += r["duration"] * r["_w"] / 3600
    factors = corpus_factors(dict(hours), args.corpus_exponent) if args.corpus_exponent != 1.0 else {}
    out = []
    for r in rows:
        m = r.pop("_w") * factors.get(r["source"], 1.0)
        copies = int(m) + (rng.random() < m - int(m))
        out.extend([r] * copies)
    rng.shuffle(out)
    if args.hours:
        kept, total = [], 0.0
        for r in out:
            if total >= args.hours * 3600:
                break
            kept.append(r)
            total += r["duration"]
        out = kept
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = defaultdict(float)
    for r in out:
        by[r["source"]] += r["duration"] / 3600
    print(f"{args.out}: {len(out)} rows, {sum(by.values()):.1f} h", {k: round(v, 1) for k, v in sorted(by.items())})


if __name__ == "__main__":
    main()
