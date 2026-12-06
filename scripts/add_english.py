#!/usr/bin/env python3
"""Add rights-clear English speech to a training list, so a fine-tuned model keeps its English.

  python scripts/add_english.py --train data/manifests_clean/train_filtered.jsonl \
      --out data/manifests_clean/train_filtered_en.jsonl

The English rows are the train split of FLEURS en_us (CC-BY-4.0, 7.5 h), written with ``lang: en``
and the source ``fleurs_en``; the trainer packs each source by itself and gives English windows the
English language token. Sentences that also occur in the English probe (FLEURS en_us test) or in
the en_us validation split are left out. Without any English, a Whisper model fine-tuned on Urdu
alone went from 4.9 to 21.9 % WER on English (docs/ACCURATE_MODEL_DESIGN.md, section 9).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import load_fleurs  # noqa: E402
from urdu_asr.normalize import normalize_for_eval  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw")
    args = ap.parse_args()
    utts = list(load_fleurs(args.raw, "en_us"))
    held_out = {normalize_for_eval(u.text) for u in utts if u.split != "train"}
    kept = [u for u in utts if u.split == "train" and normalize_for_eval(u.text) not in held_out
            and 0.4 <= u.duration <= 30.0 and u.text.strip()]
    n_train = sum(1 for u in utts if u.split == "train")
    with open(args.train, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(lines)
        for u in kept:
            f.write(json.dumps({"audio": u.audio, "text": u.text.strip(), "source": "fleurs_en", "split": "train",
                                "license": u.license, "speaker": u.speaker, "duration": round(u.duration, 3),
                                "lang": "en", "rec": "", "seg": 0, "extra": u.extra}, ensure_ascii=False) + "\n")
    hours = sum(u.duration for u in kept) / 3600
    print(f"{len(lines)} rows of {args.train} + {len(kept)} English rows ({hours:.2f} h; "
          f"{n_train - len(kept)} of the train split left out) -> {args.out}")


if __name__ == "__main__":
    main()
