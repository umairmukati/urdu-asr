#!/usr/bin/env python3
"""Train the SentencePiece vocabulary of the fast model on the training labels (NeMo environment).

  $NEMO_PY scripts/fast/make_tokenizer_nemo.py --manifest data/fast/train.jsonl --out data/fast/tokenizer_bpe1024

1,024 BPE pieces over Urdu and Latin letters: the encoder emits one frame per 80 ms, which is too
coarse for single characters with a CTC head (arXiv 2305.05084).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--coverage", type=float, default=1.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = sorted({json.loads(l)["text"] for l in open(args.manifest, encoding="utf-8")})
    corpus = out / "text_corpus.txt"
    corpus.write_text("\n".join(texts) + "\n", encoding="utf-8")
    create_spt_model(data_file=str(corpus), vocab_size=args.vocab_size, sample_size=-1, do_lower_case=False,
                     tokenizer_type="bpe", output_dir=str(out), character_coverage=args.coverage)
    corpus.unlink()
    print(f"{len(texts)} distinct sentences -> {out}")


if __name__ == "__main__":
    main()
