#!/usr/bin/env python3
"""Train the Urdu vocabulary of the Granite TurboCTC candidate as a Hugging Face `tokenizer.json`.

  GRANITE_PY=~/.cache/urdu-asr-tools/envs/granite/bin/python
  NO_LOCK=1 scripts/capped.sh $GRANITE_PY scripts/fast/make_tokenizer_granite.py \
      --manifest data/fast/train.jsonl --out data/fast/tokenizer_granite_bpe1024

The engine's Granite converter (transcribe.cpp scripts/convert-granite5_ctc.py) reads the vocabulary
from `tokenizer.json`, not from a SentencePiece model, and accepts two layouts only. This writes the
SentencePiece-style one, the layout of the engine-validated `-nc` checkpoint:

* BPE over whole words marked with U+2581, 1,024 entries with contiguous ids;
* id 0 is `<unk>`, the only added (special) token. It is the CTC blank, the padding id and the
  unknown piece at once, so a character outside the alphabet encodes to 0 and the trainer drops it
  from the labels;
* decoder `Replace(U+2581 -> space)`, which is what makes the converter pick the "bpe" flavour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BLANK = "<unk>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--alphabet", type=int, default=150,
                    help="most frequent characters kept as single pieces; the rest become <unk>")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = sorted({json.loads(l)["text"] for l in open(args.manifest, encoding="utf-8")})

    tok = Tokenizer(models.BPE(unk_token=BLANK))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, special_tokens=[BLANK],
                                  limit_alphabet=args.alphabet, show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))

    vocab = tok.get_vocab()
    if vocab[BLANK] != 0 or sorted(vocab.values()) != list(range(len(vocab))):
        raise SystemExit("vocabulary is not contiguous with the blank at id 0")
    if len(vocab) != args.vocab_size:
        raise SystemExit(f"got {len(vocab)} pieces, wanted {args.vocab_size}")
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "backend": "tokenizers", "model_max_length": 1000000000000000019884624838656,
        "pad_token": BLANK, "unk_token": BLANK, "padding": True,
        "processor_class": "GraniteSpeech5Processor", "tokenizer_class": "ParakeetTokenizer"}, indent=2) + "\n")

    # Report what the 12.5 frames per second of the encoder have to carry.
    sample = texts[:: max(1, len(texts) // 20000)]
    enc = tok.encode_batch(sample)
    n_tok = sum(len(e.ids) for e in enc)
    n_unk = sum(e.ids.count(0) for e in enc)
    n_chr = sum(len(t) for t in sample)
    print(f"{len(texts)} distinct sentences -> {out}: {len(vocab)} pieces, "
          f"{n_chr / n_tok:.2f} characters per piece, {100 * n_unk / n_tok:.4f}% unknown pieces")


if __name__ == "__main__":
    main()
