#!/usr/bin/env python3
"""Build a tiny, randomly initialised Whisper with the REAL large-v3 tokenizer, offline.

Used only for CPU smoke tests of the pipeline (training, evaluation, export to
whisper.cpp). The tokenizer is rebuilt from the vocabulary shipped inside the
``openai-whisper`` pip package, the same way OpenAI's checkpoints were converted
for Hugging Face, so token ids and special tokens match the real models.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import whisper
import whisper.tokenizer as wt
from transformers import (WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration,
                          WhisperProcessor, WhisperTokenizer)
from transformers.convert_slow_tokenizer import TikTokenConverter


def build_tokenizer(out: Path) -> WhisperTokenizer:
    tik = os.path.join(os.path.dirname(whisper.__file__), "assets", "multilingual.tiktoken")
    vocab, merges = TikTokenConverter(vocab_file=tik).extract_vocab_merges_from_model(tik)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    with open(out / "merges.txt", "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for a, b in merges:
            f.write(f"{a} {b}\n")
    enc = wt.get_encoding("multilingual", num_languages=100)
    specials = [t for t, _ in sorted(enc._special_tokens.items(), key=lambda kv: kv[1])]
    tok = WhisperTokenizer(str(out / "vocab.json"), str(out / "merges.txt"),
                           unk_token="<|endoftext|>", bos_token="<|endoftext|>",
                           eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": specials[1:]})
    assert tok.convert_tokens_to_ids("<|ur|>") == enc._special_tokens["<|ur|>"], "token ids do not match Whisper"
    assert len(tok) == enc.n_vocab
    return tok


def main(out_dir: str) -> None:
    out = Path(out_dir)
    tok = build_tokenizer(out / "_tok")
    cfg = WhisperConfig(
        vocab_size=len(tok), num_mel_bins=128, d_model=64, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128,
        max_source_positions=1500, max_target_positions=448,
        decoder_start_token_id=tok.convert_tokens_to_ids("<|startoftranscript|>"),
        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
    )
    model = WhisperForConditionalGeneration(cfg)
    gc = model.generation_config
    gc.decoder_start_token_id = cfg.decoder_start_token_id
    gc.eos_token_id = gc.pad_token_id = tok.eos_token_id
    gc.no_timestamps_token_id = tok.convert_tokens_to_ids("<|notimestamps|>")
    gc.lang_to_id = {f"<|{c}|>": tok.convert_tokens_to_ids(f"<|{c}|>") for c in wt.LANGUAGES}
    gc.task_to_id = {"transcribe": tok.convert_tokens_to_ids("<|transcribe|>"),
                     "translate": tok.convert_tokens_to_ids("<|translate|>")}
    gc.is_multilingual = True
    gc.max_length = 448
    gc._from_model_config = False  # otherwise transformers ignores lang_to_id on reload
    model.generation_config = gc
    fe = WhisperFeatureExtractor(feature_size=128)
    WhisperProcessor(feature_extractor=fe, tokenizer=tok).save_pretrained(out)
    model.save_pretrained(out, safe_serialization=True)
    print(f"tiny whisper written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-whisper")
