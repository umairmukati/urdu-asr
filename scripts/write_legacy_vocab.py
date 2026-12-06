#!/usr/bin/env python3
"""Write the legacy tokenizer / feature-extractor files next to a saved Whisper model.

The GGML and GGUF converters (whisper.cpp ``convert-h5-to-ggml.py``, transcribe.cpp
``convert-whisper.py``) read ``vocab.json``, ``added_tokens.json``, ``merges.txt`` and
``preprocessor_config.json``. transformers>=5 saves only ``tokenizer.json`` and
``processor_config.json``, so they are rebuilt here from those.
"""
import json
import sys
from pathlib import Path

from transformers import WhisperTokenizer

d = Path(sys.argv[1])
tok = WhisperTokenizer.from_pretrained(d)
base = tok.get_vocab()
added = {t: i for t, i in base.items() if i >= 50257}
vocab = {t: i for t, i in base.items() if i < 50257}
(d / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
(d / "added_tokens.json").write_text(json.dumps(added, ensure_ascii=False), encoding="utf-8")
wrote = [f"vocab.json: {len(vocab)} tokens", f"added_tokens.json: {len(added)} tokens"]

if not (d / "merges.txt").exists() and (d / "tokenizer.json").exists():
    merges = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))["model"]["merges"]
    lines = [m if isinstance(m, str) else " ".join(m) for m in merges]
    (d / "merges.txt").write_text("#version: 0.2\n" + "\n".join(lines) + "\n", encoding="utf-8")
    wrote.append(f"merges.txt: {len(lines)} merges")

if not (d / "preprocessor_config.json").exists() and (d / "processor_config.json").exists():
    cfg = json.loads((d / "processor_config.json").read_text(encoding="utf-8"))
    fe = cfg.get("feature_extractor", cfg)
    (d / "preprocessor_config.json").write_text(json.dumps(fe, indent=2), encoding="utf-8")
    wrote.append("preprocessor_config.json")
print(", ".join(wrote))
