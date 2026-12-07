#!/usr/bin/env python3
"""English WER of a Whisper checkpoint on speech from outside its training corpora.

  python scripts/english_check.py --model runs/turbo-ur-clean-en/blend50 --name ours-turbo-rights-clear

The English probe of scripts/probes.py is FLEURS en_us test. Once FLEURS en_us train is in the
training list (scripts/add_english.py) that probe is the same kind of recording as the training
data, so it flatters the model. This check uses 500 utterances of LibriSpeech test-clean
(CC-BY-4.0, read audiobooks), which no model here is trained on. Decoding as in the probe: English
language token, greedy with temperature fallback. One line per model in results/english_check.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.decode import load_whisper, transcribe_whisper  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402


def librispeech_rows(root: Path, n: int, seed: int = 0) -> list[dict]:
    rows = []
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt, text = line.split(" ", 1)
            rows.append({"id": utt, "audio": str(trans.parent / f"{utt}.flac"), "text": text.lower()})
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    for r in rows:
        r["duration"] = round(sf.info(r["audio"]).duration, 2)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--root", default="data/raw/eval/librispeech/LibriSpeech/test-clean")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/english_check.jsonl")
    args = ap.parse_args()
    rows = librispeech_rows(Path(args.root), args.n)
    model, processor = load_whisper(args.model)
    hyps = transcribe_whisper(model, processor, rows, batch=args.batch, language="en", fallback=True)
    s = score([r["text"] for r in rows], hyps)
    res = {"name": args.name or args.model, "model": args.model, "set": "librispeech test-clean", "n": s["n"],
           "hours": round(sum(r["duration"] for r in rows) / 3600, 2), "wer": s["wer"], "wer_ci": s["wer_ci"],
           "wer_clamped": s["wer_clamped"], "ins": s["ins"]}
    print(json.dumps(res), flush=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
