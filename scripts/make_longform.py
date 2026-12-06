#!/usr/bin/env python3
"""Build a long-recording test set by joining test utterances into multi-minute files.

Sentence-level test sets (FLEURS, Common Voice) never exercise what dictation depends on: walking
through audio longer than Whisper's 30 s window using predicted timestamps. This joins utterances
of one test manifest, with natural-length pauses, into recordings of about ``--seconds`` each, so
the same sentences can be scored as short clips and as long audio. A model that only learned
``<|notimestamps|>`` short clips loses text at every window boundary here.

  python scripts/make_longform.py --test data/manifests/test_fleurs.jsonl --seconds 90
  -> data/manifests/test_fleurs_long.jsonl  (+ wavs in data/longform/test_fleurs/)

Score it with scripts/evaluate_ggml.py (evaluate.py only reads the first 30 s of a file).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.audio import SR, load_audio  # noqa: E402
from urdu_asr.data import read_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--out-audio", default="data/longform")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="manifest to write (default: <test>_long.jsonl next to --test)")
    args = ap.parse_args()

    rows = read_manifest(args.test)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    name = Path(args.test).stem
    audio_dir = Path(args.out_audio) / name
    audio_dir.mkdir(parents=True, exist_ok=True)
    out_rows, pieces, texts, dur = [], [], [], 0.0

    def flush() -> None:
        nonlocal pieces, texts, dur
        if not pieces:
            return
        path = audio_dir / f"{len(out_rows):04d}.wav"
        wav = np.concatenate(pieces)
        sf.write(path, wav, SR, subtype="PCM_16")
        out_rows.append({"audio": str(path), "text": " ".join(texts), "duration": round(len(wav) / SR, 2),
                         "source": rows[0].get("source", "") + "_long", "split": "test",
                         "license": rows[0].get("license", ""), "n_utterances": len(texts)})
        pieces, texts, dur = [], [], 0.0

    for r in rows:
        wav = load_audio(r["audio"])
        if pieces:
            pieces.append(np.zeros(int(rng.uniform(0.3, 1.2) * SR), dtype=np.float32))
        pieces.append(wav)
        texts.append(r["text"])
        dur += len(wav) / SR
        if dur >= args.seconds:
            flush()
    flush()
    out = Path(args.out) if args.out else Path(args.test).with_name(f"{name}_long.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(r["duration"] for r in out_rows)
    print(f"{out}: {len(out_rows)} recordings, {total / 60:.1f} min, mean {total / max(len(out_rows), 1):.0f} s")


if __name__ == "__main__":
    main()
