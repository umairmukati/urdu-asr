#!/usr/bin/env python3
"""Time a GGUF model in Handy's engine (transcribe.cpp) on the CPU.

  python scripts/speed_test.py --model export/urdu-turbo-v1-Q8_0.gguf --manifest data/longform/fleurs_long.jsonl \
      --limit 10 --threads 8 --language ur

Prints seconds of audio transcribed per second of wall-clock time ("times real time"), with the
model load included once. Files are converted to 16 kHz mono WAV first, outside the timed part.
Run it on an otherwise idle machine; numbers from a busy one are not comparable.
"""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.audio import load_audio  # noqa: E402

CLI = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools")) / "transcribe.cpp/build/bin/transcribe-cli"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True, help="jsonl with an 'audio' field")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--language", default=None)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cli", default=str(CLI))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest)]
    if args.limit:
        rows = rows[: args.limit]
    base = Path(args.manifest).parent
    with tempfile.TemporaryDirectory() as tmp:
        paths, seconds = [], 0.0
        for i, r in enumerate(rows):
            src = Path(r["audio"])
            if not src.is_absolute() and not src.exists():
                src = base / src
            wav = load_audio(str(src))
            seconds += len(wav) / 16000
            p = Path(tmp) / f"{i:05d}.wav"
            sf.write(p, wav, 16000, subtype="PCM_16")
            paths.append(str(p))
        lst = Path(tmp) / "files.list"
        lst.write_text("\n".join(paths) + "\n")
        cmd = [args.cli, "-m", args.model, "--batch", str(lst), "--threads", str(args.threads),
               "--backend", "cpu", "-q"]
        if args.language:
            cmd += ["-l", args.language]
        best = None
        for _ in range(args.repeat):
            t = time.perf_counter()
            out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            dt = time.perf_counter() - t
            if out.returncode != 0:
                raise SystemExit(out.stderr[-2000:])
            best = dt if best is None else min(best, dt)
        words = len(out.stdout.split())
    print(json.dumps({"model": Path(args.model).name, "manifest": args.manifest, "files": len(rows),
                      "audio_s": round(seconds, 1), "wall_s": round(best, 1),
                      "times_real_time": round(seconds / best, 2), "threads": args.threads,
                      "output_words": words}))


if __name__ == "__main__":
    main()
