#!/usr/bin/env python3
"""Score an exported model file with the engines people actually run, not with PyTorch.

The Hugging Face numbers from ``evaluate.py`` are not what a Handy user gets. Handy runs its own
engine, transcribe.cpp (https://github.com/handy-computer/transcribe.cpp): greedy decoding with
temperature fallback, timestamp tokens ON, a quantised GGUF (or legacy whisper.cpp ``.bin``) file,
and long recordings walked through with the timestamps the model predicts. This script runs
exactly that, or whisper.cpp's ``whisper-cli`` (beam search), over a test manifest.

  python scripts/evaluate_ggml.py --ggml export/urdu-turbo-Q8_0.gguf \
      --test data/manifests/test_fleurs.jsonl --test data/manifests/test_long.jsonl
  python scripts/evaluate_ggml.py --engine whisper.cpp --ggml export/ggml-urdu-turbo-q8_0.bin --test ...
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.data import read_manifest  # noqa: E402
from urdu_asr.metrics import RESULT_COLUMNS, result_cells, score  # noqa: E402

TOOLS = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools"))
DEFAULT_CLI = {"transcribe.cpp": TOOLS / "transcribe.cpp/build/bin/transcribe-cli",
               "whisper.cpp": TOOLS / "whisper.cpp/build/bin/whisper-cli"}


def _write_wavs(rows: list[dict], tmp: str, start: int) -> list[str]:
    wavs = []
    for k, r in enumerate(rows):
        p = Path(tmp) / f"{start + k:07d}.wav"
        sf.write(p, load_audio(r["audio"]), 16000, subtype="PCM_16")
        wavs.append(str(p))
    return wavs


def transcribe_handy(cli: str, model: str, rows: list[dict], lang: str, threads: int, no_timestamps: bool,
                     chunk: int = 64, **_) -> list[str]:
    """transcribe.cpp, Handy's engine. Library defaults = what Handy uses."""
    out: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(rows), chunk):
            wavs = _write_wavs(rows[start:start + chunk], tmp, start)
            lst = Path(tmp) / "batch.list"
            lst.write_text("\n".join(wavs) + "\n")
            cmd = [cli, "-q", "-m", model, "--threads", str(threads), "--batch", str(lst), "--batch-jsonl"]
            if lang != "auto":
                cmd += ["-l", lang]
            if no_timestamps:
                cmd += ["--timestamps", "none"]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
            texts = {}
            for line in res.stdout.splitlines():
                if line.startswith("{"):
                    d = json.loads(line)
                    if "file" in d:
                        texts[d["file"]] = " ".join(d.get("text", "").split())
            out += [texts.get(w, "") for w in wavs]
            for w in wavs:
                os.remove(w)
    return out


def transcribe_whispercpp(cli: str, model: str, rows: list[dict], lang: str, threads: int, no_timestamps: bool,
                          beams: int = 3, chunk: int = 64) -> list[str]:
    out: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(rows), chunk):
            wavs = _write_wavs(rows[start:start + chunk], tmp, start)
            cmd = [cli, "-m", model, "-l", lang, "-bs", str(beams), "-bo", str(beams), "-t", str(threads),
                   "-mc", "0",        # no_context: every recording starts with a clean prompt
                   "-sns",            # suppress non-speech tokens
                   "-otxt", "-np"]
            if no_timestamps:
                cmd.append("-nt")
            subprocess.run(cmd + wavs, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for w in wavs:
                txt = Path(w + ".txt")
                out.append(" ".join(txt.read_text(encoding="utf-8").split()) if txt.exists() else "")
                os.remove(w)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggml", action="append", required=True)
    ap.add_argument("--test", action="append", required=True)
    ap.add_argument("--engine", choices=list(DEFAULT_CLI), default="transcribe.cpp")
    ap.add_argument("--cli", default=None, help="path to transcribe-cli / whisper-cli")
    ap.add_argument("--lang", default="ur", help="'auto' = whisper.cpp language detection")
    ap.add_argument("--beams", type=int, default=3, help="whisper.cpp only; transcribe.cpp decodes greedily")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-timestamps", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cli = args.cli or str(DEFAULT_CLI[args.engine])
    run = transcribe_handy if args.engine == "transcribe.cpp" else transcribe_whispercpp
    beams = args.beams if args.engine == "whisper.cpp" else 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "results_ggml.md"
    if not table.exists():
        cols = ["date", "engine", "model file", "test set", *RESULT_COLUMNS, "lang", "beams", "timestamps", "sec", "RTF"]
        table.write_text("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    for ggml in args.ggml:
        for test in args.test:
            rows = read_manifest(test, limit=args.limit)
            t0 = time.time()
            hyps = run(cli, ggml, rows, args.lang, args.threads, args.no_timestamps, beams=beams)
            secs = time.time() - t0
            s = score([r["text"] for r in rows], hyps)
            rtf = secs / max(sum(r.get("duration", 0) for r in rows), 1e-9)
            tag = f"{args.engine}__{Path(ggml).stem}__{Path(test).stem}__{args.lang}"
            with open(out_dir / f"pred_{tag}.jsonl", "w", encoding="utf-8") as f:
                for r, h in zip(rows, hyps):
                    f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
            cells = [str(dt.date.today()), args.engine, Path(ggml).name, Path(test).stem, *result_cells(s), args.lang,
                     str(beams), str(not args.no_timestamps), f"{secs:.0f}", f"{rtf:.3f}"]
            with open(table, "a", encoding="utf-8") as f:
                f.write("| " + " | ".join(cells) + " |\n")
            print(json.dumps({"engine": args.engine, "model": Path(ggml).name, "test": Path(test).stem, **s, "rtf": round(rtf, 3)},
                             ensure_ascii=False))


if __name__ == "__main__":
    main()
