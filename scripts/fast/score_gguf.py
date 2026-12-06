#!/usr/bin/env python3
"""Score and time a GGUF file in Handy's engine on the CPU: the one yardstick for every candidate.

  python scripts/fast/score_gguf.py --model export/fast/x-Q8_0.gguf \
      --set short=data/fast/dev.jsonl --set long=data/longform/dev_long.jsonl --out runs/fast/x/score.json

Candidates come from different training frameworks, so they are compared only here: the exported
file, run by transcribe.cpp as Handy runs it, scored with the benchmark's own normaliser. Speed is
seconds of audio per second of wall-clock time for one engine call per set, model load included.
Speeds are comparable only between runs made on an otherwise idle machine with the same thread
count; the search times the Parakeet target with this script in the same session.

Manifests may use either the repo's fields (``audio``) or NeMo's (``audio_filepath``).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

CLI = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools")) / "transcribe.cpp/build/bin/transcribe-cli"


def run_set(cli: str, model: str, rows: list[dict], threads: int, language: str | None) -> tuple[list[str], float, float]:
    """Texts, seconds of audio, wall-clock seconds of the engine call."""
    with tempfile.TemporaryDirectory() as tmp:
        wavs, seconds = [], 0.0
        for i, r in enumerate(rows):
            wav = load_audio(r.get("audio") or r["audio_filepath"])
            seconds += len(wav) / 16000
            p = Path(tmp) / f"{i:06d}.wav"
            sf.write(p, wav, 16000, subtype="PCM_16")
            wavs.append(str(p))
        lst = Path(tmp) / "files.list"
        lst.write_text("\n".join(wavs) + "\n")
        cmd = [cli, "-q", "-m", model, "--backend", "cpu", "--threads", str(threads),
               "--batch", str(lst), "--batch-jsonl"]
        if language:
            cmd += ["-l", language]
        t = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        wall = time.perf_counter() - t
        if res.returncode != 0:
            raise SystemExit(f"engine failed on {model}:\n{res.stderr[-3000:]}")
        texts = {}
        for line in res.stdout.splitlines():
            if line.startswith("{"):
                d = json.loads(line)
                if "file" in d:
                    texts[d["file"]] = " ".join(d.get("text", "").split())
    return [texts.get(w, "") for w in wavs], seconds, wall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=MANIFEST")
    ap.add_argument("--limit", type=int, default=None, help="first N rows of each set")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--language", default="ur", help="'none' passes no language to the engine")
    ap.add_argument("--speed-only", action="store_true", help="time the model, do not score its text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cli", default=str(CLI))
    args = ap.parse_args()

    language = None if args.language == "none" else args.language
    report = {"model": args.model, "size_mb": round(Path(args.model).stat().st_size / 1e6, 1),
              "threads": args.threads, "sets": {}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.set:
        name, manifest = spec.split("=", 1)
        rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        hyps, seconds, wall = run_set(args.cli, args.model, rows, args.threads, language)
        entry = {"manifest": manifest, "files": len(rows), "audio_s": round(seconds, 1), "wall_s": round(wall, 1),
                 "times_real_time": round(seconds / wall, 2)}
        if not args.speed_only:
            entry.update(score([r["text"] for r in rows], hyps, n_boot=0))
            with open(out.with_name(f"{out.stem}_{name}_pred.jsonl"), "w", encoding="utf-8") as f:
                for r, h in zip(rows, hyps):
                    f.write(json.dumps({"ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
        report["sets"][name] = entry
        print(name, json.dumps(entry, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
