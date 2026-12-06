#!/usr/bin/env python3
"""Export a fast model written by scripts/fast/train_nemo.py to GGUF for Handy (NeMo environment).

  $NEMO_PY scripts/fast/export_nemo.py runs/fast/screen-110m/best.nemo export/fast urdu-fast-110m

Handy's engine (transcribe.cpp) reads layer count, width and vocabulary from the file, so models
with removed layers load unchanged. Its converter picks model details from a table keyed by the
output folder name; this script adds an entry for our models and calls the converter, then
quantises to 8 bits. The TDT head is exported; the CTC head trained beside it is dropped.
"""
from __future__ import annotations

import argparse
import os
import importlib.util
import subprocess
import sys
from pathlib import Path

TOOLS = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools")) / "transcribe.cpp"
SLUG = "urdu-fast-tdt_ctc"   # "tdt_ctc" in the name tells the converter to drop the CTC head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help=".nemo file")
    ap.add_argument("out_dir")
    ap.add_argument("name")
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--keep-f32", action="store_true")
    ap.add_argument("--convert-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    stage = Path(args.out_dir) / SLUG
    stage.mkdir(parents=True, exist_ok=True)
    f32 = stage / f"{args.name}-F32.gguf"
    if not args.convert_only:
        # The conversion runs in its own process so that its memory (twice the model) is free again
        # before the quantiser starts; together they pass 8 GB for a 600M model.
        subprocess.run([sys.executable, __file__, args.model, args.out_dir, args.name, "--convert-only"], check=True)
    else:
        spec = importlib.util.spec_from_file_location("convert_parakeet", TOOLS / "scripts/convert-parakeet.py")
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        conv.VARIANT_PROFILES[SLUG] = {
            "variant": "tdt_ctc-urdu", "display_name": f"Urdu fast ({args.name})", "version": "v1",
            "size_label": "custom", "head_kind": "tdt", "expected_vocab_size": 1024, "languages": ["ur"],
            "lang_detect": False, "license": "other", "license_name": "see the starting checkpoint",
            "license_link": "https://github.com/umairmukati/urdu-asr",
        }
        conv.convert(str(Path(args.model).resolve()), f32)
        return
    final = Path(args.out_dir) / f"{args.name}-{args.quant}.gguf"
    subprocess.run([str(TOOLS / "build/bin/transcribe-quantize"), str(f32), str(final), "--quant", args.quant],
                   check=True, stdout=subprocess.DEVNULL)
    if not args.keep_f32:
        f32.unlink()
    print(f"wrote {final} ({final.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
