#!/usr/bin/env python3
"""Export a Granite TurboCTC model written by scripts/fast/train_granite.py to GGUF for Handy.

  GRANITE_PY=~/.cache/urdu-asr-tools/envs/granite/bin/python
  NO_LOCK=1 scripts/capped.sh $GRANITE_PY scripts/fast/export_granite.py \
      runs/fast/granite-smoke/best export/fast urdu-granite-smoke

Handy's engine (transcribe.cpp) reads layer count, width and vocabulary from the file. Its converter
(scripts/convert-granite5_ctc.py) is used unchanged, imported from the engine checkout and adjusted
at run time for the three things it fixes to the English original:

* it reads `preprocessor_config.json`, a file of the old custom-code release that newer upstream
  revisions no longer ship: one is generated in a staging folder when the model folder has none;
* language list, display name and description are replaced (Urdu; the file is not IBM's release);
* the converter names the output after the last segment of `--repo-id`: the name given here.

The converter writes 32-bit floats (the fine-tuned weights are 32-bit), then the engine's own
quantiser makes the 8-bit file.
"""
from __future__ import annotations

import argparse
import os
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

TOOLS = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools")) / "transcribe.cpp"
NEEDED = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
OPTIONAL = ("processor_config.json", "preprocessor_config.json")


def stage_folder(model: Path, stage: Path) -> None:
    """Folder with exactly the files the converter reads (links, no copies)."""
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for name in NEEDED + OPTIONAL:
        src = model / name
        if src.exists():
            (stage / name).symlink_to(src.resolve())
        elif name in NEEDED:
            raise SystemExit(f"{model} has no {name}")
    if not (stage / "preprocessor_config.json").exists():
        fe = {}
        if (model / "processor_config.json").exists():
            fe = json.loads((model / "processor_config.json").read_text()).get("feature_extractor") or {}
        (stage / "preprocessor_config.json").write_text(json.dumps({
            "sample_rate": fe.get("sampling_rate", 16000), "n_fft": fe.get("n_fft", 512),
            "win_length": fe.get("win_length", 400), "hop_length": fe.get("hop_length", 160),
            "n_mels": fe.get("num_mel_bins", 80), "stack_factor": 2, "deltas": True,
            "delta_win_length": fe.get("delta_win_length", 3),
            "logmel_floor_db": fe.get("logmel_floor_db", 8.0)}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="model folder (`best` or `last` of a training run)")
    ap.add_argument("out_dir")
    ap.add_argument("name")
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--keep-f32", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    stage = out_dir / f"{args.name}.stage"
    stage_folder(Path(args.model), stage)

    spec = importlib.util.spec_from_file_location("convert_granite5_ctc", TOOLS / "scripts/convert-granite5_ctc.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    original_identity = conv.add_general_identity

    def identity(writer, **kw):
        kw.update(name=f"Urdu Granite TurboCTC ({args.name})", languages=["ur"],
                  repo_url="https://github.com/umairmukati/urdu-asr",
                  description="Urdu encoder-CTC ASR, fine-tuned from ibm-granite/granite-speech-5.0-470m-turboctc "
                              "with a new BPE vocabulary; non-autoregressive greedy decode.")
        original_identity(writer, **kw)

    conv.add_general_identity = identity
    try:
        code = conv.main([str(stage), "--repo-id", args.name, "--outdir", str(stage), "--reference-dtype", "f32"])
        if code:
            raise SystemExit(f"converter returned {code}")
        f32 = stage / f"{args.name}-F32.gguf"
        final = out_dir / f"{args.name}-{args.quant}.gguf"
        subprocess.run([str(TOOLS / "build/bin/transcribe-quantize"), str(f32), str(final), "--quant", args.quant],
                       check=True, stdout=subprocess.DEVNULL)
        if args.keep_f32:
            f32.rename(out_dir / f32.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"wrote {final} ({final.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
