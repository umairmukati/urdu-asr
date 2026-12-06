#!/usr/bin/env python3
"""Export a GigaAM model written by scripts/fast/train_gigaam.py to GGUF for Handy (gigaam environment).

  GIGA_PY=~/.cache/urdu-asr-tools/envs/gigaam/.venv/bin/python
  NO_LOCK=1 scripts/capped.sh $GIGA_PY scripts/fast/export_gigaam.py runs/fast/gigaam-220m/best.ckpt \
      export/fast urdu-gigaam-220m --check data/fast/dev.jsonl

Handy's engine (transcribe.cpp) reads the encoder shape, the number of output classes and the
character table from the file. Its converter, scripts/convert-gigaam.py, only knows the published
GigaAM models: it takes the model details from a table of known names and loads the weights from
pinned downloads. This script adds a table entry for our model and hands the converter the
fine-tuned checkpoint in place of a download, then quantises to 8 bits. Nothing in the engine
folder is changed.

``--check MANIFEST`` writes the first clips of the manifest as 16 kHz WAV files and compares the
text from the engine (4 CPU threads) with the text from PyTorch (32-bit floats on the CPU, one
clip at a time), for the unquantised file and for the quantised one. The exit code is 1 when the
unquantised file disagrees with PyTorch; an 8-bit file may differ in a character where two
outputs are nearly tied.
"""
from __future__ import annotations

import argparse
import os
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools")) / "transcribe.cpp"
SLUG = "urdu-gigaam-ctc"
CLI = TOOLS / "build/bin/transcribe-cli"


def engine_texts(gguf: Path, wavs: list[str], lst: Path, threads: int) -> list[str]:
    res = subprocess.run([str(CLI), "-q", "-m", str(gguf), "--backend", "cpu", "--threads", str(threads),
                          "--batch", str(lst), "--batch-jsonl", "-l", "ur"], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"engine failed on {gguf}:\n{res.stdout[-2000:]}\n{res.stderr[-3000:]}")
    texts = {}
    for line in res.stdout.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            if "file" in d:
                texts[d["file"]] = " ".join(d.get("text", "").split())
    return [texts.get(w, "<no output>") for w in wavs]


def check(model, files: dict[str, Path], manifest: str, n: int, threads: int, report: Path) -> bool:
    import soundfile as sf
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from urdu_asr.audio import load_audio

    rows = [json.loads(l) for l in open(manifest, encoding="utf-8")][:n]
    with tempfile.TemporaryDirectory() as tmp:
        wavs = []
        for i, r in enumerate(rows):
            p = Path(tmp) / f"{i:03d}.wav"
            sf.write(p, load_audio(r["audio_filepath"]), 16000, subtype="PCM_16")
            wavs.append(str(p))
        lst = Path(tmp) / "files.list"
        lst.write_text("\n".join(wavs) + "\n")
        torch_texts = []
        with torch.inference_mode():
            for w in wavs:                # the same 16-bit samples the engine reads
                x = torch.from_numpy(sf.read(w, dtype="int16")[0]).float().div(32768.0)[None]
                enc, enc_len = model.encoder(*model.preprocessor(x, torch.tensor([x.shape[1]])))
                torch_texts.append(" ".join(model.decoding.decode(model.head, enc, enc_len)[0][0].split()))
        engine = {label: engine_texts(path, wavs, lst, threads) for label, path in files.items()}
    out = {"manifest": manifest, "threads": threads, "clips": []}
    for i, r in enumerate(rows):
        out["clips"].append({"audio": r["audio_filepath"], "duration": r["duration"], "ref": r["text"],
                             "pytorch": torch_texts[i], **{label: engine[label][i] for label in files}})
    for label in files:
        same = sum(a == b for a, b in zip(torch_texts, engine[label]))
        out[f"{label}_same_as_pytorch"] = f"{same}/{len(rows)}"
        print(f"check: engine {label} gives the PyTorch text on {same} of {len(rows)} clips")
    report.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"check: texts in {report}")
    return engine["F32"] == torch_texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help=".ckpt file written by train_gigaam.py")
    ap.add_argument("out_dir")
    ap.add_argument("name")
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--keep-f32", action="store_true")
    ap.add_argument("--check", default=None, metavar="MANIFEST", help="compare engine and PyTorch text on its first clips")
    ap.add_argument("--check-n", type=int, default=8)
    ap.add_argument("--check-threads", type=int, default=4)
    args = ap.parse_args()

    import gigaam

    spec = importlib.util.spec_from_file_location("convert_gigaam", TOOLS / "scripts/convert-gigaam.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)

    model = gigaam.load_model(str(Path(args.model).resolve()), fp16_encoder=False, device="cpu").float().eval()
    conv.VARIANT_PROFILES[SLUG] = {
        "variant": SLUG, "variant_key": "urdu_ctc_ft", "head_kind": "ctc", "tokenizer": "charwise",
        "expected_num_classes": None,      # read from the checkpoint: its characters plus the blank
        "basename": "gigaam-multilingual", "version": None, "languages": ["ur"],
    }
    conv.VARIANT_DISPLAY_NAMES[SLUG] = f"Urdu GigaAM CTC ({args.name})"
    conv.load_model = lambda variant_key: model      # the fine-tuned checkpoint, not a pinned download

    out_dir = Path(args.out_dir)
    stage = out_dir / SLUG
    stage.mkdir(parents=True, exist_ok=True)
    f32 = stage / f"{args.name}-F32.gguf"
    conv.convert("urdu_ctc_ft", SLUG, f32, repo_id="")
    final = out_dir / f"{args.name}-{args.quant}.gguf"
    subprocess.run([str(TOOLS / "build/bin/transcribe-quantize"), str(f32), str(final), "--quant", args.quant],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"wrote {final} ({final.stat().st_size / 1e6:.0f} MB)")

    ok = True
    if args.check:
        ok = check(model, {"F32": f32, args.quant: final}, args.check, args.check_n, args.check_threads,
                   out_dir / f"{args.name}-check.json")
    if not args.keep_f32:
        f32.unlink()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
