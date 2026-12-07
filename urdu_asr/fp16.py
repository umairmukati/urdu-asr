"""Half-precision copies of Transformers weights for publishing.

Training keeps float32 checkpoints (float16 training of Whisper diverges without loss scaling,
see scripts/train.py). For inference float16 is enough, and it halves the download, so the
published copy of model.safetensors is cast to float16 and config.json says so. The float32
checkpoints in runs/ are left untouched for further training.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert_safetensors(src: Path, dst: Path) -> dict:
    """Write dst with every float tensor of src cast to float16. Returns a small report."""
    tensors, cast, kept = {}, 0, 0
    with safe_open(str(src), "pt") as f:
        metadata = f.metadata() or {}
        for k in f.keys():
            t = f.get_tensor(k)
            if t.is_floating_point() and t.dtype != torch.float16:
                too_big = t.abs().max().item() > torch.finfo(torch.float16).max if t.numel() else False
                if too_big:
                    raise ValueError(f"{src}: tensor {k} has values beyond the float16 range")
                t, cast = t.to(torch.float16), cast + 1
            else:
                kept += 1
            tensors[k] = t.contiguous()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata={**metadata, "format": "pt"})
    tmp.replace(dst)
    return {"tensors": len(tensors), "cast": cast, "kept": kept,
            "mb_before": src.stat().st_size / 1e6, "mb_after": dst.stat().st_size / 1e6}


def convert_config(src: Path, dst: Path) -> None:
    """Copy config.json, marking the weights as float16 (both key names Transformers has used)."""
    cfg = json.loads(src.read_text(encoding="utf-8"))
    keys = [k for k in ("torch_dtype", "dtype") if k in cfg] or ["torch_dtype"]
    for k in keys:
        cfg[k] = "float16"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def is_stale(src: Path, dst: Path) -> bool:
    return not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime
