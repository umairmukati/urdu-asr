"""Keeping a training process small in host memory (the jobs here run under an 8 GB limit).

Three things that each cost gigabytes in scripts/train.py before they were found:

* a checkpoint save that copies every weight from the GPU to the host at once
  (``save_file_streaming`` writes one tensor at a time);
* freed blocks that stay inside the process's heap (``trim_heap``);
* dataloader workers, which are forks of the trainer: they inherit that freed heap, and reading a
  Python object writes its reference count, so shared pages are copied one by one
  (``release_freed_memory`` before the workers start; ``urdu_asr.packing.RowStore`` for the rows).
"""
from __future__ import annotations

import ctypes
import gc
import json
import os

import torch

_SAFETENSORS_DTYPES = {torch.float32: "F32", torch.float16: "F16", torch.float64: "F64", torch.int64: "I64",
                       torch.int32: "I32", torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL"}


def trim_heap() -> None:
    """Give freed blocks inside the heap back to the system."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass  # not glibc: nothing to give back this way


def release_freed_memory() -> None:
    """Give memory the process has freed back to the system, and shield live objects from workers.

    Call before dataloader workers are forked. Freed blocks inside the heap are otherwise kept by
    the process (3 GB after the weights have moved to the GPU); the workers inherit those pages,
    and each one the trainer reuses later exists twice from then on.
    """
    trim_heap()
    gc.freeze()  # a collection inside a worker then leaves the trainer's objects (shared pages) alone


def save_file_streaming(tensors: dict, filename: str, metadata: dict | None = None) -> None:
    """Write a safetensors file one tensor at a time.

    The library's writer first copies every tensor from the GPU to host memory, 3.2 GB for this
    model, on top of what training holds; that went over the 8 GB limit of scripts/capped.sh. Here
    the largest copy is one tensor (265 MB). The file is the same format and loads the same way.
    """
    import struct

    if any(t.dtype not in _SAFETENSORS_DTYPES for t in tensors.values()):
        from safetensors.torch import save_file
        return save_file(tensors, filename, metadata=metadata)
    order = sorted(tensors, key=lambda k: (-tensors[k].element_size(), k))
    header, offset = {}, 0
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    for k in order:
        n = tensors[k].numel() * tensors[k].element_size()
        header[k] = {"dtype": _SAFETENSORS_DTYPES[tensors[k].dtype], "shape": list(tensors[k].shape),
                     "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    tmp = f"{filename}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for k in order:
            f.write(tensors[k].detach().cpu().contiguous().numpy().tobytes())
    os.replace(tmp, filename)
