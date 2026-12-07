"""The float16 copy published to Hugging Face must equal what from_pretrained(dtype=float16) does."""
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from urdu_asr.fp16 import convert_config, convert_safetensors, is_stale


def test_weights_cast_to_float16_exactly(tmp_path):
    torch.manual_seed(0)
    src = {"w": torch.randn(64, 32), "b": torch.randn(32), "pos": torch.arange(10)}
    save_file(src, str(tmp_path / "a.safetensors"), metadata={"format": "pt"})
    r = convert_safetensors(tmp_path / "a.safetensors", tmp_path / "out/b.safetensors")
    out = load_file(str(tmp_path / "out/b.safetensors"))
    assert r == {**r, "tensors": 3, "cast": 2, "kept": 1}
    assert out["w"].dtype == torch.float16 and out["pos"].dtype == torch.int64
    # Bit-identical to the cast that loading with dtype=float16 performs.
    assert torch.equal(out["w"], src["w"].to(torch.float16))
    assert torch.equal(out["pos"], src["pos"])
    assert r["mb_after"] < r["mb_before"]


def test_refuses_values_beyond_float16(tmp_path):
    save_file({"w": torch.tensor([1e6])}, str(tmp_path / "a.safetensors"))
    with pytest.raises(ValueError):
        convert_safetensors(tmp_path / "a.safetensors", tmp_path / "b.safetensors")


def test_config_marks_float16(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"torch_dtype": "float32", "d_model": 1280}))
    convert_config(tmp_path / "c.json", tmp_path / "out/c.json")
    cfg = json.loads((tmp_path / "out/c.json").read_text())
    assert cfg == {"torch_dtype": "float16", "d_model": 1280}
    assert not is_stale(tmp_path / "c.json", tmp_path / "out/c.json")
