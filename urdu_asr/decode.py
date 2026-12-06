"""Decoding with PyTorch models, shared by scripts/evaluate.py and scripts/benchmark.py."""
from __future__ import annotations

import torch

from .audio import load_audio

# Whisper's own decoding safeguards (Radford et al. 2022, sec. 4.5; also what whisper.cpp and Handy
# do): a clip whose output is a repetition loop or has a very low probability is decoded again at a
# higher temperature.
FALLBACK = dict(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35, logprob_threshold=-1.0)


def _batches(rows: list[dict], batch: int):
    order = sorted(range(len(rows)), key=lambda i: rows[i].get("duration", 0))
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        yield idx, [load_audio(rows[i]["audio"]) for i in idx]


def load_whisper(model_id: str, device: str | None = None):
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
    if not getattr(model.generation_config, "lang_to_id", None):
        # Some community fine-tunes were saved without Whisper's language table. Token ids only
        # line up with large-v3 for the 51866-token (v3 / turbo) vocabulary.
        assert model.config.vocab_size == 51866, f"{model_id}: no lang_to_id and not a v3 vocabulary"
        ref = GenerationConfig.from_pretrained("openai/whisper-large-v3")
        for k in ("lang_to_id", "task_to_id", "is_multilingual", "no_timestamps_token_id",
                  "alignment_heads", "suppress_tokens", "begin_suppress_tokens"):
            setattr(model.generation_config, k, getattr(ref, k, None))
        print(f"note: {model_id} had no lang_to_id; borrowed Whisper large-v3's generation settings")
    model.generation_config.forced_decoder_ids = None
    return model, processor


def transcribe_whisper(model, processor, rows: list[dict], batch: int = 16, beams: int = 1,
                       language: str | None = "ur", fallback: bool = False) -> list[str]:
    """Short-form transcription (first 30 s of each clip), no timestamps."""
    out = [""] * len(rows)
    kwargs = {"task": "transcribe", "num_beams": beams, "max_new_tokens": 440}
    if language:
        kwargs["language"] = language
    if fallback:
        kwargs.update(FALLBACK)
    device, dtype = model.device, model.dtype

    def decode(audios: list) -> list[str]:
        try:
            feats = processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                ids = model.generate(feats.input_features.to(device, dtype), **kwargs)
            return processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        except torch.OutOfMemoryError:
            # a batch of long clips that all loop can exhaust a 16 GB card: split it and go on
            if len(audios) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(audios) // 2
            return decode(audios[:half]) + decode(audios[half:])

    for idx, audios in _batches(rows, batch):
        for i, t in zip(idx, decode(audios)):
            out[i] = t.strip()
    return out


def load_seamless(model_id: str = "facebook/seamless-m4t-v2-large", device: str | None = None):
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    return (SeamlessM4Tv2ForSpeechToText.from_pretrained(model_id, dtype=dtype).to(device).eval(),
            AutoProcessor.from_pretrained(model_id))


def transcribe_seamless(model, processor, rows: list[dict], batch: int = 16, beams: int = 5) -> list[str]:
    out = [""] * len(rows)
    device, dtype = model.device, model.dtype
    for idx, audios in _batches(rows, batch):
        inputs = processor(audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}
        with torch.inference_mode():
            ids = model.generate(**inputs, tgt_lang="urd", num_beams=beams, max_new_tokens=400)
        for i, t in zip(idx, processor.batch_decode(ids, skip_special_tokens=True)):
            out[i] = t.strip()
    return out
