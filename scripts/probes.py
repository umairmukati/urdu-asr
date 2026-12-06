#!/usr/bin/env python3
"""Two probes that sit beside the frozen benchmark: speech-free audio and retained English.

  python scripts/fetch_corpora.py probes
  python scripts/probes.py run --model openai/whisper-large-v3-turbo
  python scripts/probes.py run --model runs/turbo-ur-v1/best --name ours-turbo-v1
  python scripts/probes.py table

They are not part of ``urdu-v1`` (which is frozen) and never enter its mean.

**Speech-free probe** (2,000 ESC-50 environmental sounds, 200 clips of silence and faint hiss). A
dictation model should write nothing. Three numbers per system, all "lower is better" except the
first:

* ``flagged silent %``  clips whose no-speech probability (the ``<|nospeech|>`` token at the first
  decoding step) is above 0.6;
* ``writes text %``     clips for which plain greedy decoding in Urdu produces any text;
* ``passes filter %``   clips that write text AND are not removed by the rule whisper.cpp-style
  engines apply (no-speech probability > 0.6 and mean token log-probability < -1.0). This is the
  hallucination rate of arXiv 2606.07473, which reports 86.9 % for stock Whisper large-v3.

**English probe** (FLEURS en_us test, decoded with the English language token): WER, to see how
much English a model fine-tuned on Urdu has kept (arXiv 2611.41510, 2602.01008).

Only Hugging Face Whisper checkpoints are supported; a GGUF file is tested in Handy's engine with
scripts/evaluate_ggml.py on the same manifests.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.audio import load_audio  # noqa: E402
from urdu_asr.data import read_manifest  # noqa: E402
from urdu_asr.decode import load_whisper, transcribe_whisper  # noqa: E402
from urdu_asr.metrics import score  # noqa: E402

NO_SPEECH_THRESHOLD, LOGPROB_THRESHOLD = 0.6, -1.0


def nonspeech_probe(model, processor, rows: list[dict], batch: int) -> dict:
    tok = processor.tokenizer
    sot, eot = tok.convert_tokens_to_ids("<|startoftranscript|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    # the token is called <|nospeech|> in the large-v3 vocabulary and <|nocaptions|> in older ones
    nospeech = next(i for i in map(tok.convert_tokens_to_ids, ("<|nospeech|>", "<|nocaptions|>"))
                    if i is not None and i != tok.unk_token_id and i > eot)
    prefix = [sot, *(tok.convert_tokens_to_ids(t) for t in ("<|ur|>", "<|transcribe|>", "<|notimestamps|>"))]
    per_clip = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        feats = processor.feature_extractor([load_audio(r["audio"]) for r in chunk], sampling_rate=16000,
                                            return_tensors="pt").input_features.to(model.device, model.dtype)
        with torch.inference_mode():
            enc = model.model.encoder(feats)
            first = model(encoder_outputs=enc, decoder_input_ids=torch.full((len(chunk), 1), sot, device=model.device))
            p_nospeech = first.logits[:, 0].float().softmax(-1)[:, nospeech]
            ids = model.generate(feats, language="ur", task="transcribe", num_beams=1, max_new_tokens=224)
            # What was written, as plain text tokens; then one teacher-forced pass over
            # prefix + text + end-of-text gives the mean log-probability the engine thresholds on.
            texts = [[t for t in seq if t < eot] for seq in ids.tolist()]
            width = max(len(t) for t in texts) + 1
            dec = torch.tensor([prefix + t + [eot] * (width - len(t)) for t in texts], device=model.device)
            logp = model(encoder_outputs=enc, decoder_input_ids=dec).logits.float().log_softmax(-1)
        for i, r in enumerate(chunk):
            first_pos, last_pos = len(prefix), len(prefix) + len(texts[i])   # text tokens, then one end-of-text
            avg = sum(float(logp[i, t - 1, dec[i, t]]) for t in range(first_pos, last_pos + 1)) / (len(texts[i]) + 1)
            per_clip.append({"audio": Path(r["audio"]).name, "category": (r.get("extra") or {}).get("category", ""),
                             "no_speech_prob": round(float(p_nospeech[i]), 4), "avg_logprob": round(avg, 3),
                             "text": tok.decode(texts[i], skip_special_tokens=True).strip()})
    n = len(per_clip)
    silent = [c["no_speech_prob"] > NO_SPEECH_THRESHOLD for c in per_clip]
    writes = [bool(re.sub(r"\W", "", c["text"])) for c in per_clip]
    passes = [w and not (s and c["avg_logprob"] < LOGPROB_THRESHOLD) for w, s, c in zip(writes, silent, per_clip)]
    return {"n": n, "flagged_silent": round(100 * sum(silent) / n, 1), "writes_text": round(100 * sum(writes) / n, 1),
            "passes_filter": round(100 * sum(passes) / n, 1),
            "mean_chars": round(sum(len(c["text"]) for c in per_clip) / n, 1), "clips": per_clip}


def cmd_run(args) -> None:
    model, processor = load_whisper(args.model)
    name = args.name or re.sub(r"[^A-Za-z0-9._-]+", "__", args.model.strip("/"))
    root = Path(args.probes)
    res = {"model": args.model}
    rows = read_manifest(str(root / "nonspeech" / "manifest.jsonl"), limit=args.limit, seed=0)
    res["nonspeech"] = nonspeech_probe(model, processor, rows, args.batch)
    print({k: v for k, v in res["nonspeech"].items() if k != "clips"}, flush=True)
    rows = read_manifest(str(root / "english" / "manifest.jsonl"), limit=args.limit, seed=0)
    hyps = transcribe_whisper(model, processor, rows, batch=args.batch, language="en", fallback=True)
    s = score([r["text"] for r in rows], hyps, n_boot=0)
    res["english"] = {"n": s["n"], "wer": s["wer"], "wer_clamped": s["wer_clamped"], "ins": s["ins"]}
    print(res["english"], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}{'.partial' if args.limit else ''}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    cmd_table(args)


def cmd_table(args) -> None:
    systems = {p.stem: json.loads(p.read_text()) for p in sorted(Path(args.out).glob("*.json"))
               if not p.stem.endswith(".partial")}
    md = ["# Probes beside the Urdu ASR benchmark", "",
          "Generated by `python scripts/probes.py table`; do not edit. Definitions: `scripts/probes.py`.", "",
          "| system | speech-free: flagged silent % | writes text % | passes filter % | English WER % |",
          "|---|---|---|---|---|"]
    for name, r in sorted(systems.items(), key=lambda kv: kv[1]["nonspeech"]["passes_filter"]):
        ns = r["nonspeech"]
        md.append(f"| {name} | {ns['flagged_silent']} | {ns['writes_text']} | {ns['passes_filter']} | {r['english']['wer']} |")
    Path(args.table).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(systems)} systems -> {args.table}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", default="data/raw/probes")
    ap.add_argument("--out", default="results/probes")
    ap.add_argument("--table", default="benchmark/urdu-v1-probes.md")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--name", default=None)
    r.add_argument("--batch", type=int, default=24)
    r.add_argument("--limit", type=int, default=None, help="first N clips per probe; never enters the table")
    sub.add_parser("table")
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_table(args)


if __name__ == "__main__":
    main()
