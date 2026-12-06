"""WER / CER for Urdu, computed on normalised text."""
from __future__ import annotations

import random

import jiwer

from .normalize import normalize_for_eval, normalize_lenient, script_stats


def per_utterance_errors(references: list[str], hypotheses: list[str]) -> tuple[list[int], list[int]]:
    """Word errors and reference length of every utterance (strict normalisation).

    Utterances with an empty reference count as zero words, so indices line up with the input.
    """
    refs = [normalize_for_eval(r) or "\u0000" for r in references]
    hyps = [normalize_for_eval(h) for h in hypotheses]
    out = jiwer.process_words(refs, hyps)
    errs, lens = [], []
    for ref_words, chunks in zip(out.references, out.alignments):
        errs.append(sum(max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx)
                        for c in chunks if c.type != "equal"))
        lens.append(len(ref_words))
    return errs, lens


def _wer_ci(refs: list[str], hyps: list[str], n_boot: int, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of corpus WER, resampling utterances."""
    per_utt = list(zip(*per_utterance_errors(refs, hyps)))
    rng = random.Random(seed)
    n = len(per_utt)
    samples = []
    for _ in range(n_boot):
        e = w = 0
        for _ in range(n):
            a, b = per_utt[rng.randrange(n)]
            e += a
            w += b
        samples.append(e / max(w, 1))
    samples.sort()
    return samples[int(0.025 * n_boot)], samples[min(int(0.975 * n_boot), n_boot - 1)]


def score(references: list[str], hypotheses: list[str], n_boot: int = 1000) -> dict:
    """Corpus-level error rates in %.

    * ``wer`` / ``cer``      strict Urdu normalisation (``normalize_for_eval``); ``wer_ci`` is its
                             95% bootstrap interval, so small test sets are not over-read.
    * ``cer_nospace``        ignores word-boundary differences (کرتےہیں vs کرتے ہیں), which are very
                             common in Urdu and are not real recognition errors.
    * ``wer_lenient``        additionally folds accepted spelling variants and digits vs number
                             words (``normalize_lenient``).
    * ``wer_clamped``        WER with every utterance's errors capped at its reference length. One
                             repetition loop can add hundreds of words to ``wer``; it can add at most
                             the utterance's own length here, so ``wer - wer_clamped`` measures
                             runaway output (arXiv 2604.06871).
    * ``ins`` / ``del`` / ``sub``  inserted, deleted and substituted words per 100 reference words.
                             Inserted words are the signature of invented text and of not stopping.
    """
    refs, hyps, refs_l, hyps_l = [], [], [], []
    for r, h in zip(references, hypotheses):
        r_n = normalize_for_eval(r)
        if not r_n:  # an empty reference cannot be scored
            continue
        refs.append(r_n)
        hyps.append(normalize_for_eval(h))
        refs_l.append(normalize_lenient(r))
        hyps_l.append(normalize_lenient(h))
    if not refs:
        nan = float("nan")
        return {"n": 0, "wer": nan, "wer_ci": [nan, nan], "cer": nan, "cer_nospace": nan,
                "wer_lenient": nan, "urdu_script_share": nan, "wer_clamped": nan, "ins": nan, "del": nan,
                "sub": nan}
    words = jiwer.process_words(refs, hyps)
    wer = words.wer
    n_ref = max(sum(len(r) for r in words.references), 1)
    clamped = 0
    for ref_words, chunks in zip(words.references, words.alignments):
        errors = sum(max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx)
                     for c in chunks if c.type != "equal")
        clamped += min(errors, len(ref_words))
    cer = jiwer.cer(refs, hyps)
    cer_ns = jiwer.cer([r.replace(" ", "") for r in refs], [h.replace(" ", "") or "-" for h in hyps])
    lo, hi = _wer_ci(refs, hyps, n_boot) if n_boot else (wer, wer)
    urdu_share = sum(script_stats(h)["urdu"] for h in hyps) / len(hyps)
    return {
        "n": len(refs),
        "wer": round(100 * wer, 2),
        "wer_ci": [round(100 * lo, 2), round(100 * hi, 2)],
        "cer": round(100 * cer, 2),
        "cer_nospace": round(100 * cer_ns, 2),
        "wer_lenient": round(100 * jiwer.wer(refs_l, hyps_l), 2),
        "urdu_script_share": round(100 * urdu_share, 1),
        "wer_clamped": round(100 * clamped / n_ref, 2),
        "ins": round(100 * words.insertions / n_ref, 2),
        "del": round(100 * words.deletions / n_ref, 2),
        "sub": round(100 * words.substitutions / n_ref, 2),
    }


RESULT_COLUMNS = ["n", "WER %", "WER 95% CI", "CER %", "CER no-space %", "lenient WER %", "Urdu script %"]


def result_cells(s: dict) -> list[str]:
    """One results-table row fragment matching ``RESULT_COLUMNS``."""
    return [str(s["n"]), str(s["wer"]), f"{s['wer_ci'][0]}–{s['wer_ci'][1]}", str(s["cer"]),
            str(s["cer_nospace"]), str(s["wer_lenient"]), str(s["urdu_script_share"])]
