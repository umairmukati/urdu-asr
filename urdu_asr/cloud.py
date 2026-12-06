"""OpenAI's transcription service as a benchmark system (``scripts/benchmark.py run --kind openai``).

Called over plain HTTPS, so no vendor library decides anything.

Protocol: every clip is decoded with ``urdu_asr.audio.load_audio`` and sent
as 16 kHz mono FLAC (lossless, so the service hears what the local models hear); the service is
told the language is Urdu and nothing else - no vocabulary hints, no example text; its other
settings stay at their defaults. A paraphrase or tidied-up sentence counts as the error it is.

Only audio with a clear licence leaves this machine (``SENDABLE``). Every answer is appended to a
cache file as it arrives, so a run that stops is continued without paying twice.

The key is read from the environment or from ``.env`` in the repository root (git-ignored):

    OPENAI_API_KEY=...
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audio import SR, load_audio

# Sets whose audio may be passed on: recorded for the corpus and released under CC0 or CC-BY.
# CSaLT has no licence; UrduSpeech is television and YouTube audio, and its references are
# corrected output of a Google model, which could favour Google's services in a later comparison.
SENDABLE = ("fleurs", "cv23", "kathbath", "indicvoices", "svq", "fleurs_long")
SENDABLE_LICENCES = ("CC0-1.0", "CC-BY-4.0")

# US dollars, as published on 5 December 2026. Used for the estimate before a run and for the
# price column; the invoice is what counts (the full benchmark run cost $4.62).
PRICES = {
    "openai": {"gpt-transcribe": {"per_minute": 0.0045, "billed_per_second": True}},
}
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)


def load_env(path: str | Path = ".env") -> None:
    """KEY=VALUE lines of ``path`` into the environment; a variable that is already set wins."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def flac_bytes(path: str) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, load_audio(path), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def check_sendable(set_name: str, rows: list[dict]) -> None:
    if set_name not in SENDABLE:
        raise SystemExit(f"{set_name}: not sent to outside services (allowed: {', '.join(SENDABLE)})")
    bad = {r.get("license") for r in rows} - set(SENDABLE_LICENCES)
    if bad:
        raise SystemExit(f"{set_name}: rows with licence {sorted(map(str, bad))} are not sent to outside services")


class ServiceError(RuntimeError):
    pass


def _post(session, url: str, *, tries: int = 6, **kw) -> dict:
    """POST with patience for rate limits and passing server faults. Returns the decoded JSON."""
    import requests

    wait = 2.0
    for attempt in range(tries):
        try:
            resp = session.post(url, timeout=300, **kw)
        except requests.RequestException as e:
            if attempt == tries - 1:
                raise ServiceError(f"no answer from {url.split('/')[2]}: {type(e).__name__}") from None
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code not in RETRY_STATUS or attempt == tries - 1:
                raise ServiceError(f"{url.split('/')[2]} answered {resp.status_code}: {resp.text[:400]}")
            wait = max(wait, float(resp.headers.get("retry-after", 0) or 0))
        time.sleep(wait)
        wait = min(wait * 2, 60.0)
    raise ServiceError("unreachable")


class OpenAITranscribe:
    kind, label = "openai", "OpenAI"

    def __init__(self, model: str):
        import requests

        key = os.environ.get("OPENAI_API_KEY") or exit_missing("OPENAI_API_KEY")
        self.model, self.session = model, requests.Session()
        self.session.headers["Authorization"] = f"Bearer {key}"
        self.decoding = "API defaults, language given (languages[]=ur)"

    def transcribe(self, audio: bytes, seconds: float) -> tuple[str, dict]:
        d = _post(self.session, "https://api.openai.com/v1/audio/transcriptions",
                  files={"file": ("clip.flac", audio, "audio/flac")},
                  data=[("model", self.model), ("languages[]", "ur")])
        return d["text"], d.get("usage") or {}


def exit_missing(name: str):
    raise SystemExit(f"{name} is not set (environment or .env)")


SYSTEMS = {"openai": OpenAITranscribe}
DEFAULT_MODEL = {"openai": "gpt-transcribe"}


def estimate_usd(kind: str, model: str, seconds: float, clips: int) -> float | None:
    """Expected cost of ``seconds`` of audio in ``clips`` requests, from the published price.

    The service bills every request rounded up to a whole second, so each clip adds half a second on average.
    """
    p = PRICES.get(kind, {}).get(model)
    if p is None:
        return None
    billed = seconds + (0.5 * clips if p.get("billed_per_second") else 0.0)
    return billed / 60 * p["per_minute"]


def run_cloud(system, rows: list[dict], cache: Path, workers: int = 4, key: str = "id") -> list[str]:
    """Transcribe ``rows`` with ``system``; answers already in ``cache`` are not asked for again.

    Returns the hypotheses in row order. A clip the service fails on after all retries stops the
    run, with everything received so far kept in the cache.
    """
    done: dict[str, str] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["key"]] = d["hyp"]
    todo = [r for r in rows if str(r[key]) not in done]
    cache.parent.mkdir(parents=True, exist_ok=True)
    lock, failed = threading.Lock(), threading.Event()

    def one(r: dict) -> None:
        if failed.is_set():
            return          # a call has failed: the clips still queued are not sent
        t0 = time.time()
        try:
            hyp, usage = system.transcribe(flac_bytes(r["audio"]), float(r["duration"]))
        except BaseException:
            failed.set()
            raise
        rec = {"key": str(r[key]), "hyp": hyp, "audio_s": round(float(r["duration"]), 3),
               "wall_s": round(time.time() - t0, 2), "usage": usage}
        with lock:
            with open(cache, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[rec["key"]] = hyp

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(one, todo):   # the first failure is raised here, after running calls end
                pass
    return [done[str(r[key])] for r in rows]
