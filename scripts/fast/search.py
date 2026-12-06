#!/usr/bin/env python3
"""Unattended search for the fast Urdu model. Design and decision rules: docs/FAST_MODEL_DESIGN.md.

  python scripts/fast/search.py --plan weekend            # the full search (planned for up to 58 h; took 33.5 h)
  python scripts/fast/search.py --plan smoke              # the whole path in about an hour
  python scripts/fast/search.py --plan weekend --report   # rewrite the report from the saved state
  python scripts/fast/search.py --plan clean --after-plan weekend   # the finalists again without UrduSpeech

Stages
  0 target   time NVIDIA's parakeet-unified-en-0.6b in Handy's engine on the machine that runs the search
  1 screen   every candidate architecture gets the same amount of training audio from the same
             subset, is exported to GGUF, scored and timed in Handy's engine on the validation sets
  2 full     the two finalists (most accurate; best of the clearly faster ones) train on all data
  3 cut      encoder layers are removed by trial: leave-one-out scan, remove, recovery training;
             a cut is kept while validation WER stays within the tolerance of the uncut model
  4 finish   a long-recording fine-tune, only where long recordings are clearly worse than clips
  5 test     once: frozen benchmark, long-recording test, CPU speed, for the final models

Everything is selected on validation data (data/fast/dev.jsonl and data/longform/dev_long.jsonl);
the frozen benchmark is touched only in stage 5.

Safety: every job runs through scripts/capped.sh (memory and CPU limits, one GPU job at a time, the
machine-wide memory guard; it needs systemd user sessions). CAPPED=0 runs the jobs directly instead.
GPU_MEM_GB=12.5 caps each training job's GPU memory, for a card that also drives a desktop (the
published runs used 12.5, and 13 for the two 600M candidates). A job that is stopped is retried, training from its last saved state.
The state of the search is saved after every step in runs/fast/search/<plan>/state.json, so the
same command continues an interrupted search. Stage ends are fixed hours after the start; a stage
that runs out of time hands over to the next, and stage 5 always runs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(os.environ.get("TOOLS_DIR", Path.home() / ".cache/urdu-asr-tools"))
PY = str(ROOT / ".venv/bin/python")
NEMO_PY = str(TOOLS / "transcribe.cpp/scripts/envs/parakeet/.venv/bin/python")
GIGA_PY = str(TOOLS / "envs/gigaam/.venv/bin/python")
GRANITE_PY = str(TOOLS / "envs/granite/bin/python")
CKPT = "data/raw/fast/ckpt"
TOKENIZER = "data/fast/tokenizer_bpe1024"
DEV, DEV_LONG = "data/fast/dev.jsonl", "data/longform/dev_long.jsonl"
TARGET_GGUF = "data/raw/fast/gguf/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-Q8_0.gguf"


# --------------------------------------------------------------------------------------------
# Training frameworks. Each kind turns one request into commands; the search itself is the same.
# --------------------------------------------------------------------------------------------
def gpu_args(fam: dict) -> list[str]:
    """--gpu-mem-gb for a training job when GPU_MEM_GB is set: that value, or the family's own if larger."""
    if not os.environ.get("GPU_MEM_GB"):
        return []
    return ["--gpu-mem-gb", f"{max(float(os.environ['GPU_MEM_GB']), fam.get('gpu_mem_gb', 0.0)):g}"]


class Nemo:
    """FastConformer models trained with scripts/fast/train_nemo.py."""
    can_concat = True

    def train_cmd(self, fam: dict, *, init: str, fresh: bool, train: str, out: str, steps: int, eval_every: int,
                  warmup: int, lr: float, drop: str | None, start_step: int, concat: bool, limit_dev: int | None,
                  tokens: str | None = None) -> list[str]:
        cmd = [NEMO_PY, "scripts/fast/train_nemo.py", "--init", init, "--train", train, "--dev", DEV, "--out", out,
               "--max-steps", str(steps), "--eval-every", str(eval_every), "--warmup", str(warmup), "--lr", f"{lr:g}",
               "--log-every", "500", *fam["train_args"], *gpu_args(fam)]
        if fresh:
            cmd += ["--tokenizer", tokens or TOKENIZER]
        if drop:
            cmd += ["--drop-layers", drop]
        if start_step:
            cmd += ["--start-step", str(start_step)]
        if concat:
            cmd += ["--concat", "--max-duration", "40"]
        if limit_dev:
            cmd += ["--limit-dev", str(limit_dev)]
        return cmd

    def best(self, out: str) -> str:
        return f"{out}/best.nemo"

    def last(self, out: str) -> str:
        return f"{out}/last.nemo"

    def export_cmd(self, model: str, gguf_dir: str, name: str) -> list[str]:
        return [NEMO_PY, "scripts/fast/export_nemo.py", model, gguf_dir, name]

    def scan_cmd(self, model: str, remove: int, out: str, limit: int) -> list[str]:
        return [NEMO_PY, "scripts/fast/layer_scan_nemo.py", "--model", model, "--dev", DEV, "--remove", str(remove),
                "--limit", str(limit), "--out", out]


class GigaAM:
    """GigaAM Conformer with a character CTC head, trained with scripts/fast/train_gigaam.py."""
    can_concat = False

    def train_cmd(self, fam: dict, *, init: str, fresh: bool, train: str, out: str, steps: int, eval_every: int,
                  warmup: int, lr: float, drop: str | None, start_step: int, concat: bool, limit_dev: int | None,
                  tokens: str | None = None) -> list[str]:
        cmd = [GIGA_PY, "scripts/fast/train_gigaam.py", "--init", init, "--train", train, "--dev", DEV, "--out", out,
               "--max-steps", str(steps), "--eval-every", str(eval_every), "--warmup", str(warmup), "--lr", f"{lr:g}",
               "--log-every", "500", *fam["train_args"], *gpu_args(fam)]
        if fresh:      # characters from all the training data, so later stages need no new output classes
            cmd += ["--vocab-manifest", tokens or "data/fast/train.jsonl", "--min-char-count", "20", "--head-lr-mult", "10"]
        if drop:
            cmd += ["--drop-layers", drop]
        if start_step:
            cmd += ["--start-step", str(start_step)]
        if limit_dev:
            cmd += ["--limit-dev", str(limit_dev)]
        return cmd

    def best(self, out: str) -> str:
        return f"{out}/best.ckpt"

    def last(self, out: str) -> str:
        return f"{out}/last.ckpt"

    def export_cmd(self, model: str, gguf_dir: str, name: str) -> list[str]:
        return [GIGA_PY, "scripts/fast/export_gigaam.py", model, gguf_dir, name]

    def scan_cmd(self, model: str, remove: int, out: str, limit: int) -> list[str]:
        return [GIGA_PY, "scripts/fast/layer_scan_gigaam.py", "--model", model, "--dev", DEV, "--remove", str(remove),
                "--limit", str(limit), "--out", out]


class Granite:
    """IBM Granite TurboCTC (Conformer, subword CTC), trained with scripts/fast/train_granite.py."""
    can_concat = False

    def train_cmd(self, fam: dict, *, init: str, fresh: bool, train: str, out: str, steps: int, eval_every: int,
                  warmup: int, lr: float, drop: str | None, start_step: int, concat: bool, limit_dev: int | None,
                  tokens: str | None = None) -> list[str]:
        cmd = [GRANITE_PY, "scripts/fast/train_granite.py", "--init", init, "--train", train, "--dev", DEV, "--out", out,
               "--max-steps", str(steps), "--eval-every", str(eval_every), "--warmup", str(warmup), "--lr", f"{lr:g}",
               "--log-every", "500", *fam["train_args"], *gpu_args(fam)]
        if fresh:
            cmd += ["--tokenizer", tokens or "data/fast/tokenizer_granite_bpe1024"]
        if drop:
            cmd += ["--drop-layers", drop]
        if start_step:
            cmd += ["--start-step", str(start_step)]
        if limit_dev:
            cmd += ["--limit-dev", str(limit_dev)]
        return cmd

    def best(self, out: str) -> str:
        return f"{out}/best"

    def last(self, out: str) -> str:
        return f"{out}/last"

    def export_cmd(self, model: str, gguf_dir: str, name: str) -> list[str]:
        return [GRANITE_PY, "scripts/fast/export_granite.py", model, gguf_dir, name]

    def scan_cmd(self, model: str, remove: int, out: str, limit: int) -> list[str]:
        return [GRANITE_PY, "scripts/fast/layer_scan_granite.py", "--model", model, "--dev", DEV, "--remove", str(remove),
                "--limit", str(limit), "--out", out]


KINDS = {"nemo": Nemo(), "gigaam": GigaAM(), "granite": Granite()}

# est_audio_h_per_h and est_audio_s_per_step come from the dry runs of 3 December; they only size
# the screening stage. Later stages use what the screening run of the same family measured.
# The 600M models: at 2e-4 the gradient norm jumped to 100,000 once the learning rate reached its
# peak and one run ended in NaN, so 1e-4. Their training filled a 16 GB card shared with a desktop
# (cuFFT and watchdog errors): weights, gradients and optimizer state hold 9.3 GB, an
# ordinary batch adds 2.3 GB, and a single clip of 25 to 30 s adds up to 3.9 GB whatever the batch
# size. So: 30 s batches, five to a step, no clip over 20 s (6 % of the audio), 13 GB at most.
# The 110M model was screened with 300 s batches (12.1 GB) and Granite with 120 s (13.7 GB held);
# later stages use 250 s and 100 s for the same reason.
FAMILIES = {
    "fc110": {
        "kind": "nemo", "label": "FastConformer 110M, from `parakeet-tdt_ctc-110m` (English)",
        "init": f"{CKPT}/parakeet-tdt_ctc-110m/parakeet-tdt_ctc-110m.nemo",
        "train_args": ["--batch-duration", "250", "--workers", "4"], "lr": 3e-4, "layers": 17,
        "est_audio_h_per_h": 950, "est_audio_s_per_step": 164,
    },
    "fc600": {
        "kind": "nemo", "label": "FastConformer 600M, from `parakeet-tdt-0.6b-v3` (25 European languages)",
        "init": f"{CKPT}/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3.nemo",
        "train_args": ["--batch-duration", "30", "--workers", "2", "--grad-accum", "5", "--max-duration", "20"],
                       "lr": 1e-4, "layers": 24, "no_concat": True, "gpu_mem_gb": 13.0,
        "est_audio_h_per_h": 210, "est_audio_s_per_step": 95,
    },
    "fc600hi": {
        "kind": "nemo", "label": "FastConformer 600M, from `nemotron-3.5-asr-streaming-0.6b` (streaming, 40 languages with Hindi)",
        "init": f"{CKPT}/nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo",
        "train_args": ["--batch-duration", "30", "--workers", "2", "--grad-accum", "5", "--max-duration", "20"],
                       "lr": 1e-4, "layers": 24, "no_concat": True, "gpu_mem_gb": 13.0,
        "est_audio_h_per_h": 155, "est_audio_s_per_step": 95,
    },
    "gigaam": {
        "kind": "gigaam", "label": "GigaAM Conformer 220M, from `GigaAM-Multilingual` (self-supervised), character CTC",
        "init": f"{CKPT}/gigaam-multilingual-ssl",
        "train_args": ["--batch-duration", "120", "--workers", "2"], "lr": 1e-4, "layers": 16,
        "est_audio_h_per_h": 650, "est_audio_s_per_step": 104,
    },
    "granite": {
        "kind": "granite", "label": "Granite TurboCTC 440M, from `granite-speech-5.0-470m-turboctc` (English), subword CTC",
        "init": f"{CKPT}/granite-speech-5.0-470m-turboctc",
        "train_args": ["--batch-duration", "100", "--workers", "2"], "lr": 1e-4, "layers": 16,
        "est_audio_h_per_h": 750, "est_audio_s_per_step": 93,
    },
}

PLANS = {
    "weekend": {
        "families": ["fc110", "gigaam", "granite", "fc600", "fc600hi"],
        "train_screen": "data/fast/train_150h.jsonl", "train_full": "data/fast/train.jsonl",
        "full_data_h": 757.0,
        "screen_audio_h": 600.0,          # training audio per candidate in stage 1
        "ends": {"screen": 15.0, "full": 37.0, "cut": 54.0, "finish": 58.0},   # hours after the start
        "full_share": {"accurate": 0.65, "fast": 0.35}, "full_max_epochs": 10.0,
        "recover_audio_h": 300.0, "cut_tolerance": 0.5, "long_gap": 2.0,
        "scan_clips": 300, "limit": None, "max_cut_rounds": 12, "test_limit": None, "retry_wait_s": 300,
    },
    "smoke": {
        "families": ["fc110"],
        "train_screen": "data/fast/train_10h.jsonl", "train_full": "data/fast/train_150h.jsonl",
        "full_data_h": 150.0,
        "screen_audio_h": 8.0,
        "ends": {"screen": 0.3, "full": 0.6, "cut": 3.0, "finish": 4.0},
        "full_share": {"accurate": 0.65, "fast": 0.35}, "full_max_epochs": 0.1,
        "recover_audio_h": 5.0, "cut_tolerance": 50.0, "long_gap": -100.0,   # always kept, always fine-tuned
        "scan_clips": 24, "limit": 40, "max_cut_rounds": 2, "test_limit": 3, "retry_wait_s": 5,
    },
}


# The two finalists once more, on the training data whose licences are clear: UrduSpeech (broadcast
# and YouTube audio, docs/FAST_MODEL_DESIGN.md "Rights-clear models") is left out of the training
# data and of the vocabulary, the models start again from the public checkpoints, and the test uses
# only the benchmark sets with a clear licence. Same recipe as the weekend otherwise; layers are
# cut down to the count the weekend model ended with, by the same rule.
PLANS["clean"] = dict(
    PLANS["weekend"], families=["gigaam", "fc110"], finalists={"accurate": "gigaam", "fast": "fc110"},
    exclude_sources=["urduspeech"],
    train_screen="data/fast/clean/train_150h.jsonl", train_full="data/fast/clean/train.jsonl",
    tokens={"nemo": "data/fast/clean/tokenizer_bpe1024", "gigaam": "data/fast/clean/train.jsonl"},
    ends={"screen": 3.0, "full": 18.0, "cut": 32.0, "finish": 34.5},
    cut_like="weekend", prefix="urdu-fast-clean",
    test_sets="fleurs,cv23,kathbath,indicvoices,svq", test_long=["data/longform/fleurs_long.jsonl"],
    note="Rights-clear run: UrduSpeech is left out of the training data, the vocabulary and the test.",
)


def now() -> float:
    return time.time()


def stamp(t: float | None = None) -> str:
    return dt.datetime.fromtimestamp(t or now()).strftime("%a %d %b %H:%M")


class Search:
    def __init__(self, plan_name: str):
        self.name = plan_name
        self.plan = PLANS[plan_name]
        self.dir = ROOT / "runs/fast/search" / plan_name
        (self.dir / "logs").mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.s = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "plan": plan_name, "started": now(), "jobs": {}, "events": [], "screen": {}, "full": {}, "cut": {},
            "finish": {}, "test": {}}
        self.save()

    # ---------------------------------------------------------------- bookkeeping
    def rel(self, *parts: str) -> str:
        return str((self.dir.relative_to(ROOT)).joinpath(*parts))

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1, ensure_ascii=False))
        tmp.replace(self.state_path)
        try:
            self.report()
        except Exception as e:  # the report must never stop the search
            print("report failed:", repr(e), flush=True)

    def event(self, text: str) -> None:
        print(f"[{stamp()}] {text}", flush=True)
        self.s["events"].append([stamp(), text])
        self.save()

    def left(self, stage: str) -> float:
        """Hours until the end of a stage. The clock starts with the first full run; a run limited
        to screening (--until-stage screen) counts from its own start."""
        base = self.s.get("clock") or self.s["started"]
        return (base + self.plan["ends"][stage] * 3600 - now()) / 3600

    # ---------------------------------------------------------------- running things
    def wait_for_memory(self, key: str, need_gb: float = 7.0, longest_h: float = 12.0) -> None:
        """Hold a job back while the machine is short of memory.

        A job needs up to 8 GB and is stopped by scripts/capped.sh when the machine has under
        2.5 GB available; starting it into a full machine would only burn an attempt."""
        def avail() -> float:      # as scripts/capped.sh counts it: with the droppable ZFS cache
            try:
                return int(subprocess.run(["scripts/mem_available_kb.sh"], cwd=ROOT, capture_output=True,
                                          text=True, timeout=20).stdout.split()[0]) / 2**20
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                return 1e9

        t0, told = now(), False
        while avail() < need_gb and now() - t0 < longest_h * 3600:
            if not told:
                print(f"[{stamp()}] {key}: waiting, the machine has {avail():.1f} GB of memory available "
                      f"and the job is started at {need_gb:g}", flush=True)
                told = True
            time.sleep(60)
        if told:
            print(f"[{stamp()}] {key}: starting with {avail():.1f} GB available", flush=True)

    def job(self, key: str, cmd: list[str], *, hours: float, cpu: str | None = None, attempt: int = 0) -> bool:
        """Run one command (through capped.sh unless CAPPED=0). True when it exits with 0."""
        capped = os.environ.get("CAPPED", "1") != "0"
        unit = "urdu-asr-search-" + "".join(c if c.isalnum() else "-" for c in key) + f"-{int(now())}"
        env = dict(os.environ, UNIT_NAME=unit, LOCK_WAIT="86400")
        if cpu:
            env["CPU_MAX"] = cpu
        limit = hours * 3600 * 2 + 1800
        if capped:
            self.wait_for_memory(key)
        t0 = now()
        with open(self.dir / "logs" / f"{key}.log", "a") as log:
            log.write(f"\n===== {stamp()} attempt {attempt}: {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(["scripts/capped.sh", *cmd] if capped else cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=not capped)
            try:
                rc = proc.wait(timeout=limit)
            except KeyboardInterrupt:
                if not capped:
                    os.killpg(proc.pid, 9)     # the job runs in its own session; do not leave it behind
                raise
            except subprocess.TimeoutExpired:
                if capped:
                    subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", f"{unit}.scope"])
                else:
                    os.killpg(proc.pid, 9)     # the job and its data workers
                proc.wait()
                rc = -9
                log.write(f"\n===== stopped after {limit / 3600:.1f} h (time limit)\n")
        self.s["jobs"].setdefault(key, []).append({"rc": rc, "minutes": round((now() - t0) / 60, 1), "at": stamp(t0)})
        self.save()
        if rc != 0:
            print(f"[{stamp()}] job {key} ended with code {rc}", flush=True)
        return rc == 0

    @staticmethod
    def progress(out: str) -> dict | None:
        """Last line of a training run's dev_log.jsonl, with measured throughput."""
        p = ROOT / out / "dev_log.jsonl"
        if not p.exists():
            return None
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if not rows:
            return None
        r = rows[-1]
        done = r["step"] - r.get("resumed_from", 0)
        r["audio_s_per_step"] = r["audio_h"] * 3600 / max(done, 1)
        r["audio_h_per_h"] = r["audio_h"] / max(r["minutes"] / 60, 1e-6)
        r["best_wer"] = min((x.get("tdt") or x.get("ctc") or x)["wer"] for x in rows)
        return r

    def train(self, key: str, fam_name: str, *, init: str, fresh: bool, train: str, steps: int, hours: float,
              lr: float, warmup: int, drop: str | None = None, concat: bool = False) -> str | None:
        """Train (resuming after an interruption). Returns the best model's path, or None."""
        fam, kind = FAMILIES[fam_name], KINDS[FAMILIES[fam_name]["kind"]]
        out = self.rel(key)
        evals = max(3, min(40, round(hours * 2.5)))
        eval_every = max(50, steps // evals)
        prog = self.progress(out)
        if prog and prog["step"] >= steps and (ROOT / kind.best(out)).exists():
            return kind.best(out)      # finished in an earlier session
        # A stopped run (memory guard, GPU error) continues from its last save. It is given up
        # after four attempts in a row that saved nothing new, or 40 attempts in all.
        stuck = 0
        for attempt in range(40):
            start, a_init, a_fresh, a_drop = 0, init, fresh, drop
            prog = self.progress(out)
            if prog and (ROOT / kind.last(out)).exists():
                if prog["step"] >= steps:
                    break
                start, a_init, a_fresh, a_drop = prog["step"], kind.last(out), False, None
            cmd = kind.train_cmd(fam, init=a_init, fresh=a_fresh, train=train, out=out, steps=steps,
                                 eval_every=eval_every, warmup=warmup, lr=lr, drop=a_drop, start_step=start,
                                 concat=concat, limit_dev=self.plan["limit"],
                                 tokens=(self.plan.get("tokens") or {}).get(fam["kind"]))
            if self.job(f"{key}.train", cmd, hours=hours * (1 - start / steps) + 0.2, attempt=attempt):
                break
            after = self.progress(out)
            stuck = 0 if after and after["step"] > start and (ROOT / kind.last(out)).exists() else stuck + 1
            if stuck >= 4:
                self.event(f"{key}: four attempts in a row saved nothing new, given up")
                return None
            time.sleep(self.plan["retry_wait_s"])
        else:
            self.event(f"{key}: training stopped 40 times, given up")
            return None
        best = kind.best(out)
        if not (ROOT / best).exists():
            self.event(f"{key}: training ended without a model")
            return None
        last = ROOT / kind.last(out)
        if last.is_file():
            last.unlink()              # same content as a saved state we no longer need; frees disk
        return best

    def measure(self, key: str, fam_name: str, model: str) -> dict | None:
        """Export a model to GGUF, then score and time it in Handy's engine on the validation sets."""
        kind = KINDS[FAMILIES[fam_name]["kind"]]
        gguf_dir = self.rel("gguf")
        name = key.replace("/", "-")
        gguf = f"{gguf_dir}/{name}-Q8_0.gguf"
        if not (ROOT / gguf).exists() and not self.job(f"{key}.export", kind.export_cmd(model, gguf_dir, name), hours=0.3):
            self.event(f"{key}: export to GGUF failed")
            return None
        m = self.score(key, gguf)
        if m:
            m.update({"model": model, "gguf": gguf})
            # The target is timed again right before or after every candidate, so each speed ratio
            # compares two runs made minutes apart on the same machine load.
            t = self.score(key + ".target", TARGET_GGUF, speed_only=True)
            if t:
                m.update({"target_short": t["speed_short"], "target_long": t["speed_long"]})
        return m

    def score(self, key: str, gguf: str, speed_only: bool = False) -> dict | None:
        out = self.rel(key + ".score.json")
        if not (ROOT / out).exists():
            cmd = [PY, "scripts/fast/score_gguf.py", "--model", gguf, "--set", f"short={DEV}", "--set", f"long={DEV_LONG}",
                   "--threads", "8", "--out", out]
            if self.plan["limit"]:
                cmd += ["--limit", str(self.plan["limit"])]
            if speed_only:
                cmd += ["--speed-only", "--language", "none"]
            if not self.job(f"{key}.score", cmd, hours=0.5, cpu="800%"):
                self.event(f"{key}: scoring in the engine failed")
                return None
        r = json.loads((ROOT / out).read_text())
        sh, lo = r["sets"]["short"], r["sets"]["long"]
        m = {"size_mb": r["size_mb"], "speed_short": sh["times_real_time"], "speed_long": lo["times_real_time"]}
        if not speed_only:
            m.update({"short_wer": sh["wer"], "long_wer": lo["wer"], "val": round((sh["wer"] + lo["wer"]) / 2, 2),
                      "short_cer": sh["cer"], "long_cer": lo["cer"], "long_ins": lo["ins"]})
        return m

    def rate(self, fam_name: str) -> tuple[float, float]:
        """(hours of audio per hour, seconds of audio per step): measured in screening if available."""
        fam = FAMILIES[fam_name]
        sc = self.s["screen"].get(fam_name, {})
        return (sc.get("audio_h_per_h") or fam["est_audio_h_per_h"],
                sc.get("audio_s_per_step") or fam["est_audio_s_per_step"])

    # ---------------------------------------------------------------- stages
    def stage_target(self) -> None:
        if "target" in self.s:
            return
        m = self.score("target", TARGET_GGUF, speed_only=True)
        if m is None:
            raise SystemExit("the speed target could not be measured; nothing else makes sense without it")
        self.s["target"] = m
        self.event(f"speed target (parakeet-unified-en-0.6b): {m['speed_short']} x real time on clips, "
                   f"{m['speed_long']} x on long recordings")

    def stage_prepare(self) -> None:
        """For a plan that leaves sources out: its training files and the vocabulary made from them."""
        p = self.plan
        drop = set(p.get("exclude_sources") or [])
        if not drop or "prepared" in self.s:
            return
        src = {"train_screen": PLANS["weekend"]["train_screen"],
               "train_full": PLANS["weekend"]["train_full"]}
        done = {}
        for which in ("train_screen", "train_full"):
            kept, hours, left_out = [], 0.0, 0.0
            for line in open(ROOT / src[which], encoding="utf-8"):
                d = json.loads(line)
                if d["source"] in drop:
                    left_out += d["duration"] / 3600
                else:
                    kept.append(line)
                    hours += d["duration"] / 3600
            (ROOT / p[which]).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / p[which]).write_text("".join(kept), encoding="utf-8")
            done[which] = {"file": p[which], "hours": round(hours, 1), "left_out_hours": round(left_out, 1)}
        tok = (p.get("tokens") or {}).get("nemo")
        if tok and any(FAMILIES[f]["kind"] == "nemo" for f in p["families"]) and not (ROOT / tok / "tokenizer.model").exists():
            if not self.job("prepare.tokenizer", [NEMO_PY, "scripts/fast/make_tokenizer_nemo.py", "--manifest", p["train_full"],
                                                  "--out", tok], hours=0.3):
                raise SystemExit("the vocabulary could not be made from the reduced training data")
        self.s["prepared"] = done
        self.event(f"training data without {sorted(drop)}: {done['train_full']['hours']} h "
                   f"({done['train_full']['left_out_hours']} h left out), screening subset {done['train_screen']['hours']} h")

    def full_data_h(self) -> float:
        return (self.s.get("prepared") or {}).get("train_full", {}).get("hours") or self.plan["full_data_h"]

    def stage_screen(self) -> None:
        p = self.plan
        todo = [f for f in p["families"] if f not in self.s["screen"]]
        if todo:
            # Same audio for everyone; less of it if the stage would not fit its window.
            window = max(self.left("screen") - 0.4 * len(todo), 0.2)
            fit = window / sum(1 / FAMILIES[f]["est_audio_h_per_h"] for f in todo)
            budget = self.s.setdefault("screen_audio_h", round(min(p["screen_audio_h"], fit), 1))
            self.event(f"screening {todo} with {budget} h of training audio each")
        for f in todo:
            fam = FAMILIES[f]
            budget = self.s["screen_audio_h"]
            steps = max(100, round(budget * 3600 / fam["est_audio_s_per_step"]))
            rec = {"label": fam["label"], "status": "failed"}
            model = self.train(f"screen-{f}", f, init=fam["init"], fresh=True, train=p["train_screen"], steps=steps,
                               hours=budget / fam["est_audio_h_per_h"], lr=fam["lr"], warmup=min(1000, steps // 10))
            if model:
                prog = self.progress(self.rel(f"screen-{f}")) or {}
                rec.update({k: round(prog[k], 1) for k in ("audio_h", "audio_s_per_step", "audio_h_per_h") if k in prog})
                m = self.measure(f"screen-{f}", f, model)
                if m:
                    rec.update(m, status="ok")
            self.s["screen"][f] = rec
            self.event(f"screen {f}: " + (f"validation WER {rec['short_wer']} clips / {rec['long_wer']} long, "
                                          f"{rec['speed_short']} x real time" if rec["status"] == "ok" else "failed"))

    def stage_pick(self) -> None:
        if "finalists" in self.s:
            return
        if self.plan.get("finalists"):      # decided by an earlier search; nothing to choose here
            fixed = {line: f for line, f in self.plan["finalists"].items()
                     if self.s["screen"].get(f, {}).get("status") == "ok"}
            if not fixed:
                raise SystemExit("no candidate passed screening")
            self.s["finalists"] = fixed
            self.event(f"finalists (fixed by the plan): {fixed}")
            return
        t = self.s["target"]
        ok = {f: r for f, r in self.s["screen"].items() if r["status"] == "ok"}
        # A candidate far below the target speed cannot be brought up to it by removing layers
        # without losing most of the model, so it is not a finalist.
        def ratio(r: dict) -> float:
            return r["speed_short"] / r.get("target_short", t["speed_short"])

        usable = {f: r for f, r in ok.items() if ratio(r) >= 0.6}
        for f in ok:
            if f not in usable:
                self.s["screen"][f]["note"] = "below 0.6 x the target speed: not a finalist"
        if not usable:
            raise SystemExit("no candidate passed screening")
        by_wer = sorted(usable, key=lambda f: usable[f]["val"])
        accurate = by_wer[0]
        quick = [f for f in by_wer if f != accurate and ratio(usable[f]) >= 2]
        rest = [f for f in by_wer if f != accurate]
        fast = quick[0] if quick else (rest[0] if rest else None)
        self.s["finalists"] = {"accurate": accurate, **({"fast": fast} if fast else {})}
        self.event(f"finalists: {self.s['finalists']}")

    def stage_full(self) -> None:
        p = self.plan
        lines = list(self.s["finalists"].items())
        for i, (line, f) in enumerate(lines):
            if line in self.s["full"]:
                continue
            fam = FAMILIES[f]
            thr, per_step = self.rate(f)
            share = p["full_share"][line] / sum(p["full_share"][l] for l, _ in lines[i:])
            hours = max(self.left("full") * share - 0.4, 0.1)
            audio_h = min(hours * thr, p["full_max_epochs"] * self.full_data_h())
            steps = max(100, round(audio_h * 3600 / per_step))
            self.event(f"full training of {f} ({line}): {audio_h:.0f} h of audio, {steps} steps, about {audio_h / thr:.1f} h")
            rec = {"family": f, "status": "failed", "audio_h": round(audio_h)}
            model = self.train(f"full-{f}", f, init=self.s["screen"][f]["model"], fresh=False, train=p["train_full"],
                               steps=steps, hours=audio_h / thr, lr=fam["lr"], warmup=min(500, steps // 10))
            m = self.measure(f"full-{f}", f, model) if model else None
            if m:
                rec.update(m, status="ok")
            else:   # fall back to the screening model so the line is not lost
                rec.update({k: v for k, v in self.s["screen"][f].items() if k != "label"}, status="screen model kept")
            self.s["full"][line] = rec
            self.event(f"full {f}: validation WER {rec.get('short_wer')} clips / {rec.get('long_wer')} long ({rec['status']})")

    def cut_targets(self) -> dict[str, int]:
        """line -> layer count to stop at, for a plan that repeats another plan's models."""
        like = self.plan.get("cut_like")
        if not like:
            return {}
        path = ROOT / "runs/fast/search" / like / "state.json"
        other = json.loads(path.read_text()) if path.exists() else {}
        out = {}
        for line, f in self.s["finalists"].items():
            c = (other.get("cut") or {}).get(line) or {}
            same = c.get("family") == f and (c.get("current") or {}).get("layers")
            out[line] = same or FAMILIES[f]["layers"]      # nothing to copy: no cutting
        return out

    def stage_cut(self) -> None:
        p = self.plan
        targets = self.cut_targets()
        for line, f in self.s["finalists"].items():
            if line not in self.s["cut"]:
                full = self.s["full"][line]
                self.s["cut"][line] = {"family": f, "reference_val": full["val"],
                                       "current": dict(full, removed=[], layers=FAMILIES[f].get("layers")),
                                       "rounds": [], "fails": 0, "next_remove": None, "state": "open",
                                       **({"target_layers": targets[line]} if line in targets else {})}
        self.save()
        while True:
            progressed = False
            for line, c in self.s["cut"].items():
                if c["state"] != "open":
                    continue
                if len(c["rounds"]) >= p["max_cut_rounds"]:
                    c["state"] = "stopped: round limit"
                    continue
                if c.get("target_layers") and (c["current"].get("layers") or 0) <= c["target_layers"]:
                    c["state"] = f"stopped: {c['target_layers']} layers, as in the '{p['cut_like']}' model"
                    continue
                f = c["family"]
                thr, per_step = self.rate(f)
                need = p["recover_audio_h"] / thr + 0.7
                if self.left("cut") < need:
                    c["state"] = "out of time"
                    self.event(f"cut {line}: stopped, {self.left('cut'):.1f} h left and a round needs {need:.1f} h")
                    continue
                self.cut_round(line, c, thr, per_step)
                progressed = True
            if not progressed:
                break

    def cut_round(self, line: str, c: dict, thr: float, per_step: float) -> None:
        p, f = self.plan, c["family"]
        fam, kind = FAMILIES[f], KINDS[FAMILIES[f]["kind"]]
        k = len(c["rounds"]) + 1
        key = f"cut-{f}-r{k}"
        cur = c["current"]
        layers = cur.get("layers")
        remove = c["next_remove"] or (max(1, round(layers / 8)) if layers else 2)
        if c.get("target_layers") and layers:
            remove = max(1, min(remove, layers - c["target_layers"]))
        scan_out = self.rel(f"{key}.scan.json")
        if not (ROOT / scan_out).exists() and not self.job(
                f"{key}.scan", kind.scan_cmd(cur["model"], remove, scan_out, p["scan_clips"]), hours=1.0):
            c["state"] = "scan failed"
            self.event(f"cut {line}: layer scan failed, cutting stopped for this model")
            return
        scan = json.loads((ROOT / scan_out).read_text())
        before = len(scan["rounds"][0]["scan"])
        drop = sorted(scan["remove"])
        steps = max(100, round(p["recover_audio_h"] * 3600 / per_step))
        model = self.train(key, f, init=cur["model"], fresh=False, train=p["train_full"], steps=steps,
                           hours=p["recover_audio_h"] / thr, lr=fam["lr"] / 2, warmup=min(300, steps // 10),
                           drop=",".join(map(str, drop)))
        m = self.measure(key, f, model) if model else None
        rnd = {"round": k, "layers_before": before, "removed": drop, "layers_after": before - len(drop),
               "wer_right_after_removal": scan["rounds"][-1]["wer_after"], "scan_full_wer": scan["full_wer"]}
        if m is None:
            rnd["result"] = "failed to train or export"
            kept = False
        else:
            rnd.update(m)
            kept = m["val"] <= c["reference_val"] + p["cut_tolerance"]
            rnd["result"] = "kept" if kept else "rejected"
        c["rounds"].append(rnd)
        if kept:
            c["current"] = dict(m, layers=before - len(drop), removed=cur.get("removed", []) + [drop])
            c["fails"] = 0
        else:
            c["current"]["layers"] = before
            c["fails"] += 1
            if c["fails"] >= 2:
                c["state"] = "stopped: two cuts in a row failed"
            else:
                c["next_remove"] = max(1, len(drop) // 2)   # try a smaller cut once
        self.event(f"cut {line} round {k}: {before} -> {before - len(drop)} layers, validation "
                   f"{m['val'] if m else '-'} against {c['reference_val']} + {p['cut_tolerance']}: {rnd['result']}")

    def final_models(self) -> dict[str, dict]:
        """name -> record of every model that goes to the test: uncut and cut, per line."""
        out = {}
        pre = self.plan.get("prefix", "urdu-fast")
        for line, f in self.s["finalists"].items():
            full = self.s["full"].get(line)
            if full and "gguf" in full:
                out[f"{pre}-{f}"] = dict(full, line=line, family=f)
            c = self.s["cut"].get(line)
            if c and c["current"].get("removed"):
                out[f"{pre}-{f}-{c['current']['layers']}layers"] = dict(c["current"], line=line, family=f)
        for name, rec in self.s["finish"].items():
            if rec.get("result") == "kept":
                src = out.pop(rec["from"], None)
                if src:
                    out[name] = dict(rec, line=src["line"], family=src["family"])
        return out

    def stage_finish(self) -> None:
        """Long-recording fine-tune, only for models whose long recordings are clearly worse."""
        p = self.plan
        for name, rec in list(self.final_models().items()):
            new = name + "-long"
            f = rec["family"]
            kind = KINDS[FAMILIES[f]["kind"]]
            if new in self.s["finish"] or name.endswith("-long") or not kind.can_concat:
                continue
            if rec["long_wer"] <= rec["short_wer"] + p["long_gap"]:
                continue
            if FAMILIES[f].get("no_concat"):
                self.s["finish"][new] = {"from": name, "result": "skipped"}
                self.event(f"finish {name}: joined clips of 40 s do not fit on this GPU for this model; no long-recording fine-tune")
                continue
            thr, per_step = self.rate(f)
            if self.left("finish") < p["recover_audio_h"] / thr + 0.5:
                self.event(f"finish {name}: no time left for the long-recording fine-tune")
                continue
            steps = max(100, round(p["recover_audio_h"] * 3600 / per_step))
            model = self.train(f"finish-{name}", f, init=rec["model"], fresh=False, train=p["train_full"], steps=steps,
                               hours=p["recover_audio_h"] / thr, lr=FAMILIES[f]["lr"] / 4, warmup=min(300, steps // 10),
                               concat=True)
            m = self.measure(f"finish-{name}", f, model) if model else None
            out = {"from": name, "result": "failed"}
            if m:
                out.update(m, layers=rec.get("layers"), removed=rec.get("removed"),
                           result="kept" if m["val"] < rec["val"] else "rejected")
            self.s["finish"][new] = out
            self.event(f"finish {name}: long-recording fine-tune {out['result']}"
                       + (f", validation {m['short_wer']} clips / {m['long_wer']} long" if m else ""))

    def stage_test(self) -> None:
        lim = self.plan["test_limit"]     # set only in the smoke plan: a few clips, results kept out of the tables
        extra = ["--limit", str(lim)] if lim else []
        long_out = "results/longform" if not lim else self.rel("test-longform")
        sets = self.plan.get("test_sets")          # None: every set of the benchmark
        long_tests = self.plan.get("test_long") or ["data/longform/fleurs_long.jsonl", "data/longform/csalt_long.jsonl"]
        (ROOT / "export/fast").mkdir(parents=True, exist_ok=True)
        for name, rec in self.final_models().items():
            if lim:
                name = "smoke-" + name
            t = self.s["test"].setdefault(name, {})
            gguf = f"export/fast/{name}-Q8_0.gguf"
            if not (ROOT / gguf).exists():
                shutil.copyfile(ROOT / rec["gguf"], ROOT / gguf)
            if "benchmark" not in t:
                ok = self.job(f"test-{name}.benchmark", [PY, "scripts/benchmark.py", "run", "--model", gguf, "--name", name,
                                                        "--kind", "gguf", "--threads", "8", *extra,
                                                        *(["--sets", "fleurs"] if lim else ["--sets", sets] if sets else [])],
                              hours=2.0, cpu="800%")
                t["benchmark"] = "done" if ok else "failed"
            if "long" not in t:
                ok = self.job(f"test-{name}.long", [PY, "scripts/evaluate_ggml.py", "--ggml", gguf,
                                                   *[a for t_ in long_tests for a in ("--test", t_)],
                                                   "--out", f"{long_out}/{name}-Q8_0", *extra], hours=1.0, cpu="800%")
                t["long"] = "done" if ok else "failed"
            if "speed" not in t:
                t["speed"] = {}
                for label, manifest, limit in (("short", "data/benchmark/urdu-v1/fleurs.jsonl", "100"),
                                               ("long", "data/longform/fleurs_long.jsonl", "10")):
                    log = self.dir / "logs" / f"test-{name}.speed-{label}.log"
                    before = log.stat().st_size if log.exists() else 0
                    if self.job(f"test-{name}.speed-{label}", [PY, "scripts/speed_test.py", "--model", gguf, "--manifest", manifest,
                                                               "--limit", limit, "--threads", "8", "--language", "ur",
                                                               "--repeat", "2"], hours=0.3, cpu="800%"):
                        with open(log) as fh:
                            fh.seek(before)
                            lines = [l for l in fh if l.startswith("{")]
                        if lines:
                            t["speed"][label] = json.loads(lines[-1])["times_real_time"]
                            if not lim:
                                with open(ROOT / "results/speed_cpu.jsonl", "a") as fh:
                                    fh.write(lines[-1])
            self.save()
            self.event(f"test {name}: benchmark {t['benchmark']}, long recordings {t['long']}, speed {t['speed']}")
        if not lim:
            subprocess.run([PY, "scripts/benchmark.py", "table"], cwd=ROOT)

    def run(self, until: str | None = None) -> None:
        self.event(f"search '{self.name}' running; started {stamp(self.s['started'])}")
        if until is None and "clock" not in self.s:
            self.s["clock"] = now()
        self.stage_target()
        self.stage_prepare()
        self.stage_screen()
        if until == "screen":
            self.event("stopped after screening, as asked; run again without --until-stage to continue")
            return
        self.stage_pick()
        self.stage_full()
        self.stage_cut()
        self.stage_finish()
        self.stage_test()
        self.s["finished"] = now()
        self.event("search finished")

    # ---------------------------------------------------------------- report
    def report(self) -> None:
        s, p = self.s, self.plan
        t = s.get("target")
        md = [f"# Fast-model search `{self.name}`", "",
              f"Written by `scripts/fast/search.py` after every step. Started {stamp(s['started'])}; "
              + (f"finished {stamp(s['finished'])}." if "finished" in s else f"last update {stamp()}."), "",
              "Validation WER is measured on the exported 8-bit GGUF file in Handy's engine: 600 clips "
              "(`data/fast/dev.jsonl`) and 42 joined recordings (`data/longform/dev_long.jsonl`). "
              "Speed is seconds of audio per second on the CPU of the machine running the search, with 8 threads.", ""]
        if p.get("note"):
            md += [p["note"], ""]
        if t:
            md += [f"Speed target, `parakeet-unified-en-0.6b` on the same audio: **{t['speed_short']}** on clips, "
                   f"**{t['speed_long']}** on long recordings at the start. It is timed again next to every "
                   "candidate, and the ratios below use that paired measurement.", ""]

        def row(name: str, r: dict, extra: list[str] | None = None) -> str:
            def rel_speed(key: str) -> str:
                if not t or key not in r:
                    return "–"
                return f"{r[key]:.0f} ({r[key] / r.get(key.replace('speed', 'target'), t[key]):.1f}x target)"
            cells = [name, *(extra or []), str(r.get("short_wer", "–")), str(r.get("long_wer", "–")), str(r.get("val", "–")),
                     rel_speed("speed_short"), rel_speed("speed_long"), str(r.get("size_mb", "–"))]
            return "| " + " | ".join(cells) + " |"

        head = "validation WER, clips | validation WER, long | mean | speed, clips | speed, long | file MB |"
        if s["screen"]:
            md += [f"## Stage 1: screening ({s.get('screen_audio_h', '?')} h of training audio each, from "
                   f"`{p['train_screen']}`)", "", "| candidate | start | state | " + head, "|---|---|---|" + "---|" * 6]
            md += [row(f, r, [r["label"], r["status"] + (", " + r["note"] if "note" in r else "")])
                   for f, r in s["screen"].items()]
            md += [""]
        if "finalists" in s:
            md += ["Finalists: " + ", ".join(f"{line}: `{f}`" for line, f in s["finalists"].items()) + ".", ""]
        if s["full"]:
            md += [f"## Stage 2: training on all data (`{p['train_full']}`)", "",
                   "| line | family | training audio, h | state | " + head, "|---|---|---|---|" + "---|" * 6]
            md += [row(line, r, [r["family"], str(r.get("audio_h", "–")), r["status"]]) for line, r in s["full"].items()]
            md += [""]
        for line, c in s["cut"].items():
            md += [f"## Stage 3: layer cutting, {line} line (`{c['family']}`)", "",
                   f"A cut is kept while the mean validation WER stays within {p['cut_tolerance']} points of the "
                   f"uncut model ({c['reference_val']}). State: {c['state']}.", "",
                   "| round | layers | removed | WER right after removal (no training) | result | " + head,
                   "|---|---|---|---|---|" + "---|" * 6]
            md += [row(str(r["round"]), r, [f"{r['layers_before']} → {r['layers_after']}", str(r["removed"]),
                                            f"{r['wer_right_after_removal']} (all layers: {r['scan_full_wer']})", r["result"]])
                   for r in c["rounds"]]
            md += [""]
        if s["finish"]:
            md += ["## Stage 4: long-recording fine-tune", "", "| model | from | result | " + head, "|---|---|---|" + "---|" * 6]
            md += [row(n, r, [r["from"], r["result"]]) for n, r in s["finish"].items()]
            md += [""]
        if s["test"]:
            md += ["## Stage 5: test", "", "Frozen benchmark and long-recording test: see `benchmark/urdu-v1-results.md`."
                   + (f" Sets run: {p['test_sets']}." if p.get("test_sets") else ""), "",
                   "| model | benchmark | long recordings | speed on 100 benchmark clips | speed on 10 long recordings |",
                   "|---|---|---|---|---|"]
            md += [f"| {n} | {r.get('benchmark', '–')} | {r.get('long', '–')} | {r.get('speed', {}).get('short', '–')} | "
                   f"{r.get('speed', {}).get('long', '–')} |" for n, r in s["test"].items()]
            md += [""]
        md += ["## Log", ""] + [f"- {a}: {b}" for a, b in s["events"][-60:]]
        (self.dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=list(PLANS), required=True)
    ap.add_argument("--report", action="store_true", help="only rewrite REPORT.md from the saved state")
    ap.add_argument("--until-stage", choices=["screen"], default=None,
                    help="stop after this stage (screening can run on an earlier night; the clock of the "
                         "later stages starts with the full run)")
    ap.add_argument("--after-plan", choices=list(PLANS), default=None,
                    help="start only when this other plan's search has finished (its state says so)")
    args = ap.parse_args()
    os.chdir(ROOT)
    if not args.report:
        # One driver per plan: a second copy started while the first is still running leaves at once
        # instead of starting the same jobs again.
        import fcntl
        lock_dir = ROOT / "runs/fast/search" / args.plan
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock = open(lock_dir / "driver.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("another driver is running this plan; leaving")
            raise SystemExit(75)
    if args.after_plan and not args.report and not (ROOT / "runs/fast/search" / args.plan / "state.json").exists():
        other = ROOT / "runs/fast/search" / args.after_plan / "state.json"

        def other_finished() -> bool:
            try:
                return "finished" in json.loads(other.read_text())
            except (OSError, ValueError):
                return False

        if not other_finished():
            print(f"[{stamp()}] plan '{args.plan}' waits for the search '{args.after_plan}' to finish", flush=True)
            while not other_finished():
                time.sleep(120)
    search = Search(args.plan)
    if "finished" in search.s and not args.report:
        print("this search has finished; see", search.dir / "REPORT.md")
        return
    if args.report:
        search.report()
        print(search.dir / "REPORT.md")
        return
    search.run(args.until_stage)


if __name__ == "__main__":
    main()
