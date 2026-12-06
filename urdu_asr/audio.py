"""Audio loading and training-time augmentation.

The augmentations target the audio people actually dictate in: phone mics,
WhatsApp voice notes (narrow-band, compressed), background noise, fast talkers.
"""
from __future__ import annotations

import random

import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    try:
        wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
    except Exception:
        import librosa

        wav, file_sr = librosa.load(path, sr=None, mono=True)
    if file_sr != sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def speed_perturb(wav: np.ndarray, factor: float) -> np.ndarray:
    """Kaldi-style speed change by resampling (factor 1.1 = 10% faster and higher pitched)."""
    import librosa

    return librosa.resample(wav, orig_sr=int(SR * factor), target_sr=SR)


def _coloured_noise(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    """Noise with a 1/f^exponent power spectrum: 0 = white (hiss), 1 = pink, 2 = brown (rumble)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    freqs[0] = freqs[1] if n > 1 else 1.0
    noise = np.fft.irfft(spec / freqs ** (exponent / 2), n)
    return (noise / (np.std(noise) + 1e-9)).astype(np.float32)


def _reverb(wav: np.ndarray, rng: np.random.Generator, rt60: float) -> np.ndarray:
    """Small-room reverberation from a synthetic exponentially decaying impulse response."""
    from scipy.signal import fftconvolve

    n = int(rt60 * SR)
    rir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)  # -60 dB at rt60
    rir[0] = 1.0  # direct path
    rir[1:] *= 0.3 / (np.sqrt(np.sum(rir[1:] ** 2)) + 1e-9)
    out = fftconvolve(wav, rir)[: len(wav)]
    return out.astype(np.float32)


def _noise_clip(n: int, rng: random.Random, nrng: np.random.Generator, noise_files: list[str] | None) -> np.ndarray:
    """``n`` samples of unit-variance noise: a recorded file when available, else coloured noise."""
    if noise_files and rng.random() < 0.7:
        try:
            noise = load_audio(rng.choice(noise_files))
            if len(noise) < n:
                noise = np.tile(noise, n // max(len(noise), 1) + 1)
            start = rng.randrange(len(noise) - n + 1)
            noise = noise[start:start + n]
            return (noise / (np.std(noise) + 1e-9)).astype(np.float32)
        except Exception:
            pass
    return _coloured_noise(n, nrng, rng.choice([0.0, 0.0, 1.0, 2.0]))


def noise_only(n: int, rng: random.Random, noise_files: list[str] | None = None) -> np.ndarray:
    """A window with no speech in it, at a random (mostly low) level."""
    nrng = np.random.default_rng(rng.randrange(2**31))
    return _noise_clip(n, rng, nrng, noise_files) * (10 ** (rng.uniform(-60, -20) / 20))


def augment_window(wav: np.ndarray, rng: random.Random, noise_files: list[str] | None = None) -> np.ndarray:
    """Recording-condition augmentation for one training window (speed is applied before this).

    Reverberation (laptop mic in a room), narrow-band audio (phone calls, voice notes), level
    changes and additive noise: recorded noise when ``noise_files`` is given, otherwise white /
    pink / brown noise.
    """
    import librosa

    nrng = np.random.default_rng(rng.randrange(2**31))
    if rng.random() < 0.2:
        wav = _reverb(wav, nrng, rng.uniform(0.15, 0.7))
    if rng.random() < 0.25:
        wav = librosa.resample(librosa.resample(wav, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR)
    if rng.random() < 0.5:
        wav = wav * (10 ** (rng.uniform(-10, 6) / 20))
    if rng.random() < 0.5:
        power = float(np.mean(wav**2)) + 1e-10
        snr = rng.uniform(5, 30)
        noise = _noise_clip(len(wav), rng, nrng, noise_files)
        wav = wav + noise * np.sqrt(power / (10 ** (snr / 10)))
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav.astype(np.float32)
