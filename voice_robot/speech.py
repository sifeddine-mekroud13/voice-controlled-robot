"""Audio capture (mono 16-bit WAV) and speech recognition.

Recording uses python-sounddevice when PortAudio is available, otherwise ALSA `arecord`
(Linux without root access to install libportaudio2).

Transcription backends (ASR_BACKEND in .env):
  local  : faster-whisper on the CPU (default; no network, no key). ASR_MODEL = model folder or size name.
  openai : any OpenAI-compatible /audio/transcriptions endpoint (ASR_BASE_URL, ASR_API_KEY, ASR_MODEL).
Aristote (the course's free LLM service) offers chat models only, so ASR runs locally by default.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class AudioError(RuntimeError):
    pass


# ---- devices / recording ----------------------------------------------------
def _sounddevice():
    try:
        import sounddevice as sd  # noqa: F401
        return sd
    except (ImportError, OSError):
        return None


def list_devices() -> str:
    sd = _sounddevice()
    if sd:
        return str(sd.query_devices())
    if shutil.which("arecord"):
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
        return "sounddevice/PortAudio unavailable: using ALSA arecord.\n" + out + \
               "\nUse --device hw:CARD,DEV (e.g. --device hw:0,0) or omit for the default input."
    raise AudioError("no audio backend: install libportaudio2 (sounddevice) or alsa-utils (arecord)")


def record(output: str | Path, seconds: float = 4.0, device=None, on_start=None) -> Path:
    if not 0.5 <= seconds <= 15:
        raise AudioError("--seconds must be between 0.5 and 15")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sd = _sounddevice()
    if sd:
        dev = int(device) if device not in (None, "") and str(device).isdigit() else device
        sample_rate = int(sd.query_devices(dev, "input")["default_samplerate"])
        if on_start:
            on_start()
        audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1,
                       dtype="int16", device=dev, blocking=True)
        _write_wav(output, audio.reshape(-1), sample_rate)
    elif shutil.which("arecord"):
        sample_rate = 16000  # ALSA 'plug' layer resamples from the device's native rate
        cmd = ["arecord", "-q", "-f", "S16_LE", "-c", "1", "-r", str(sample_rate), "-t", "raw"]
        if device not in (None, ""):
            cmd += ["-D", f"plug{device}" if str(device).startswith("hw:") else str(device)]
        if on_start:
            on_start()
        p = subprocess.run(cmd + ["-d", str(int(np.ceil(seconds)))], capture_output=True, timeout=seconds + 10)
        if p.returncode != 0:
            raise AudioError(f"arecord failed: {p.stderr.decode(errors='ignore').strip()}")
        audio = np.frombuffer(p.stdout, dtype=np.int16)[: int(seconds * sample_rate)]
        _write_wav(output, audio, sample_rate)
    else:
        raise AudioError("no audio backend: install libportaudio2 (sounddevice) or alsa-utils (arecord)")
    check_wav(output)
    return output


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)          # 16-bit PCM
        w.setframerate(sample_rate)
        w.writeframes(audio.astype(np.int16).tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise AudioError("expected 16-bit PCM WAV")
        sr, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return data, sr


def check_wav(path: str | Path) -> dict:
    """Reject empty or all-zero recordings (background noise can still pass)."""
    data, sr = read_wav(path)
    if data.size == 0:
        raise AudioError(f"{path}: empty recording")
    peak = int(np.abs(data.astype(np.int32)).max())
    if peak == 0:
        raise AudioError(f"{path}: all-zero signal (microphone muted or wrong device?)")
    rms = float(np.sqrt(np.mean((data / 32768.0) ** 2)))
    return {"seconds": round(data.size / sr, 2), "sample_rate": sr, "peak": peak, "rms": round(rms, 4)}


# ---- transcription ----------------------------------------------------------
_local_model = None


def asr_settings() -> dict:
    return {"backend": os.getenv("ASR_BACKEND", "local"),
            "model": os.getenv("ASR_MODEL", "models/whisper-small"),
            "base_url": os.getenv("ASR_BASE_URL", ""),
            "api_key": os.getenv("ASR_API_KEY", "")}


def _resolve_model(name: str) -> str:
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / p
    return str(p) if p.exists() else name  # a size name like "small" is downloaded by faster-whisper


def transcribe(path: str | Path, language: str | None = None) -> tuple[str, float]:
    """Return (transcript, wall-clock seconds of the transcription call)."""
    s = asr_settings()
    check_wav(path)
    if s["backend"] == "local":
        global _local_model
        from faster_whisper import WhisperModel
        if _local_model is None:
            _local_model = WhisperModel(_resolve_model(s["model"]), device="cpu", compute_type="int8")
        t0 = time.perf_counter()
        segs, _ = _local_model.transcribe(str(path), language=language or os.getenv("ASR_LANGUAGE") or None, beam_size=5,
                                          condition_on_previous_text=False, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segs).strip()
        return text, time.perf_counter() - t0
    if s["backend"] == "openai":
        from openai import OpenAI
        client = OpenAI(base_url=s["base_url"] or None, api_key=s["api_key"], timeout=20.0, max_retries=0)
        t0 = time.perf_counter()
        with Path(path).open("rb") as audio_file:
            result = client.audio.transcriptions.create(model=s["model"], file=audio_file)
        return result.text.strip(), time.perf_counter() - t0
    raise AudioError(f"unknown ASR_BACKEND {s['backend']!r}")
