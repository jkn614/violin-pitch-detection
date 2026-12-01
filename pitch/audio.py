"""녹음 파일 읽기/쓰기. 휴대폰 녹음(m4a 등)은 ffmpeg로 44.1kHz 모노 wav로 바꿔 읽는다."""
import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from pitch.signals import SR


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    data = (x * 32767).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)


def _read_wav16(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("16-bit wav only")
    x = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def read_audio(path, sr=SR):
    """아무 형식이나 읽어서 sr Hz 모노 float 배열로 돌려준다."""
    try:
        x, file_sr = _read_wav16(path)
        if file_sr == sr:
            return x
    except (wave.Error, ValueError, EOFError):
        pass
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("wav(16-bit, 44.1kHz)가 아니면 ffmpeg가 필요합니다")
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "a.wav")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-ac", "1",
                        "-ar", str(sr), "-sample_fmt", "s16", out], check=True)
        x, _ = _read_wav16(out)
    return x
