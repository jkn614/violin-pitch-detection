"""실험용 인공 신호. 정답 주파수를 정확히 알 수 있다.

seed를 고정해서 누가 돌려도 같은 신호가 나온다.
"""
import numpy as np

SR = 44100
A4 = 440.0
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_hz(m, a4=A4):
    return a4 * 2 ** ((m - 69) / 12)


def hz_to_midi(f, a4=A4):
    return 69 + 12 * np.log2(f / a4)


def note_name(m):
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def cents(measured, truth):
    """측정값이 정답에서 몇 센트 떨어졌는지. 반음 = 100센트."""
    if measured <= 0:
        return np.nan
    return 1200 * np.log2(measured / truth)


def sine(f, dur, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return np.sin(2 * np.pi * f * t)


def violin_like(f, dur, sr=SR, n_harm=12, missing_fundamental=False, vibrato_cents=0.0,
                vibrato_rate=5.5, seed=0, fund_gain=1.0):
    """배음이 섞인 현악기 비슷한 소리 (톱니파처럼 n번째 배음 세기 1/n).

    배음마다 위상을 무작위로 주어 순수 톱니파보다 실제 소리에 가깝게 했다.
    missing_fundamental=True 이면 1번째 배음(기본음)을 지운다.
    fund_gain 으로 기본음 세기만 따로 줄일 수 있다 (1 = 그대로, 0 = 지움).
    vibrato_cents>0 이면 음 높이가 ±vibrato_cents 만큼 vibrato_rate Hz로 흔들린다.
    """
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    if vibrato_cents > 0:
        inst_f = f * 2 ** (vibrato_cents / 1200 * np.sin(2 * np.pi * vibrato_rate * t))
    else:
        inst_f = np.full(n, f)
    phase = 2 * np.pi * np.cumsum(inst_f) / sr
    x = np.zeros(n)
    for k in range(1, n_harm + 1):
        if missing_fundamental and k == 1:
            continue
        if k * f >= sr / 2:
            break
        gain = fund_gain if k == 1 else 1.0
        x += gain * (1.0 / k) * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    return x / np.max(np.abs(x)), inst_f


def add_noise(x, snr_db, seed=0):
    """신호 대 잡음비(SNR, dB)에 맞춰 백색 잡음을 더한다."""
    rng = np.random.default_rng(seed)
    p_signal = np.mean(x ** 2)
    p_noise = p_signal / (10 ** (snr_db / 10))
    return x + rng.normal(0, np.sqrt(p_noise), len(x))


def frames(x, frame_len, hop):
    """신호를 frame_len 길이로 hop만큼씩 밀며 자른다."""
    return [x[i: i + frame_len] for i in range(0, len(x) - frame_len + 1, hop)]
