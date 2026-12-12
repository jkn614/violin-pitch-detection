"""녹음 파일 하나(여러 음을 쉬면서 차례로 친 것)를 음마다 잘라 세 방식을 비교한다.

    python -m experiments.run_recording_session

data/recordings/session.m4a : 바이올린 앱(Real Violin Solo) 소리를 휴대폰 스피커로 내고 녹음한 것
data/recordings/session_notes.txt : 친 순서대로 음 이름 (한 줄에 하나)
data/recordings/tuning.txt : 기준 A4 주파수 (없으면 440)

앱 소리에는 비브라토가 기본으로 들어 있어서 프레임마다 정답이 조금씩 흔들린다.
그래서 음마다 (1) 프레임 추정값의 중앙값이 그 음의 이론 주파수와 몇 센트 다른지,
(2) 비브라토 흔들림 폭(센트 표준편차), (3) 50센트·600센트를 넘는 프레임 비율을 본다.
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from pitch.audio import read_audio
from pitch.methods import METHODS
from pitch.signals import NOTE_NAMES, SR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "recordings")
COLORS = {"FFT peak": "#d1495b", "Autocorrelation": "#2e86ab", "YIN": "#3b7d3b"}
MARKERS = {"FFT peak": "o", "Autocorrelation": "s", "YIN": "^"}
FRAME, HOP = 2048, 512


def note_to_hz(name, a4):
    m = re.fullmatch(r"([A-G]#?)(\d)", name)
    semis = NOTE_NAMES.index(m.group(1)) + 12 * (int(m.group(2)) + 1)
    return a4 * 2 ** ((semis - 69) / 12)


def segments(x, min_len=0.4):
    """소리가 나는 구간 찾기: 50ms마다 RMS를 재서 최대의 5%를 넘는 구간 중 0.4초 이상인 것."""
    win = int(0.05 * SR)
    rms = np.array([np.sqrt(np.mean(x[i: i + win] ** 2)) for i in range(0, len(x) - win, win)])
    on = rms > 0.05 * rms.max()
    segs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * win / SR >= min_len:
                # 앞뒤 0.1초(활 긋기 시작/끝)는 빼고 쓴다
                segs.append(((start + 2) * win, (i - 2) * win))
            start = None
    return segs


def main():
    a4 = 440.0
    tf = os.path.join(DATA, "tuning.txt")
    if os.path.exists(tf):
        a4 = float(open(tf).read().strip())
    notes = [l.strip() for l in open(os.path.join(DATA, "session_notes.txt")) if l.strip()]
    x = read_audio(os.path.join(DATA, "session.m4a"))
    x = x / np.max(np.abs(x))
    segs = segments(x)
    if len(segs) != len(notes):
        raise SystemExit(f"찾은 구간 {len(segs)}개, 적힌 음 {len(notes)}개: 개수가 다릅니다")

    rows, tracks = [], []
    for (s, e), note in zip(segs, notes):
        truth = note_to_hz(note, a4)
        starts = range(s, e - FRAME + 1, HOP)
        t = np.array([(i + FRAME / 2) / SR for i in starts])
        for name, detect in METHODS.items():
            est = np.array([detect(x[i: i + FRAME], SR) for i in starts])
            c = np.where(est > 0, 1200 * np.log2(np.maximum(est, 1e-9) / truth), np.nan)
            a = np.abs(np.nan_to_num(c, nan=1e4))
            ok = np.abs(c) < 600
            rows.append({"note": note, "nominal_hz": round(truth, 2), "method": name, "frames": len(est),
                         "median_hz": round(float(np.median(est)), 2),
                         "center_cents_vs_nominal": round(float(np.nanmedian(c)), 1),
                         "vibrato_std_cents": round(float(np.nanstd(c[ok])), 1) if ok.any() else "",
                         "wrong_note_rate": round(float(np.mean(a > 50)), 3),
                         "octave_error_rate": round(float(np.mean(a > 600)), 3)})
            tracks.append((note, name, t, est))
    path = os.path.join(ROOT, "results", "recording_session.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  saved results/recording_session.csv")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    seen = set()
    for (s, e), note in zip(segs, notes):
        f = note_to_hz(note, a4)
        ax.hlines(f, s / SR, e / SR, color="black", lw=1, ls=":")
        ax.text((s + e) / 2 / SR, f * 1.06, note, ha="center", fontsize=7)
    for note, name, t, est in tracks:
        lab = name if name not in seen else None
        seen.add(name)
        ax.plot(t, np.where(est > 0, est, np.nan), MARKERS[name], ms=2.2, color=COLORS[name], label=lab)
    ax.set_yscale("log")
    ax.set_yticks([196, 294, 440, 659, 880, 1320])
    ax.set_yticklabels(["196", "294", "440", "659", "880", "1320"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(170, 2300)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Estimated pitch (Hz)")
    ax.set_title("Violin app recording: open strings G D A E, then A-string scale (dotted = nominal pitch)")
    ax.legend(fontsize=8, markerscale=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "10_recording.png"), dpi=150)
    print("  saved figures/10_recording.png")


if __name__ == "__main__":
    main()
