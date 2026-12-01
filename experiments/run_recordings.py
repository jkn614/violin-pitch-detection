"""직접 녹음한 바이올린 소리로 세 방식을 비교한다.

data/recordings/ 아래 파일 이름 규칙:
    open_G3.m4a, open_D4.m4a, open_A4.m4a, open_E5.m4a   개방현 (정답 음 이름을 파일 이름에)
    scale_A.m4a                                           음계 (정답 없이 세 방식의 궤적 비교)
    vibrato_A4.m4a                                        비브라토
tuning.txt 에 튜너 기준 A4 주파수를 한 줄로 적는다 (예: 442). 없으면 440.

    python -m experiments.run_recordings
"""
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pitch.audio import read_audio
from pitch.methods import METHODS
from pitch.signals import NOTE_NAMES, SR, cents

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "recordings")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
COLORS = {"FFT peak": "#d1495b", "Autocorrelation": "#2e86ab", "YIN": "#3b7d3b"}
FRAME, HOP = 2048, 512


def note_to_hz(name, a4):
    m = re.fullmatch(r"([A-G]#?)(\d)", name)
    semis = NOTE_NAMES.index(m.group(1)) + 12 * (int(m.group(2)) + 1)
    return a4 * 2 ** ((semis - 69) / 12)


def track(x):
    """프레임마다 세 방식의 추정값. 소리가 작은 프레임(RMS가 최대의 10% 미만)은 건너뛴다."""
    starts = list(range(0, len(x) - FRAME + 1, HOP))
    rms = np.array([np.sqrt(np.mean(x[s: s + FRAME] ** 2)) for s in starts])
    voiced = rms > 0.1 * rms.max()
    t = (np.array(starts) + FRAME / 2) / SR
    est = {name: np.array([f(x[s: s + FRAME], SR) if v else np.nan for s, v in zip(starts, voiced)])
           for name, f in METHODS.items()}
    return t, voiced, est


def main():
    a4 = 440.0
    tf = os.path.join(DATA, "tuning.txt")
    if os.path.exists(tf):
        a4 = float(open(tf).read().strip())
    files = sorted(f for f in glob.glob(os.path.join(DATA, "*")) if not f.endswith(".txt"))
    if not files:
        print("data/recordings/ 에 녹음 파일이 없습니다")
        return
    rows = []
    tracks = {}
    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        x = read_audio(path)
        x = x / (np.max(np.abs(x)) + 1e-12)
        t, voiced, est = track(x)
        tracks[base] = (t, est)
        kind, _, label = base.partition("_")
        truth = note_to_hz(label, a4) if kind in ("open", "vibrato") else None
        for name in METHODS:
            e = est[name][voiced]
            row = {"file": base, "method": name, "voiced_frames": int(voiced.sum()),
                   "median_hz": round(float(np.nanmedian(e)), 2)}
            if truth:
                c = np.array([cents(v, truth) for v in e])
                a = np.abs(np.where(np.isnan(c), 1e4, c))
                row.update({"nominal_hz": round(truth, 2),
                            "median_cents_vs_nominal": round(float(np.nanmedian(c)), 1),
                            "wrong_note_rate": round(float(np.mean(a > 50)), 3),
                            "octave_error_rate": round(float(np.mean(a > 600)), 3)})
            # 세 방식 중 YIN과의 차이 (정답 없는 음계용)
            if name != "YIN":
                d = 1200 * np.log2(e / est["YIN"][voiced])
                row["median_abs_cents_vs_YIN"] = round(float(np.nanmedian(np.abs(d))), 1)
            rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, "recordings.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("  saved results/recordings.csv")

    n = len(tracks)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.4 * n), squeeze=False)
    for ax, (base, (t, est)) in zip(axes[:, 0], tracks.items()):
        for name in METHODS:
            ax.plot(t, est[name], ".", ms=2.5, color=COLORS[name], label=name)
        ax.set_yscale("log")
        ax.set_ylabel("Hz")
        ax.set_title(base)
    axes[0, 0].legend(fontsize=8, markerscale=3, ncol=3)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "8_recordings.png"), dpi=150)
    print("  saved figures/8_recordings.png")


if __name__ == "__main__":
    main()
