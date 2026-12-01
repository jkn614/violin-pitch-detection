"""인공 신호 실험 전체를 돌리고 results/ 에 CSV, figures/ 에 그래프를 저장한다.

    python -m experiments.run_synthetic          # 전부
    python -m experiments.run_synthetic notes    # 하나만

모든 신호는 seed를 고정해서 다시 돌려도 같은 숫자가 나온다 (실행 시간만 컴퓨터마다 다르다).
"""
import csv
import os
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pitch.methods import METHODS
from pitch.signals import (SR, add_noise, cents, frames, midi_to_hz, note_name, sine,
                           violin_like)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

COLORS = {"FFT peak": "#d1495b", "Autocorrelation": "#2e86ab", "YIN": "#3b7d3b"}
MARKERS = {"FFT peak": "o", "Autocorrelation": "s", "YIN": "^"}
GROSS = 50.0    # 50센트를 넘으면 다른 음 이름으로 읽은 것
OCTAVE = 600.0  # 600센트를 넘으면 옥타브(또는 배음) 수준으로 크게 틀린 것
HOP = 1024


def save_csv(name, rows):
    path = os.path.join(RES, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  saved", os.path.relpath(path, ROOT))


def save_fig(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  saved", os.path.relpath(path, ROOT))


def summarize(errs):
    """센트 오차 목록 -> (중앙값 |오차|, 음 이름 틀림 비율, 큰 오류 비율). 못 찾은 프레임은 큰 오류로 센다."""
    e = np.array(errs, dtype=float)
    missing = np.isnan(e)
    a = np.abs(np.where(missing, 1e4, e))
    return float(np.median(a)), float(np.mean(a > GROSS)), float(np.mean(a > OCTAVE))


def evaluate(x, truth, frame_len):
    """신호 x를 프레임으로 잘라 세 방식의 센트 오차를 돌려준다."""
    out = {}
    for name, detect in METHODS.items():
        out[name] = [cents(detect(fr, SR), truth) for fr in frames(x, frame_len, HOP)]
    return out


# ---------------------------------------------------------------------------
def exp_notes():
    """실험 1: 바이올린 음역 G3~E6 반음마다, 프레임 2048."""
    print("[1] notes")
    rows = []
    for m in range(55, 89):
        f = midi_to_hz(m)
        x, _ = violin_like(f, 1.0, seed=m)
        x = add_noise(x, 30, seed=m)
        errs = evaluate(x, f, 2048)
        for name, e in errs.items():
            med, gross, octv = summarize(e)
            rows.append({"midi": m, "note": note_name(m), "freq_hz": round(f, 2), "method": name,
                         "median_abs_cents": round(med, 2), "wrong_note_rate": round(gross, 3),
                         "octave_error_rate": round(octv, 3)})
    save_csv("notes.csv", rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    for name in METHODS:
        r = [x for x in rows if x["method"] == name]
        ax.plot([x["freq_hz"] for x in r], [max(x["median_abs_cents"], 0.01) for x in r],
                marker=MARKERS[name], color=COLORS[name], label=name, ms=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True pitch (Hz), G3 to E6")
    ax.set_ylabel("Median |error| (cents)")
    ax.set_title("Accuracy across the violin range (frame 2048, SNR 30 dB)")
    ax.axhline(5, color="gray", ls=":", lw=1)
    ax.text(200, 5.6, "5 cents", color="gray", fontsize=8)
    ax.legend()
    save_fig(fig, "1_notes.png")


def exp_frame_length():
    """실험 2: 프레임 길이 512~4096. 낮은 음(G3)과 높은 음(E5)에서."""
    print("[2] frame length")
    rows = []
    for label, m in [("G3", 55), ("A4", 69), ("E5", 76)]:
        f = midi_to_hz(m)
        x, _ = violin_like(f, 1.0, seed=m)
        x = add_noise(x, 30, seed=m)
        for n in [512, 1024, 2048, 4096]:
            errs = evaluate(x, f, n)
            for name, e in errs.items():
                med, gross, octv = summarize(e)
                rows.append({"note": label, "frame_len": n, "frame_ms": round(1000 * n / SR, 1),
                             "method": name, "median_abs_cents": round(med, 2),
                             "wrong_note_rate": round(gross, 3), "octave_error_rate": round(octv, 3)})
    save_csv("frame_length.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, label in zip(axes, ["G3", "A4", "E5"]):
        for name in METHODS:
            r = [x for x in rows if x["method"] == name and x["note"] == label]
            ax.plot([x["frame_len"] for x in r], [max(x["median_abs_cents"], 0.01) for x in r],
                    marker=MARKERS[name], color=COLORS[name], label=name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([512, 1024, 2048, 4096])
        ax.set_xticklabels(["512", "1024", "2048", "4096"])
        ax.set_title(label)
        ax.set_xlabel("Frame length (samples)")
    axes[0].set_ylabel("Median |error| (cents)")
    axes[0].legend(fontsize=8)
    save_fig(fig, "2_frame_length.png")


def exp_noise():
    """실험 3: 잡음 세기. 개방현 4개 x SNR 40~0 dB."""
    print("[3] noise")
    rows = []
    snrs = [40, 20, 10, 5, 0, -5]
    for name in METHODS:
        for snr in snrs:
            errs = []
            for m in [55, 62, 69, 76]:
                f = midi_to_hz(m)
                x, _ = violin_like(f, 1.0, seed=m)
                x = add_noise(x, snr, seed=100 + m)
                errs += [cents(METHODS[name](fr, SR), f) for fr in frames(x, 2048, HOP)]
            med, gross, octv = summarize(errs)
            rows.append({"snr_db": snr, "method": name, "median_abs_cents": round(med, 2),
                         "wrong_note_rate": round(gross, 3), "octave_error_rate": round(octv, 3)})
    save_csv("noise.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in METHODS:
        r = [x for x in rows if x["method"] == name]
        axes[0].plot([x["snr_db"] for x in r], [x["median_abs_cents"] for x in r],
                     marker=MARKERS[name], color=COLORS[name], label=name)
        axes[1].plot([x["snr_db"] for x in r], [100 * x["wrong_note_rate"] for x in r],
                     marker=MARKERS[name], color=COLORS[name], label=name)
    for ax in axes:
        ax.invert_xaxis()
        ax.set_xlabel("SNR (dB)  -> more noise")
    axes[0].set_ylabel("Median |error| (cents)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Wrong note (> 50 cents) %")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Error vs noise (open strings)")
    axes[1].set_title("Wrong-note rate vs noise")
    save_fig(fig, "3_noise.png")


def exp_timing():
    """실험 4: 프레임 하나 처리 시간. 크기별 30번 평균과 표준편차."""
    print("[4] timing")
    rows = []
    sizes = [512, 1024, 2048, 4096, 8192]
    reps = 30
    x, _ = violin_like(440.0, 1.0, seed=1)
    for n in sizes:
        frame = x[:n]
        for name, detect in METHODS.items():
            detect(frame, SR)  # 처음 한 번은 버린다 (준비 시간)
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                detect(frame, SR)
                ts.append(time.perf_counter() - t0)
            ts = np.array(ts) * 1000
            rows.append({"frame_len": n, "method": name, "mean_ms": round(float(ts.mean()), 4),
                         "std_ms": round(float(ts.std()), 4), "reps": reps})
    save_csv("timing.csv", rows)
    with open(os.path.join(RES, "timing_env.txt"), "w") as f:
        f.write(f"python {platform.python_version()}, numpy {np.__version__}, "
                f"{platform.system()} {platform.machine()}, {platform.processor() or 'cpu'}\n")

    # 프레임 길이 N은 2048로 두고, 살펴보는 지연 개수 L(= sr / fmin)만 바꾼다
    rows_l = []
    frame = x[:4096]
    for fmin in [800, 400, 200, 100, 50]:
        L = int(SR / fmin)
        for name, detect in METHODS.items():
            detect(frame, SR, fmin=fmin)
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                detect(frame, SR, fmin=fmin)
                ts.append(time.perf_counter() - t0)
            ts = np.array(ts) * 1000
            rows_l.append({"fmin_hz": fmin, "lags_L": L, "method": name,
                           "mean_ms": round(float(ts.mean()), 4), "std_ms": round(float(ts.std()), 4)})
    save_csv("timing_lags.csv", rows_l)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for name in METHODS:
        r = [x for x in rows if x["method"] == name]
        ns = np.array([x["frame_len"] for x in r])
        ms = np.array([x["mean_ms"] for x in r])
        slope = np.polyfit(np.log2(ns), np.log2(ms), 1)[0]
        ax.errorbar(ns, ms, yerr=[x["std_ms"] for x in r], marker=MARKERS[name],
                    color=COLORS[name], label=f"{name} (slope {slope:.2f})", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Frame length N (samples), lags fixed")
    ax.set_ylabel("Time per frame (ms), mean of 30")
    ax.set_title("Changing N (log-log)")
    ax.legend(fontsize=8)
    ax = axes[1]
    for name in METHODS:
        r = [x for x in rows_l if x["method"] == name]
        ls = np.array([x["lags_L"] for x in r])
        ms = np.array([x["mean_ms"] for x in r])
        slope = np.polyfit(np.log2(ls), np.log2(ms), 1)[0]
        ax.errorbar(ls, ms, yerr=[x["std_ms"] for x in r], marker=MARKERS[name],
                    color=COLORS[name], label=f"{name} (slope {slope:.2f})", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Lags searched L = sr / fmin, N = 4096")
    ax.set_title("Changing L (log-log)")
    ax.legend(fontsize=8)
    save_fig(fig, "4_timing.png")


def exp_boundary():
    """실험 5: A4(440Hz)에서 A#4까지 5센트씩. 각 방식이 몇 센트로 읽고 어느 음 이름을 고르는지."""
    print("[5] boundary A4 -> A#4")
    rows = []
    for c in range(0, 101, 5):
        f = 440.0 * 2 ** (c / 1200)
        x, _ = violin_like(f, 1.0, seed=7)
        x = add_noise(x, 30, seed=c)
        for name, detect in METHODS.items():
            est = [detect(fr, SR) for fr in frames(x, 2048, HOP)]
            meas = np.array([1200 * np.log2(e / 440.0) for e in est if e > 0])
            names = ["A4" if v < 50 else "A#4" for v in meas]
            rows.append({"true_cents_above_A4": c, "method": name,
                         "mean_measured_cents": round(float(meas.mean()), 2),
                         "std_cents": round(float(meas.std()), 3),
                         "share_read_as_A#4": round(names.count("A#4") / len(names), 3)})
    save_csv("boundary.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in METHODS:
        r = [x for x in rows if x["method"] == name]
        cs = [x["true_cents_above_A4"] for x in r]
        axes[0].plot(cs, [x["mean_measured_cents"] - x["true_cents_above_A4"] for x in r],
                     marker=MARKERS[name], color=COLORS[name], label=name)
        axes[1].plot(cs, [100 * x["share_read_as_A#4"] for x in r], marker=MARKERS[name],
                     color=COLORS[name], label=name)
    axes[0].axhline(0, color="gray", lw=1)
    axes[0].set_xlabel("True pitch (cents above A4 = 440 Hz)")
    axes[0].set_ylabel("Mean measured - true (cents)")
    axes[0].set_title("Bias on the way from A4 to A#4")
    axes[1].axvline(50, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("True pitch (cents above A4)")
    axes[1].set_ylabel("Frames named A#4 (%)")
    axes[1].set_title("Where the note name flips")
    axes[0].legend(fontsize=8)
    save_fig(fig, "5_boundary.png")


def exp_missing_fundamental():
    """실험 6: 기본음을 지우고 배음만 남긴 소리."""
    print("[6] missing fundamental")
    rows = []
    for m in [55, 62, 69, 76]:
        f = midi_to_hz(m)
        x, _ = violin_like(f, 1.0, seed=m, missing_fundamental=True)
        x = add_noise(x, 30, seed=m)
        for name, detect in METHODS.items():
            est = np.array([detect(fr, SR) for fr in frames(x, 2048, HOP)])
            ratio = np.median(est / f)
            err = [cents(e, f) for e in est]
            med, gross, octv = summarize(err)
            rows.append({"note": note_name(m), "freq_hz": round(f, 2), "method": name,
                         "median_estimate_hz": round(float(np.median(est)), 2),
                         "median_ratio_to_true": round(float(ratio), 3),
                         "wrong_note_rate": round(gross, 3)})
    save_csv("missing_fundamental.csv", rows)

    # 기본음 세기를 1에서 0까지 줄여 가며 (2번째 배음 세기는 0.5로 고정)
    gains = [1.0, 0.75, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    rows2 = []
    for g in gains:
        for m in [55, 62, 69, 76]:
            f = midi_to_hz(m)
            x, _ = violin_like(f, 1.0, seed=m, fund_gain=g)
            x = add_noise(x, 30, seed=m)
            for name, detect in METHODS.items():
                est = np.array([detect(fr, SR) for fr in frames(x, 2048, HOP)])
                err = [cents(e, f) for e in est]
                rows2.append({"fund_gain": g, "note": note_name(m), "method": name,
                              "wrong_note_rate": round(summarize(err)[1], 3)})
    save_csv("fundamental_strength.csv", rows2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    notes = ["G3", "D4", "A4", "E5"]
    w = 0.25
    for i, name in enumerate(METHODS):
        r = [x for x in rows if x["method"] == name]
        ax.bar(np.arange(4) + (i - 1) * w, [x["median_ratio_to_true"] for x in r], w,
               color=COLORS[name], label=name)
    ax.axhline(1, color="gray", lw=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(notes)
    ax.set_ylabel("Estimate / true pitch")
    ax.set_title("Fundamental removed (2 = read the 2nd harmonic)")
    ax.set_ylim(0, 2.6)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax = axes[1]
    for name in METHODS:
        ys = [100 * np.mean([x["wrong_note_rate"] for x in rows2
                             if x["method"] == name and x["fund_gain"] == g]) for g in gains]
        ax.plot(gains, ys, marker=MARKERS[name], color=COLORS[name], label=name)
    ax.axvline(0.5, color="gray", ls=":", lw=1)
    ax.text(0.51, 50, "fundamental = 2nd harmonic", color="gray", fontsize=8)
    ax.invert_xaxis()
    ax.set_xlabel("Fundamental strength (1 = normal, 0 = removed)")
    ax.set_ylabel("Wrong note (> 50 cents) %")
    ax.set_title("Weakening the fundamental (open strings)")
    save_fig(fig, "6_missing_fundamental.png")


def exp_vibrato():
    """실험 7 (추가): 비브라토 ±25센트, 5.5Hz. 프레임 길이에 따라 흔들림을 따라가는지."""
    print("[7] vibrato")
    rows = []
    f0 = 440.0
    x, inst = violin_like(f0, 2.0, seed=3, vibrato_cents=25, vibrato_rate=5.5)
    x = add_noise(x, 30, seed=3)
    hop = 256
    for n in [1024, 2048, 4096]:
        for name, detect in METHODS.items():
            errs = []
            for i in range(0, len(x) - n + 1, hop):
                truth = float(np.mean(inst[i: i + n]))
                errs.append(cents(detect(x[i: i + n], SR), truth))
            med, gross, octv = summarize(errs)
            rows.append({"frame_len": n, "method": name, "median_abs_cents": round(med, 2),
                         "wrong_note_rate": round(gross, 3)})
    save_csv("vibrato.csv", rows)
    # 그래프: 프레임 1024에서 시간에 따른 추적
    n = 1024
    fig, ax = plt.subplots(figsize=(9, 3.6))
    centers = np.arange(0, len(x) - n + 1, hop) + n // 2
    t = centers / SR
    ax.plot(np.arange(len(inst)) / SR, 1200 * np.log2(inst / f0), color="black", lw=1.2,
            label="True pitch")
    for name, detect in METHODS.items():
        est = [detect(x[c - n // 2: c + n // 2], SR) for c in centers]
        ax.plot(t, [1200 * np.log2(e / f0) if e > 0 else np.nan for e in est], color=COLORS[name],
                marker=MARKERS[name], ms=2.5, lw=0.8, label=name)
    ax.set_ylim(-60, 60)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cents from A4")
    ax.set_title("Tracking a vibrato (A4, +/-25 cents, 5.5 Hz), frame 1024")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    save_fig(fig, "7_vibrato.png")


EXPERIMENTS = {
    "notes": exp_notes,
    "frame": exp_frame_length,
    "noise": exp_noise,
    "timing": exp_timing,
    "boundary": exp_boundary,
    "missing": exp_missing_fundamental,
    "vibrato": exp_vibrato,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    for n in names:
        EXPERIMENTS[n]()
