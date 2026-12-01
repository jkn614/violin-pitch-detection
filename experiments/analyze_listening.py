"""귀로 들은 답(listening/answers.csv)과 정답(listening/key.csv), 세 방식의 결과(results/boundary.csv)를 비교한다.

    python -m experiments.analyze_listening
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = {"FFT peak": "#d1495b", "Autocorrelation": "#2e86ab", "YIN": "#3b7d3b"}


def main():
    key = {r["file"]: int(r["cents_above_A4"]) for r in csv.DictReader(open(os.path.join(ROOT, "listening", "key.csv")))}
    ans = list(csv.DictReader(open(os.path.join(ROOT, "listening", "answers.csv"))))
    rows = []
    for a in sorted(ans, key=lambda a: key[a["file"]]):
        c = key[a["file"]]
        rows.append({"cents_above_A4": c, "file": a["file"], "heard_as": a["heard_as"], "note": a["note"],
                     "confidence": int(a["confidence_1to3"]), "nearest_note": "A4" if c < 50 else ("A#4" if c > 50 else "boundary")})
    with open(os.path.join(ROOT, "results", "listening.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  saved results/listening.csv")

    alg = list(csv.DictReader(open(os.path.join(ROOT, "results", "boundary.csv"))))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for name, col in COLORS.items():
        r = [x for x in alg if x["method"] == name]
        ax.plot([int(x["true_cents_above_A4"]) for x in r], [100 * float(x["share_read_as_A#4"]) for x in r],
                color=col, lw=1.5, label=name)
    cs = np.array([r["cents_above_A4"] for r in rows])
    ys = np.array([100 if r["heard_as"] == "A#4" else 0 for r in rows])
    size = np.array([30 + 40 * r["confidence"] for r in rows])
    ax.scatter(cs, ys, s=size, color="black", zorder=3, label="My ear (size = confidence)")
    ax.axvline(50, color="gray", ls=":", lw=1)
    ax.set_xlabel("True pitch (cents above A4 = 440 Hz)")
    ax.set_ylabel("Named A#4 (%)")
    ax.set_title("Where the name flips: three methods vs absolute-pitch listening")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "9_listening.png"), dpi=150)
    print("  saved figures/9_listening.png")


if __name__ == "__main__":
    main()
