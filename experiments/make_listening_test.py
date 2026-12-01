"""귀로 듣는 음 경계 실험용 소리를 만든다 (절대음감 청취 기록용).

A4(440Hz)부터 A#4까지 5센트 간격 21개 소리를 무작위 순서로 섞어 listening/ 에 저장한다.
번호만 보고 들은 음 이름(A4 또는 A#4)과 확신도(1~3)를 listening/answers.csv 에 적는다.
정답은 listening/key.csv 에 있으니, 다 듣기 전에는 열지 않는다.

    python -m experiments.make_listening_test
"""
import csv
import os

import numpy as np

from pitch.audio import write_wav
from pitch.signals import violin_like

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "listening")


def main(seed=2026):
    os.makedirs(OUT, exist_ok=True)
    steps = list(range(0, 101, 5))
    order = np.random.default_rng(seed).permutation(len(steps))
    key = []
    for i, j in enumerate(order, start=1):
        c = steps[j]
        x, _ = violin_like(440.0 * 2 ** (c / 1200), 2.0, seed=7)
        fade = np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / 2000)
        write_wav(os.path.join(OUT, f"{i:02d}.wav"), 0.6 * x * fade)
        key.append({"file": f"{i:02d}.wav", "cents_above_A4": c})
    with open(os.path.join(OUT, "key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "cents_above_A4"])
        w.writeheader()
        w.writerows(key)
    ans = os.path.join(OUT, "answers.csv")
    if not os.path.exists(ans):
        with open(ans, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "heard_as", "confidence_1to3"])
            for k in key:
                w.writerow([k["file"], "", ""])
    print(f"saved {len(key)} files to listening/")


if __name__ == "__main__":
    main()
