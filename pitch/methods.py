"""세 가지 음정 검출 방식.

모두 같은 모양으로 부른다: detect(frame, sr, fmin, fmax) -> 주파수(Hz), 못 찾으면 0.0
- frame: 1차원 numpy 배열 (한 프레임의 소리)
- sr: 샘플링 주파수 (Hz)
- fmin, fmax: 찾을 음 높이의 범위. 바이올린 G3(196Hz)부터 넉넉하게 잡는다.

numpy는 배열 계산과 FFT(np.fft.rfft)에만 쓴다. 각 방식의 핵심 계산은 직접 구현했다.
"""
import numpy as np

FMIN = 150.0   # 바이올린 최저음 G3 = 196 Hz 아래로 여유
FMAX = 2000.0  # E현 높은 포지션까지


def _parabolic(y, i):
    """y[i]가 꼭짓점일 때, 양옆 두 점과 포물선을 맞춰 소수점 단위 위치를 돌려준다."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    denom = a - 2 * b + c
    if denom == 0:
        return float(i)
    return i + 0.5 * (a - c) / denom


# ---------------------------------------------------------------------------
# 1) FFT 최댓값: 스펙트럼에서 가장 센 주파수를 음 높이로 본다.  O(N log N)
# ---------------------------------------------------------------------------
def fft_peak(frame, sr, fmin=FMIN, fmax=FMAX):
    n = len(frame)
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(frame * window))
    freqs = np.arange(len(spectrum)) * sr / n
    lo = int(np.ceil(fmin * n / sr))
    hi = min(int(fmax * n / sr) + 1, len(spectrum) - 1)
    if hi <= lo:
        return 0.0
    k = lo + int(np.argmax(spectrum[lo:hi]))
    if spectrum[k] <= 0:
        return 0.0
    # 로그 크기로 포물선 보간하면 Hann 창에서 오차가 더 작다
    logmag = np.log(spectrum + 1e-12)
    k_exact = _parabolic(logmag, k)
    return float(k_exact * sr / n)


# ---------------------------------------------------------------------------
# 2) 자기상관: 신호를 τ만큼 밀어 원래 신호와 곱해 더한다.
#    한 주기만큼 밀었을 때 가장 크게 겹친다.  O(N · L), L = 살펴보는 지연 개수
# ---------------------------------------------------------------------------
def autocorrelation(frame, sr, fmin=FMIN, fmax=FMAX):
    x = frame - np.mean(frame)
    n = len(x)
    tau_min = max(1, int(sr / fmax))
    tau_max = min(int(sr / fmin) + 1, n - 2)
    if tau_max <= tau_min + 1:
        return 0.0
    r = np.zeros(tau_max + 2)
    for tau in range(tau_max + 2):
        # r(τ) = Σ x[t] · x[t+τ]
        # 겹치는 길이(n-τ)로 나누지 않고 봉우리를 고른다. 나누면 2τ, 3τ 봉우리도 τ만큼 높아져
        # 한 옥타브 아래로 읽는 실수가 크게 늘었다 (README의 설계 기록 참고).
        r[tau] = np.dot(x[: n - tau], x[tau:])
    if r[0] <= 0:
        return 0.0
    r = r / r[0]
    # 범위 안에서 가장 높은 봉우리(양옆보다 큰 점)를 고른다
    seg = r[tau_min: tau_max + 1]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        return 0.0
    best = max(peaks, key=lambda i: seg[i])
    tau = tau_min + best
    # 봉우리 위치를 다듬을 때는 겹친 길이로 나눈 값을 쓴다.
    # 나누지 않은 r은 τ가 커질수록 줄어드는 기울기 때문에 꼭짓점이 앞으로 쏠린다.
    r_unbiased = r[tau - 1: tau + 2] / (n - np.arange(tau - 1, tau + 2))
    tau_exact = tau - 1 + _parabolic(r_unbiased, 1)
    return float(sr / tau_exact)


# ---------------------------------------------------------------------------
# 3) YIN (de Cheveigné & Kawahara, 2002)
#    차이 함수 d(τ) = Σ (x[t] - x[t+τ])² 가 작아지는 τ를 찾되,
#    누적 평균으로 정규화(CMNDF)하고 문턱값 아래 첫 골짜기를 고른다.  O(W · L)
# ---------------------------------------------------------------------------
def yin(frame, sr, fmin=FMIN, fmax=FMAX, threshold=0.1):
    x = frame - np.mean(frame)
    n = len(x)
    tau_max = min(int(sr / fmin) + 1, n // 2)
    tau_min = max(2, int(sr / fmax))
    if tau_max <= tau_min + 1:
        return 0.0
    w = n - tau_max  # 비교 창 길이 (모든 τ에서 같은 길이)
    # 1단계: 차이 함수
    d = np.zeros(tau_max + 1)
    for tau in range(1, tau_max + 1):
        diff = x[:w] - x[tau: tau + w]
        d[tau] = np.dot(diff, diff)
    # 2단계: 누적 평균 정규화 차이 함수 d'(τ) = d(τ) / ((1/τ) Σ_{j=1..τ} d(j))
    cmndf = np.ones(tau_max + 1)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += d[tau]
        cmndf[tau] = d[tau] * tau / running if running > 0 else 1.0
    # 3단계: 문턱값 아래로 처음 내려간 뒤 골짜기 바닥까지 따라간다
    tau = tau_min
    found = -1
    while tau < tau_max:
        if cmndf[tau] < threshold:
            while tau + 1 < tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            found = tau
            break
        tau += 1
    if found < 0:
        # 문턱값 아래가 없으면 전체 최솟값을 쓴다 (원 논문의 대안)
        found = tau_min + int(np.argmin(cmndf[tau_min:tau_max]))
    # 4단계: 포물선 보간 (원 차이 함수 d에서)
    tau_exact = _parabolic(d, found)
    return float(sr / tau_exact) if tau_exact > 0 else 0.0


METHODS = {
    "FFT peak": fft_peak,
    "Autocorrelation": autocorrelation,
    "YIN": yin,
}
