# 바이올린 음정 검출: FFT 최댓값 vs 자기상관 vs YIN

고급알고리즘(SIT2001-01) 개인프로젝트 · 2026193212 권정현

바이올린 소리 한 토막(프레임)을 보고 음 높이(Hz)를 알아내는 세 가지 방식을 같은 조건에서 비교한다.

| 방식 | 핵심 아이디어 | 프레임 하나의 시간 복잡도 |
| --- | --- | --- |
| FFT 최댓값 | 스펙트럼에서 가장 센 주파수 | O(N log N) |
| 자기상관 | 한 주기만큼 밀었을 때 가장 잘 겹친다 | O(N · L) |
| YIN | 밀어서 뺀 차이가 가장 작아지는 지연, 정규화와 문턱값 | O(N · L) |

N = 프레임 길이(샘플 수), L = 살펴보는 지연 개수 = 샘플링 주파수 / 최저 주파수.

## 실행 방법

Python 3.10 이상.

```bash
pip install -r requirements.txt
python -m unittest                         # 세 방식이 기본 음을 맞히는지 테스트
python -m experiments.run_synthetic        # 인공 신호 실험 7개 -> results/*.csv, figures/*.png
python -m experiments.run_recording_session  # 바이올린 앱 녹음 실험 -> results/recording_session.csv, figures/10_recording.png
python -m experiments.make_listening_test  # 귀로 듣는 음 경계 실험용 소리 -> listening/
python -m experiments.analyze_listening    # 청취 실험 답안 분석 -> results/listening.csv, figures/9_listening.png
```

실험 하나만 돌리려면 `python -m experiments.run_synthetic notes` 처럼 이름을 붙인다
(notes, frame, noise, timing, boundary, missing, vibrato). 전체는 1분 안에 끝난다.

녹음 파일(m4a 등 wav가 아닌 형식)을 읽으려면 [ffmpeg](https://ffmpeg.org/)가 필요하다.

## 폴더 구조

```
pitch/methods.py        세 방식 구현 (이 프로젝트의 핵심 코드)
pitch/signals.py        인공 신호 만들기, 센트 계산
pitch/audio.py          녹음 파일 읽기/쓰기
experiments/            실험 스크립트
tests/                  단위 테스트
data/recordings/        바이올린 앱 녹음(session.m4a), 친 음 순서(session_notes.txt), 기준 A4(tuning.txt)
results/                실험 결과 CSV
figures/                그래프
listening/              청취 실험 소리, 답안지, 정답
```

## 실험 목록

| 번호 | 실험 | 바꾸는 것 |
| --- | --- | --- |
| 1 | 음역 전체 정확도 | G3~E6 반음마다 (34개 음) |
| 2 | 프레임 길이 | 512, 1024, 2048, 4096 샘플 |
| 3 | 잡음 | SNR 40 ~ -5 dB |
| 4 | 실행 시간 | 프레임 길이 N, 지연 개수 L (각 30번 반복) |
| 5 | 음과 음 사이 경계 | A4에서 A#4까지 5센트씩 |
| 6 | 사라진 기본음 | 기본음 세기 1 → 0 |
| 7 | 비브라토 | ±25센트, 5.5Hz |
| 8 | 청취 실험 (절대음감) | 실험 5와 같은 소리 21개를 무작위 순서로 듣고 음 이름 적기 |
| 9 | 바이올린 앱 녹음 | 휴대폰 앱(Real Violin Solo) 소리를 녹음한 개방현 4개 + A현 음계 8개 |

정확도는 센트로 잰다: 1200 × log2(측정값 / 정답). 반음 = 100센트.
50센트를 넘으면 다른 음 이름으로 읽은 것(음 이름 오류), 600센트를 넘으면 옥타브·배음 수준의 큰 오류로 센다.

인공 신호는 모두 seed를 고정해서 누가 돌려도 같은 숫자가 나온다. 실행 시간만 컴퓨터마다 다르며,
측정한 환경은 `results/timing_env.txt`에 남는다.

## 직접 쓴 코드와 라이브러리

- 직접 구현: 세 방식의 핵심 계산 (자기상관 합, YIN 차이 함수와 누적 평균 정규화, 문턱값 탐색, 포물선 보간), 실험 설계와 평가 지표
- 라이브러리: numpy (배열 계산, `np.fft.rfft`, `np.hanning`), matplotlib (그래프), ffmpeg (녹음 파일 변환)
- YIN은 de Cheveigné & Kawahara (2002), "YIN, a fundamental frequency estimator for speech and music", JASA 111(4)의 1~5단계 중 1~4단계를 따랐다 (5단계 최적 지역 탐색은 뺐다).

## 설계 기록

- **자기상관 정규화**: 처음에는 r(τ)를 겹친 길이(N−τ)로 나눴더니 2τ, 3τ 봉우리가 τ와 거의 같은 높이가 되어
  한 옥타브 아래로 읽는 일이 많았다 (음역 실험에서 34개 음 중 18개). 나누지 않은 값으로 봉우리를 고르고,
  위치를 다듬을 때만 나눈 값을 쓰도록 바꿨다.
- **세 방식 모두 같은 탐색 범위**: 150 ~ 2000 Hz.

## AI 사용

코드 작성과 실험 설계 정리에 Claude(Anthropic)를 사용했다. 자세한 내용은 보고서의 AI 사용 내역에 있다.
