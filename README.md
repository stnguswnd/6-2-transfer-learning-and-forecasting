# AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기

[평가항목 20개 상세 답변·실제 코드·2026-12-29 재실행 결과](평가항목.md)

동물 사진 200장으로 학습한 분류기와 애플의 다음 거래일 종가를 예측하는 모델을 만들었다. 각 모델이 틀린 이유를 살펴보고 학습 방법을 바꿔 효과를 비교했다.

**핵심 결과**  사진 분류 정확도는 27.18%에서 70.26%로 올랐다. 종가 예측은 전일 종가를 그대로 쓰는 방법이 가장 정확했다.

[구현 과정](#구현-과정) · [실행 방법](#실행-방법) · [실험 결과](#실험-결과) · [자주 묻는 질문](#자주-묻는-질문)

## 프로젝트 개요

> **미션 소개 원문**
> 이 미션은 데이터 부족(Few-shot) 상황과 시계열 예측 문제를 해결하되, 체계적인 성능 진단(Diagnosis)과 오차 분석(Error Analysis)을 수행하는 데 중점을 둔다.

두 실험에서 데이터의 역할을 분리했다. 학습용으로 모델을 훈련하고 검증용으로 모델을 고른 뒤, 평가용 데이터로 성능을 확인했다.

| 용도 | 동물 사진 | 종가 예측 |
|---|---:|---:|
| 학습(Train) | 200장 | 850일 |
| 검증(Validation, 원문의 Dev) | 1,500장 | 126일 |
| 평가(Test) | 5,000장 | 252일 |

## 구현 과정

### 1. 말 사진을 개로 분류한 이유 찾기

고양이·개·사슴·말·새 사진은 학습용으로 종류별 40장씩만 썼다. 윤곽과 질감을 찾는 합성곱 신경망 ResNet18을 세 가지 방식으로 학습했다.

- **처음부터 학습** · 모든 층의 가중치를 무작위로 정하고 시작했다.
- **분류층 학습** · 다른 사진에서 배운 특징을 고정하고 동물을 고르는 마지막 층만 학습했다.
- **전층 미세조정** · 이미 배운 특징까지 조금씩 바꿀 수 있게 모든 층을 학습했다.

전층 미세조정 모델은 검증 사진 `train:6117`의 **말을 개라고 예측하고 93.2%의 확률을 부여했다.** ID의 `train`은 원본 출처를 가리킨다. 이 사진은 학습에서 제외했다.

직접 사진을 보니 큰 개와 형태가 비슷해 ‘클래스 유사성’으로 기록했다. 같은 방식으로 후보 80장 중 30장의 [오류표](reports/errors.csv)를 작성하고 [태그별 갤러리](figures/tag_gallery.png)에 묶었다.

| 관찰한 특징 | 건수 |
|---|---:|
| 모델 한계 | 17 |
| 클래스 유사성 | 8 |
| 품질 | 3 |
| 배경·가림 | 2 |
| 라벨 의심 | 0 |

‘모델 한계’가 가장 많았다. 동물의 위치가 바뀌어도 알아보게 하면 도움이 될지 확인하려고 학습 사진을 가로·세로 최대 10%씩 옮겨 봤다. 여러 모델의 오답이 섞여 있어 태그만으로 실제 원인을 단정하기는 어렵다.

### 2. 2024년 1월 3일의 애플 종가 예측하기

1월 2일 종가는 185.64달러였다. 이 가격을 그대로 다음 날 예측값으로 쓰는 방법을 **Naive**라고 한다.

비교 모델인 GRU는 과거 30거래일의 종가를 순서대로 읽으며 어떤 정보를 기억할지 정하는 순환 신경망이다. 같은 구조로 종가 자체를 예측하거나 전날과의 차이를 예측하도록 학습했다.

변화량 모델은 약 0.0746달러 하락을 예상했다. 전일 종가에 더하면 `185.64 − 0.0746 ≈ 185.5654`달러다. [예측 기록](reports/test_series_predictions.csv)을 실제 종가 **184.25달러**와 비교했다.

| 방법 | 예측값(달러) | 절대 오차(달러) |
|---|---:|---:|
| 전일 종가 | 185.64 | 1.39 |
| 종가 GRU | 186.51 | 2.26 |
| 변화량 GRU | 185.57 | **1.32** |

이날은 변화량 모델이 가장 가까웠다. 그러나 같은 계산을 252거래일에 반복해 평균 절대 오차(MAE)를 구하면 순위가 바뀐다.

## 실험 결과

### 사진 분류에서 사전학습이 얼마나 도움이 됐나?

분류층만 학습한 모델은 5,000장 중 **3,513장**을 맞혔다. 처음부터 학습한 모델보다 정확도가 43.08%p 높았고, 전층 미세조정보다 0.54%p 높았다.

| ResNet18 | 학습 회차 | 검증 | 평가 | 무작위 대비 |
|---|---:|---:|---:|---:|
| 무작위 전층 | 2 | 28.20% | 27.18% | 0.00%p |
| 분류층 학습 | 9 | 70.80% | 70.26% | +43.08%p |
| 전층 미세조정 | 6 | 70.27% | 69.72% | +42.54%p |

**모델 선택 기준**은 검증 교차 엔트로피가 가장 낮은 시점이다. 정답에 낮은 확률을 줄수록 손실이 커진다. 아래 격차는 검증 손실에서 학습 손실을 뺀 값이다.

| 선택한 모델 | 학습 | 검증 | 평가 | 격차 |
|---|---:|---:|---:|---:|
| [무작위 전층](reports/vision_random_loss.csv) | 1.44498 | 1.66886 | 1.66204 | 0.22388 |
| [분류층 학습](reports/vision_probe_loss.csv) | 0.25491 | 0.80102 | 0.80160 | 0.54611 |
| [전층 미세조정](reports/vision_finetune_loss.csv) | 0.01764 | 0.85368 | 0.84973 | 0.83604 |

- **과소적합(높은 편향)** · 무작위 모델은 선택 시점에 학습 손실도 높았다. 아직 규칙을 충분히 익히지 못했을 수 있다.
- **과적합(높은 분산)** · 전층 미세조정은 학습 손실이 0.01764까지 낮아졌지만 검증 손실은 0.85368이었다. [진단 보고서](reports/diagnosis.md)에서는 마지막 회차의 격차도 확인할 수 있다.

### 사진을 옮겨 학습하면 오답이 줄었나?

[후속 증강 실험](reports/MANUAL_REVIEW.md)에서 오답 137개를 고쳤지만 기존 정답 198개를 틀렸다. 검증 1,500장 중 정답이 61개 줄어 정확도가 **70.27% → 66.20%**로 하락했다. 이 방법은 채택하지 않았다.

기존 Test를 공개한 뒤 검증 데이터에서만 비교한 [후속 결과](reports/review_run/result.json)다. [후속 손실 곡선](figures/vision_finetune_improved_loss.png)도 기존 실험과 분리했다.

### 종가 예측에서 전일 종가를 넘어섰나?

2024년 252거래일 동안 변화량 모델은 가격 수준 모델보다 오차를 줄였다. 그래도 전일 종가보다 하루 평균 **0.001398달러** 더 빗나갔다.

| 방법 | MAE | RMSE | MAPE(%) | 개선율 |
|---|---:|---:|---:|---:|
| Naive | 2.141785 | 2.911955 | 1.0415 | 0.000% |
| SMA 5일 | 3.505198 | 4.419870 | 1.7008 | −63.658% |
| EMA 0.5 | 2.672597 | 3.437398 | 1.2962 | −24.784% |
| 가격 수준 GRU | 7.902819 | 10.329174 | 3.5256 | −268.983% |
| 변화량 GRU | 2.143183 | 2.915877 | 1.0421 | −0.065% |

- **MAE와 RMSE**는 달러 단위다. RMSE는 큰 오차에 더 무게를 둔다. **MAPE**는 실제 가격 대비 절대 오차율의 평균이다. 세 지표 모두 작을수록 좋다.
- **개선율**은 `100 × (전일 종가 MAE − 모델 MAE) ÷ 전일 종가 MAE`다. 음수이면 기준보다 오차가 크다.
- **SMA**는 최근 5·10·20일 단순 평균, **EMA**는 최근 값에 가중치를 주는 지수 이동평균(계수 0.1·0.3·0.5)이다. [전체 비교표](reports/comparison.md)에서 변화량 모델은 EMA 0.5보다 MAE를 19.809% 줄였다.

가격 수준 GRU의 마지막 평균 제곱 오차(MSE)는 학습 0.01165, 검증 0.00759였다. 검증 오차가 더 작아 과적합의 근거는 약했다. 학습 때 보지 못한 가격대에 대응하기 위해 예측 목표만 변화량으로 바꿨다.

한 종목과 한 기간에서 시드 42로 얻은 결과다. 다른 기간의 성능이나 투자 수익을 보장하지 않는다.

## 실행 방법

Python 3.10 이상이 필요하다. Windows에서 Python 3.13.5와 PyTorch 2.8.0 CPU로 검증했다. macOS와 Linux에서는 실행 파일을 `.venv/bin/python`으로 바꾼다.

새 환경에서는 **Test 평가 전에 검토와 증강 실험을 마친다.** 기존 검토표가 있으면 `export-errors`로 다시 만들 필요가 없다. 이번 실험의 실제 순서는 [검토 이력](reports/MANUAL_REVIEW.md)에 있다.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m unittest discover -s tests -v
./.venv/Scripts/python.exe main.py prepare --cifar-mirror https://air-example-data.s3.us-west-2.amazonaws.com/cifar-10-python.tar.gz
./.venv/Scripts/python.exe main.py baseline
./.venv/Scripts/python.exe main.py train --track both
./.venv/Scripts/python.exe main.py export-errors
./.venv/Scripts/python.exe main.py improve --track series
# local/reviews.html을 열고 사람이 CSV 최소 30행을 직접 검토한 후 아래 명령을 실행한다.
./.venv/Scripts/python.exe main.py improve --track vision --reviews local/reviews.csv
./.venv/Scripts/python.exe main.py evaluate
./.venv/Scripts/python.exe main.py report
```

### 오분류 30건 직접 검토하기

`local/reviews.html`에서 사진을 보고 `local/reviews.csv`의 `tag`, `observation`, `reviewed`만 채운다. [검토 절차](reports/MANUAL_REVIEW.md)에 따라 아래 명령으로 확인한다.

```powershell
./.venv/Scripts/python.exe main.py validate-reviews --reviews local/reviews.csv
./.venv/Scripts/python.exe main.py report --reviews local/reviews.csv
```

검토 전이라면 `improve --track series`까지 진행하고 이미지 개선을 미완료로 둔 채 `evaluate`, `report`를 실행할 수 있다. `improve --reviews ...`는 기본적으로 두 실험을 실행하며 검토가 부족하면 이미지 개선을 중단한다.

<details>
<summary>데이터 출처와 미래 정보 누수 방지</summary>

**사진** · Alex Krizhevsky, Vinod Nair, Geoffrey Hinton의 [CIFAR-10과 기술 보고서](https://www.cs.toronto.edu/~kriz/cifar.html)를 사용했다. [AWS 미러](https://docs.ray.io/en/latest/_collections/train/examples/pytorch/distributing-pytorch/README.html)에서 받은 파일도 torchvision의 압축 파일 및 배치 MD5와 대조한다.

종류별 학습 40장과 검증 300장은 서로 겹치지 않는다. [분할표](reports/vision_split.csv)에 원본 ID를 남기고 공식 Test는 최종 평가에만 사용한다. [CIFAR-10 전체 60,000장](local/data/cifar/cifar-10-batches-py/)과 [AAPL 주가 1,258행](local/data/prices.csv), 두 분할표와 해시 기록은 저장소에 포함했다. 압축본은 내부 파일 8개가 모두 일치해 중복으로 올리지 않는다. 개별 검토 갤러리와 학습 체크포인트는 로컬에 보관한다.

**가격** · [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)로 Yahoo Finance의 AAPL 종가를 2020년부터 2024년까지 수집했다. `auto_adjust=False`의 Close를 사용하며 배당 조정 Adj Close는 제외했다. [데이터 기록](reports/series_data.json)에 수집 기간과 결측 처리가 있다.

1. 날짜순으로 70%와 80% 지점에서 나눈다. 첫 30일은 입력에만 사용한다.
2. `shift(1)`로 전날까지의 값만 이동평균에 포함한다. 표준화에 쓰는 평균과 표준편차는 학습 기간에서만 구한다.
3. `baseline`이 학습 전에 예측을 저장한다. Test 결과는 `local/run`에 두고 모델 선택에서 제외한다. 원자료나 분할 해시가 달라지면 학습을 거부한다.
4. 검증 기준으로 후보를 확정해 `final_lock.json`에 기록한 뒤 Test를 평가한다. 이후 같은 작업 폴더에서는 추가 학습을 차단한다.

</details>

<details>
<summary>모델과 학습 조건</summary>

head는 마지막 분류층, backbone은 특징을 추출하는 층이다. LR은 가중치를 얼마나 바꿀지 정하는 학습률이다.

|이미지 방식|초기값|학습 범위|head LR|backbone LR|
|---|---|---|---:|---:|
|random|무작위|전체|0.001|0.001|
|probe|ImageNet1K V1|head만|0.001|동결|
|finetune|ImageNet1K V1|전체|0.001|0.0001|

- **사진** · ResNet18, 출력 5개, AdamW(weight decay 0.01), 배치 16으로 15회 학습했다. 원본 크기와 CPU 비용을 고려해 권장 224보다 작은 96×96으로 고정하고 ImageNet 기준으로 정규화했다.
- 학습 사진에만 좌우 반전을 적용하고 손실은 변형 없이 측정했다. 분류층만 학습할 때는 BatchNorm 통계도 고정했다. 학습률까지 다르므로 초기값만의 효과로 단정하기 어렵다.
- **시계열** · GRU의 마지막 상태 32개를 예측값 하나로 바꾼다. 순서대로 32개씩 묶어 Adam(학습률 0.001)으로 MSE를 줄였다. 증강은 사용하지 않았다.
- 최대 80회 학습하고 검증 손실이 10회 연속 개선되지 않으면 멈춘다. 예측을 달러로 복원해 같은 날짜끼리 비교한다.

</details>

<details>
<summary>장치 선택, 데이터 재사용과 중단 복구</summary>

- CUDA는 `requirements-cuda.txt`로 설치할 수 있다. 장치는 CUDA → MPS → CPU 순서로 선택한다. 사전학습 가중치는 `local/torch-cache/checkpoints/`에 저장한다.
- 축소 실행은 `--quick --epochs 1 --series-epochs 1`과 `--work-dir local/smoke --reports local/smoke_reports`를 함께 지정한다. 최종 평가에는 사용할 수 없다.
- 저장소를 복제했다면 `prepare`는 포함된 분할표와 주가 기록을 재사용한다. 데이터를 읽을 때 CIFAR-10 배치와 주가 파일의 해시를 확인한다. 모든 명령에 `--data-dir <검증된 캐시 디렉터리>`를 지정할 수도 있다.
- 가격 다운로드에 실패하면 같은 기간의 `Date,Close` CSV와 `main.py prepare --track series --csv <파일> --source <출처>`를 사용한다. 최소 3년의 양수 종가가 필요하다. 새 데이터에는 별도 `--data-dir`, `--work-dir`, `--reports`, `--figures`를 쓴다.
- 완료한 실험은 다시 학습하지 않는다. 이미지 모델은 매 회차 모델·최적화·난수·데이터 로더 상태를 저장해 같은 명령으로 재개한다. 복구 파일이 없던 최초 중단분은 성적에서 제외했다.

</details>

### 재현 근거

회귀 테스트 **36/36 통과** · 오분류 직접 검토 **30건 완료**

- [실측 요약](reports/results.md), [Test 전체 비교](reports/comparison.md), [기계 판독 지표](reports/metrics.json)
- [두 트랙 손실·진단·한계](reports/diagnosis.md), [시간·분할 누수 검사](reports/leakage.md)
- [원 실험 테스트](reports/tests.log), [회귀 테스트 36건](reports/review_run/recheck_tests.log), [실제 학습 로그](reports/training.log), [환경 버전](reports/environment.txt)
- [Train/Validation 학습 곡선](figures/vision_finetune_loss.png), [실제 파랑·예측 빨강](figures/forecast.png), [기준별 MAE/RMSE](figures/baseline_errors.png), [태그 갤러리](figures/tag_gallery.png)
- [요건별 검증 명령](reports/requirements.md), [fresh clone 재현](reports/reproduction.md)

## 자주 묻는 질문

### 학습 사진을 전부 맞힌 모델을 왜 고르지 않았나?

전층 미세조정 모델의 마지막 학습 정확도는 100%였지만 검증 정확도는 69.27%였다. 학습 사진에 지나치게 맞춘 징후다. 검증 손실이 가장 낮았던 분류층 학습 모델의 9번째 회차를 골랐다.

### 정확도보다 손실을 기준으로 삼은 이유는?

말을 개로 잘못 분류하면 확신이 얼마나 크든 오답 한 건이다. 교차 엔트로피는 정답인 말에 얼마나 낮은 확률을 줬는지도 반영한다. 모든 모델에 같은 기준을 적용했다.

### 1월 2일의 실제 Test 종가를 다음 예측에 써도 되나?

매일 장이 끝난 뒤 하루 앞만 예측하므로 1월 2일 종가는 이미 알고 있다. 1월 3일 종가는 이날 채점에만 쓰고 1월 4일 예측부터 입력에 넣는다. 연초에 252일을 한꺼번에 예측한다면 이 방식은 쓸 수 없다.

### 변화량 모델은 왜 전일 종가와 비슷한가?

전일 종가에 예측한 변화량을 더하기 때문이다. 변화량을 항상 0으로 예측하면 Naive와 정확히 같다.

## 미션 원문

<details>
<summary><strong>미션 소개</strong> · 과제 원문</summary>

실무에서 AI 모델링은 단순히 코드를 돌리는 것이 아니라, 성능 병목을 진단하고 개선하는 과정의 연속이다. 이 미션은 데이터 부족(Few-shot) 상황과 시계열 예측 문제를 해결하되, 체계적인 성능 진단(Diagnosis)과 오차 분석(Error Analysis)을 수행하는 데 중점을 둔다.

학습자는 Train/Validation/Test 셋의 성능 격차를 기반으로 모델의 상태(편향 vs 분산)를 진단해야 하며, 직접 학습 vs 사전학습 모델의 효용성을 실험을 통해 비교한다. 또한 딥러닝 모델이 단순 베이스라인보다 실제로 우수한지를 정량적으로 증명해야 한다. 이 과정은 향후 스마트팩토리, 핀테크 등 도메인 특화 프로젝트를 수행하기 위한 필수적인 기반이 된다.

본 미션은 이미지 전이학습(트랙 A)과 시계열 예측(트랙 B) 두 가지 트랙으로 구성된다.

두 트랙 모두 동일한 성능 개선 사이클을 따른다: (1) 베이스라인 설정 → (2) 딥러닝 모델 적용 → (3) 편향/분산 진단 및 오차 분석 → (4) 개선 적용 및 성과 정량화. 이 공통 프레임을 통해 학습자는 도메인이 달라도 적용 가능한 체계적 성능 개선 방법론을 구체화한다.

</details>

<details>
<summary><strong>최종 결과물</strong> · 과제 원문</summary>

다음 내용이 모두 포함된 GitHub 레포지토리(Repository) URL을 제출한다.

- 전이 학습(Transfer Learning) 및 시계열 예측(RNN) 모델 소스 코드
- 성능 진단 리포트(Diagnosis Report) : 편향/분산 진단 및 해결 전략 기술 (Markdown)
- 오차 분석표(Error Analysis Table) : 오분류된 데이터의 실패 원인 태깅 및 통계 (최소 30건 이상)
- 베이스라인 비교 리포트 : 딥러닝 모델 vs 베이스라인 모델 성능 비교표
- 실험 결과 시각화 (필수 4종) : Train/Val Loss 곡선, 예측 vs 실제 그래프, 베이스라인 비교 막대그래프, 오분류 이미지 갤러리
- 누수 방지 근거 섹션: 시계열 분할/전처리 시 Data Leakage 방지 방법 기술 (Markdown)

</details>

<details>
<summary><strong>과제 목표</strong> · 과제 원문</summary>

이 과제를 마친 후, 학습자는 아래를 스스로 설명할 수 있어야 한다.

- Train/Dev/Test 셋의 Loss 차이를 기반으로 높은 편향(Underfitting)과 높은 분산(Overfitting)을 진단할 수 있다.
- 전이 학습 시 데이터 크기에 따른 최적의 Fine-tuning 범위(Layer Freezing Strategy)를 결정할 수 있다.
- CNN(이미지)과 RNN(시계열) 모델의 구조적 차이와 적용 도메인을 구분할 수 있다.
- 오차 분석을 통해 모델이 실패하는 케이스의 패턴을 찾고 데이터 증강 전략을 수립할 수 있다.
- 딥러닝 모델과 베이스라인 모델의 성능 차이를 정량적으로 분석하고 해석할 수 있다.
- 시계열 데이터 처리 시 Data Leakage가 발생하는 구간을 식별하고, 이를 방지하는 전처리 원칙을 설명할 수 있다.

</details>
