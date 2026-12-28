# 이미지 전이학습과 시계열 오차 진단

CIFAR-10의 5개 클래스에서 ResNet18 세 방식을 비교하고, AAPL 일봉에서 GRU와 7개 기준 예측을 비교한다. 사람의 이미지 관찰이 필요한 부분은 **MANUAL**로 분리한다. 제출 준비 완료 여부와 실제 수치는 아래 결과 파일을 기준으로 판단한다.

## 새 clone에서 시작

Python 3.10 이상을 사용한다. 검증 환경은 Windows/Python 3.13이며, 프로젝트별 가상환경을 사용한다.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m unittest discover -s tests -v
./.venv/Scripts/python.exe main.py prepare --cifar-mirror https://air-example-data.s3.us-west-2.amazonaws.com/cifar-10-python.tar.gz
./.venv/Scripts/python.exe main.py baseline
./.venv/Scripts/python.exe main.py train --track both
./.venv/Scripts/python.exe main.py export-errors
./.venv/Scripts/python.exe main.py improve --track series
# local/reviews.html을 열고 사람이 CSV 최소 30행을 직접 검토한 후:
./.venv/Scripts/python.exe main.py improve --track vision --reviews local/reviews.csv
./.venv/Scripts/python.exe main.py evaluate
./.venv/Scripts/python.exe main.py report
```

macOS/Linux에서는 실행 파일을 `.venv/bin/python`으로 바꾼다. CUDA 설치는 선택이며 `requirements-cuda.txt`를 사용할 수 있다. 코드가 CUDA→MPS→CPU 순서로 장치를 선택한다. CPU에서도 모든 경로가 실행된다. 이미지 학습은 15 epochs, 시계열은 최대 80 epochs와 Validation patience 10이다. 축소 실행은 `--quick --epochs 1 --series-epochs 1`과 별도 `--work-dir local/smoke --reports local/smoke_reports`를 함께 지정한다. 축소 실행은 최종 평가가 거부된다.

검증된 기존 데이터 캐시를 공급할 때는 추출한 공식 CIFAR 배치를 새 clone의 `local/data/cifar/cifar-10-batches-py/`에 복사하고 `prepare`를 실행할 수 있다. 가격은 같은 CSV를 `--csv ... --source ...`로 공급한다. 또는 모든 명령에 `--data-dir <검증된 캐시 디렉터리>`를 지정한다. 외부 입력만 공급하며 코드는 다른 저장소에서 import하지 않는다. 사전학습 가중치는 자동 다운로드되며 캐시 위치는 `local/torch-cache/checkpoints/`다.

사람 검토가 아직 없다면 `improve --track series`까지 실행하고, 이미지 개선은 미완료로 기록한 채 `evaluate`, `report`를 수행할 수 있다. `improve --reviews ...` 기본값은 두 트랙이므로 시계열 개선은 수행하고 이미지 검토가 부족하면 비정상 종료한다. 이는 정상적인 검토 차단 동작이다.

## 데이터와 실행 순서

- 이미지: [CIFAR-10 원출처](https://www.cs.toronto.edu/~kriz/cifar.html). cat/dog/deer/horse/bird 각각 공식 Train 40장, 중복 없는 Validation 300장, 시드 42. 공식 Test는 마지막 평가에서만 연다. “50장 미만”은 클래스별 **학습** 표본 조건이다. Train 200장, Validation 1,500장, Test 5,000장이다.
- 원 서버가 느릴 경우 [Ray 문서에 사용된 AWS 미러](https://docs.ray.io/en/latest/_collections/train/examples/pytorch/distributing-pytorch/README.html)를 쓴다. torchvision의 공식 archive MD5 및 배치 MD5를 확인하므로 같은 원본이다. 원본 ID와 분할은 [vision_split.csv](reports/vision_split.csv)에 있다. 원자료와 개별 갤러리는 `local/`에만 저장한다. CIFAR-10을 만든 Alex Krizhevsky, Vinod Nair, Geoffrey Hinton 및 원출처의 기술 보고서를 인용한다.
- 시계열: Yahoo Finance AAPL, 2020-01-01 이상 2025-01-01 미만, [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)의 `auto_adjust=False` Close. 이 열은 배당 조정 Adj Close가 아니며 제공자의 분할 처리 방식을 따른다. 실제 수집 기간·해시·결측 처리 수는 [series_data.json](reports/series_data.json)에 있다. 가격 단위는 **USD**다. 원 단위 지표는 정규화를 역변환한 가격 단위를 뜻하며 KRW 환산이 아니다.
- 다운로드 실패 시 같은 기간/종목의 `Date,Close` CSV를 준비하고 `main.py prepare --track series --csv <파일> --source <출처>`를 사용한다. 한 종목 3년 이상, 유효한 양수 종가가 필요하다. 출처를 숨기거나 합성 데이터를 제출 성적으로 사용하지 않는다.
- 원자료 날짜순 70%/80% 경계를 고정한다. `shift(1)`과 과거 rolling을 분할 전에 만들고 첫 30개 목표만 Train에서 제외한다. 스케일러는 Train 기간에서만 fit한다. Validation/Test 입력에 직전 구간의 과거 실측값을 사용한 **매일 갱신하는 1단계 예측**이다.
- `baseline`이 학습 전에 Validation 및 Test 예측을 저장한다. Test 수치는 `local/run`에 보존하고 학습 선택에는 읽지 않는다. 분할/원자료 해시가 바뀌면 학습을 거부한다. 최종 후보를 Validation 기준으로 잠근 `final_lock.json` 이후에만 Test를 평가한다. 이미 Test를 연 작업 디렉터리에서는 추가 학습을 거부한다.

## 모델과 공정한 비교의 범위

|이미지 방식|초기값|학습 범위|head LR|backbone LR|
|---|---|---|---:|---:|
|random|무작위|전체|0.001|0.001|
|probe|ImageNet1K V1|head만|0.001|동결|
|finetune|ImageNet1K V1|전체|0.001|0.0001|

모두 ResNet18, 5개 출력, AdamW(weight decay=0.01), batch 16, 동일 15 epochs, 평가 이미지 96×96, ImageNet 정규화를 사용한다. 작은 원본과 CPU 경로의 계산 비용을 고려해 해상도를 사전에 96으로 고정했다. 사전학습 권장 224 해상도보다 작다는 한계가 있다. 학습만 좌우 반전 증강하고 Train/Validation 손실은 모두 증강 없는 eval 모드에서 측정한다. probe의 모든 BatchNorm 이동 평균·분산·누적 횟수를 동결하고 변화량을 기록한다. 사전학습 파일 다운로드 실패를 무작위 초기화로 숨기지 않는다. 학습률 차이가 있으므로 초기값의 순수 인과 효과로 단정하지 않는다.

GRU는 `(B,30,1)→hidden32→Linear(1)`, MSE, Adam 0.001, batch32, shuffle=False다. 개선은 구조·분할을 고정하고 목표만 가격 수준에서 전일 대비 변화량으로 바꾼다. 예측을 전일 가격에 더해 복원한 USD 오차로 비교한다. 기준은 Naive, SMA5/10/20, EMA0.1/0.3/0.5다.

## 결과와 증빙

실제 Test 5,000장 정확도는 random **27.18%**, probe **70.26%**, finetune **69.72%**였다. 고정 Test 252일 MAE는 Naive **2.141785 USD**, 가격 수준 GRU **7.902819 USD**, 변화량 GRU **2.143183 USD**다. 변화량 모델은 초기 GRU를 개선했지만 Naive보다 약간 나빴다. 자동 단위 테스트 **30/30 통과**, 사람 오분류 검토는 **0/30**이므로 전체 상태는 **MANUAL**이다.

- [실측 요약](reports/results.md), [Test 전체 비교](reports/comparison.md), [기계 판독 지표](reports/metrics.json)
- [두 트랙 손실·진단·한계](reports/diagnosis.md), [시간·분할 누수 검사](reports/leakage.md)
- [단위 테스트 로그](reports/tests.log), [실제 학습 로그](reports/training.log), [환경 버전](reports/environment.txt)
- [Train/Validation 학습 곡선](figures/vision_finetune_loss.png), [실제 파랑·예측 빨강](figures/forecast.png), [기준별 MAE/RMSE](figures/baseline_errors.png), [태그 갤러리](figures/tag_gallery.png)
- [요건별 검증 명령](reports/requirements.md), [fresh clone 재현](reports/reproduction.md)

모델·전체 원자료·개인 평가 답안은 커밋하지 않는다. 실제 결과물과 소스는 커밋하며 원격은 미설정이고 push하지 않는다. 같은 명령도 장치와 라이브러리 차이에 따른 수치 오차가 생길 수 있다. 단일 시드 결과이며 통계적 우월성 또는 투자 수익성을 주장하지 않는다.

## 사람이 마칠 작업

`local/reviews.html`의 실제 Validation 오류를 직접 보고 `local/reviews.csv`의 `tag`, `observation`, `reviewed`를 입력한다. ID 중복 없이 최소 30건이다. 태그는 `quality`, `background_occlusion`, `class_similarity`, `label_suspicion`, `model_limit` 중 하나다. 태그는 보이는 현상의 기록이며 원인의 증명은 아니다. 관찰하지 않은 행을 TRUE로 표시하지 않는다.

```powershell
./.venv/Scripts/python.exe main.py validate-reviews --reviews local/reviews.csv
```

검증기는 원본 ID·예측 기록·정답/예측 라벨과 대조하고 미검토 행을 세지 않는다. 사람이 확인하기 전에는 [errors.csv](reports/errors.csv)가 헤더만 가진다. 갤러리에는 **UNREVIEWED**라고 표시한다. 검토 후에는 태그별 빈도와 분모를 기록하며 가장 흔한 태그에 대응하는 증강 하나로 미세조정을 추가한다. 라벨 의심은 증강으로 정답을 고치는 것이 아니므로 별도 라벨 확인도 필요하다.

이미 Test가 공개된 현재 실행은 잠겨 있다. 사람 검토 기반 개선은 새 `--work-dir local/review_run --reports reports/review_run`으로 baseline→train을 재현하고, 그 실행의 Validation 오류를 검토한 후 improve→evaluate→report 순서로 진행한다. 기존 성적과 섞지 말고 후속 실험으로 명시한다. 원본 실행의 검토 CSV는 덮어쓰지 않는다.

## 중단 복구

완료 summary가 있는 실험은 다시 학습하지 않는다. 이미지 학습은 epoch마다 모델·AdamW 상태·난수 상태·DataLoader 상태를 원자적으로 저장하여 같은 명령으로 이어간다. 재개 파일이 없던 최초 중단 실행은 `local/interrupted/`에 보존했고 결과 성적에서 제외했다. `reports/training.log`와 각 `*_loss.csv`가 완료된 실행의 증거다.
