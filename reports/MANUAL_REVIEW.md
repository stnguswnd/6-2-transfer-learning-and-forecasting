# 오분류 직접 검토와 증강 실험

## 검토 결과

실제 Validation 오분류 후보 80장을 다섯 클래스에서 고르게 추출했다. 이 중 사용자가 직접 본 고유 ID 30개를 [오류표](errors.csv)에 반영했다. 나머지 50장은 빈 검토 상태로 보존한다. [검토 증빙](human_review.json)은 앱이 검토표를 집계하던 시점의 기록이다. 그 뒤 별도로 수행한 실험은 [후속 결과](review_run/result.json)에 기록했다.

| 태그 | 의미 | 검토 수 | 비율 |
|---|---|---:|---:|
| model_limit | 모델 한계 | 17 | 56.7% |
| class_similarity | 클래스 유사성 | 8 | 26.7% |
| quality | 품질 | 3 | 10.0% |
| background_occlusion | 배경·가림 | 2 | 6.7% |
| label_suspicion | 라벨 의심 | 0 | 0.0% |

각 비율의 분모는 30이며 소수 첫째 자리까지 표시한 값들의 합은 100%와 다를 수 있다. [태그별 갤러리](../figures/tag_gallery.png)에 같은 태그를 함께 놓았다. 여러 모델에서 틀린 이미지는 하나만 남겼다. 이미지가 작거나 동물의 형태가 비슷해 보인다는 설명은 원인 가설이다. 무작위 초기화 모델의 오류도 섞여 있어 17건 전체를 전층 미세조정의 한계로 해석할 수 없다.

## Test 공개 이후의 후속 실험

최빈 태그에 대응해 **Train에서 물체의 위치가 달라져도 분류가 유지되는지** 시험했다. 원래의 좌우 반전에 `RandomAffine(0, translate=(0.1, 0.1))`만 추가했다. 회전은 0도이고 평행 이동 폭은 가로·세로 각각 최대 10%다. 다른 조건은 ResNet18 ImageNet1K V1, CPU, 시드 42, Train 200장, Validation 1,500장, batch 16, AdamW, 학습률 분류층 0.001과 나머지 0.0001, 15 epochs로 고정했다.

| 항목 | 기존 전층 미세조정 | 평행 이동 추가 |
|---|---:|---:|
| Validation 교차 엔트로피 최소 epoch | 6 | 5 |
| 선택한 모델의 Validation 교차 엔트로피 | 0.853676 | 0.949941 |
| 선택한 모델의 Validation 정확도 | 70.27% (1,054/1,500) | 66.20% (993/1,500) |
| 마지막 epoch의 Train 손실 | 0.00449 | 0.01932 |
| 마지막 epoch의 Validation 손실 | 0.96555 | 1.12088 |
| 마지막 epoch의 손실 차이 | 0.96106 | 1.10156 |

오답 137건이 정답으로 바뀌었고 정답 198건이 오답으로 바뀌어 **61건 감소, −4.07%p**였다. 평행 이동을 추가하면 작은 이미지에서 가장자리의 물체 일부가 잘릴 수 있다. 이 실험에서는 손실 격차도 커져 증강을 채택하지 않았다. 최댓값만 고르는 일을 피하기 위해 양쪽 모두 미리 정한 최소 교차 엔트로피 기준을 유지했다. 파일명의 `improved`는 시도한 실험을 식별한다.

기존 모델의 Test 결과가 이미 공개된 뒤 진행한 **Validation 비교**다. 태그 선택에 같은 Validation 표본의 일부를 썼다. 독립 Test에서의 효과는 미검증이며 원래 Test와 모델 잠금을 그대로 보존했다. 더 강한 결론에는 독립 표본과 여러 시드가 필요하다.

[기존 손실](../figures/vision_finetune_loss.png) · [증강 후 손실](../figures/vision_finetune_improved_loss.png) · [epoch별 기록](review_run/vision_finetune_improved_loss.csv) · [학습 로그](review_run/training.log) · [실행 설정](review_run/vision_finetune_improved_config.json)

## 재현 방법

원래 실행에서는 이미지 세 방식과 시계열 두 방식을 학습한 뒤 Test를 평가했다. 그 뒤 사용자가 검토표를 완성했다. 이 순서를 재현하려면 별도 복제본에서 README의 기본 절차 중 `improve --track vision`을 생략하고 `evaluate`까지 수행한다. 해당 실행의 `local/reviews.html`을 보고 `local/reviews.csv`의 태그와 직접 관찰한 내용, `reviewed=True`를 입력한다. 다른 실행의 기록을 임의로 옮기지 않는다.

```powershell
./.venv/Scripts/python.exe main.py validate-reviews --reviews local/reviews.csv
./.venv/Scripts/python.exe -m src.followup
./.venv/Scripts/python.exe main.py report --reviews local/reviews.csv
```

[후속 실행 코드](../src/followup.py)는 `local/review_run`과 `reports/review_run`을 쓴다. 기존 잠금의 해시·분할·장치를 확인하고 3개 모델의 Validation 예측 4,500건을 재생성한다. 원본 ID·정답·예측·신뢰도를 비교하고 고유 검토 30건을 재검증한 다음 최빈 태그에 해당하는 증강만 적용한다. 실행이 완료된 작업 폴더에서는 재훈련을 차단한다. 검토표를 변경한 경우 기존 후속 실험은 해당 시점의 입력 해시 기준으로만 유효하다.
