# 손실과 오차 진단

모든 Train/Validation 손실은 증강 없는 평가 모드다. Test는 후보 잠금 이후 한 번만 평가했다.

|실험|최종 Train loss|최종 Validation loss|gap|
|---|---:|---:|---:|
|series_delta_loss|0.00789797|0.00497229|-0.00292568|
|series_level_loss|0.0116465|0.00758565|-0.00406086|
|vision_finetune_loss|0.00449414|0.96555|0.961056|
|vision_probe_loss|0.144568|0.80922|0.664652|
|vision_random_loss|0.113079|3.20709|3.09401|

## 시계열 가설과 조치

가격 수준 회귀는 Train 범위 밖의 가격에서 외삽이 어렵다. 단일 가설로 목표만 전일 대비 변화량으로 변경했다. 입력 30일, hidden 32, Adam 0.001 및 분할은 고정했다. 서로 다른 목표의 정규화 MSE만으로 개선을 선언하지 않고 복원한 USD MAE를 비교했다.
초기 Validation MAE=2.179469; 변화량 Validation MAE=1.655451.
마지막 epoch에서 Validation 손실이 Train보다 낮으면 큰 양의 격차를 근거로 한 높은 분산 진단은 어렵다. 목표의 변동성과 기준 예측이 다르므로 음의 격차만으로 높은 편향도 단정하지 않는다. Naive와 같은 날짜에서 복원한 오차를 [비교표](comparison.md)에 제시했다. 가격 예측 성능을 수익성으로 해석하지 않는다.

## 이미지 진단과 사람 검토

Train 손실과 Validation 격차는 과적합의 단서지만 단일 시드만으로 원인을 확정하지 않는다. 영상 크기는 모든 모델 96×96으로 고정했다. 사전학습 표준 224보다 작아 전이 성능에 제약이 있다. 무작위/미세조정의 backbone 학습률 차이도 초기값 효과의 교란 요인이다.
finetune: 최종 Train 정확도 100.00%, Validation 69.27%, CE gap 0.961056. 선택 checkpoint는 6 epoch, Validation 정확도 70.27%이다.
probe: 최종 Train 정확도 99.00%, Validation 71.40%, CE gap 0.664652. 선택 checkpoint는 9 epoch, Validation 정확도 70.80%이다.
random: 최종 Train 정확도 96.50%, Validation 34.60%, CE gap 3.094009. 선택 checkpoint는 2 epoch, Validation 정확도 28.20%이다.
최종 Train 정확도가 매우 높으면서 Validation 성능이 정체하는 양상은 과적합의 근거다. Train 전용 증강으로 위치 변화에 대한 의존도를 줄일 수 있는지 검토한다. 관찰 태그만으로 원인을 확정하지 않는다.
사람 검토 완료 30건. 태그 빈도: {'model_limit': 17, 'class_similarity': 8, 'quality': 3, 'background_occlusion': 2}.

## Test 공개 후 별도 Validation 실험

최빈 태그 `model_limit`에 대응한 증강 하나를 추가했다. 동일한 Validation 1500장 기준으로 정확도는 70.27%에서 66.20%로 -4.07%p 변했다. [실험 조건과 한계](MANUAL_REVIEW.md)를 함께 본다.
