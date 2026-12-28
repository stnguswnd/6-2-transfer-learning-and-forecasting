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
최종 Test 성적이 Naive보다 나빠도 그대로 보고한다. 가격 예측 성능을 수익성으로 해석하지 않는다.

## 이미지 진단과 사람 검토

Train 손실과 Validation 격차는 과적합의 단서지만 단일 시드만으로 원인을 확정하지 않는다. 영상 크기는 모든 모델 96×96으로 고정했다. 사전학습 표준 224보다 작아 전이 성능에 제약이 있다. 무작위/미세조정의 backbone 학습률 차이도 초기값 효과의 교란 요인이다.
random: 최종 Train 정확도 96.50%, Validation 34.60%, CE gap 3.094009. 선택 checkpoint는 2 epoch, Validation 정확도 28.20%이다.
probe: 최종 Train 정확도 99.00%, Validation 71.40%, CE gap 0.664652. 선택 checkpoint는 9 epoch, Validation 정확도 70.80%이다.
finetune: 최종 Train 정확도 100.00%, Validation 69.27%, CE gap 0.961056. 선택 checkpoint는 6 epoch, Validation 정확도 70.27%이다.
최종 Train 정확도가 매우 높으면서 Validation 성능이 정체하는 양상은 과적합의 근거다. 그러나 사람 검토 없이 특정 배경·가림·라벨 문제를 원인이라고 정하지 않는다.
**MANUAL**: MANUAL: 0/30 distinct human-reviewed errors. 태그와 관찰은 꾸며 넣지 않았다. 이미지 개선 학습은 검토 완료 후 새 실험 디렉터리에서 수행한다.
