# 손실과 오차 진단

모든 Train/Validation 손실은 증강 없는 평가 모드다. Test는 후보 잠금 이후 한 번만 평가했다.

|실험|최종 Train loss|최종 Validation loss|gap|
|---|---:|---:|---:|
|series_delta_loss|0.00789797|0.00497229|-0.00292568|
|series_level_loss|0.0116464|0.00758569|-0.00406067|
|vision_finetune_loss|0.0048944|0.958553|0.953658|
|vision_probe_loss|0.144565|0.809181|0.664615|
|vision_random_loss|0.168614|3.11629|2.94768|

## 시계열 가설과 조치

가격 수준 회귀는 Train 범위 밖의 가격에서 외삽이 어렵다. 단일 가설로 목표만 전일 대비 변화량으로 변경했다. 입력 30일, hidden 32, Adam 0.001 및 분할은 고정했다. 서로 다른 목표의 정규화 MSE만으로 개선을 선언하지 않고 복원한 USD MAE를 비교했다.
초기 Validation MAE=2.179471; 변화량 Validation MAE=1.655450.
마지막 epoch에서 Validation 손실이 Train보다 낮으면 큰 양의 격차를 근거로 한 높은 분산 진단은 어렵다. 목표의 변동성과 기준 예측이 다르므로 음의 격차만으로 높은 편향도 단정하지 않는다. Naive와 같은 날짜에서 복원한 오차를 [비교표](comparison.md)에 제시했다. 가격 예측 성능을 수익성으로 해석하지 않는다.

## 이미지 진단과 사람 검토

Train 손실과 Validation 격차는 과적합의 단서지만 단일 시드만으로 원인을 확정하지 않는다. 영상 크기는 모든 모델 96×96으로 고정했다. 사전학습 표준 224보다 작아 전이 성능에 제약이 있다. 무작위/미세조정의 backbone 학습률 차이도 초기값 효과의 교란 요인이다.
finetune: 최종 Train 정확도 100.00%, Validation 68.47%, CE gap 0.953658. 선택 checkpoint는 9 epoch, Validation 정확도 70.33%이다.
probe: 최종 Train 정확도 99.00%, Validation 71.47%, CE gap 0.664615. 선택 checkpoint는 9 epoch, Validation 정확도 70.80%이다.
random: 최종 Train 정확도 93.00%, Validation 34.33%, CE gap 2.947676. 선택 checkpoint는 4 epoch, Validation 정확도 34.13%이다.
최종 Train 정확도가 매우 높으면서 Validation 성능이 정체하는 양상은 과적합의 근거다. Train 전용 증강으로 위치 변화에 대한 의존도를 줄일 수 있는지 검토한다. 관찰 태그만으로 원인을 확정하지 않는다.
**MANUAL**: MANUAL: 0/30 distinct human-reviewed errors. 태그와 관찰은 꾸며 넣지 않았다. 이미지 개선 학습은 검토 완료 후 새 실험 디렉터리에서 수행한다.
