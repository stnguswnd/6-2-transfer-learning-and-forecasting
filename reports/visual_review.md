# 그림 실제 열람 기록

2026-12-28, 생성된 PNG 8개를 실제 이미지 뷰어 도구로 열어 축, 단위, 범례와 잘림을 확인했다.

- 이미지 3모델의 loss: Train/Validation 범례, epoch 축, cross entropy 축, 첫 epoch의 큰 loss 모두 표시됨.
- GRU level/delta loss: 표준화된 목표 MSE로 표시하고 서로 다른 목표의 MSE를 직접 성능 비교하지 않음.
- delta loss의 긴 y축 설명이 최초 렌더링에서 일부 잘린 것을 확인했다. 저장에 `bbox_inches="tight"`를 적용한 후 다시 열어 전체 `MSE (standardized target)`가 보임을 확인했다.
- forecast: 실제는 파랑, 예측은 빨강 점선, USD 단위와 Test 날짜, 1단계 예측 조건 및 범례가 보임.
- baseline_errors: 동일 날짜의 9개 방법, MAE/RMSE 두 패널, USD 단위와 모든 방법명이 보임.
- 태그별 갤러리는 검토한 30개 ID를 배경·가림 2, 클래스 유사성 8, 모델 한계 17, 품질 3으로 묶었다. 범례와 ID, 정답→예측이 잘리지 않는지 확인했다.
- 후속 실험의 `vision_finetune_improved_loss.png`에서 Train/Validation 두 곡선과 15 epochs가 보인다. 5번째 epoch 이후 Validation 손실이 다시 높아지는 경향을 수치표와 대조했다.

원문 대조 후 새로 생긴 후속 손실 그림을 포함해 PNG 9개를 다시 열었다. 이 확인은 그림의 가독성 검사이며 [사람 검토 30건](MANUAL_REVIEW.md)은 별도로 집계했다.
