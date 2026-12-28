# 그림 실제 열람 기록

2026-12-28, 생성된 PNG 8개를 실제 이미지 뷰어 도구로 열어 축, 단위, 범례와 잘림을 확인했다.

- 이미지 3모델의 loss: Train/Validation 범례, epoch 축, cross entropy 축, 첫 epoch의 큰 loss 모두 표시됨.
- GRU level/delta loss: 표준화된 목표 MSE로 표시하고 서로 다른 목표의 MSE를 직접 성능 비교하지 않음.
- delta loss의 긴 y축 설명이 최초 렌더링에서 일부 잘린 것을 확인했다. 저장에 `bbox_inches="tight"`를 적용한 후 다시 열어 전체 `MSE (standardized target)`가 보임을 확인했다.
- forecast: 실제는 파랑, 예측은 빨강 점선, USD 단위와 Test 날짜, 1단계 예측 조건 및 범례가 보임.
- baseline_errors: 동일 날짜의 9개 방법, MAE/RMSE 두 패널, USD 단위와 모든 방법명이 보임.
- tag_gallery: 30개 실제 Validation 오류의 ID/정답→예측, 다섯 클래스 매핑, **UNREVIEWED** 상태가 보임. 클래스 매핑을 추가한 최종본도 다시 열었다.

이 검토는 그림의 기술적 가독성 확인이다. 사람이 각 오분류의 원인을 관찰하여 태깅한 것으로 세지 않는다. 태그별 인간 검토는 별도 MANUAL 항목이다.
