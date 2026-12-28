# 실측 요약

사람 검토 완료. 별도 증강 실험의 Validation 정확도 변화는 -4.07%p다. 후속 Test 평가는 하지 않았다.

|이미지 방식|학습 epoch 수|Test 정확도 (%)|Test 분모|
|---|---|---:|---:|
|finetune|15|69.72|5000|
|probe|15|70.26|5000|
|random|15|27.18|5000|

|시계열|Test MAE (USD)|Test RMSE (USD)|분모|
|---|---:|---:|---:|
|Naive|2.141785|2.911955|252|
|level|7.902819|10.329174|252|
|delta|2.143183|2.915877|252|

Validation 기준으로 잠근 후보: 이미지 **probe**, 시계열 **delta**.
원자료는 CIFAR-10 공식 분할과 일봉 1,258일이다. 실제 학습과 합성 단위 테스트를 분리했다.
사람이 검토한 30건을 저장된 Validation 오분류와 대조했다. [태그 통계](tag_counts.json)와 [검토 기록](MANUAL_REVIEW.md)을 참조한다.
모델과 원본 데이터는 local/에만 있고, 출처/해시/분할/epoch 곡선/예측표는 reports/에 남긴다.
단위 테스트는 tests.log, 새 clone 재현은 reproduction.md를 확인한다. 원격 미설정이며 push는 수행하지 않았다.
