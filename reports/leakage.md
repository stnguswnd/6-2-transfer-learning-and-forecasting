# 누수 검사

- PASS 미래 가격 100배 교란에도 해당일 및 과거 lag/rolling 피처 불변: True
- PASS 마지막 입력 날짜 < 목표 날짜: True
- PASS 모든 시계열 모델 Test 날짜 해시 동일: True
- PASS 이미지 Train/Validation 원본 ID 교집합 0건
- Test 원본은 test: 접두사, Train/Validation은 train: 접두사로 공식 분할 유지
- 원자료 70%, 80% 경계 인덱스: [880, 1006]
- Train scaler fit: 2020-01-02 ~ 2023-06-30
- Train mean=134.62206811, std=30.8476394099; 미래에 refit하지 않음
- 분할별 목표 개수: {'Train': 850, 'Test': 252, 'Validation': 126}
- 첫 Validation 목표 2023-07-03, 직전 입력 2023-06-30
- 첫 Test 목표 2024-01-02, 직전 입력 2023-12-29
- 원자료 정렬 후 shift(1), rolling; 첫 30행만 Train에서 제외. backfill 없음.
- 1단계 예측이므로 이전 구간의 실제 과거 관측치 허용. 다단계 미래예측 실험이 아님.
