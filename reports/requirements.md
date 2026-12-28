# 요건과 검증 근거

아래 명령은 저장소 루트에서 프로젝트 가상환경 Python으로 실행한다. 작은 합성 단위 테스트와 실제 데이터 실험은 분리한다.

|요건|검증 명령|기대값|증빙|상태|
|---|---|---|---|---|
|이미지 원본 분할|`main.py prepare` / `main.py report`|클래스별 Train40/Validation300, ID 교집합0|vision_split.csv, leakage.md|자동 검증|
|이미지 다수 baseline|`main.py baseline`|정확도0.2, 학습 선행|vision_baseline.json|자동 검증|
|세 ResNet18|`main.py train --track vision`|각15 epochs, 같은96×96,5출력|vision_*_config.json, *_loss.csv|실제 실행|
|probe BN 동결|`python -m unittest discover -s tests -v` / 학습기 자체 검사|모든BN buffer 변화0|tests.log, vision_probe_config.json|자동 검증|
|실제 오분류 30건 사람 검토|`main.py validate-reviews --reviews local/reviews.csv`|reviewed 고유ID≥30|errors.csv / local/reviews.csv|MANUAL|
|태그 기반 증강 개선|`main.py improve --track vision --reviews local/reviews.csv`|태그빈도 분모와 한가지 증강|tag_counts.json, vision_finetune_improved_*|MANUAL|
|가격 원본·기간|`main.py prepare --track series`|한종목3년+, Date/Close 유효|series_data.json|자동 검증|
|Naive/SMA/EMA 선측정|`main.py baseline`|7기준, Validation/Test 동일분할|baseline_validation.json, local/run/baseline.json|실제 실행|
|baseline 선행·해시|`main.py train --track both`|기준기록 없거나 해시 다르면 오류|tests.log, *_config.json|자동 검증|
|GRU·Validation 조기종료|`main.py train --track series`|30일,hidden32,Adam.001,shuffle=False|series_level_config.json|실제 실행|
|시계열 개선|`main.py improve --track series`|목표를변화량으로만 변경|series_delta_config.json|실제 실행|
|학습오차·gap|`main.py report`|eval-mode Train/Validation/gap 모두 기록|diagnosis.md, *_loss.csv/png|자동 검증|
|미래교란/시간/스케일링|`main.py report` / 단위 테스트|미래변경시 과거불변, 입력<목표,Train-only fit|leakage.md, tests.log|자동 검증|
|후보잠금후 Test|`main.py evaluate`|고정 Test, 선택 후에만 점수 노출|final_lock.json, metrics.json|실제 실행|
|MAE/RMSE/MAPE/개선율|`main.py evaluate` / `main.py report`|USD 복원,0제외,음수악화,%p구분|comparison.md|자동 검증|
|PNG 네 형태|`main.py report`|곡선/예측/오차막대/갤러리|figures/*.png|갤러리 태그 MANUAL|
|실행 재현|README 설치·테스트·축소학습|새 clone 경로에서 독립실행|reproduction.md|별도 실측|

보너스 Random Search 및 Attention은 수행하지 않았다. 사람 검토가 없는 현재 전체 상태는 PASS가 아닌 MANUAL이다.
