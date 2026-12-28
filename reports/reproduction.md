# 새 clone 재현

- 검증 코드 HEAD: `9dbd795256ff79d082de4b820bcba805439be59f`
- 완료 UTC: 2026-12-28T05:30:13.989069+00:00
- 원본에서 실제 3×15 이미지 epochs와 GRU80/11 epochs를 완료한 후, 새 임시 디렉터리에 로컬 clone했다.
- clone 안에 새 .venv를 만들고 README의 requirements.txt를 설치했다. CPU wheel 사용.
- unittest 30/30 PASS, prepare/baseline PASS.
- 이미지 세 방식 각각 1 epoch, Train16/Validation20의 축소 실행 PASS.
- GRU 초기/변화량 각각 1 epoch, Train64/Validation32의 축소 실행 PASS.
- 원본의 검증된 공식 CIFAR/AAPL 캐시를 README의 --data-dir 절차로 외부 입력으로 공급했다. 코드나 모델을 형제 저장소에서 import하지 않았다. 사전학습 가중치는 clone의 local/torch-cache로 다운로드했다.
- 축소 실험은 local/smoke 및 local/smoke_reports에 격리했고 Test 성적으로 사용하지 않았다.
- clone의 git status --short는 빈 결과였다.
- 이 재현 시점에는 사람 검토 전이었다. 이후 [실제 30건 검토](MANUAL_REVIEW.md)를 별도로 마쳤다. 원격 push는 하지 않았다.

이전 문서/증빙 최종 커밋 뒤 최종 HEAD의 추가 clone 검증 결과는 상위 .codex-run/6-2.md에 기록한다. 상세 명령과 실제 종료코드는 local/clone_verification.json에 보존한다.

## 원문 대조 후 재검증

기존 전용 환경에서 `pip check`와 [35개 단위 검사](review_run/tests.log)를 통과했다. 검증된 원자료 캐시로 [prepare](review_run/prepare.meta.json), [baseline](review_run/baseline.meta.json)을 실행하고 별도 `local/full_review_smoke`에서 [이미지 3종과 가격 수준 GRU](review_run/smoke.meta.json), [변화량 GRU](review_run/smoke_delta.meta.json)를 각 1 epoch 확인했다. 축소 성적은 실험 성적에서 제외했다. 기존 Validation 예측에서 [후보 80건을 별도 폴더에 내보내](review_run/export_errors.meta.json) ID·모델·정답·예측이 기존 후보와 일치하는지 확인했다. 원래 Test는 저장된 잠금과 해시를 검사해 다시 읽었다. 후속 실험의 범위는 [검토 기록](MANUAL_REVIEW.md)을 따른다.

재점검에서는 이미지 기준 측정 없이 학습을 시작할 수 있던 경우를 막았다. [단위 검사 36건](review_run/recheck_tests.log)과 별도 `local/recheck_v2`에서 [기준 측정 후 1 epoch 축소 학습](review_run/recheck_smoke.meta.json)을 통과했다. 사용자가 검토한 원본 30건과 Test 잠금의 해시가 유지됐다.
