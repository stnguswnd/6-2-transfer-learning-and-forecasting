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
- 사람의 오분류 검토는 재현 테스트로 대체하지 않으며 미완료다. 원격 push는 하지 않았다.

문서/증빙 최종 커밋 뒤 최종 HEAD의 추가 clone 검증 결과는 상위 .codex-run/6-2.md에 기록한다. 상세 명령과 실제 종료코드는 local/clone_verification.json에 보존한다.
