# 실제 장애와 수정 이력

1. **원 서버 지연:** CIFAR 공식 서버에서 내려받는 속도가 낮았다. 다운로드 프로세스를 확인해 해당 프로세스만 종료하고, Ray 문서의 AWS 미러로 바꾸었다. 공식 archive MD5 `c58f30108f718f92721af3b95e74349a`와 각 배치 checksum을 검증해 같은 입력임을 유지했다. 입력 크기/평가 기준을 줄이지 않았다.
2. **설치 중 실행:** CUDA wheel로 교체하는 중 시작한 Python이 `c10_cuda.dll`을 찾지 못했다. 설치 종료 후 다시 실행하여 정상 import와 RTX3090 forward/backward를 확인했다. 의존성 설치와 실행을 순서대로 해야 한다.
3. **환경 중단:** 첫 CUDA random 실험이 12/15 epochs에서 중단되었다. 종료된 프로세스와 미완료 summary를 확인했다. 해당 로그·best checkpoint는 `local/interrupted/first_random/`에 보존했고 제출 성적에서 제외했다. 이후 epoch마다 모델/optimizer/난수/loader 상태를 임시파일에 저장하고 원자적으로 교체하는 재개 기능을 추가했다.
4. **메모리 실패:** 재개 시 전체 CIFAR 배열146MiB, 이후 checkpoint 복사9MiB 할당도 실패했다. 물리메모리는 남아 있었지만 Windows commit 134.6/137.3GB(98%)였다. 사용자 프로세스는 종료하지 않았다. 배치별 checksum 검증 후 선택한 이미지만 유지하도록 원본 로더를 수정하고 CUDA DLL의 commit 부담을 줄이기 위해 CPU wheel로 전환했다. 별도 ResNet 16×3×96×96 forward/backward probe는 통과했다. 최종 실제 학습은 CPU에서 동일한 조건으로 수행하며 장치를 config에 남긴다.
5. **로그 인코딩:** Windows CP949 출력과 UTF-8 자식 프로세스 출력의 혼합으로 기록기가 예외를 일으켰다. 자식 환경 `PYTHONIOENCODING=utf-8`, 부모 stdout UTF-8을 고정했다. 이후 로그는 UTF-8이며 실행 종료코드를 별도 JSON에 기록한다.

의도적으로 shift를 빼는 누수 재현은 `tests/test_contracts.py::test_missing_shift_mutant_is_detected` 안에 격리되어 있다. 실제 학습 코드의 누수 사고로 꾸미지 않는다.
