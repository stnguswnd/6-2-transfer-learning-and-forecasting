# 남은 사람 검토와 재개

현재 실제 오류 80개가 `local/reviews.html`, `local/reviews.csv`에 있다. 다섯 클래스에서 고르게 뽑았고 원본 ID를 중복 제거했다. **사람 검토는 0건**이며 소스 모델의 예측만 채웠다.

1. HTML에서 이미지를 직접 본다.
2. 최소 30개의 서로 다른 ID에 관찰 가능한 내용과 태그를 적는다. 태그는 `quality`, `background_occlusion`, `class_similarity`, `label_suspicion`, `model_limit` 중 하나다.
3. 실제로 확인한 행만 `reviewed=True`로 바꾼다. 라벨/예측/ID/모델 출처는 변경하지 않는다.
4. 다음 명령으로 원본 예측과 대조한다. 성공 시 검토한 행만 `reports/errors.csv`로 저장한다.

```powershell
./.venv/Scripts/python.exe main.py validate-reviews --reviews local/reviews.csv
```

현재 실행은 이미 Test를 공개했으므로 추가 학습을 잠갔다. 아래 새 디렉터리에서 후속 실험을 진행한다. 이전 성적을 덮어쓰지 않고, Test를 이미 알게 된 후속 실험이라는 사실도 명시한다.

```powershell
./.venv/Scripts/python.exe main.py baseline --work-dir local/review_run --reports reports/review_run
./.venv/Scripts/python.exe main.py train --track both --work-dir local/review_run --reports reports/review_run
./.venv/Scripts/python.exe main.py export-errors --work-dir local/review_run --reviews local/review_run/reviews.csv
# 이 실행에서 생성된 검토표를 사람이 확인한다.
./.venv/Scripts/python.exe main.py improve --reviews local/review_run/reviews.csv --work-dir local/review_run --reports reports/review_run
./.venv/Scripts/python.exe main.py evaluate --work-dir local/review_run --reports reports/review_run
./.venv/Scripts/python.exe main.py report --reviews local/review_run/reviews.csv --work-dir local/review_run --reports reports/review_run --figures figures/review_run
```

검토표를 채운다고 원인이 입증되는 것은 아니다. 최빈 태그에 대응하는 증강 하나를 같은 분할에서 비교해야 한다. 라벨 의심은 증강으로 해결되었다고 간주하지 않으며 별도 라벨 검토가 필요하다. 현재 이미지 개선, 인간 태그 갤러리와 30건 검토 제출 조건은 MANUAL이다.
