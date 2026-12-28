from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.common import improvement, read_json, write_json
from src.series.data import features, load
from src.vision.data import load_split
from src.review import COLUMNS, validated


def number(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def run(data_root, work_root, reports, figures, reviews="local/reviews.csv"):
    data_root, work_root, reports, figures = map(Path, [data_root, work_root, reports, figures])
    figures.mkdir(parents=True, exist_ok=True)
    result = read_json(work_root / "evaluation.json")
    text = ["# 동일 Test 구간 비교", "", "가격 오차 단위는 AAPL의 원 가격 단위 USD다. 원화 환산이 아니다.", "",
            "|방법|MAE (USD)|RMSE (USD)|MAPE (%)|0 제외|분모|", "|---|---:|---:|---:|---:|---:|"]
    for name, m in result["series"].items():
        text.append(f'|{name}|{m["MAE"]:.6f}|{m["RMSE"]:.6f}|{number(m["MAPE"],4)}|{m["MAPE_excluded_zero"]}|{m["n"]}|')
    text += ["", "## 각 기준 대비 개선율", "", "100 × (기준 − 모델) / 기준. 음수는 악화, 0인 분모는 N/A.", "",
             "|기준|모델|MAE 개선율 (%)|RMSE 개선율 (%)|", "|---|---|---:|---:|"]
    for base in [n for n in result["series"] if n not in ("level", "delta")]:
        for model in ("level", "delta"):
            if model in result["series"]:
                b, m = result["series"][base], result["series"][model]
                text.append(f'|{base}|{model}|{number(improvement(b["MAE"],m["MAE"]))}|{number(improvement(b["RMSE"],m["RMSE"]))}|')
    text += ["", "## 이미지", "", "|방식|Test 정확도 (%)|무작위 대비 변화 (%p)|분모|", "|---|---:|---:|---:|"]
    random_accuracy = result["vision"]["random"]["accuracy"]
    for name, m in result["vision"].items():
        text.append(f'|{name}|{100*m["accuracy"]:.3f}|{100*(m["accuracy"]-random_accuracy):.3f}|{m["n"]}|')
    (reports / "comparison.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    diagnosis = ["# 손실과 오차 진단", "", "모든 Train/Validation 손실은 증강 없는 평가 모드다. Test는 후보 잠금 이후 한 번만 평가했다.", "",
                 "|실험|최종 Train loss|최종 Validation loss|gap|", "|---|---:|---:|---:|"]
    for path in sorted(reports.glob("*_loss.csv")):
        h = pd.read_csv(path)
        last = h.iloc[-1]
        diagnosis.append(f'|{path.stem}|{last.train_loss:.6g}|{last.validation_loss:.6g}|{last.gap:.6g}|')
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(h.epoch, h.train_loss, label="Train (eval mode)")
        ax.plot(h.epoch, h.validation_loss, label="Validation")
        ax.set(xlabel="Epoch", ylabel="MSE (standardized target)" if "series" in path.name else "Cross entropy", title=path.stem)
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(figures / (path.stem+".png"), dpi=140, bbox_inches="tight"); plt.close(fig)
    level = read_json(work_root / "series_level.json")
    delta = read_json(work_root / "series_delta.json") if (work_root / "series_delta.json").exists() else None
    diagnosis += ["", "## 시계열 가설과 조치", "",
                  "가격 수준 회귀는 Train 범위 밖의 가격에서 외삽이 어렵다. 단일 가설로 목표만 전일 대비 변화량으로 변경했다. "
                  "입력 30일, hidden 32, Adam 0.001 및 분할은 고정했다. 서로 다른 목표의 정규화 MSE만으로 개선을 선언하지 않고 복원한 USD MAE를 비교했다.",
                  f'초기 Validation MAE={level["validation_metrics"]["MAE"]:.6f}; '+
                  (f'변화량 Validation MAE={delta["validation_metrics"]["MAE"]:.6f}.' if delta else "변화량 미실행."),
                  "최종 Test 성적이 Naive보다 나빠도 그대로 보고한다. 가격 예측 성능을 수익성으로 해석하지 않는다.", "",
                  "## 이미지 진단과 사람 검토", "",
                  "Train 손실과 Validation 격차는 과적합의 단서지만 단일 시드만으로 원인을 확정하지 않는다. "
                  "영상 크기는 모든 모델 96×96으로 고정했다. 사전학습 표준 224보다 작아 전이 성능에 제약이 있다. "
                  "무작위/미세조정의 backbone 학습률 차이도 초기값 효과의 교란 요인이다."]
    for name in ("random", "probe", "finetune"):
        history = pd.read_csv(reports / f"vision_{name}_loss.csv")
        last = history.iloc[-1]
        config = read_json(work_root / f"vision_{name}.json")
        selected = history[history.epoch == config["best_epoch"]].iloc[0]
        diagnosis.append(f'{name}: 최종 Train 정확도 {100*last.train_accuracy:.2f}%, '
                         f'Validation {100*last.validation_accuracy:.2f}%, CE gap {last.gap:.6f}. '
                         f'선택 checkpoint는 {config["best_epoch"]} epoch, '
                         f'Validation 정확도 {100*selected.validation_accuracy:.2f}%이다.')
    diagnosis.append("최종 Train 정확도가 매우 높으면서 Validation 성능이 정체하는 양상은 과적합의 근거다. "
                     "그러나 사람 검토 없이 특정 배경·가림·라벨 문제를 원인이라고 정하지 않는다.")
    try:
        reviewed = validated(reviews, work_root)
        review_count = len(reviewed)
        reviewed[COLUMNS].to_csv(reports / "errors.csv", index=False)
        diagnosis += [f"사람 검토 완료 {len(reviewed)}건. 태그 빈도: {reviewed.tag.value_counts().to_dict()}."]
        gallery_rows = reviewed.head(30)
        gallery_title = "Human-reviewed Validation errors"
        write_json(reports / "tag_counts.json", {"counts": reviewed.tag.value_counts().to_dict(), "denominator": review_count})
    except (ValueError, FileNotFoundError) as exc:
        review_count = 0
        pd.DataFrame(columns=COLUMNS).to_csv(reports / "errors.csv", index=False)
        diagnosis += [f"**MANUAL**: {exc}. 태그와 관찰은 꾸며 넣지 않았다. 이미지 개선 학습은 검토 완료 후 새 실험 디렉터리에서 수행한다."]
        gallery_rows = pd.read_csv(reviews).head(30) if Path(reviews).exists() else pd.DataFrame()
        gallery_title = "UNREVIEWED Validation errors (tags pending)"
        write_json(reports / "tag_counts.json", {"status": "MANUAL", "counts": {}, "denominator": 0})
    if len(gallery_rows):
        fig, axes = plt.subplots(5, 6, figsize=(13, 11))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, row) in zip(axes.flat, gallery_rows.iterrows()):
            ax.imshow(Image.open(row.file))
            tag = row.tag if pd.notna(row.tag) else "UNREVIEWED"
            ax.set_title(f'{row.image_id}\n{row.true_label} -> {row.predicted_label}\n{tag}', fontsize=8)
        fig.suptitle(gallery_title + "\n0=cat, 1=dog, 2=deer, 3=horse, 4=bird")
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(figures / "tag_gallery.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    (reports / "diagnosis.md").write_text("\n".join(diagnosis)+"\n", encoding="utf-8")
    table = pd.read_csv(reports / "test_series_predictions.csv", parse_dates=["Date"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(table.Date, table.actual, color="blue", label="Actual")
    ax.plot(table.Date, table[result["lock"]["series"]], color="red", linestyle="--", label="Prediction: "+result["lock"]["series"])
    ax.set(xlabel="Test target date", ylabel="AAPL Close (USD)", title="One-step forecast; previous actual observed daily")
    ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(figures / "forecast.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    names = list(result["series"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.bar(names, [result["series"][n][metric] for n in names])
        ax.set(ylabel=metric+" (USD)", title="Same Test dates")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(figures / "baseline_errors.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    frame, a, manifest = load(data_root)
    changed = frame.copy()
    cutoff = a["boundaries"][1]
    changed.loc[cutoff:, "Close"] *= 100
    invariant = np.allclose(features(frame).iloc[:cutoff+1], features(changed).iloc[:cutoff+1], equal_nan=True)
    image_ids = load_split(data_root)
    image_overlap = set(image_ids[image_ids.split=="Train"].image_id) & set(image_ids[image_ids.split=="Validation"].image_id)
    same_dates = len({m["dates_hash"] for m in result["series"].values()}) == 1
    causal = bool(np.all(a["last_dates"] < a["dates"]))
    if not (invariant and not image_overlap and same_dates and causal):
        raise AssertionError("leakage checks failed")
    leakage = f'''# 누수 검사\n\n- PASS 미래 가격 100배 교란에도 해당일 및 과거 lag/rolling 피처 불변: {invariant}\n- PASS 마지막 입력 날짜 < 목표 날짜: {causal}\n- PASS 모든 시계열 모델 Test 날짜 해시 동일: {same_dates}\n- PASS 이미지 Train/Validation 원본 ID 교집합 {len(image_overlap)}건\n- Test 원본은 test: 접두사, Train/Validation은 train: 접두사로 공식 분할 유지\n- 원자료 70%, 80% 경계 인덱스: {manifest['boundaries']}\n- Train scaler fit: {manifest['scaler']['fit_first']} ~ {manifest['scaler']['fit_last']}\n- Train mean={a['mean']:.12g}, std={a['std']:.12g}; 미래에 refit하지 않음\n- 분할별 목표 개수: {manifest['counts']}\n- 첫 Validation 목표 {a['dates'][a['split']=='Validation'][0]}, 직전 입력 {a['last_dates'][a['split']=='Validation'][0]}\n- 첫 Test 목표 {a['dates'][a['split']=='Test'][0]}, 직전 입력 {a['last_dates'][a['split']=='Test'][0]}\n- 원자료 정렬 후 shift(1), rolling; 첫 30행만 Train에서 제외. backfill 없음.\n- 1단계 예측이므로 이전 구간의 실제 과거 관측치 허용. 다단계 미래예측 실험이 아님.\n'''
    (reports / "leakage.md").write_text(leakage, encoding="utf-8")
    summary = ["# 실측 요약", "", "전체 판정: " + ("사람 검토 완료, 개선 실험 별도 확인" if review_count >= 30 else "MANUAL — 사람 검토 및 이미지 개선 미완료"), "",
               "|이미지 방식|15 epochs 완료|Test 정확도 (%)|Test 분모|", "|---|---|---:|---:|"]
    for name, value in result["vision"].items():
        summary.append(f'|{name}|완료|{100*value["accuracy"]:.2f}|{value["n"]}|')
    summary += ["", "|시계열|Test MAE (USD)|Test RMSE (USD)|분모|", "|---|---:|---:|---:|"]
    for name in ("Naive", "level", "delta"):
        value = result["series"][name]
        summary.append(f'|{name}|{value["MAE"]:.6f}|{value["RMSE"]:.6f}|{value["n"]}|')
    summary += ["", f'Validation 기준으로 잠근 후보: 이미지 **{result["lock"]["vision"]}**, 시계열 **{result["lock"]["series"]}**.',
                "원자료는 CIFAR-10 공식 분할과 AAPL 실제 1,258일이다. 실제 학습과 합성 단위 테스트를 분리했다.",
                f"사람 검토 {review_count}/30건. 오분류 검토표는 빈칸을 유지하며 사람 관찰을 작성하지 않았다.",
                "모델과 원본 데이터는 local/에만 있고, 출처/해시/분할/epoch 곡선/예측표는 reports/에 남긴다.",
                "단위 테스트는 tests.log, 새 clone 재현은 reproduction.md를 확인한다. 원격 미설정이며 push는 수행하지 않았다."]
    (reports / "results.md").write_text("\n".join(summary)+"\n", encoding="utf-8")
    return result
