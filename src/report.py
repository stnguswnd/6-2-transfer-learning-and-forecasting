from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.common import digest, improvement, read_json, write_json
from src.series.data import features, load
from src.vision.data import load_split
from src.review import COLUMNS, gallery_groups, validated


def number(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def draw_gallery(rows, verified, output):
    """Keep every reviewed tag together, including small groups beyond row 30."""
    groups = gallery_groups(rows, verified)
    palette = {"background_occlusion": "#075968", "class_similarity": "#713886",
               "model_limit": "#294b99", "quality": "#a44810", "label_suspicion": "#922741"}
    columns = 5
    height = (sum(map(len, (group for _, group in groups))) + columns - 1) // columns
    fig, axes = plt.subplots(height, columns, figsize=(10.5, 2.45 * height + 1.1), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    slots = iter(axes.flat)
    for tag, group in groups:
        for row in group.itertuples():
            ax = next(slots)
            with Image.open(row.file) as image:
                ax.imshow(image)
            ax.set_title(f"{tag.replace('_', ' ')} ({len(group)})", fontsize=9, weight="bold",
                         color=palette.get(tag, "#364359"))
            ax.text(.5, -.09, f"{row.image_id}   {row.true_label} → {row.predicted_label}",
                    ha="center", transform=ax.transAxes, fontsize=9, color="#223048")
    title = "Human-reviewed Validation errors" if verified else "Unverified Validation errors"
    fig.suptitle(title, y=1-.16/fig.get_figheight(), fontsize=16, weight="bold", color="#223048")
    fig.text(.5, 1-.68/fig.get_figheight(), "True → predicted     ·     0 cat     1 dog     2 deer     3 horse     4 bird",
             ha="center", fontsize=11, color="#364359")
    fig.subplots_adjust(top=1-1.15/fig.get_figheight(), bottom=.28/fig.get_figheight(), hspace=.4, wspace=.12, left=.02, right=.98)
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)


def loss_figure(history, name, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.epoch, history.train_loss, label="Train (eval mode)")
    ax.plot(history.epoch, history.validation_loss, label="Validation")
    ax.set(xlabel="Epoch", ylabel="MSE (standardized target)" if "series" in name else "Cross entropy", title=name)
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


def run(data_root, work_root, reports, figures, reviews="local/reviews.csv"):
    data_root, work_root, reports, figures = map(Path, [data_root, work_root, reports, figures])
    figures.mkdir(parents=True, exist_ok=True)
    if not (work_root / "evaluation.json").exists():
        raise FileNotFoundError("run evaluate before generating reports")
    from src.evaluate import run as evaluate
    result = evaluate(data_root, work_root, reports)
    text = ["# 동일 Test 구간 비교", "", "가격 오차 단위는 AAPL의 원 가격 단위 USD다. 원화 환산이 아니다.", "",
            "|방법|MAE (USD)|RMSE (USD)|MAPE (%)|0 제외|분모|", "|---|---:|---:|---:|---:|---:|"]
    for name, m in result["series"].items():
        text.append(f'|{name}|{m["MAE"]:.6f}|{m["RMSE"]:.6f}|{number(m["MAPE"],4)}|{m["MAPE_excluded_zero"]}|{m["n"]}|')
    text += ["", "## 각 기준 대비 개선율", "", "100 × (기준 − 모델) / 기준. 음수는 악화, 0인 분모는 N/A.", "",
             "|기준|모델|MAE 개선율 (%)|RMSE 개선율 (%)|MAPE 개선율 (%)|", "|---|---|---:|---:|---:|"]
    for base in [n for n in result["series"] if n not in ("level", "delta")]:
        for model in ("level", "delta"):
            if model in result["series"]:
                b, m = result["series"][base], result["series"][model]
                changes = [number(improvement(b[k], m[k])) if b[k] is not None and m[k] is not None else "N/A"
                           for k in ("MAE", "RMSE", "MAPE")]
                text.append(f'|{base}|{model}|' + "|".join(changes) + "|")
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
        loss_figure(h, path.stem, figures / (path.stem+".png"))
    level = read_json(work_root / "series_level.json")
    delta = read_json(work_root / "series_delta.json") if (work_root / "series_delta.json").exists() else None
    diagnosis += ["", "## 시계열 가설과 조치", "",
                  "가격 수준 회귀는 Train 범위 밖의 가격에서 외삽이 어렵다. 단일 가설로 목표만 전일 대비 변화량으로 변경했다. "
                  "입력 30일, hidden 32, Adam 0.001 및 분할은 고정했다. 서로 다른 목표의 정규화 MSE만으로 개선을 선언하지 않고 복원한 USD MAE를 비교했다.",
                  f'초기 Validation MAE={level["validation_metrics"]["MAE"]:.6f}; '+
                  (f'변화량 Validation MAE={delta["validation_metrics"]["MAE"]:.6f}.' if delta else "변화량 미실행."),
                  "마지막 epoch에서 Validation 손실이 Train보다 낮으면 큰 양의 격차를 근거로 한 높은 분산 진단은 어렵다. "
                  "목표의 변동성과 기준 예측이 다르므로 음의 격차만으로 높은 편향도 단정하지 않는다. "
                  "Naive와 같은 날짜에서 복원한 오차를 [비교표](comparison.md)에 제시했다. 가격 예측 성능을 수익성으로 해석하지 않는다.", "",
                  "## 이미지 진단과 사람 검토", "",
                  "Train 손실과 Validation 격차는 과적합의 단서지만 단일 시드만으로 원인을 확정하지 않는다. "
                  "영상 크기는 모든 모델 96×96으로 고정했다. 사전학습 표준 224보다 작아 전이 성능에 제약이 있다. "
                  "무작위/미세조정의 backbone 학습률 차이도 초기값 효과의 교란 요인이다."]
    for name in sorted(result["vision"]):
        history = pd.read_csv(reports / f"vision_{name}_loss.csv")
        last = history.iloc[-1]
        config = read_json(work_root / f"vision_{name}.json")
        selected = history[history.epoch == config["best_epoch"]].iloc[0]
        diagnosis.append(f'{name}: 최종 Train 정확도 {100*last.train_accuracy:.2f}%, '
                         f'Validation {100*last.validation_accuracy:.2f}%, CE gap {last.gap:.6f}. '
                         f'선택 checkpoint는 {config["best_epoch"]} epoch, '
                         f'Validation 정확도 {100*selected.validation_accuracy:.2f}%이다.')
    diagnosis.append("최종 Train 정확도가 매우 높으면서 Validation 성능이 정체하는 양상은 과적합의 근거다. "
                     "Train 전용 증강으로 위치 변화에 대한 의존도를 줄일 수 있는지 검토한다. 관찰 태그만으로 원인을 확정하지 않는다.")
    try:
        reviewed = validated(reviews, work_root)
        review_count = len(reviewed)
        reviewed[COLUMNS].to_csv(reports / "errors.csv", index=False)
        diagnosis += [f"사람 검토 완료 {len(reviewed)}건. 태그 빈도: {reviewed.tag.value_counts().to_dict()}."]
        gallery_rows = reviewed
        write_json(reports / "tag_counts.json", {"counts": reviewed.tag.value_counts().to_dict(), "denominator": review_count})
    except (ValueError, FileNotFoundError) as exc:
        if (reports / "human_review.json").exists():
            raise ValueError("Invalid reviews. Preserving the verified review outputs.") from exc
        review_count = 0
        pd.DataFrame(columns=COLUMNS).to_csv(reports / "errors.csv", index=False)
        diagnosis += [f"**MANUAL**: {exc}. 태그와 관찰은 꾸며 넣지 않았다. 이미지 개선 학습은 검토 완료 후 새 실험 디렉터리에서 수행한다."]
        gallery_rows = pd.read_csv(reviews).head(30) if Path(reviews).exists() else pd.DataFrame()
        write_json(reports / "tag_counts.json", {"status": "MANUAL", "counts": {}, "denominator": 0})
    if len(gallery_rows):
        draw_gallery(gallery_rows, review_count >= 30, figures / "tag_gallery.png")
    followup = reports / "review_run" / "result.json"
    study_result = None
    if review_count and followup.exists():
        study = read_json(followup)
        if study["review_sha256"] == digest(Path(reviews)) and study["original_lock_sha256"] == digest(work_root / "final_lock.json"):
            name = "vision_finetune_improved_loss"
            loss_figure(pd.read_csv(followup.parent / (name+".csv")), name, figures / (name+".png"))
            study_result = f'별도 증강 실험의 Validation 정확도 변화는 {study["change_pp"]:+.2f}%p다. 후속 Test 평가는 하지 않았다.'
            diagnosis += ["", "## Test 공개 후 별도 Validation 실험", "",
                          f'최빈 태그 `{study["extra"]}`에 대응한 증강 하나를 추가했다. 동일한 Validation {study["n"]}장 기준으로 '
                          f'정확도는 {100*study["original_accuracy"]:.2f}%에서 {100*study["new_accuracy"]:.2f}%로 '
                          f'{study["change_pp"]:+.2f}%p 변했다. [실험 조건과 한계](MANUAL_REVIEW.md)를 함께 본다.']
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
    summary = ["# 실측 요약", "", ("사람 검토 완료. " + (study_result or "증강 비교는 실험별 기록을 확인한다.")
                                    if review_count >= 30 else "MANUAL — 사람 검토 및 이미지 개선 미완료"), "",
               "|이미지 방식|학습 epoch 수|Test 정확도 (%)|Test 분모|", "|---|---|---:|---:|"]
    for name, value in result["vision"].items():
        epochs = read_json(work_root / f"vision_{name}.json")["epochs"]
        summary.append(f'|{name}|{epochs}|{100*value["accuracy"]:.2f}|{value["n"]}|')
    summary += ["", "|시계열|Test MAE (USD)|Test RMSE (USD)|분모|", "|---|---:|---:|---:|"]
    for name in ("Naive", "level", "delta"):
        if name not in result["series"]:
            continue
        value = result["series"][name]
        summary.append(f'|{name}|{value["MAE"]:.6f}|{value["RMSE"]:.6f}|{value["n"]}|')
    summary += ["", f'Validation 기준으로 잠근 후보: 이미지 **{result["lock"]["vision"]}**, 시계열 **{result["lock"]["series"]}**.',
                f'원자료는 CIFAR-10 공식 분할과 일봉 {len(frame):,}일이다. 실제 학습과 합성 단위 테스트를 분리했다.',
                (f"사람이 검토한 {review_count}건을 저장된 Validation 오분류와 대조했다. [태그 통계](tag_counts.json)와 [검토 기록](MANUAL_REVIEW.md)을 참조한다."
                 if review_count else "검토 기준을 충족하지 못했다. [진단 보고서](diagnosis.md)에서 사유를 확인한다."),
                "모델과 원본 데이터는 local/에만 있고, 출처/해시/분할/epoch 곡선/예측표는 reports/에 남긴다.",
                "단위 테스트는 tests.log, 새 clone 재현은 reproduction.md를 확인한다. 원격 미설정이며 push는 수행하지 않았다."]
    (reports / "results.md").write_text("\n".join(summary)+"\n", encoding="utf-8")
    return result
