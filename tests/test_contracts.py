import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import improvement, metrics, write_json, digest
from src.series.baselines import predict, guard
from src.series.data import arrays, clean, features, prepare, load
from src.series.train import Forecast
from src.vision.data import make_split, CIFAR_LABELS, transform
from src.vision.train import build, training_mode
from src.review import COLUMNS, validated


def fixture(n=1200):
    return pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=n),
                         "Close": np.linspace(80, 180, n) + np.sin(np.arange(n))})


class CausalTests(unittest.TestCase):
    def test_naive(self):
        p = predict([1, 2, 4, 8, 16, 32])["Naive"]
        np.testing.assert_array_equal(p[1:], [1, 2, 4, 8, 16])

    def test_sma(self):
        p = predict(np.arange(1, 40))["SMA5"]
        self.assertEqual(p[5], 3)

    def test_ema_first_observation(self):
        p = predict([10, 20, 30])["EMA0.5"]
        np.testing.assert_allclose(p[1:], [10, 15])

    def test_ema_causal(self):
        close = np.arange(1, 50, dtype=float)
        before = predict(close)
        close[25:] = 999
        after = predict(close)
        for key in before:
            np.testing.assert_allclose(before[key][:26], after[key][:26], equal_nan=True)

    def test_feature_current_target_invariant(self):
        f = fixture()
        old = features(f)
        f.loc[700:, "Close"] *= 100
        np.testing.assert_allclose(features(f).iloc[:701], old.iloc[:701], equal_nan=True)

    def test_missing_shift_mutant_is_detected(self):
        f = fixture()
        broken = f.Close.rolling(5).mean()
        f.loc[700, "Close"] *= 100
        self.assertNotEqual(f.Close.rolling(5).mean()[700], broken[700])

    def test_split_counts(self):
        a = arrays(fixture(1000))
        self.assertEqual([(a["split"] == s).sum() for s in ("Train", "Validation", "Test")], [670, 100, 200])

    def test_boundary_has_previous_history(self):
        a = arrays(fixture(1000))
        self.assertEqual(a["target"][a["split"] == "Validation"][0], 700)
        self.assertTrue(np.all(a["last_dates"] < a["dates"]))

    def test_scaler_future_invariance(self):
        f = fixture(1000)
        original = arrays(f)
        f.loc[700:, "Close"] *= 100
        changed = arrays(f)
        self.assertEqual(original["mean"], changed["mean"])
        self.assertEqual(original["std"], changed["std"])

    def test_sequence_oldest_first(self):
        f = fixture(1000)
        a = arrays(f)
        np.testing.assert_allclose(a["x"][0, :, 0] * a["std"] + a["mean"], f.Close[:30], rtol=1e-6)

    def test_clean_no_fill_and_duplicates(self):
        f = fixture()
        f = pd.concat([f, f.iloc[[0]]], ignore_index=True)
        f.loc[10, "Close"] = np.nan
        cleaned, meta = clean(f)
        self.assertEqual(meta["invalid_rows_removed"], 1)
        self.assertEqual(meta["duplicate_dates_removed"], 1)
        self.assertEqual(len(cleaned), 1199)

    def test_insufficient_history_rejected(self):
        with self.assertRaises(ValueError):
            clean(fixture(100))

    def test_constant_scaler_rejected(self):
        f = fixture(); f.Close = 1
        with self.assertRaises(ValueError):
            arrays(f)

    def test_baseline_missing_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); fixture().to_csv(p / "input.csv", index=False)
            prepare(p / "data", p / "input.csv", "synthetic unit fixture")
            with self.assertRaises(FileNotFoundError):
                guard(p / "data", p / "work")

    def test_manifest_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); fixture().to_csv(p / "input.csv", index=False)
            prepare(p / "data", p / "input.csv", "synthetic unit fixture")
            load(p / "data")
            with (p / "data/prices.csv").open("a") as file:
                file.write("2025-01-01,100\n")
            with self.assertRaises(ValueError):
                load(p / "data")

    def test_stale_baseline_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); fixture().to_csv(p / "input.csv", index=False)
            manifest = prepare(p / "data", p / "input.csv", "synthetic unit fixture")
            write_json(p / "work/baseline.json", dict(split_hash="changed", data_hash=manifest["sha256"]))
            with self.assertRaisesRegex(ValueError, "stale"):
                guard(p / "data", p / "work")

    def test_changed_series_configuration_rejected(self):
        from src.series.baselines import run as baselines
        from src.series.train import run as training
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); fixture().to_csv(p / "input.csv", index=False)
            manifest = prepare(p / "data", p / "input.csv", "synthetic unit fixture")
            baselines(p / "data", p / "work", p / "reports")
            write_json(p / "work/series_level.json", dict(split_hash=manifest["split_hash"], max_epochs=1, quick=True))
            with self.assertRaisesRegex(ValueError, "configuration"):
                training(p / "data", p / "work", p / "reports", epochs=80)

    def test_changed_locked_checkpoint_rejected(self):
        from src.evaluate import run as evaluate
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); fixture().to_csv(p / "input.csv", index=False)
            prepare(p / "data", p / "input.csv", "synthetic unit fixture")
            (p / "work").mkdir()
            checkpoint = p / "work/fixture.pt"
            checkpoint.write_bytes(b"original fixture; never loaded as a model")
            write_json(p / "work/evaluation.json", {"lock": {"candidates": {"fixture.pt": digest(checkpoint)}}})
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "candidate changed"):
                evaluate(p / "data", p / "work", p / "reports")


class ModelTests(unittest.TestCase):
    def test_split_disjoint_and_balanced(self):
        labels = np.repeat(CIFAR_LABELS, 400)
        split = make_split(labels)
        self.assertFalse(split.image_id.duplicated().any())
        self.assertEqual(set(split.groupby(["split", "label"]).size()), {40, 300})

    def test_split_reproducible(self):
        labels = np.repeat(CIFAR_LABELS, 400)
        self.assertTrue(make_split(labels).equals(make_split(labels)))

    def test_insufficient_images_rejected(self):
        with self.assertRaises(ValueError):
            make_split(np.repeat(CIFAR_LABELS, 20))

    def test_frozen_bn_and_head_only(self):
        torch.set_num_threads(2)
        model = build("probe", pretrained=False)
        before = model.bn1.running_mean.clone()
        training_mode(model, "probe")
        model(torch.randn(2, 3, 96, 96)).sum().backward()
        self.assertTrue(torch.equal(before, model.bn1.running_mean))
        self.assertTrue(all(n.startswith("fc.") for n,p in model.named_parameters() if p.grad is not None))

    def test_gru_output_shape(self):
        self.assertEqual(Forecast()(torch.zeros(4, 30, 1)).shape, (4,))

    def test_image_eval_transform_deterministic(self):
        from PIL import Image
        image = Image.fromarray(np.full((32,32,3), 128, dtype=np.uint8))
        t = transform()
        self.assertTrue(torch.equal(t(image), t(image)))
        self.assertEqual(t(image).shape, (3,96,96))


class ReportTests(unittest.TestCase):
    def test_metrics_values(self):
        m = metrics([1, 3], [2, 1])
        self.assertEqual(m["MAE"], 1.5)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(2.5))

    def test_mape_zero_excluded(self):
        m = metrics([0, 2], [9, 1])
        self.assertEqual(m["MAPE_excluded_zero"], 1)
        self.assertEqual(m["MAPE"], 50)

    def test_improvement_zero_and_negative(self):
        self.assertIsNone(improvement(0, 2))
        self.assertEqual(improvement(10, 12), -20)

    def test_invalid_metrics(self):
        with self.assertRaises(ValueError):
            metrics([1], [1, 2])
        with self.assertRaises(ValueError):
            metrics([1], [np.nan])

    def test_unreviewed_not_counted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "reviews.csv"
            pd.DataFrame([dict.fromkeys(COLUMNS, "") for _ in range(30)]).to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "0/30"):
                validated(p, d)

    def test_fake_review_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "reviews.csv"
            rows = [dict(image_id=f"train:{i}", file="", true_label=0, predicted_label=1,
                         confidence=.9, run_id="fake", tag="quality", observation="test fixture", reviewed=True) for i in range(30)]
            pd.DataFrame(rows).to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError, "unknown error run"):
                validated(p,d)


if __name__ == "__main__":
    unittest.main()
