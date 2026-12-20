import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rehab_mtl.checkpoint import FeatureSetMismatchError, feature_metadata, save_checkpoint
from rehab_mtl.datasets.label_maps import LEGACY_8_EXERCISE_TO_ID, TASK_MAPPINGS
from rehab_mtl.features.angles import NUM_ANGLES
from rehab_mtl.inference.predictor import load_model, predict
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone
from rehab_mtl.training.engine import evaluate, fit

CHECKPOINT = Path(__file__).resolve().parents[2] / "artifacts" / "model_v6" / "best_model.pt"
MODEL_V12 = Path(__file__).resolve().parents[2] / "artifacts" / "Model v12" / "best_model.pt"
MODEL_V14 = Path(__file__).resolve().parents[2] / "artifacts" / "Model v14" / "best_model.pt"


@unittest.skipUnless(CHECKPOINT.is_file(), "cần artifacts/model_v6/best_model.pt")
class TestPredictor(unittest.TestCase):
    def test_model_v6_tra_6_head_phan_loai_va_quality(self):
        model = load_model(CHECKPOINT)
        rng = np.random.default_rng(0)
        keraal = rng.normal(size=(40, 25, 3)).astype(np.float32)
        kimore = rng.normal(size=(120, 25, 3)).astype(np.float32)

        probabilities, quality = predict(model, keraal, kimore)

        self.assertEqual(
            set(probabilities),
            {"exercise", "exercise_error_class", "global_evaluation",
             "error_type", "severity", "body_part"},
        )
        for values in probabilities.values():
            self.assertAlmostEqual(float(values.sum()), 1.0, places=5)
        self.assertIsNotNone(quality)
        self.assertTrue(0.0 <= quality <= 1.0)


class TestExerciseConditionedPredictor(unittest.TestCase):
    @unittest.skipUnless(MODEL_V12.is_file(), "cần artifacts/Model v12/best_model.pt")
    def test_load_legacy_model_v12_backward_compatible(self):
        model = load_model(MODEL_V12, allow_feature_mismatch=True)
        self.assertFalse(model.exercise_conditioned)
        seq = np.random.default_rng(1).uniform(0.1, 2.0, size=(90, 12)).astype(np.float32)
        probs, quality = predict(model, seq, expected_exercise="ELK")
        self.assertEqual(len(probs["exercise"]), 8)
        self.assertIsNotNone(quality)

    def test_conditioned_checkpoint_keeps_exercise_head_independent(self):
        torch.manual_seed(7)
        raw_model = KeraalSharedBackbone(
            input_dim=NUM_ANGLES,
            exercise_conditioned=True,
            exercise_embedding_dim=16,
            conditioned_hidden_size=64,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "best_model.pt"
            save_checkpoint(raw_model, ckpt_path, feature_metadata(NUM_ANGLES))
            model = load_model(ckpt_path)

        self.assertTrue(model.exercise_conditioned)
        seq = np.random.default_rng(42).uniform(0.2, 2.2, size=(90, NUM_ANGLES)).astype(np.float32)

        probs_elk, q_elk = predict(model, seq, expected_exercise="ELK")
        probs_sfe, q_sfe = predict(model, seq, expected_exercise="SFE")
        probs_auto, _ = predict(model, seq, expected_exercise=None)

        self.assertEqual(len(probs_elk["exercise"]), 4)
        # Nhánh dự đoán tên bài tập độc lập 100% với expected_exercise
        np.testing.assert_allclose(probs_elk["exercise"], probs_sfe["exercise"], atol=1e-7)
        np.testing.assert_allclose(probs_elk["exercise"], probs_auto["exercise"], atol=1e-7)

        # Các nhánh bắt lỗi thay đổi khi đổi bài tập điều kiện (ELK vs SFE)
        self.assertFalse(
            np.allclose(probs_elk["global_evaluation"], probs_sfe["global_evaluation"], atol=1e-5)
        )
        self.assertFalse(
            np.allclose(probs_elk["error_type"], probs_sfe["error_type"], atol=1e-5)
        )
        self.assertIsNotNone(q_elk)
        self.assertIsNotNone(q_sfe)

    def test_checkpoint_without_feature_metadata_is_refused(self):
        raw_model = KeraalSharedBackbone(input_dim=NUM_ANGLES, exercise_conditioned=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "best_model.pt"
            torch.save(raw_model.state_dict(), ckpt_path)
            with self.assertRaises(FeatureSetMismatchError):
                load_model(ckpt_path)
            model = load_model(ckpt_path, allow_feature_mismatch=True)
        self.assertEqual(model.input_dim, NUM_ANGLES)

    def test_checkpoint_with_other_feature_names_is_refused(self):
        raw_model = KeraalSharedBackbone(input_dim=NUM_ANGLES, exercise_conditioned=True)
        metadata = feature_metadata(NUM_ANGLES)
        metadata["feature_names"] = list(reversed(metadata["feature_names"]))
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "best_model.pt"
            save_checkpoint(raw_model, ckpt_path, metadata)
            with self.assertRaises(FeatureSetMismatchError):
                load_model(ckpt_path)

    def test_conditioned_fit_and_evaluate_with_condition_dropout(self):
        torch.manual_seed(11)
        model = KeraalSharedBackbone(input_dim=NUM_ANGLES, exercise_conditioned=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # 2 mẫu có nhãn bài tập (ELK, SFL) + 2 mẫu kiểu KiMoRe (exercise_mask=False)
        batch = {
            "xyz": torch.rand(4, 90, NUM_ANGLES),
            "lengths": torch.tensor([90, 90, 90, 90], dtype=torch.long),
            "target_ids": {
                "exercise": torch.tensor([1, 3, 0, 0], dtype=torch.long),
                "exercise_error_class": torch.tensor([2, 0, 0, 0], dtype=torch.long),
                "global_evaluation": torch.tensor([1, 0, 0, 0], dtype=torch.long),
                "error_type": torch.tensor([2, 0, 0, 0], dtype=torch.long),
                "severity": torch.tensor([1, 0, 0, 0], dtype=torch.long),
                "body_part": torch.tensor([0, 3, 0, 0], dtype=torch.long),
            },
            "target_masks": {
                "exercise": torch.tensor([True, True, False, False]),
                "exercise_error_class": torch.tensor([True, True, False, False]),
                "global_evaluation": torch.tensor([True, True, False, False]),
                "error_type": torch.tensor([True, True, False, False]),
                "severity": torch.tensor([True, False, False, False]),
                "body_part": torch.tensor([True, False, False, False]),
                "quality": torch.tensor([False, True, True, True]),
            },
            "regression_targets": {
                "quality": torch.tensor([0.0, 0.9, 0.7, 0.85], dtype=torch.float32),
            },
        }

        history = fit(
            model,
            [batch],
            [batch],
            optimizer,
            epochs=2,
            device="cpu",
            condition_dropout=0.5,
            verbose=False,
        )
        self.assertEqual(len(history), 2)
        metrics = evaluate(model, [batch], device="cpu")
        self.assertIn("exercise", metrics["task_accuracies"])
        self.assertIn("error_type", metrics["task_accuracies"])
        self.assertIn("quality", metrics["task_mae"])

    @unittest.skipUnless(MODEL_V14.is_file(), "cần artifacts/Model v14/best_model.pt")
    def test_load_model_v14_backward_compatible(self):
        model = load_model(MODEL_V14, allow_feature_mismatch=True)
        self.assertTrue(model.exercise_conditioned)
        self.assertFalse(model.use_error_branch)
        seq = np.random.default_rng(5).uniform(0.1, 2.0, size=(90, 12)).astype(np.float32)
        probs, quality = predict(model, seq, expected_exercise="ELK")
        self.assertEqual(len(probs["exercise"]), 8)
        self.assertIsNotNone(quality)

    @unittest.skipUnless(MODEL_V12.is_file(), "cần artifacts/Model v12/best_model.pt")
    def test_frozen_backbone_preserves_model_v12_exercise_predictions_exactly(self):
        v12 = load_model(MODEL_V12, allow_feature_mismatch=True)
        torch.manual_seed(99)
        legacy_mappings = {**TASK_MAPPINGS, "exercise": LEGACY_8_EXERCISE_TO_ID}
        v15 = KeraalSharedBackbone(
            input_dim=12,
            task_mappings=legacy_mappings,
            exercise_conditioned=True,
            use_error_branch=True,
            error_hidden_size=48,
        )
        v12_state = torch.load(MODEL_V12, map_location="cpu", weights_only=True)
        cur_state = v15.state_dict()
        for k, val in v12_state.items():
            if k in cur_state and cur_state[k].shape == val.shape:
                cur_state[k] = val
        v15.load_state_dict(cur_state)
        v15.set_freeze_exercise_backbone(True)

        optimizer = torch.optim.AdamW(
            [p for p in v15.parameters() if p.requires_grad],
            lr=1e-3,
            weight_decay=5e-4,
        )
        batch = {
            "xyz": torch.rand(4, 90, 12),
            "lengths": torch.tensor([90, 90, 90, 90], dtype=torch.long),
            "target_ids": {
                "exercise": torch.tensor([1, 6, 3, 0], dtype=torch.long),
                "exercise_error_class": torch.tensor([2, 1, 0, 0], dtype=torch.long),
                "global_evaluation": torch.tensor([1, 1, 0, 0], dtype=torch.long),
                "error_type": torch.tensor([2, 1, 0, 0], dtype=torch.long),
                "severity": torch.tensor([1, 0, 0, 0], dtype=torch.long),
                "body_part": torch.tensor([0, 2, 3, 0], dtype=torch.long),
            },
            "target_masks": {
                "exercise": torch.tensor([True, True, True, False]),
                "exercise_error_class": torch.tensor([True, True, True, False]),
                "global_evaluation": torch.tensor([True, True, True, False]),
                "error_type": torch.tensor([True, True, True, False]),
                "severity": torch.tensor([True, True, False, False]),
                "body_part": torch.tensor([True, True, False, False]),
                "quality": torch.tensor([False, True, True, True]),
            },
            "regression_targets": {
                "quality": torch.tensor([0.0, 0.4, 0.92, 0.8], dtype=torch.float32),
            },
        }
        pecw = {"global_evaluation": torch.ones((8, 4), dtype=torch.float32)}

        with tempfile.TemporaryDirectory() as tmpdir:
            fit(
                v15,
                [batch],
                [batch],
                optimizer,
                epochs=3,
                device="cpu",
                task_weights={"global_evaluation": 1.2, "error_type": 1.2, "quality": 1.0},
                per_exercise_class_weights=pecw,
                checkpoint_dir=tmpdir,
                verbose=False,
            )
            reloaded = load_model(Path(tmpdir) / "best_model.pt")

        self.assertTrue(reloaded.exercise_conditioned)
        self.assertTrue(reloaded.use_error_branch)
        seq = np.random.default_rng(123).uniform(0.2, 2.5, size=(90, 12)).astype(np.float32)
        probs_v12, _ = predict(v12, seq)
        probs_v15_elk, _ = predict(reloaded, seq, expected_exercise="ELK")
        probs_v15_sar, _ = predict(reloaded, seq, expected_exercise="SAR")

        # Đảm bảo 100% xác suất nhận diện bài tập sau khi train giống hệt Model v12!
        np.testing.assert_allclose(probs_v12["exercise"], probs_v15_elk["exercise"], atol=1e-6)
        np.testing.assert_allclose(probs_v12["exercise"], probs_v15_sar["exercise"], atol=1e-6)
        self.assertFalse(
            np.allclose(probs_v15_elk["global_evaluation"], probs_v15_sar["global_evaluation"], atol=1e-5)
        )


if __name__ == "__main__":
    unittest.main()
