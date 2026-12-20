"""Bộ góc angles_v3_17 (nâng tay, ngả thân có dấu, xoay vai), chặn bất động, chọn checkpoint theo F1."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rehab_mtl.checkpoint import feature_metadata, load_checkpoint
from rehab_mtl.features.angles import (
    ANGLE_INDEX,
    ELBOW_LEFT,
    ELBOW_RIGHT,
    HIP_LEFT,
    HIP_RIGHT,
    NUM_ANGLES,
    SHOULDER_LEFT,
    SHOULDER_RIGHT,
    SPINE_BASE,
    SPINE_SHOULDER,
    WRIST_LEFT,
    WRIST_RIGHT,
    extract_angles_from_kinect_frame,
    transform_kinect_sequence_to_angles,
)
from rehab_mtl.inference.assessment import apply_motionless_guard
from rehab_mtl.inference.attempt_detector import MIN_MOTION_AMPLITUDE, motion_amplitude
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone
from rehab_mtl.training.engine import error_macro_f1, fit


def make_pose(
    *,
    left_arm_deg: float = 0.0,
    right_arm_deg: float = 0.0,
    lean_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Upright person facing the camera (-Z); arms raised in the frontal plane.

    ``lean_deg`` tilts the trunk forward (towards -Z), ``yaw_deg`` turns the shoulders.
    """
    frame = np.zeros((25, 3), dtype=np.float32)
    lean = math.radians(lean_deg)
    spine_top = np.array([0.0, 0.5 * math.cos(lean), -0.5 * math.sin(lean)], dtype=np.float32)
    frame[SPINE_BASE] = [0.0, 0.0, 0.0]
    frame[HIP_LEFT] = [-0.15, 0.0, 0.0]
    frame[HIP_RIGHT] = [0.15, 0.0, 0.0]
    frame[SPINE_SHOULDER] = spine_top
    yaw = math.radians(yaw_deg)
    half = 0.2 * np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
    frame[SHOULDER_LEFT] = spine_top - half
    frame[SHOULDER_RIGHT] = spine_top + half
    for shoulder, elbow, wrist, angle, side in (
        (SHOULDER_LEFT, ELBOW_LEFT, WRIST_LEFT, left_arm_deg, -1.0),
        (SHOULDER_RIGHT, ELBOW_RIGHT, WRIST_RIGHT, right_arm_deg, 1.0),
    ):
        rad = math.radians(angle)
        direction = np.array([side * math.sin(rad), -math.cos(rad), 0.0], dtype=np.float32)
        frame[elbow] = frame[shoulder] + 0.3 * direction
        frame[wrist] = frame[elbow] + 0.25 * direction
    # Chân thẳng đứng, bàn chân hướng về camera
    for hip, knee, ankle, foot in ((HIP_LEFT, 13, 14, 15), (HIP_RIGHT, 17, 18, 19)):
        frame[knee] = frame[hip] + [0.0, -0.45, 0.0]
        frame[ankle] = frame[hip] + [0.0, -0.9, 0.0]
        frame[foot] = frame[ankle] + [0.0, -0.05, -0.12]
    frame[1] = 0.5 * (frame[SPINE_BASE] + spine_top)  # SpineMid
    frame[2] = spine_top + [0.0, 0.08, 0.0]  # Neck
    frame[3] = spine_top + [0.0, 0.2, 0.0]  # Head
    return frame


class TestAnglesV3(unittest.TestCase):
    def test_num_angles_and_names(self):
        self.assertEqual(NUM_ANGLES, 17)
        for name in ("left_arm_elevation", "right_arm_elevation", "shoulder_rotation", "trunk_sagittal_lean"):
            self.assertIn(name, ANGLE_INDEX)

    def test_arm_elevation_follows_arm_raise(self):
        for degrees in (0.0, 45.0, 90.0, 160.0):
            angles = extract_angles_from_kinect_frame(make_pose(left_arm_deg=degrees, right_arm_deg=30.0))
            self.assertAlmostEqual(math.degrees(angles[ANGLE_INDEX["left_arm_elevation"]]), degrees, places=3)
            self.assertAlmostEqual(math.degrees(angles[ANGLE_INDEX["right_arm_elevation"]]), 30.0, places=3)

    def test_arm_elevation_is_relative_to_trunk(self):
        # Ngả thân 20° về trước mà tay buông dọc thân: tay vẫn 0° so với thân.
        frame = make_pose(lean_deg=20.0)
        trunk_down = frame[SPINE_BASE] - frame[SPINE_SHOULDER]
        trunk_down /= np.linalg.norm(trunk_down)
        frame[ELBOW_LEFT] = frame[SHOULDER_LEFT] + 0.3 * trunk_down
        angles = extract_angles_from_kinect_frame(frame)
        self.assertAlmostEqual(float(angles[ANGLE_INDEX["left_arm_elevation"]]), 0.0, places=3)

    def test_sagittal_lean_sign(self):
        index = ANGLE_INDEX["trunk_sagittal_lean"]
        forward = extract_angles_from_kinect_frame(make_pose(lean_deg=15.0))[index]
        backward = extract_angles_from_kinect_frame(make_pose(lean_deg=-15.0))[index]
        self.assertAlmostEqual(math.degrees(forward), 105.0, places=2)
        self.assertAlmostEqual(math.degrees(backward), 75.0, places=2)

    def test_sequence_lean_and_rotation_are_relative_to_start(self):
        # Người đứng hơi chúi 10° (do camera) rồi ngả sau thêm 20° và xoay vai 40°.
        frames = [make_pose(lean_deg=10.0) for _ in range(10)]
        frames += [make_pose(lean_deg=10.0 - 20.0 * t / 19, yaw_deg=40.0 * t / 19) for t in range(20)]
        angles = transform_kinect_sequence_to_angles(np.stack(frames), target_length=30)
        lean = np.degrees(angles[:, ANGLE_INDEX["trunk_sagittal_lean"]])
        rotation = np.degrees(angles[:, ANGLE_INDEX["shoulder_rotation"]])
        self.assertAlmostEqual(float(lean[0]), 90.0, places=2)
        self.assertAlmostEqual(float(lean[-1]), 70.0, places=1)
        self.assertAlmostEqual(float(rotation[0]), 0.0, places=2)
        self.assertAlmostEqual(float(rotation[-1]), 40.0, places=1)

    def test_rotation_has_no_wraparound(self):
        # Trục vai quay qua ±180° không được nhảy giá trị.
        frames = [make_pose(yaw_deg=170.0 + 20.0 * t / 9) for t in range(10)]
        angles = transform_kinect_sequence_to_angles(np.stack(frames), target_length=10)
        rotation = np.degrees(angles[:, ANGLE_INDEX["shoulder_rotation"]])
        self.assertLess(float(rotation.max()), 25.0)


class TestMotionlessGuard(unittest.TestCase):
    def test_still_pose_has_small_amplitude(self):
        rng = np.random.default_rng(0)
        still = np.stack([make_pose() + rng.normal(0, 0.005, (25, 3)) for _ in range(90)])
        self.assertLess(motion_amplitude(still), MIN_MOTION_AMPLITUDE)

    def test_arm_raise_has_large_amplitude(self):
        frames = np.stack([make_pose(left_arm_deg=a, right_arm_deg=a) for a in np.linspace(0, 120, 60)])
        self.assertGreater(motion_amplitude(frames), MIN_MOTION_AMPLITUDE)

    def test_missing_frames_are_ignored(self):
        frames = np.stack([make_pose(left_arm_deg=a) for a in np.linspace(0, 120, 30)])
        frames[5:10] = np.nan
        self.assertGreater(motion_amplitude(frames), MIN_MOTION_AMPLITUDE)
        self.assertEqual(motion_amplitude(np.full((5, 25, 3), np.nan)), 0.0)

    def test_guard_overrides_passed_result(self):
        result = {"verdict": "ĐÚNG", "passed": True, "score": 98.0, "grade": "Tốt", "warnings": [], "error": None}
        guarded = apply_motionless_guard(result, 0.05, MIN_MOTION_AMPLITUDE)
        self.assertEqual(guarded["verdict"], "SAI")
        self.assertFalse(guarded["passed"])
        self.assertLess(guarded["score"], 10.0)
        self.assertEqual(guarded["error"]["reason"], "Motionless")
        self.assertIs(apply_motionless_guard(result, 1.2, MIN_MOTION_AMPLITUDE), result)


def _batch(n: int = 8) -> dict:
    generator = torch.Generator().manual_seed(3)
    exercise = torch.arange(n) % 4
    error_class = torch.arange(n) % 4
    return {
        "xyz": torch.rand(n, 90, NUM_ANGLES, generator=generator),
        "lengths": torch.full((n,), 90, dtype=torch.long),
        "target_ids": {
            "exercise": exercise,
            "exercise_error_class": error_class,
            "global_evaluation": (error_class > 0).long(),
            "error_type": error_class,
            "severity": torch.zeros(n, dtype=torch.long),
            "body_part": torch.zeros(n, dtype=torch.long),
        },
        "target_masks": {
            "exercise": torch.ones(n, dtype=torch.bool),
            "exercise_error_class": torch.ones(n, dtype=torch.bool),
            "global_evaluation": torch.ones(n, dtype=torch.bool),
            "error_type": torch.ones(n, dtype=torch.bool),
            "severity": error_class > 0,
            "body_part": error_class > 0,
            "quality": torch.zeros(n, dtype=torch.bool),
        },
        "regression_targets": {"quality": torch.zeros(n)},
    }


class TestErrorF1Selection(unittest.TestCase):
    def test_error_macro_f1_ignores_unlabeled_tasks(self):
        evaluation = {
            "task_macro_f1": {"exercise_error_class": 0.6, "global_evaluation": 0.8, "error_type": 0.1, "exercise": 1.0},
            "task_sample_counts": {"exercise_error_class": 5, "global_evaluation": 5, "error_type": 0},
        }
        self.assertAlmostEqual(error_macro_f1(evaluation), 0.7)
        self.assertEqual(error_macro_f1({}), 0.0)

    def test_fit_with_error_f1_saves_checkpoint_with_metadata(self):
        torch.manual_seed(0)
        model = KeraalSharedBackbone(input_dim=NUM_ANGLES, exercise_conditioned=True, use_error_branch=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = _batch()
        metadata = {**feature_metadata(NUM_ANGLES), "exercise_labels": ["CTK", "ELK", "RTK", "SFE"]}
        with tempfile.TemporaryDirectory() as tmpdir:
            history = fit(
                model,
                [batch],
                [batch],
                optimizer,
                epochs=3,
                device="cpu",
                checkpoint_dir=tmpdir,
                selection_metric="error_f1",
                checkpoint_metadata=metadata,
                verbose=False,
            )
            state, saved = load_checkpoint(Path(tmpdir) / "best_model.pt")
        self.assertTrue(all("error_macro_f1" in h["validation"] for h in history))
        self.assertEqual(saved["feature_set"], metadata["feature_set"])
        self.assertIn(saved["best_epoch"], {h["epoch"] for h in history if h["is_best"]})
        self.assertEqual(set(state), set(model.state_dict()))

    def test_fit_rejects_unknown_selection_metric(self):
        model = KeraalSharedBackbone(input_dim=NUM_ANGLES)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with self.assertRaises(ValueError):
            fit(model, [], [], optimizer, epochs=1, device="cpu", selection_metric="accuracy")


if __name__ == "__main__":
    unittest.main()
