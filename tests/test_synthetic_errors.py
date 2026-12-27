"""Bộ sinh lỗi tổng hợp và nhánh Conv1d của model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rehab_mtl.checkpoint import feature_metadata, save_checkpoint
from rehab_mtl.datasets.synthetic_errors import (
    LEFT,
    MIRROR_ORDER,
    RIGHT,
    SFE_ARM_NOISE,
    SYNTHETIC_CLASSES,
    arm_elevation,
    elbow_angle,
    elbow_unevenness,
    fast_angles,
    hip_rotation,
    join_clips,
    lateral_tilt,
    make_motionless,
    make_variant,
    raised_elbow,
    sagittal_lean,
    set_arm_elevation,
    shoulder_rotation,
    simulate_webcam,
    split_elk_sides,
)
from rehab_mtl.features.angles import ANGLE_NAMES, NUM_ANGLES, transform_kinect_sequence_to_angles
from rehab_mtl.inference.predictor import load_model, predict
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone


def _standing() -> np.ndarray:
    pose = np.zeros((25, 3))
    pose[1], pose[20], pose[2], pose[3] = (0, 0.28, 0), (0, 0.5, 0), (0, 0.58, 0), (0, 0.72, 0)
    for side, joints in ((-1, (4, 5, 6, 7, 21, 22, 12, 13, 14, 15)), (1, (8, 9, 10, 11, 23, 24, 16, 17, 18, 19))):
        points = (
            (0.18, 0.46, 0), (0.21, 0.18, 0.01), (0.22, -0.07, -0.02), (0.22, -0.14, -0.02), (0.22, -0.2, -0.02),
            (0.2, -0.12, -0.05), (0.09, 0, 0), (0.1, -0.42, -0.01), (0.1, -0.84, 0), (0.1, -0.88, -0.12),
        )
        for joint, (x, y, z) in zip(joints, points):
            pose[joint] = (side * x, y, z)
    return pose


def _correct_clip(exercise: str) -> np.ndarray:
    """Một lần tập đúng đơn giản: nâng tay (và nghiêng/xoay) rồi trở về."""
    clip = np.repeat(_standing()[None], 90, axis=0)
    phase = np.clip(1.6 * np.sin(np.linspace(0, np.pi, 90)), 0, 1)
    peaks = {"ELK": (160, 8), "RTK": (92, 92), "SFE": (165, 165)}[exercise]
    for arm, peak in zip((LEFT, RIGHT), peaks):
        start = arm_elevation(clip, arm)
        clip = set_arm_elevation(clip, arm, start * (1 - phase) + np.radians(peak) * phase)
    if exercise == "RTK":
        theta = np.radians(35) * phase
        upper = [1, 2, 3, *range(4, 12), *range(20, 25)]
        x, z = clip[:, upper, 0].copy(), clip[:, upper, 2].copy()
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        clip[:, upper, 0], clip[:, upper, 2] = x * c + z * s, -x * s + z * c
    return clip


def _measure(x: np.ndarray) -> dict[str, float]:
    """Các số đo (độ) mà mỗi loại lỗi phải làm lệch."""
    left, right = arm_elevation(x, LEFT), arm_elevation(x, RIGHT)
    both = (left + right) / 2
    top = both >= np.percentile(both, 80)
    raised, other = (left, right) if np.percentile(left, 95) >= np.percentile(right, 95) else (right, left)
    tilt, lean = lateral_tilt(x), sagittal_lean(x)
    values = {
        "raised_elbow": np.radians(raised_elbow(x)),
        "arm_peak": np.percentile(both, 95),
        "other_arm_at_top": np.median(other[raised >= np.percentile(raised, 80)]),
        "lateral_tilt_range": np.percentile(tilt, 95) - np.percentile(tilt, 5),
        "shoulder_rotation_peak": np.percentile(np.abs(shoulder_rotation(x)), 95),
        "deepest_lean": np.percentile((lean - np.median(lean[:5]))[both >= np.percentile(both, 60)], 10),
        "elbow_diff_at_top": np.median(np.abs(elbow_angle(x, LEFT) - elbow_angle(x, RIGHT))[top]),
    }
    return {name: float(np.degrees(value)) for name, value in values.items()}


class SyntheticErrorTests(unittest.TestCase):
    def _metric(self, exercise: str, label: str, name: str) -> np.ndarray:
        rng = np.random.default_rng(0)
        base = _correct_clip(exercise)
        return np.array([_measure(make_variant(base, exercise, label, rng).xyz)[name] for _ in range(12)])

    def test_fast_angles_match_project_features(self) -> None:
        rng = np.random.default_rng(1)
        for exercise in SYNTHETIC_CLASSES:
            clip = simulate_webcam(_correct_clip(exercise), rng)
            expected = transform_kinect_sequence_to_angles(clip.astype(np.float32), target_length=90)
            np.testing.assert_allclose(fast_angles(clip), expected, atol=2e-3)

    def test_each_error_moves_its_own_measurement(self) -> None:
        # (bài, số đo, lỗi, chiều lệch so với bản đúng)
        cases = (
            ("ELK", "other_arm_at_top", "Error1", 1), ("ELK", "lateral_tilt_range", "Error2", -1),
            ("ELK", "raised_elbow", "Error3", 1),
            ("RTK", "arm_peak", "Error1", -1), ("RTK", "shoulder_rotation_peak", "Error2", -1),
            ("RTK", "lateral_tilt_range", "Error3", 1), ("RTK", "arm_peak", "Other", 1),
            ("SFE", "arm_peak", "Error1", -1), ("SFE", "deepest_lean", "Error2", -1),
            ("SFE", "elbow_diff_at_top", "Error3", 1),
        )
        for exercise, metric, label, sign in cases:
            with self.subTest(exercise=exercise, label=label):
                correct = self._metric(exercise, "Correct", metric) * sign
                wrong = self._metric(exercise, label, metric) * sign
                self.assertGreater(wrong.min(), correct.max())

    def test_missing_trunk_rotation_also_stops_the_hips(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(6):
            clip = make_variant(_correct_clip("RTK"), "RTK", "Error2", rng).xyz
            self.assertLess(np.degrees(np.percentile(np.abs(hip_rotation(clip)), 95)), 9.0)

    def test_editing_keeps_bone_lengths_and_input(self) -> None:
        base = _correct_clip("RTK")
        original = base.copy()
        clip = make_variant(base, "RTK", "Error1", np.random.default_rng(2)).xyz
        np.testing.assert_array_equal(base, original)
        for a, b in ((4, 5), (5, 6), (8, 9), (9, 10), (0, 20)):
            np.testing.assert_allclose(
                np.linalg.norm(clip[:, a] - clip[:, b], axis=1),
                np.linalg.norm(base[:, a] - base[:, b], axis=1), atol=1e-6,
            )

    def test_correct_elk_arm_goes_up_straight_and_bends_later(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(8):
            clip = make_variant(_correct_clip("ELK"), "ELK", "Correct", rng).xyz
            elevation, elbow = np.degrees(arm_elevation(clip, LEFT)), np.degrees(elbow_angle(clip, LEFT))
            rising = (elevation > 80) & (elevation < 110) & (np.arange(90) < 45)
            self.assertGreater(np.median(elbow[rising]), 145)
            self.assertLess(raised_elbow(clip), 145)

    def test_correct_sfe_elbows_stay_even_after_webcam_noise(self) -> None:
        rng = np.random.default_rng(5)
        gaps = {
            label: [
                elbow_unevenness(simulate_webcam(
                    make_variant(_correct_clip("SFE"), "SFE", label, rng).xyz, rng, arm_noise=SFE_ARM_NOISE
                ))
                for _ in range(20)
            ]
            for label in ("Correct", "Error3")
        }
        self.assertLess(np.percentile(gaps["Correct"], 90), np.percentile(gaps["Error3"], 10))

    def test_unknown_label_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_variant(_correct_clip("ELK"), "ELK", "Other", np.random.default_rng(0))

    def test_two_sided_elk_clip_splits_into_single_sides(self) -> None:
        first = _correct_clip("ELK")
        second = first.copy()
        for left, right in zip((4, 5, 6, 7, 21, 22, 12, 13, 14, 15), (8, 9, 10, 11, 23, 24, 16, 17, 18, 19)):
            second[:, [left, right]] = first[:, [right, left]] * [-1, 1, 1]
        sides = split_elk_sides(join_clips(first, second))
        self.assertEqual(len(sides), 2)
        raised = [[np.degrees(arm_elevation(side, arm).max()) > 90 for arm in (LEFT, RIGHT)] for side in sides]
        self.assertEqual(raised, [[True, False], [False, True]])
        self.assertEqual(split_elk_sides(first), [])

    def test_motionless_clip_does_not_move(self) -> None:
        clip = make_motionless(_correct_clip("SFE"), np.random.default_rng(0))
        self.assertEqual(float(np.ptp(clip, axis=0).max()), 0.0)

    def test_mirror_order_swaps_left_and_right(self) -> None:
        for index, name in enumerate(ANGLE_NAMES):
            expected = name.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_")
            self.assertEqual(ANGLE_NAMES[MIRROR_ORDER[index]], expected)


class ConvEncoderTests(unittest.TestCase):
    def _model(self) -> KeraalSharedBackbone:
        torch.manual_seed(0)
        model = KeraalSharedBackbone(
            input_dim=NUM_ANGLES, exercise_conditioned=True, use_error_branch=True, temporal_encoder="conv"
        )
        model.set_input_statistics(torch.full((NUM_ANGLES,), 1.5), torch.full((NUM_ANGLES,), 0.4))
        return model.eval()

    def test_checkpoint_round_trip_gives_same_prediction(self) -> None:
        model = self._model()
        features = fast_angles(_correct_clip("SFE"))
        with torch.no_grad():
            direct = model(torch.from_numpy(features)[None], torch.tensor([90]), torch.tensor([3]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best_model.pt"
            save_checkpoint(model, path, feature_metadata(NUM_ANGLES))
            loaded = load_model(path)
        self.assertEqual(loaded.temporal_encoder, "conv")
        probabilities, quality = predict(loaded, features, expected_exercise="SFE")
        np.testing.assert_allclose(
            probabilities["error_type"], torch.softmax(direct["error_type"][0], -1).numpy(), atol=1e-6
        )
        self.assertAlmostEqual(quality, float(direct["quality"][0]), places=6)

    def test_padded_batches_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._model()(torch.zeros(2, 90, NUM_ANGLES), torch.tensor([90, 60]))

    def test_gru_remains_the_default(self) -> None:
        self.assertEqual(KeraalSharedBackbone(input_dim=NUM_ANGLES).temporal_encoder, "gru")


if __name__ == "__main__":
    unittest.main()
