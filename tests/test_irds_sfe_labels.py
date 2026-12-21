"""Luật gán nhãn giả SFE (IntelliRehabDS) và chia tập theo người."""

from __future__ import annotations

import importlib.util
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from rehab_mtl.features.angles import ANGLE_INDEX, NUM_ANGLES

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "IntelliRehabDS" / "build_intelli_rehab_manifest.py"
_spec = importlib.util.spec_from_file_location("build_intelli_rehab_manifest", SCRIPT)
B = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(B)


def make_sample(
    corr: str,
    *,
    subject: str = "201",
    group: str = "Healthy",
    arm_peak: tuple[float, float] = (160.0, 160.0),
    elbow_peak: float = 165.0,
    trunk_rom: float = 6.0,
    lean_min: float = 86.0,
    rng: np.random.Generator | None = None,
) -> dict:
    peak = np.full(NUM_ANGLES, 170.0)
    low = np.full(NUM_ANGLES, 90.0)
    peak[ANGLE_INDEX["left_arm_elevation"]], peak[ANGLE_INDEX["right_arm_elevation"]] = arm_peak
    low[ANGLE_INDEX["left_arm_elevation"]] = low[ANGLE_INDEX["right_arm_elevation"]] = 20.0
    peak[ANGLE_INDEX["left_elbow"]] = peak[ANGLE_INDEX["right_elbow"]] = elbow_peak
    low[ANGLE_INDEX["trunk_tilt"]] = 2.0
    peak[ANGLE_INDEX["trunk_tilt"]] = 2.0 + trunk_rom
    low[ANGLE_INDEX["trunk_lateral_tilt"]] = 1.0
    peak[ANGLE_INDEX["trunk_lateral_tilt"]] = 5.0
    low[ANGLE_INDEX["trunk_sagittal_lean"]] = lean_min
    if rng is not None:
        peak = peak + rng.normal(0, 4, peak.shape)
        low = low + rng.normal(0, 1, low.shape)
    return {
        "sample_id": f"IRDS-{subject}-{corr}-{rng.integers(1e9) if rng is not None else 0}",
        "subject_id": f"irds:{group}:{subject}",
        "status": "ok",
        "exercise_code": "SFE",
        "correct_label": corr,
        "group": group,
        "peak_deg": peak,
        "min_deg": low,
        "rom_deg": peak - low,
    }


def healthy_pool(n: int = 40) -> list[dict]:
    rng = np.random.default_rng(0)
    return [make_sample("1", subject=f"3{i % 10:02d}", rng=rng) for i in range(n)]


def label_of(sample: dict) -> str:
    targets = sample["derived_targets"]
    if targets["exercise_error_class_mask"] != "true":
        return "unknown"
    return targets["exercise_error_class_target"]


class TestSfePseudoLabels(unittest.TestCase):
    def label(self, **kwargs) -> dict:
        sample = make_sample("2", **kwargs)
        B.apply_method2_biomechanical_targets(healthy_pool() + [sample])
        return sample

    def test_specific_errors_win_over_low_arms(self):
        bent = self.label(arm_peak=(95.0, 95.0), elbow_peak=105.0)
        self.assertEqual(label_of(bent), "Error3")
        uneven = self.label(arm_peak=(120.0, 75.0))
        self.assertEqual(label_of(uneven), "Error3")
        compensating = self.label(arm_peak=(110.0, 110.0), trunk_rom=20.0)
        self.assertEqual(label_of(compensating), "Error2")
        self.assertEqual(compensating["derived_targets"]["body_part_target"], "Spine")

    def test_low_arms_without_other_error_is_error1(self):
        low = self.label(arm_peak=(95.0, 95.0))
        self.assertEqual(label_of(low), "Error1")
        self.assertEqual(low["derived_targets"]["global_evaluation_target"], "Incorrect")

    def test_stopped_early_is_incomplete_error1_even_with_bent_elbows(self):
        stopped = self.label(arm_peak=(45.0, 40.0), elbow_peak=105.0)
        self.assertEqual(label_of(stopped), "Error1")
        self.assertEqual(stopped["derived_targets"]["global_evaluation_target"], "Incomplete")
        self.assertEqual(stopped["derived_targets"]["severity_target"], "LargeError")

    def test_undetectable_error_keeps_verdict_but_masks_type(self):
        looks_fine = self.label(arm_peak=(160.0, 160.0))
        targets = looks_fine["derived_targets"]
        self.assertEqual(label_of(looks_fine), "unknown")
        self.assertEqual(targets["global_evaluation_target"], "Incorrect")
        self.assertEqual(targets["global_evaluation_mask"], "true")
        for task in ("error_type", "severity", "body_part"):
            self.assertEqual(targets[f"{task}_mask"], "false")

    def test_correct_samples_are_correct(self):
        pool = healthy_pool()
        B.apply_method2_biomechanical_targets(pool)
        self.assertEqual({label_of(s) for s in pool}, {"Correct"})


class TestSubjectSplit(unittest.TestCase):
    def test_dominant_error_subject_goes_to_train(self):
        rng = np.random.default_rng(1)
        samples = healthy_pool(60)
        samples += [make_sample("2", subject="207", arm_peak=(95.0, 95.0), elbow_peak=105.0) for _ in range(12)]
        samples += [make_sample("2", subject="207", arm_peak=(110.0, 110.0), trunk_rom=20.0) for _ in range(4)]
        for subject, kwargs in (
            ("201", {"arm_peak": (110.0, 110.0), "trunk_rom": 20.0}),
            ("210", {"arm_peak": (95.0, 95.0), "elbow_peak": 105.0}),
            ("211", {"arm_peak": (95.0, 95.0)}),
            ("212", {"arm_peak": (95.0, 95.0)}),
        ):
            samples += [make_sample("2", subject=subject, rng=rng, **kwargs) for _ in range(2)]
        B.apply_method2_biomechanical_targets(samples)
        split = B.split_subjects_stratified(samples, seed=42)
        self.assertEqual(split["irds:Healthy:207"], "train")
        self.assertEqual(set(split.values()), {"train", "validation", "test"})
        per_subject = Counter(s["subject_id"] for s in samples)
        self.assertEqual(set(split), set(per_subject))


if __name__ == "__main__":
    unittest.main()
