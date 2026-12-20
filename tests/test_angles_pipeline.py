"""Kiểm thử tính đúng đắn của pipeline trích xuất 12 góc khớp và nội suy 90 frames."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from rehab_mtl.datasets.keraal_dataset import collate_keraal_mtl
from rehab_mtl.datasets.kimore_dataset import collate_kimore_mtl
from rehab_mtl.features.angles import (
    ANGLE_NAMES,
    HIP_LEFT,
    HIP_RIGHT,
    NUM_ANGLES,
    SHOULDER_LEFT,
    SHOULDER_RIGHT,
    SPINE_BASE,
    SPINE_SHOULDER,
    calculate_angle_3d,
    extract_angles_from_kinect_frame,
    resample_sequence_to_fixed_length,
    transform_kinect_sequence_to_angles,
)
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone


class TestAnglesPipeline(unittest.TestCase):
    def test_calculate_angle_3d_known_values(self):
        # Góc vuông 90 độ (pi / 2 rad)
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        angle = calculate_angle_3d(a, b, c)
        self.assertAlmostEqual(angle, math.pi / 2, places=5)

        # Góc thẳng 180 độ (pi rad)
        c_straight = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        angle_straight = calculate_angle_3d(a, b, c_straight)
        self.assertAlmostEqual(angle_straight, math.pi, places=5)

        # Trùng điểm (suy biến) không bị crash / nan
        angle_zero = calculate_angle_3d(b, b, c)
        self.assertEqual(angle_zero, 0.0)

    def test_extract_angles_from_kinect_frame(self):
        rng = np.random.default_rng(42)
        frame = rng.normal(size=(25, 3)).astype(np.float32)

        angles = extract_angles_from_kinect_frame(frame)
        self.assertEqual(angles.shape, (NUM_ANGLES,))
        self.assertTrue(np.all(angles >= 0.0))
        self.assertTrue(np.all(angles <= math.pi))

    def test_trunk_tilt_symmetry_and_torso_twist(self):
        self.assertEqual(NUM_ANGLES, 17)
        tilt_idx = ANGLE_NAMES.index("trunk_tilt")
        twist_idx = ANGLE_NAMES.index("torso_twist")
        lat_idx = ANGLE_NAMES.index("trunk_lateral_tilt")

        def make_pose(tilt_x: float = 0.0, twist_deg: float = 0.0) -> np.ndarray:
            frame = np.zeros((25, 3), dtype=np.float32)
            frame[SPINE_BASE] = [0.0, 0.0, 0.0]
            frame[HIP_LEFT] = [-0.15, 0.0, 0.0]
            frame[HIP_RIGHT] = [0.15, 0.0, 0.0]
            frame[SPINE_SHOULDER] = [tilt_x, 0.5, 0.0]
            rad = math.radians(twist_deg)
            dx, dz = 0.2 * math.cos(rad), 0.2 * math.sin(rad)
            frame[SHOULDER_LEFT] = [tilt_x - dx, 0.5, -dz]
            frame[SHOULDER_RIGHT] = [tilt_x + dx, 0.5, dz]
            return frame

        tilt_left = extract_angles_from_kinect_frame(make_pose(tilt_x=-0.25))
        tilt_right = extract_angles_from_kinect_frame(make_pose(tilt_x=0.25))
        self.assertAlmostEqual(float(tilt_left[tilt_idx]), float(tilt_right[tilt_idx]), places=5)
        self.assertAlmostEqual(float(tilt_left[lat_idx]), float(tilt_right[lat_idx]), places=5)
        self.assertGreater(float(tilt_left[tilt_idx]), 0.4)
        self.assertGreater(float(tilt_left[lat_idx]), 0.4)
        self.assertAlmostEqual(float(tilt_left[twist_idx]), 0.0, places=3)

        upright = extract_angles_from_kinect_frame(make_pose(tilt_x=0.0))
        self.assertAlmostEqual(float(upright[tilt_idx]), 0.0, places=3)

        twisted = extract_angles_from_kinect_frame(make_pose(twist_deg=45.0))
        self.assertAlmostEqual(float(twisted[twist_idx]), math.radians(45.0), places=3)

    def test_resample_sequence_to_fixed_length(self):
        rng = np.random.default_rng(42)
        # Chuỗi dài 50 frames
        seq_short = rng.normal(size=(50, NUM_ANGLES)).astype(np.float32)
        resampled_50 = resample_sequence_to_fixed_length(seq_short, target_length=90)
        self.assertEqual(resampled_50.shape, (90, NUM_ANGLES))

        # Chuỗi dài 150 frames
        seq_long = rng.normal(size=(150, NUM_ANGLES)).astype(np.float32)
        resampled_150 = resample_sequence_to_fixed_length(seq_long, target_length=90)
        self.assertEqual(resampled_150.shape, (90, NUM_ANGLES))

    def test_transform_kinect_sequence_to_angles(self):
        rng = np.random.default_rng(42)
        sequence_xyz = rng.normal(size=(110, 25, 3)).astype(np.float32)

        result = transform_kinect_sequence_to_angles(sequence_xyz, target_length=90)
        self.assertEqual(result.shape, (90, NUM_ANGLES))
        self.assertEqual(result.dtype, np.float32)
        self.assertFalse(bool(np.isnan(result).any()))

    def test_shared_backbone_with_angles(self):
        model = KeraalSharedBackbone(input_dim=NUM_ANGLES)
        batch_size = 4
        x = torch.randn(batch_size, 90, NUM_ANGLES)
        lengths = torch.tensor([90] * batch_size, dtype=torch.long)

        outputs = model(x, lengths)
        self.assertIn("exercise", outputs)
        self.assertIn("quality", outputs)
        self.assertEqual(outputs["exercise"].shape, (batch_size, 4))
        self.assertEqual(outputs["quality"].shape, (batch_size,))

    def test_collate_fn_with_angles(self):
        items = [
            {
                "sample_id": f"sample_{i}",
                "xyz": torch.randn(90, NUM_ANGLES),
                "length": 90,
                "target_ids": {"exercise": 0, "global_evaluation": 1},
                "target_masks": {"exercise": True, "global_evaluation": True},
                "quality_target": torch.tensor(0.75, dtype=torch.float32),
                "exercise_code": "CTK",
            }
            for i in range(3)
        ]
        batch = collate_keraal_mtl(items)
        self.assertEqual(batch["xyz"].shape, (3, 90, NUM_ANGLES))
        self.assertEqual(batch["lengths"].tolist(), [90, 90, 90])

        batch_kimore = collate_kimore_mtl(items)
        self.assertEqual(batch_kimore["xyz"].shape, (3, 90, NUM_ANGLES))
        self.assertEqual(batch_kimore["lengths"].tolist(), [90, 90, 90])

    def test_blazepose_json_loader_and_keraal_dataset_sources(self):
        import csv
        import json
        import tempfile
        from pathlib import Path
        from rehab_mtl.datasets.keraal import BLAZEPOSE_LANDMARK_NAMES, load_blazepose_xyz
        from rehab_mtl.datasets.keraal_dataset import KeraalMTLDataset

        def make_bp_frame(offset: float) -> dict[str, list[float]]:
            frame = {}
            for idx, name in enumerate(BLAZEPOSE_LANDMARK_NAMES):
                frame[name] = [0.5 + 0.01 * idx + offset, 0.5 + 0.01 * idx, -0.1]
            return frame

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "group1A" / "kinect").mkdir(parents=True)
            (root / "group1A" / "blazepose").mkdir(parents=True)

            kinect_line = " ".join("0.1" for _ in range(25 * 7))
            for fname in ("k1.txt", "k2.txt"):
                (root / "group1A" / "kinect" / fname).write_text(
                    f"{kinect_line}\n{kinect_line}\n", encoding="utf-8"
                )

            bp_payload = {
                "positions": {
                    "10.0": make_bp_frame(0.3),
                    "5.0": {},
                    "1.0": make_bp_frame(0.1),
                    "2.0": make_bp_frame(0.2),
                }
            }
            bp_path = root / "group1A" / "blazepose" / "bp1.json"
            bp_path.write_text(json.dumps(bp_payload), encoding="utf-8")

            bp_empty_path = root / "group1A" / "blazepose" / "bp_empty.json"
            bp_empty_path.write_text(
                json.dumps({"positions": {str(i): {} for i in range(20)}}),
                encoding="utf-8",
            )

            xyz = load_blazepose_xyz(bp_path)
            self.assertEqual(len(xyz), 3)
            self.assertEqual(len(xyz[0]), 25)
            self.assertEqual(len(xyz[0][0]), 3)
            self.assertNotEqual(xyz[0], xyz[2])

            manifest_path = root / "manifest.csv"
            targets_path = root / "targets.csv"
            splits_path = root / "splits.csv"

            manifest_fields = [
                "sample_id", "group", "subject_token", "exercise_code",
                "kinect_path", "kinect_frame_count", "blazepose_path",
                "annotator_a_global_evaluation", "annotator_a_error_type",
                "annotator_a_severity", "annotator_a_body_part",
                "annotator_a_temporal_error_status", "annotator_a_temporal_error_event_count",
                "annotator_b_global_evaluation", "annotator_b_error_type",
                "annotator_b_severity", "annotator_b_body_part",
                "annotator_b_temporal_error_status", "annotator_b_temporal_error_event_count",
            ]
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=manifest_fields)
                writer.writeheader()
                for sid, ex_code, kf, bf in [
                    ("S1", "ELK", "group1A/kinect/k1.txt", "group1A/blazepose/bp1.json"),
                    ("S2", "CTK", "group1A/kinect/k2.txt", "group1A/blazepose/bp_empty.json"),
                ]:
                    writer.writerow({
                        "sample_id": sid, "group": "group1A", "subject_token": "R1",
                        "exercise_code": ex_code, "kinect_path": kf, "kinect_frame_count": "2",
                        "blazepose_path": bf,
                        "annotator_a_global_evaluation": "Correct", "annotator_a_error_type": "none",
                        "annotator_a_severity": "", "annotator_a_body_part": "",
                        "annotator_a_temporal_error_status": "track_absent",
                        "annotator_a_temporal_error_event_count": "",
                        "annotator_b_global_evaluation": "Correct", "annotator_b_error_type": "none",
                        "annotator_b_severity": "", "annotator_b_body_part": "",
                        "annotator_b_temporal_error_status": "track_absent",
                        "annotator_b_temporal_error_event_count": "",
                    })

            target_fields = [
                "sample_id", "review_flags",
                "exercise_target", "exercise_mask", "exercise_resolution",
                "exercise_error_class_target", "exercise_error_class_mask", "exercise_error_class_resolution",
                "global_evaluation_target", "global_evaluation_mask", "global_evaluation_resolution",
                "error_type_target", "error_type_mask", "error_type_resolution",
                "severity_target", "severity_mask", "severity_resolution",
                "body_part_target", "body_part_mask", "body_part_resolution",
            ]
            with targets_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=target_fields)
                writer.writeheader()
                for sid, ex_code in (("S1", "ELK"), ("S2", "CTK")):
                    writer.writerow({
                        "sample_id": sid, "review_flags": "",
                        "exercise_target": ex_code, "exercise_mask": "true", "exercise_resolution": "manifest_metadata",
                        "exercise_error_class_target": "Correct", "exercise_error_class_mask": "true", "exercise_error_class_resolution": "both_agree",
                        "global_evaluation_target": "Correct", "global_evaluation_mask": "true", "global_evaluation_resolution": "both_agree",
                        "error_type_target": "none", "error_type_mask": "true", "error_type_resolution": "both_agree",
                        "severity_target": "", "severity_mask": "false", "severity_resolution": "not_applicable",
                        "body_part_target": "", "body_part_mask": "false", "body_part_resolution": "not_applicable",
                    })

            with splits_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["sample_id", "split"])
                writer.writeheader()
                writer.writerow({"sample_id": "S1", "split": "train"})
                writer.writerow({"sample_id": "S2", "split": "train"})

            ds_kinect = KeraalMTLDataset(
                root, split="train", manifest_path=manifest_path,
                targets_path=targets_path, split_path=splits_path,
                skeleton_source="kinect",
            )
            ds_bp = KeraalMTLDataset(
                root, split="train", manifest_path=manifest_path,
                targets_path=targets_path, split_path=splits_path,
                skeleton_source="blazepose",
            )
            ds_both = KeraalMTLDataset(
                root, split="train", manifest_path=manifest_path,
                targets_path=targets_path, split_path=splits_path,
                skeleton_source="both", preload=True,
            )

            self.assertEqual(len(ds_kinect), 2)
            self.assertEqual(len(ds_bp), 1)
            self.assertEqual(len(ds_both), 3)
            self.assertEqual(ds_bp[0]["skeleton_source"], "blazepose")
            self.assertEqual(ds_bp[0]["xyz"].shape, (90, NUM_ANGLES))
            self.assertEqual({ds_both[i]["skeleton_source"] for i in range(len(ds_both))}, {"kinect", "blazepose"})

            ds_filtered = KeraalMTLDataset(
                root, split="train", manifest_path=manifest_path,
                targets_path=targets_path, split_path=splits_path,
                skeleton_source="kinect",
                allowed_exercises=["ELK", "RTK"],
            )
            self.assertEqual(len(ds_filtered), 1)
            self.assertEqual(ds_filtered[0]["exercise_code"], "ELK")

    def test_intelli_rehab_loader_and_dataset(self):
        import csv
        import tempfile
        from pathlib import Path
        from rehab_mtl.datasets.intelli_rehab import load_intelli_rehab_xyz
        from rehab_mtl.datasets.intelli_rehab_dataset import IntelliRehabMTLDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simp_dir = root / "SkeletonData" / "Simplified"
            simp_dir.mkdir(parents=True)

            line_75 = ",".join("0.15" for _ in range(75))
            skel_file = simp_dir / "101_18_2_1_1_stand.txt"
            skel_file.write_text(f"{line_75}\n{line_75}\n{line_75}\n", encoding="utf-8")

            xyz = load_intelli_rehab_xyz(skel_file)
            self.assertEqual(len(xyz), 3)
            self.assertEqual(len(xyz[0]), 25)
            self.assertEqual(len(xyz[0][0]), 3)

            manifest_path = root / "intelli_rehab_manifest.csv"
            targets_path = root / "intelli_rehab_targets_preview.csv"
            splits_path = root / "intelli_rehab_subject_split_preview.csv"

            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sample_id", "dataset", "group", "subject_id", "subject_token",
                        "gesture_code", "exercise_code", "repetition_num", "correct_label",
                        "position", "kinect_path", "kinect_frame_count",
                        "quality_score_normalized", "status",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "sample_id": "IRDS-101-18-G2-R1-1-stand",
                    "dataset": "intelli_rehab",
                    "group": "Patient",
                    "subject_id": "irds:Patient:101",
                    "subject_token": "101",
                    "gesture_code": "2",
                    "exercise_code": "SFR",
                    "repetition_num": "1",
                    "correct_label": "1",
                    "position": "stand",
                    "kinect_path": "SkeletonData/Simplified/101_18_2_1_1_stand.txt",
                    "kinect_frame_count": "3",
                    "quality_score_normalized": "0.9200",
                    "status": "ok",
                })

            with targets_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sample_id", "quality_target", "quality_mask", "quality_resolution",
                        "exercise_target", "exercise_mask", "exercise_resolution",
                        "exercise_error_class_target", "exercise_error_class_mask", "exercise_error_class_resolution",
                        "global_evaluation_target", "global_evaluation_mask", "global_evaluation_resolution",
                        "error_type_target", "error_type_mask", "error_type_resolution",
                        "severity_target", "severity_mask", "severity_resolution",
                        "body_part_target", "body_part_mask", "body_part_resolution",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "sample_id": "IRDS-101-18-G2-R1-1-stand",
                    "quality_target": "0.9200", "quality_mask": "true", "quality_resolution": "method2",
                    "exercise_target": "SFR", "exercise_mask": "true", "exercise_resolution": "gesture",
                    "exercise_error_class_target": "Correct", "exercise_error_class_mask": "true", "exercise_error_class_resolution": "method2",
                    "global_evaluation_target": "Correct", "global_evaluation_mask": "true", "global_evaluation_resolution": "method2",
                    "error_type_target": "none", "error_type_mask": "true", "error_type_resolution": "method2",
                    "severity_target": "", "severity_mask": "false", "severity_resolution": "not_applicable",
                    "body_part_target": "", "body_part_mask": "false", "body_part_resolution": "not_applicable",
                })

            with splits_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["sample_id", "split"])
                writer.writeheader()
                writer.writerow({"sample_id": "IRDS-101-18-G2-R1-1-stand", "split": "train"})

            ds = IntelliRehabMTLDataset(
                root,
                split="train",
                manifest_path=manifest_path,
                targets_path=targets_path,
                split_path=splits_path,
            )
            self.assertEqual(len(ds), 1)
            item = ds[0]
            self.assertEqual(item["xyz"].shape, (90, NUM_ANGLES))
            self.assertEqual(item["exercise_code"], "SFR")
            self.assertTrue(item["target_masks"]["quality"])
            self.assertAlmostEqual(float(item["quality_target"]), 0.92, places=4)

    def test_keraal_mediapipe_world_npy_and_kinect_and_mediapipe_source(self):
        import csv
        import tempfile
        from pathlib import Path
        from rehab_mtl.datasets.keraal import load_mediapipe_world_npy
        from rehab_mtl.datasets.keraal_dataset import KeraalMTLDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "group1A" / "kinect").mkdir(parents=True)
            (root / "mediapipe_world").mkdir(parents=True)

            kinect_line = " ".join("0.1" for _ in range(25 * 7))
            (root / "group1A" / "kinect" / "k1.txt").write_text(
                f"{kinect_line}\n{kinect_line}\n", encoding="utf-8"
            )
            mp_seq = np.random.default_rng(7).normal(size=(12, 25, 3)).astype(np.float32)
            mp_path = root / "mediapipe_world" / "S1.npy"
            np.save(mp_path, mp_seq, allow_pickle=False)
            loaded = load_mediapipe_world_npy(mp_path)
            self.assertEqual(len(loaded), 12)

            manifest_path = root / "manifest.csv"
            targets_path = root / "targets.csv"
            splits_path = root / "splits.csv"
            manifest_fields = [
                "sample_id", "group", "subject_token", "exercise_code",
                "kinect_path", "kinect_frame_count", "blazepose_path",
                "annotator_a_global_evaluation", "annotator_a_error_type",
                "annotator_a_severity", "annotator_a_body_part",
                "annotator_a_temporal_error_status", "annotator_a_temporal_error_event_count",
                "annotator_b_global_evaluation", "annotator_b_error_type",
                "annotator_b_severity", "annotator_b_body_part",
                "annotator_b_temporal_error_status", "annotator_b_temporal_error_event_count",
            ]
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=manifest_fields)
                writer.writeheader()
                writer.writerow({
                    "sample_id": "S1", "group": "group1A", "subject_token": "R1",
                    "exercise_code": "ELK", "kinect_path": "group1A/kinect/k1.txt",
                    "kinect_frame_count": "2", "blazepose_path": "",
                    "annotator_a_global_evaluation": "Correct", "annotator_a_error_type": "none",
                    "annotator_a_severity": "", "annotator_a_body_part": "",
                    "annotator_a_temporal_error_status": "track_absent",
                    "annotator_a_temporal_error_event_count": "",
                    "annotator_b_global_evaluation": "Correct", "annotator_b_error_type": "none",
                    "annotator_b_severity": "", "annotator_b_body_part": "",
                    "annotator_b_temporal_error_status": "track_absent",
                    "annotator_b_temporal_error_event_count": "",
                })
            with targets_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sample_id", "exercise_target", "exercise_mask", "exercise_resolution",
                        "exercise_error_class_target", "exercise_error_class_mask", "exercise_error_class_resolution",
                        "global_evaluation_target", "global_evaluation_mask", "global_evaluation_resolution",
                        "error_type_target", "error_type_mask", "error_type_resolution",
                        "severity_target", "severity_mask", "severity_resolution",
                        "body_part_target", "body_part_mask", "body_part_resolution",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "sample_id": "S1",
                    "exercise_target": "ELK", "exercise_mask": "true", "exercise_resolution": "test",
                    "exercise_error_class_target": "Correct", "exercise_error_class_mask": "true", "exercise_error_class_resolution": "test",
                    "global_evaluation_target": "Correct", "global_evaluation_mask": "true", "global_evaluation_resolution": "test",
                    "error_type_target": "none", "error_type_mask": "true", "error_type_resolution": "test",
                    "severity_target": "", "severity_mask": "false", "severity_resolution": "test",
                    "body_part_target": "", "body_part_mask": "false", "body_part_resolution": "test",
                })
            with splits_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["sample_id", "split"])
                writer.writeheader()
                writer.writerow({"sample_id": "S1", "split": "train"})

            ds = KeraalMTLDataset(
                root,
                split="train",
                manifest_path=manifest_path,
                targets_path=targets_path,
                split_path=splits_path,
                skeleton_source="kinect_and_mediapipe",
            )
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds[0]["skeleton_source"], "kinect")
            self.assertEqual(ds[1]["skeleton_source"], "mediapipe_world")
            self.assertEqual(ds[0]["xyz"].shape, (90, NUM_ANGLES))
            self.assertEqual(ds[1]["xyz"].shape, (90, NUM_ANGLES))


if __name__ == "__main__":
    unittest.main()
