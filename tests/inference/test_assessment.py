import unittest

import numpy as np

from rehab_mtl.inference.assessment import TASK_LABELS, assess


def probabilities(**overrides):
    base = {
        "exercise": [0.9, 0.05, 0.05, 0.0],
        "exercise_error_class": [0.7, 0.1, 0.1, 0.1],
        "global_evaluation": [0.7, 0.2, 0.05, 0.05],
        "error_type": [0.6, 0.1, 0.1, 0.1, 0.1],
        "severity": [0.8, 0.2],
        "body_part": [0.1, 0.7, 0.1, 0.1],
    }
    base.update(overrides)
    return {task: np.asarray(values) for task, values in base.items()}


class TestAssess(unittest.TestCase):
    def test_thu_tu_nhan_lay_tu_label_maps(self):
        self.assertEqual(
            TASK_LABELS["exercise"],
            ("CTK", "ELK", "RTK", "SFE"),
        )
        self.assertEqual(TASK_LABELS["global_evaluation"][0], "Correct")
        self.assertEqual(TASK_LABELS["error_type"][0], "none")

    def test_diem_ket_hop_do_dung_va_quality_strict_mode(self):
        result = assess(
            probabilities(), quality=0.9, expected_exercise="CTK", scoring_mode="strict"
        )

        # độ đúng = (0.7/0.9 + 0.7/0.8 + 0.6/0.7) / 3 = 83.66
        self.assertAlmostEqual(result["correctness"], 83.7, places=1)
        self.assertEqual(result["quality"], 90.0)
        self.assertAlmostEqual(result["score"], 86.8, places=1)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertIsNone(result["error"])
        self.assertEqual(result["warnings"], [])

    def test_strict_mode_khong_co_quality_thi_diem_bang_do_dung(self):
        result = assess(probabilities(), quality=None, scoring_mode="strict")
        self.assertIsNone(result["quality"])
        self.assertEqual(result["score"], result["correctness"])

    def test_penalty_dong_tac_dung_thang_diem_90_100(self):
        result = assess(probabilities(), quality=None)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertIsNone(result["error"])
        # Độ đúng 83.7 -> chuẩn hóa theo (83.7 - 40) / 60 -> 90 + 10 * 0.728 = 97.3
        self.assertAlmostEqual(result["score"], 97.3, places=1)
        self.assertEqual(result["grade"], "Tốt")

    def test_penalty_dong_tac_dung_ket_hop_quality(self):
        result = assess(probabilities(), quality=0.9, expected_exercise="CTK")
        self.assertEqual(result["verdict"], "ĐÚNG")
        # 0.5 * 97.3 + 0.5 * 90.0 = 93.6
        self.assertAlmostEqual(result["score"], 93.6, places=1)
        self.assertEqual(result["grade"], "Tốt")

    def test_cham_chuoc_loi_nhe_do_tin_cay_thap_thang_diem_70_85(self):
        # Tầng 2: correctness < pass_score (40), error_conf < 0.40, SmallError, correctness >= 30
        # -> Châm chước chấm là ĐÚNG (Khá/Đạt), lỗi chuyển thành nhắc nhở nhẹ trong warnings
        result = assess(
            probabilities(
                exercise_error_class=[0.3, 0.3, 0.2, 0.2],
                global_evaluation=[0.25, 0.65, 0.05, 0.05],
                error_type=[0.2, 0.3, 0.2, 0.2, 0.1],
                severity=[0.84, 0.16],
                body_part=[0.1, 0.74, 0.08, 0.08],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["error"])
        self.assertTrue(any("Nhắc nhở nhẹ" in w for w in result["warnings"]))
        self.assertGreaterEqual(result["score"], 70.0)
        self.assertLessEqual(result["score"], 85.0)
        self.assertIn(result["grade"], ("Khá", "Đạt"))

    def test_bat_loi_sai_khi_loi_nhe_nhung_error_conf_cao(self):
        # Tầng 3: error_conf >= 0.40 rõ ràng -> Vẫn bắt SAI dù là SmallError
        result = assess(
            probabilities(
                exercise_error_class=[0.2, 0.5, 0.15, 0.15],
                global_evaluation=[0.2, 0.7, 0.05, 0.05],
                error_type=[0.2, 0.5, 0.1, 0.1, 0.1],
                severity=[0.85, 0.15],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["severity"], "SmallError")
        self.assertGreaterEqual(result["error"]["error_type_confidence"], 0.40)

    def test_bat_loi_sai_khi_do_dung_duoi_30(self):
        # Tầng 3: correctness < 30.0 -> Bắt SAI dù error_conf thấp
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.3, 0.3, 0.3],
                global_evaluation=[0.1, 0.7, 0.1, 0.1],
                error_type=[0.1, 0.25, 0.25, 0.25, 0.15],
                severity=[0.8, 0.2],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertLess(result["correctness"], 30.0)
        self.assertIsNotNone(result["error"])

    def test_penalty_loi_nang_thang_diem_30_50(self):
        # Lỗi nặng LargeError chiếm ưu thế (90%)
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.6, 0.2, 0.1],
                global_evaluation=[0.1, 0.7, 0.1, 0.1],
                error_type=[0.1, 0.6, 0.1, 0.1, 0.1],
                severity=[0.1, 0.9],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["severity"], "LargeError")
        self.assertGreaterEqual(result["score"], 30.0)
        self.assertLessEqual(result["score"], 50.0)
        self.assertIn(result["grade"], ("Chưa đạt", "Kém"))

    def test_dong_tac_tren_40_la_dung_thang_diem_90_100(self):
        # Tầng 1: correctness >= pass_score (40.0) -> ĐÚNG (thang 90-100)
        # Độ đúng khoảng 45% (vốn bị coi là SAI ở ngưỡng 50 cũ, nay đạt ở ngưỡng 40 mới)
        result = assess(
            probabilities(
                exercise_error_class=[0.35, 0.35, 0.15, 0.15],
                global_evaluation=[0.35, 0.45, 0.1, 0.1],
                error_type=[0.35, 0.35, 0.1, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertGreaterEqual(result["correctness"], 40.0)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["error"])
        self.assertGreaterEqual(result["score"], 90.0)

    def test_quality_cao_khong_lam_lan_tap_sai_thanh_dung(self):
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.1, 0.1, 0.7],
                global_evaluation=[0.1, 0.2, 0.6, 0.1],
                error_type=[0.1, 0.1, 0.1, 0.6, 0.1],
                severity=[0.3, 0.7],
                body_part=[0.1, 0.1, 0.1, 0.7],
            ),
            quality=0.95,
        )
        self.assertEqual(result["verdict"], "SAI")
        error = result["error"]
        self.assertEqual(error["error_type"], "Error3")
        self.assertEqual(error["reason"], "Incomplete")
        self.assertEqual(error["body_part"], "LeftArm")
        self.assertEqual(error["severity"], "LargeError")
        self.assertIn("tay trái", error["message"])

    def test_tra_ve_sai_khi_du_doan_khac_bai_da_chon(self):
        result = assess(
            probabilities(exercise=[0.1, 0.8, 0.1, 0.0]),
            expected_exercise="CTK",
        )
        self.assertEqual(result["exercise"], "ELK")
        self.assertEqual(result["verdict"], "SAI")
        self.assertIs(result["passed"], False)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["grade"], "Kém")
        self.assertEqual(result["failure_reason"], "exercise_mismatch")
        self.assertEqual(result["expected_exercise"], "CTK")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "WrongExercise")
        self.assertIn("CTK", result["error"]["message"])
        self.assertEqual(result["warnings"], [])

    def test_khong_cham_khi_do_tin_cay_bai_tap_thap(self):
        result = assess(
            probabilities(exercise=[0.4, 0.35, 0.25, 0.0]),
            expected_exercise="CTK",
        )
        self.assertEqual(result["verdict"], "CHƯA ĐỦ TIN CẬY")
        self.assertIsNone(result["passed"])
        self.assertIsNone(result["score"])
        self.assertIsNone(result["grade"])
        self.assertIsNone(result["correctness"])
        self.assertEqual(result["failure_reason"], "low_exercise_confidence")
        self.assertIsNone(result["error"])
        self.assertEqual(len(result["warnings"]), 1)

    def test_uncertain_elk_does_not_prove_wrong_intelli_exercise(self):
        for expected in (None, "SFE"):
            with self.subTest(expected=expected):
                result = assess(
                    probabilities(exercise=[0.04, 0.48, 0.08, 0.40]),
                    expected_exercise=expected,
                )
                self.assertIsNone(result["passed"])
                self.assertIsNone(result["error"])
                self.assertIsNone(result["score"])
                self.assertEqual(result["failure_reason"], "low_exercise_confidence")
                self.assertEqual(result["expected_exercise"], expected)
                self.assertIn("48%", result["warnings"][0])

    def test_cham_bai_tap_intelli_rehab_sfe(self):
        result = assess(
            probabilities(
                exercise=[0.02, 0.03, 0.05, 0.90],  # SFE
                exercise_error_class=[0.1, 0.7, 0.1, 0.1],  # Error1
                global_evaluation=[0.1, 0.75, 0.1, 0.05],  # Incorrect
                error_type=[0.1, 0.7, 0.1, 0.05, 0.05],  # Error1
                severity=[0.2, 0.8],  # LargeError
                body_part=[0.05, 0.80, 0.08, 0.07],  # BothArms
            ),
            quality=0.40,
            expected_exercise="SFE",
        )
        self.assertEqual(result["exercise"], "SFE")
        self.assertEqual(result["verdict"], "SAI")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "Error1")
        self.assertEqual(result["error"]["body_part"], "BothArms")
        self.assertIn("Hai tay nâng qua đầu", result["error"]["description"])

    def test_selected_elk_reports_three_errors_despite_wrong_or_uncertain_recognition(self):
        descriptions = (
            "Tay đối diện không giữ dọc theo thân",
            "Thân chưa nghiêng đủ",
            "Tay phía trên chưa gập đúng",
        )
        for exercise_probs in (
            [0.9, 0.05, 0.05, 0.0],  # confident CTK
            [0.4, 0.35, 0.25, 0.0],  # uncertain CTK
            [0.3, 0.4, 0.3, 0.0],  # uncertain ELK
        ):
            for error_index, description in enumerate(descriptions, start=1):
                with self.subTest(exercise=exercise_probs, error=error_index):
                    error_class = [0.05] * 4
                    error_class[error_index] = 0.85
                    error_type = [0.05] * 5
                    error_type[error_index] = 0.8
                    probs = probabilities(
                        exercise=exercise_probs,
                        exercise_error_class=error_class,
                        error_type=error_type,
                        global_evaluation=[0.05, 0.85, 0.05, 0.05],
                        severity=[0.1, 0.9],
                    )
                    original = {key: value.copy() for key, value in probs.items()}
                    result = assess(probs, expected_exercise="ELK", exercise_mode="selected")
                    self.assertEqual(result["exercise"], "ELK")
                    self.assertEqual(result["exercise_mode"], "selected")
                    self.assertEqual(result["expected_exercise"], "ELK")
                    self.assertEqual(result["exercise_confidence"], exercise_probs[1])
                    prediction = result["head_predictions"]["exercise"]
                    self.assertEqual(result["predicted_exercise"], prediction["label"])
                    self.assertEqual(result["predicted_exercise_confidence"], max(exercise_probs))
                    self.assertFalse(result["passed"])
                    self.assertIsNotNone(result["score"])
                    self.assertNotIn("failure_reason", result)
                    self.assertEqual(result["error"]["error_type"], f"Error{error_index}")
                    self.assertEqual(result["error"]["description"], description)
                    self.assertIn("tham khảo", result["warnings"][0])
                    # Selected ELK must use the same calibration as recognized ELK.
                    reference = assess(probabilities(
                        **{**probs, "exercise": [0.05, 0.9, 0.05, 0.0]}
                    ), expected_exercise="ELK")
                    self.assertEqual(result["error"], reference["error"])
                    self.assertEqual(result["score"], reference["score"])
                    for task in probs:
                        np.testing.assert_array_equal(probs[task], original[task])

    def test_selected_exercise_does_not_force_an_error(self):
        result = assess(probabilities(), expected_exercise="ELK", exercise_mode="selected")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["predicted_exercise"], "CTK")
        self.assertTrue(result["warnings"])

    def test_invalid_exercise_selection(self):
        for options in (
            {"exercise_mode": "selected"},
            {"exercise_mode": "unknown"},
            {"expected_exercise": "unknown"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                assess(probabilities(), **options)

    def test_conditioned_elk_error_not_blocked_when_motion_resembles_sfe(self):
        # Tập ELK mắc Error1 (nhấc cả tay đối diện) khiến nhánh exercise đoán nhầm sang SFE (75%)
        probs = probabilities(
            exercise=[0.05, 0.10, 0.10, 0.75],  # SFE 75%
            exercise_error_class=[0.05, 0.80, 0.10, 0.05],  # Error1
            global_evaluation=[0.05, 0.85, 0.05, 0.05],  # Incorrect
            error_type=[0.05, 0.80, 0.05, 0.05, 0.05],  # Error1
            severity=[0.20, 0.80],  # LargeError
            body_part=[0.70, 0.10, 0.10, 0.10],  # Spine
        )
        result = assess(probs, expected_exercise="ELK", conditioned=True)
        self.assertTrue(result["conditioned"])
        self.assertEqual(result["exercise"], "ELK")
        self.assertEqual(result["predicted_exercise"], "SFE")
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertNotIn("failure_reason", result)
        self.assertEqual(result["error"]["error_type"], "Error1")
        self.assertEqual(result["error"]["description"], "Tay đối diện không giữ dọc theo thân")
        self.assertTrue(any("SFE" in w for w in result["warnings"]))

    def test_conditioned_verify_still_catches_obvious_wrong_exercise(self):
        # Giao bài RTK nhưng người tập làm động tác SFE rõ rệt (94% >= 60%, cặp không liên quan)
        probs = probabilities(
            exercise=[0.02, 0.02, 0.02, 0.94],
        )
        result = assess(probs, expected_exercise="RTK", conditioned=True)
        self.assertEqual(result["verdict"], "SAI")
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["failure_reason"], "exercise_mismatch")
        self.assertEqual(result["error"]["error_type"], "WrongExercise")

    def test_conditioned_biomechanical_cross_error_when_sfe_tilts_into_elk(self):
        # Giao bài SFE nhưng nghiêng thân bù trừ khiến chuyển động giống ELK (52% vs SFE 33%) -> bắt Error2 (Spine)
        probs = probabilities(
            exercise=[0.03, 0.52, 0.12, 0.33],
            exercise_error_class=[0.75, 0.05, 0.12, 0.08],
            global_evaluation=[0.75, 0.15, 0.05, 0.05],
            error_type=[0.72, 0.06, 0.13, 0.08, 0.01],
            severity=[0.55, 0.45],
            body_part=[0.77, 0.07, 0.14, 0.02],
        )
        result = assess(probs, expected_exercise="SFE", conditioned=True)
        self.assertEqual(result["exercise"], "SFE")
        self.assertEqual(result["predicted_exercise"], "ELK")
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "Error2")
        self.assertEqual(result["error"]["body_part"], "Spine")
        self.assertIn("Lưng bị ưỡn hoặc thân nghiêng", result["error"]["description"])

    def test_conditioned_biomechanical_cross_error_when_sfe_bends_into_ctk(self):
        # Giao bài SFE nhưng gập khuỷu tay dừng ngang đầu khiến giống CTK (58% vs SFE 24%) -> bắt Error3 (BothArms)
        probs = probabilities(
            exercise=[0.58, 0.10, 0.08, 0.24],
            exercise_error_class=[0.88, 0.03, 0.04, 0.05],
            global_evaluation=[0.87, 0.08, 0.03, 0.02],
            error_type=[0.90, 0.02, 0.03, 0.04, 0.01],
            severity=[0.40, 0.60],
            body_part=[0.30, 0.55, 0.10, 0.05],
        )
        result = assess(probs, expected_exercise="SFE", conditioned=True)
        self.assertEqual(result["exercise"], "SFE")
        self.assertEqual(result["predicted_exercise"], "CTK")
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertEqual(result["error"]["error_type"], "Error3")
        self.assertEqual(result["error"]["body_part"], "BothArms")
        self.assertEqual(result["error"]["severity"], "LargeError")

    def test_legacy_8_class_probabilities_backward_compatible(self):
        probs = probabilities(exercise=[0.02, 0.03, 0.03, 0.01, 0.01, 0.01, 0.01, 0.88])
        result = assess(probs, expected_exercise="SFE", conditioned=True)
        self.assertEqual(result["exercise"], "SFE")
        self.assertEqual(result["verdict"], "ĐÚNG")


if __name__ == "__main__":
    unittest.main()
