"""Đổi đầu ra của model thành kết quả: đúng/sai, sai ở đâu, điểm 0-100.

- Đánh giá đúng/sai theo 3 tầng lọc:
  + Tầng 1: Nếu correctness >= pass_score (mặc định 40.0) -> ĐÚNG (90-100 điểm).
  + Tầng 2 (Châm chước lỗi nhẹ): Nếu correctness < pass_score nhưng:
      * error_conf < min_error_confidence (mặc định 0.40 - mô hình không chỉ rõ lỗi nào vượt trội)
      * mức độ dự đoán chỉ là lỗi nhẹ (SmallError)
      * correctness >= 30.0
      -> Châm chước chấm là ĐÚNG (thang điểm Khá/Đạt, 65-85 điểm), đưa mô tả lỗi vào mục warnings (nhắc nhở nhẹ).
  + Tầng 3 (Bắt lỗi): Nếu lỗi nặng (LargeError), error_conf >= min_error_confidence, hoặc correctness < 30.0
      -> Phán SAI và gán đầy đủ thông tin lỗi trong error_info.
- Điểm:
  + Chế độ 'penalty' (mặc định): trừ điểm từ 100 theo mức độ nghiêm trọng
    (đúng: 90-100, châm chước lỗi nhẹ: 65-85, lỗi nặng LargeError: 30-50,
    chưa hoàn thành: 35-50, không chuyển động: 5-20).
  + Chế độ 'strict': (1 - quality_weight) × độ đúng + quality_weight × quality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rehab_mtl.datasets.label_maps import LEGACY_8_EXERCISE_TO_ID, TASK_MAPPINGS

# Tên lớp theo thứ tự id lúc train
TASK_LABELS: dict[str, tuple[str, ...]] = {
    task: tuple(sorted(mapping, key=lambda k: mapping[k])) for task, mapping in TASK_MAPPINGS.items()
}
LEGACY_8_EXERCISE_LABELS: tuple[str, ...] = tuple(
    sorted(LEGACY_8_EXERCISE_TO_ID, key=lambda k: LEGACY_8_EXERCISE_TO_ID[k])
)
CORRECT_HEADS = ("global_evaluation", "exercise_error_class", "error_type")
ERROR_CODES = ("Error1", "Error2", "Error3", "Other")
DEFAULT_PASS_SCORE = 40.0
EXERCISE_PASS_SCORES: dict[str, float] = {
    "RTK": 42.0,
}
DEFAULT_MIN_ERROR_CONFIDENCE = 0.40
DEFAULT_MIN_EXERCISE_CONFIDENCE = 0.60
DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE = 0.88
MIN_LENIENT_CORRECTNESS = 35.0
DEFAULT_QUALITY_WEIGHT = 0.5
DEFAULT_SCORING_MODE = "penalty"
VALID_SCORING_MODES = ("penalty", "strict")
VALID_EXERCISE_MODES = ("verify", "selected")

# Hiệu chỉnh xác suất nền (Prior Calibration) cho bài ELK do tập train KERAAL bị mất cân bằng cục bộ
# (trong KERAAL train, riêng bài ELK chỉ có 27 mẫu Correct nhưng có tới 50 mẫu Error2 và 10 mẫu Incomplete).
EXERCISE_PRIOR_CALIBRATION: dict[str, dict[str, tuple[float, ...]]] = {
    "ELK": {
        "global_evaluation": (1.60, 1.00, 0.55, 1.00),
        "exercise_error_class": (1.45, 1.00, 0.75, 1.00),
        "error_type": (1.40, 1.00, 0.75, 1.00, 1.00),
    },
}

# Ánh xạ lỗi sinh cơ học khi người tập thực hiện bài được giao (expected) sai kỹ thuật
# khiến hình thái chuyển động bị biến dạng sang một bài tập liên quan (predicted) trong bộ 4 bài (CTK, ELK, RTK, SFE).
# Các cặp không thuộc bảng này (khác hẳn nhóm cơ/động tác) sẽ bị bắt lỗi WrongExercise.
CROSS_EXERCISE_BIOMECHANICAL_MAP: dict[tuple[str, str], tuple[str, str]] = {
    # ELK (Kéo giãn bên): thiếu nghiêng thân / xoay thân hoặc nhấc luôn cả tay đối diện
    ("ELK", "RTK"): ("Error2", "Spine"),
    ("ELK", "SFE"): ("Error1", "Spine"),
    ("ELK", "CTK"): ("Error1", "Spine"),
    # RTK (Xoay thân): thân bị nghiêng sang bên thay vì giữ thẳng trục xoay
    ("RTK", "ELK"): ("Error3", "Spine"),
    # SFE (Đan 2 tay nâng cao): gập khuỷu dừng thấp ngang đầu/mặt hoặc nghiêng lệch thân sang một bên
    ("SFE", "CTK"): ("Error3", "BothArms"),
    ("SFE", "ELK"): ("Error2", "Spine"),
    # CTK (Che mặt): duỗi thẳng hai tay vươn quá đầu thay vì gập khuỷu che mặt
    ("CTK", "SFE"): ("Error3", "BothArms"),
}
MIN_CROSS_EXERCISE_MARGIN = 0.10

GLOBAL_EVALUATION_VI = {
    "Correct": "Đúng",
    "Incorrect": "Sai động tác",
    "Incomplete": "Chưa hoàn thành động tác",
    "Motionless": "Không có chuyển động",
}
SEVERITY_VI = {"SmallError": "nhẹ", "LargeError": "nặng"}
BODY_PART_VI = {
    "Spine": "cột sống / thân",
    "BothArms": "cả hai tay",
    "RightArm": "tay phải",
    "LeftArm": "tay trái",
}
GRADES = ((80.0, "Tốt"), (65.0, "Khá"), (50.0, "Đạt"), (35.0, "Chưa đạt"), (0.0, "Kém"))
DEFAULT_DESCRIPTIONS = Path(__file__).with_name("error_descriptions.json")


def grade_of(score: float) -> str:
    for minimum, label in GRADES:
        if score >= minimum:
            return label
    return GRADES[-1][1]


def load_descriptions(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DEFAULT_DESCRIPTIONS).open(encoding="utf-8") as file:
        return json.load(file)


MOTIONLESS_SCORE = 5.0


def apply_motionless_guard(
    result: dict[str, Any], amplitude: float, min_amplitude: float
) -> dict[str, Any]:
    """Phán SAI/Motionless khi cả lần tập gần như không cử động.

    Model được train trên các lần tập có chuyển động nên đứng yên vẫn có thể bị
    chấm ĐÚNG với điểm cao. ``amplitude`` là ``motion_amplitude`` của lần tập
    (đơn vị: chiều dài thân); dưới ``min_amplitude`` thì bỏ qua dự đoán của model.
    """
    if amplitude >= min_amplitude:
        return result
    guarded = dict(result)
    message = (
        f"{GLOBAL_EVALUATION_VI['Motionless']}: biên độ cử động {amplitude:.2f} "
        f"chiều dài thân (< {min_amplitude:.2f})"
    )
    guarded.update(
        verdict="SAI",
        passed=False,
        score=MOTIONLESS_SCORE,
        grade=grade_of(MOTIONLESS_SCORE),
        correctness=0.0,
        error={
            "reason": "Motionless",
            "error_type": None,
            "error_type_confidence": 1.0,
            "description": GLOBAL_EVALUATION_VI["Motionless"],
            "body_part": None,
            "body_part_confidence": None,
            "severity": "LargeError",
            "severity_confidence": 1.0,
            "message": message,
        },
        warnings=[*result.get("warnings", []), message],
        motion_amplitude=round(float(amplitude), 3),
    )
    return guarded


def _top(task: str, probabilities: np.ndarray, labels: tuple[str, ...] | None = None) -> tuple[str, float]:
    active_labels = labels or TASK_LABELS[task]
    index = int(np.argmax(probabilities))
    return active_labels[index], round(float(probabilities[index]), 4)


def _resolve_exercise_labels(ex_probs: np.ndarray) -> tuple[str, ...]:
    n = len(ex_probs)
    if n == len(TASK_LABELS["exercise"]):
        return TASK_LABELS["exercise"]
    if n == len(LEGACY_8_EXERCISE_LABELS):
        return LEGACY_8_EXERCISE_LABELS
    if 0 < n < len(TASK_LABELS["exercise"]):
        return TASK_LABELS["exercise"][:n]
    raise ValueError(f"Kích thước xác suất exercise không hợp lệ: {n}")


def assess(
    probabilities: dict[str, np.ndarray],
    quality: float | None = None,
    *,
    expected_exercise: str | None = None,
    exercise_mode: str = "verify",
    conditioned: bool = False,
    wrong_exercise_confidence: float = DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE,
    pass_score: float | None = None,
    min_error_confidence: float = DEFAULT_MIN_ERROR_CONFIDENCE,
    min_exercise_confidence: float = DEFAULT_MIN_EXERCISE_CONFIDENCE,
    quality_weight: float = DEFAULT_QUALITY_WEIGHT,
    scoring_mode: str = DEFAULT_SCORING_MODE,
    descriptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess a prediction, supporting both unconditioned and exercise-conditioned models.

    - When ``conditioned=True`` and ``expected_exercise`` is provided, the neural error
      heads have already been conditioned on ``expected_exercise``. ``verify`` mode grades
      technical errors for ``expected_exercise`` directly unless ``heads['exercise']``
      predicts a completely different exercise with confidence >= ``wrong_exercise_confidence``.
    - When ``conditioned=False`` (legacy checkpoints), ``selected`` bypasses recognition
      gates for diagnostics without conditioning the neural error heads.
    """
    if exercise_mode not in VALID_EXERCISE_MODES:
        raise ValueError(f"exercise_mode phải là một trong {VALID_EXERCISE_MODES}")
    if exercise_mode == "selected" and expected_exercise is None:
        raise ValueError("Chế độ selected cần expected_exercise")
    if pass_score is not None and not 0 < pass_score < 100:
        raise ValueError("pass_score phải nằm trong (0, 100)")
    if not 0 <= min_error_confidence <= 1:
        raise ValueError("min_error_confidence phải nằm trong [0, 1]")
    if not 0 <= min_exercise_confidence <= 1:
        raise ValueError("min_exercise_confidence phải nằm trong [0, 1]")
    if not 0 <= wrong_exercise_confidence <= 1:
        raise ValueError("wrong_exercise_confidence phải nằm trong [0, 1]")
    if not 0 <= quality_weight <= 1:
        raise ValueError("quality_weight phải nằm trong [0, 1]")
    if scoring_mode not in VALID_SCORING_MODES:
        raise ValueError(
            f"scoring_mode phải là một trong {VALID_SCORING_MODES}, nhận được: {scoring_mode!r}"
        )
    descriptions = descriptions or load_descriptions()
    probs = {task: np.asarray(probabilities[task], dtype=float) for task in TASK_LABELS}
    ex_labels = _resolve_exercise_labels(probs["exercise"])

    if expected_exercise is not None and expected_exercise not in ex_labels:
        raise ValueError(f"Mã bài tập không hợp lệ: {expected_exercise!r}")

    use_conditioned = bool(conditioned and expected_exercise is not None)
    predicted_exercise, predicted_conf = _top("exercise", probs["exercise"], ex_labels)
    exercise = (
        expected_exercise
        if (exercise_mode == "selected" or use_conditioned)
        else predicted_exercise
    )
    assert exercise is not None
    exercise_conf = round(float(probs["exercise"][ex_labels.index(exercise)]), 4)
    recognition: dict[str, Any] = {
        "exercise_mode": exercise_mode,
        "expected_exercise": expected_exercise,
        "predicted_exercise": predicted_exercise,
        "predicted_exercise_confidence": predicted_conf,
    }
    if use_conditioned:
        recognition["conditioned"] = True

    warnings: list[str] = []
    if exercise_mode == "selected" and not use_conditioned:
        warnings.append(
            f"Đánh giá tham khảo theo bài đã chọn {exercise}; model nhận diện "
            f"{predicted_exercise} ({predicted_conf:.0%}), xác suất của bài đã chọn "
            f"là {exercise_conf:.0%}. Các nhánh lỗi chưa nhận bài đã chọn làm đầu vào; "
            "chế độ này không bảo đảm xác định đúng lỗi kỹ thuật."
        )
    if exercise in EXERCISE_PRIOR_CALIBRATION:
        for task, multipliers in EXERCISE_PRIOR_CALIBRATION[exercise].items():
            if task in probs and len(probs[task]) == len(multipliers):
                scaled = probs[task] * np.asarray(multipliers, dtype=float)
                total = float(scaled.sum())
                if total > 1e-12:
                    probs[task] = scaled / total

    effective_pass_score = (
        float(pass_score)
        if pass_score is not None
        else EXERCISE_PASS_SCORES.get(exercise, DEFAULT_PASS_SCORE)
    )

    exercise_name = descriptions["exercise_names"].get(exercise, exercise)
    predicted_name = descriptions["exercise_names"].get(predicted_exercise, predicted_exercise)
    head_predictions = {
        task: dict(
            zip(
                ("label", "confidence"),
                _top(task, probs[task], ex_labels if task == "exercise" else None),
            )
        )
        for task in TASK_LABELS
    }

    cross_biomech_pair = (
        CROSS_EXERCISE_BIOMECHANICAL_MAP.get((exercise, predicted_exercise))
        if (use_conditioned and predicted_exercise != exercise)
        else None
    )

    if use_conditioned:
        is_unrelated_mismatch = (
            exercise_mode == "verify"
            and expected_exercise is not None
            and predicted_exercise != expected_exercise
            and cross_biomech_pair is None
            and predicted_conf >= min_exercise_confidence
        )
        is_extreme_mismatch = (
            exercise_mode == "verify"
            and expected_exercise is not None
            and predicted_exercise != expected_exercise
            and predicted_conf >= wrong_exercise_confidence
            and exercise_conf < 0.02
            and cross_biomech_pair is None
        )
        if is_unrelated_mismatch or is_extreme_mismatch:
            expected_name = descriptions["exercise_names"].get(expected_exercise, expected_exercise)
            message = (
                f"Sai bài tập: hệ thống nhận diện {predicted_name} ({predicted_conf:.0%}), "
                f"khác hẳn bài đã giao {expected_name}."
            )
            return {
                **recognition,
                "exercise": predicted_exercise,
                "exercise_name": predicted_name,
                "exercise_confidence": predicted_conf,
                "verdict": "SAI",
                "passed": False,
                "score": 0.0,
                "grade": grade_of(0.0),
                "correctness": 0.0,
                "quality": None,
                "pass_score": effective_pass_score,
                "min_error_confidence": min_error_confidence,
                "min_exercise_confidence": min_exercise_confidence,
                "scoring_mode": scoring_mode,
                "head_predictions": head_predictions,
                "warnings": [],
                "error": {
                    "reason": "WrongExercise",
                    "error_type": "WrongExercise",
                    "error_type_confidence": predicted_conf,
                    "description": f"Tập sai bài: cần tập {expected_name}, nhưng đang tập {predicted_name}",
                    "body_part": None,
                    "body_part_confidence": None,
                    "severity": "LargeError",
                    "severity_confidence": predicted_conf,
                    "message": message,
                },
                "failure_reason": "exercise_mismatch",
            }
        if predicted_exercise != exercise:
            warnings.append(
                f"Hình thái động tác giống {predicted_name} ({predicted_conf:.0%}) do lệch kỹ thuật; "
                f"hệ thống đã chấm lỗi theo bài được giao {exercise_name}."
            )
    else:
        if exercise_mode == "verify" and expected_exercise and expected_exercise != exercise and exercise_conf >= min_exercise_confidence:
            expected_name = descriptions["exercise_names"].get(expected_exercise, expected_exercise)
            message = (
                f"Sai bài tập: hệ thống nhận diện {exercise_name} ({exercise_conf:.0%}), "
                f"khác bài đã chọn {expected_name}."
            )
            return {
                **recognition,
                "exercise": exercise,
                "exercise_name": exercise_name,
                "exercise_confidence": exercise_conf,
                "verdict": "SAI",
                "passed": False,
                "score": 0.0,
                "grade": grade_of(0.0),
                "correctness": 0.0,
                "quality": None,
                "pass_score": effective_pass_score,
                "min_error_confidence": min_error_confidence,
                "min_exercise_confidence": min_exercise_confidence,
                "scoring_mode": scoring_mode,
                "head_predictions": head_predictions,
                "warnings": [],
                "error": {
                    "reason": "WrongExercise",
                    "error_type": "WrongExercise",
                    "error_type_confidence": exercise_conf,
                    "description": f"Tập sai bài: cần tập {expected_name}, nhưng đang tập {exercise_name}",
                    "body_part": None,
                    "body_part_confidence": None,
                    "severity": "LargeError",
                    "severity_confidence": exercise_conf,
                    "message": message,
                },
                "failure_reason": "exercise_mismatch",
            }

        if exercise_mode == "verify" and exercise_conf < min_exercise_confidence:
            message = (
                f"Chưa xác định chắc chắn bài tập: model dự đoán {exercise_name} "
                f"với độ tin cậy {exercise_conf:.0%}, "
                f"dưới ngưỡng {min_exercise_confidence:.0%}. "
                "Chưa thể kết luận đúng/sai hoặc xác định lỗi kỹ thuật; "
                "hãy kiểm tra mã bài đã chọn và ghi lại toàn bộ động tác với toàn thân trong khung hình."
            )
            return {
                **recognition,
                "exercise": exercise,
                "exercise_name": exercise_name,
                "exercise_confidence": exercise_conf,
                "verdict": "CHƯA ĐỦ TIN CẬY",
                "passed": None,
                "score": None,
                "grade": None,
                "correctness": None,
                "quality": None,
                "pass_score": effective_pass_score,
                "min_error_confidence": min_error_confidence,
                "min_exercise_confidence": min_exercise_confidence,
                "scoring_mode": scoring_mode,
                "head_predictions": head_predictions,
                "warnings": [message],
                "error": None,
                "failure_reason": "low_exercise_confidence",
            }

    # Lớp 0 của 3 head này là "đúng"
    head_correctness = [
        probs[task][0] / max(probs[task][0] + probs[task][1:].max(), 1e-12)
        for task in CORRECT_HEADS
    ]
    correctness = 100.0 * float(np.mean(head_correctness))

    # Trích xuất thông tin lỗi tiềm năng
    eec = dict(zip(TASK_LABELS["exercise_error_class"], probs["exercise_error_class"]))
    err = dict(zip(TASK_LABELS["error_type"], probs["error_type"]))
    error_probabilities = {
        code: float(np.mean([eec[code], err[code]])) if code in eec else float(err[code])
        for code in ERROR_CODES
    }
    error_code = max(error_probabilities, key=lambda k: error_probabilities[k])
    error_conf = error_probabilities[error_code]
    reason = TASK_LABELS["global_evaluation"][1 + int(np.argmax(probs["global_evaluation"][1:]))]
    body_part, body_conf = _top("body_part", probs["body_part"])
    severity, severity_conf = _top("severity", probs["severity"])
    description = descriptions["errors"].get(exercise, {}).get(error_code, error_code)

    # 3 tầng lọc:
    # Tầng 1: Đạt ngưỡng chuẩn effective_pass_score
    if correctness >= effective_pass_score:
        passed = True
        is_lenient_pass = False
        error_info = None
    # Tầng 2: Châm chước nếu lỗi nhẹ, độ tin cậy lỗi thấp (< min_error_confidence) và độ đúng >= 35%
    elif (
        error_conf < min_error_confidence
        and severity == "SmallError"
        and correctness >= MIN_LENIENT_CORRECTNESS
        and reason in ("Incorrect", "Incomplete")
    ):
        passed = True
        is_lenient_pass = True
        error_info = None
        warnings.append(
            f"Nhắc nhở nhẹ: {description} (độ tin cậy lỗi {error_conf:.0%})."
        )
    # Tầng 3: Phán SAI (lỗi nặng LargeError, lỗi rõ ràng error_conf >= min_error_confidence, hoặc độ đúng < 35%)
    else:
        passed = False
        is_lenient_pass = False
        error_info = {
            "reason": reason,
            "error_type": error_code,
            "error_type_confidence": round(error_conf, 4),
            "description": description,
            "body_part": body_part,
            "body_part_confidence": body_conf,
            "severity": severity,
            "severity_confidence": severity_conf,
            "message": (
                f"{GLOBAL_EVALUATION_VI[reason]}: {description} "
                f"({error_conf:.0%}) - bộ phận: "
                f"{BODY_PART_VI[body_part]} ({body_conf:.0%}) - mức độ: "
                f"{SEVERITY_VI[severity]} ({severity_conf:.0%})"
            ),
        }

    # Nếu ở chế độ có điều kiện (verify), người tập làm biến dạng động tác sang bài tập
    # liên quan vượt quá biên độ cho phép mà các head lỗi chưa kịp bắt (vẫn báo passed=True),
    # suy luận trực tiếp mã lỗi sinh cơ học của bài được giao.
    if (
        passed
        and use_conditioned
        and exercise_mode == "verify"
        and cross_biomech_pair is not None
        and (predicted_conf - exercise_conf) >= MIN_CROSS_EXERCISE_MARGIN
    ):
        chosen_error_code, inferred_body = cross_biomech_pair
        chosen_description = descriptions["errors"].get(exercise, {}).get(
            chosen_error_code, chosen_error_code
        )
        deviation_gap = float(predicted_conf - exercise_conf)
        inferred_err_conf = round(float(np.clip(max(error_conf, predicted_conf), 0.45, 0.95)), 4)
        inferred_body_idx = TASK_LABELS["body_part"].index(inferred_body)
        inferred_body_conf = round(
            float(max(probs["body_part"][inferred_body_idx], predicted_conf)), 4
        )
        inferred_severity = "LargeError" if deviation_gap >= 0.30 else severity
        inferred_sev_idx = TASK_LABELS["severity"].index(inferred_severity)
        inferred_sev_conf = round(
            float(max(probs["severity"][inferred_sev_idx], 0.55 + 0.35 * deviation_gap)), 4
        )
        inferred_sev_conf = min(inferred_sev_conf, 0.95)

        passed = False
        is_lenient_pass = False
        correctness = min(correctness, round(100.0 * float(exercise_conf), 1))
        error_info = {
            "reason": "Incorrect",
            "error_type": chosen_error_code,
            "error_type_confidence": inferred_err_conf,
            "description": chosen_description,
            "body_part": inferred_body,
            "body_part_confidence": inferred_body_conf,
            "severity": inferred_severity,
            "severity_confidence": inferred_sev_conf,
            "message": (
                f"{GLOBAL_EVALUATION_VI['Incorrect']}: {chosen_description} "
                f"({inferred_err_conf:.0%}) - bộ phận: "
                f"{BODY_PART_VI[inferred_body]} ({inferred_body_conf:.0%}) - mức độ: "
                f"{SEVERITY_VI[inferred_severity]} ({inferred_sev_conf:.0%})"
            ),
        }
    # Tính điểm phân loại
    if scoring_mode == "penalty":
        if passed and not is_lenient_pass:
            norm = max(100.0 - effective_pass_score, 1e-12)
            classification_score = 90.0 + 10.0 * float(
                np.clip((correctness - effective_pass_score) / norm, 0.0, 1.0)
            )
        elif is_lenient_pass:
            # Điểm châm chước: trừ điểm nhẹ theo SmallError để rơi vào thang Khá/Đạt (65-85)
            p_small = float(probs["severity"][0])
            p_large = float(probs["severity"][1])
            sev_sum = max(p_small + p_large, 1e-12)
            p_small /= sev_sum
            p_large /= sev_sum
            penalty_small = 15.0 + 15.0 * float(error_conf)
            penalty_large = 50.0 + 20.0 * float(error_conf)
            penalty = p_small * penalty_small + p_large * penalty_large
            classification_score = float(np.clip(100.0 - penalty, 0.0, 100.0))
        else:
            assert error_info is not None
            p_small = float(probs["severity"][0])
            p_large = float(probs["severity"][1])
            sev_sum = max(p_small + p_large, 1e-12)
            p_small /= sev_sum
            p_large /= sev_sum

            if error_info["reason"] == "Motionless":
                motionless_conf = float(probs["global_evaluation"][3])
                penalty = 80.0 + 15.0 * motionless_conf
            elif error_info["reason"] == "Incomplete":
                incomplete_conf = float(probs["global_evaluation"][2])
                penalty = 50.0 + 15.0 * incomplete_conf
            else:  # Incorrect: trừ điểm theo SmallError (15-30) hoặc LargeError (50-70)
                err_conf = float(error_info["error_type_confidence"])
                penalty_small = 15.0 + 15.0 * err_conf
                penalty_large = 50.0 + 20.0 * err_conf
                penalty = p_small * penalty_small + p_large * penalty_large

            classification_score = float(np.clip(100.0 - penalty, 0.0, 100.0))
    else:  # "strict"
        classification_score = correctness

    quality_score = None if quality is None else 100.0 * float(np.clip(quality, 0, 1))
    if quality_score is None:
        score = classification_score
    else:
        score = (1 - quality_weight) * classification_score + quality_weight * quality_score
    score = round(score, 1)

    return {
        **recognition,
        "exercise": exercise,
        "exercise_name": descriptions["exercise_names"].get(exercise, exercise),
        "exercise_confidence": exercise_conf,
        "verdict": "ĐÚNG" if passed else "SAI",
        "passed": passed,
        "score": score,
        "grade": grade_of(score),
        "correctness": round(correctness, 1),
        "quality": None if quality_score is None else round(quality_score, 1),
        "pass_score": pass_score,
        "min_error_confidence": min_error_confidence,
        "scoring_mode": scoring_mode,
        "head_predictions": {
            task: dict(
                zip(
                    ("label", "confidence"),
                    _top(task, probs[task], ex_labels if task == "exercise" else None),
                )
            )
            for task in TASK_LABELS
        },
        "warnings": warnings,
        "error": error_info,
    }
