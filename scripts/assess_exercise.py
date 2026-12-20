#!/usr/bin/env python3
"""Test một lần tập vật lý trị liệu bằng model đã train.

Webcam: tự nhận biết một lần tập từ tư thế giữ yên rồi trở về tư thế đó.
Chế độ --webcam-mode manual dùng SPACE để bắt đầu/kết thúc. Video: cả video là một lần tập.

    python scripts/assess_exercise.py --source 0 --exercise CTK
    python scripts/assess_exercise.py --source video.mp4 --exercise ELK --no-display
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.inference.assessment import (  # noqa: E402
    DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE,
    DEFAULT_MIN_ERROR_CONFIDENCE,
    DEFAULT_PASS_SCORE,
    LEGACY_8_EXERCISE_LABELS,
    TASK_LABELS,
    apply_motionless_guard,
    assess,
    load_descriptions,
)
from rehab_mtl.features.angles import transform_kinect_sequence_to_angles  # noqa: E402
from rehab_mtl.inference.attempt_detector import (  # noqa: E402
    MIN_MOTION_AMPLITUDE,
    AutoAttemptDetector,
    motion_amplitude,
)
from rehab_mtl.inference.mediapipe_to_kinect import (  # noqa: E402
    DEFAULT_CAMERA_PITCH_DEG,
    KERAAL_FPS,
    KIMORE_FPS,
)
from rehab_mtl.inference.predictor import load_model, predict  # noqa: E402
from rehab_mtl.inference.recorder import SkeletonRecorder, usable_kinect_frame  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

WINDOW_NAME = "Physical Therapy Assessment"
COUNTDOWN_SECONDS = 3.0
MIN_CLIP_SECONDS = 3.0
MIN_VISIBLE_RATIO = 0.7
# Webcam hay mất khớp cổ tay/khuỷu khi tay đi ngang thân (RTK); 1 giây nội suy
# tuyến tính vẫn giữ được hình dạng động tác mà cứu được nhiều lần tập hơn 0.5 giây.
MAX_INTERPOLATION_GAP_SECONDS = 1.0


def _default_model_path() -> Path:
    for name in ("Model v21", "Model v20", "Model v19", "Model v18", "Model v17", "Model v16", "Model v15"):
        candidate = PROJECT_ROOT / "artifacts" / name / "best_model.pt"
        if candidate.is_file():
            return candidate
    return PROJECT_ROOT / "artifacts" / "Model v20" / "best_model.pt"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Đánh giá một lần tập vật lý trị liệu từ webcam/video bằng model đã train."
    )
    parser.add_argument("--source", default="0", help="Chỉ số webcam hoặc file video")
    parser.add_argument(
        "--webcam-mode",
        choices=("auto", "manual"),
        default="auto",
        help="Chế độ webcam: tự phát hiện một lần tập (mặc định) hoặc dùng SPACE",
    )
    parser.add_argument(
        "--video-mode",
        choices=("clip", "auto"),
        default="auto",
        help="Chế độ file video: 'auto' tự tách nhiều lần tập (mặc định), 'clip' coi cả video là 1 lần tập",
    )
    parser.add_argument(
        "--exercise",
        choices=TASK_LABELS["exercise"],
        help="Bài người tập được giao (CTK, ELK, RTK, SFE); dùng cùng --exercise-mode verify/selected",
    )
    parser.add_argument(
        "--exercise-mode",
        choices=("verify", "selected"),
        default="verify",
        help="verify: kiểm tra nhận diện bài (mặc định); selected: đánh giá tham khảo theo --exercise dù nhận diện khác",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=_default_model_path(),
    )
    parser.add_argument(
        "--wrong-exercise-confidence",
        type=float,
        default=DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE,
        help="Ngưỡng nhận diện bài khác để báo WrongExercise trên model Exercise-Conditioned (mặc định: 0.88)",
    )
    parser.add_argument(
        "--pass-score",
        type=float,
        default=None,
        help="Ngưỡng độ đúng (0-100); bỏ trống để dùng ngưỡng mặc định theo từng bài tập",
    )
    parser.add_argument(
        "--min-error-confidence",
        type=float,
        default=DEFAULT_MIN_ERROR_CONFIDENCE,
        help="Ngưỡng độ tin cậy lỗi để bắt lỗi SAI khi độ đúng dưới pass-score (mặc định: 0.40)",
    )
    parser.add_argument(
        "--quality-weight",
        type=float,
        default=0.0,
        help=(
            "Tỉ trọng head quality KiMoRe trong điểm cuối (mặc định: 0 - head quality "
            "chưa phân biệt được đúng/sai trên video webcam)"
        ),
    )
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=MAX_INTERPOLATION_GAP_SECONDS,
        help="Khoảng mất khớp dài nhất được nội suy trong một lần tập (giây)",
    )
    parser.add_argument(
        "--min-motion",
        type=float,
        default=MIN_MOTION_AMPLITUDE,
        help=(
            "Biên độ cử động tối thiểu (chiều dài thân); thấp hơn thì phán SAI - "
            "Không có chuyển động. Đặt 0 để tắt"
        ),
    )
    parser.add_argument(
        "--scoring-mode",
        choices=("penalty", "strict"),
        default="penalty",
        help="Chế độ tính điểm: 'penalty' (trừ điểm theo mức độ lỗi, mặc định) hoặc 'strict' (theo xác suất độ đúng)",
    )
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument(
        "--camera-pitch",
        type=float,
        default=DEFAULT_CAMERA_PITCH_DEG,
        help="Góc quay XYZ (độ); không đổi 12 góc 3D của model hiện tại",
    )
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--report", type=Path, help="Lưu kết quả các lần tập ra file JSON")
    parser.add_argument("--no-display", action="store_true")
    return parser


def evaluate_attempt(recorder, model, args, descriptions) -> dict[str, Any]:
    total = len(recorder)
    visible_ratio = recorder.visible_frames / total if total else 0.0
    attempt: dict[str, Any] = {
        "duration_seconds": round(recorder.duration, 2),
        "visible_ratio": round(visible_ratio, 3),
    }
    if recorder.duration < MIN_CLIP_SECONDS:
        attempt["skipped"] = f"Lần tập quá ngắn (< {MIN_CLIP_SECONDS:g} giây)"
        return attempt
    if visible_ratio < MIN_VISIBLE_RATIO:
        attempt["skipped"] = (
            f"Chỉ thấy đủ khớp ở {visible_ratio:.0%} số frame; "
            "hãy để camera thấy toàn thân và ghi lại"
        )
        return attempt
    amplitude = motion_amplitude(np.stack(recorder.frames)) if total else 0.0
    attempt["motion_amplitude"] = round(amplitude, 3)
    try:
        if model.input_dim != 75:
            # Cùng thứ tự với Dataset lúc train: XYZ -> góc -> 90 frame.
            # Chỉ nội suy XYZ để lấp frame mất, không lấy mẫu lại ở 10/30 FPS.
            xyz = recorder.sequence_for_angles(
                max_gap_seconds=getattr(args, "max_gap_seconds", MAX_INTERPOLATION_GAP_SECONDS)
            )
            xyz = xyz - xyz[0, 0].copy()
            features = transform_kinect_sequence_to_angles(xyz, target_length=90)[:, :model.input_dim]
            if features.shape != (90, model.input_dim) or not np.isfinite(features).all():
                raise ValueError("Chuỗi góc đầu vào không hợp lệ")
            probabilities, quality = predict(
                model,
                features,
                expected_exercise=args.exercise,
            )
        else:
            # Giữ cách dự đoán của checkpoint tọa độ cũ.
            keraal_sequence = recorder.sequence(KERAAL_FPS)
            kimore_sequence = recorder.sequence(KIMORE_FPS)
            probabilities, quality = predict(
                model,
                keraal_sequence,
                kimore_sequence,
                expected_exercise=args.exercise,
            )
    except ValueError as error:
        attempt["skipped"] = str(error)
        return attempt

    is_conditioned_eval = bool(
        getattr(model, "exercise_conditioned", False) and args.exercise is not None
    )
    result = assess(
        probabilities,
        quality if args.quality_weight > 0 else None,
        expected_exercise=args.exercise,
        exercise_mode=args.exercise_mode,
        conditioned=is_conditioned_eval,
        wrong_exercise_confidence=args.wrong_exercise_confidence,
        pass_score=args.pass_score,
        min_error_confidence=args.min_error_confidence,
        quality_weight=args.quality_weight,
        scoring_mode=args.scoring_mode,
        descriptions=descriptions,
    )
    attempt["assessment"] = apply_motionless_guard(
        result, amplitude, getattr(args, "min_motion", MIN_MOTION_AMPLITUDE)
    )
    return attempt


def print_attempt(number: int, attempt: dict[str, Any]) -> None:
    print("-" * 72)
    print(f"Lần {number}: {attempt['duration_seconds']} giây")
    if "skipped" in attempt:
        print(f"  Bỏ qua: {attempt['skipped']}")
        return
    result = attempt["assessment"]
    if result["passed"] is None:
        print(
            f"  Model đoán: {result['exercise_name']} "
            f"(độ tin cậy {result['exercise_confidence']:.0%})"
        )
        print(f"  Kết quả : {result['verdict']}")
        for warning in result["warnings"]:
            print(f"  Lý do   : {warning}")
        return
    if result.get("conditioned"):
        print(f"  Bài giao: {result['exercise_name']}")
        print(
            f"  Nhận diện chuyển động: {result['predicted_exercise']} "
            f"({result['predicted_exercise_confidence']:.0%}); "
            f"xác suất khớp bài giao {result['exercise_confidence']:.0%}"
        )
    elif result.get("exercise_mode") == "selected":
        print(f"  Bài chọn: {result['exercise_name']} (đánh giá tham khảo)")
        print(
            f"  Model đoán: {result['predicted_exercise']} "
            f"({result['predicted_exercise_confidence']:.0%}); "
            f"xác suất bài đã chọn {result['exercise_confidence']:.0%}"
        )
    else:
        print(
            f"  Bài tập : {result['exercise_name']} "
            f"(độ tin cậy {result['exercise_confidence']:.0%})"
        )
    detail = f"độ đúng {result['correctness']}"
    if result["quality"] is not None:
        detail += f", chất lượng {result['quality']}"
    print(
        f"  Kết quả : {result['verdict']} - {result['score']}/100 "
        f"({result['grade']}) [{detail}]"
    )
    if result["error"]:
        print(f"  Sai ở   : {result['error']['message']}")
    for warning in result["warnings"]:
        print(f"  Cảnh báo: {warning}")


def overlay_lines(state, recorder, last_attempt, now, countdown_end, is_webcam, auto_mode):
    # OpenCV không vẽ được chữ có dấu nên dùng tiếng Anh
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if state == "recording":
        instruction = "Return to start pose" if auto_mode else "SPACE to stop"
        lines.append((f"RECORDING {recorder.duration:4.1f}s | {instruction}", (0, 0, 255)))
    elif state == "countdown":
        lines.append((f"Get ready... {max(0.0, countdown_end - now):.1f}", (0, 255, 255)))
    elif state == "ready":
        lines.append(("Hold still to get ready", (0, 255, 255)))
    elif state == "armed":
        lines.append(("READY | Move, then return to start pose", (0, 220, 0)))
    elif state == "cooldown":
        lines.append(("Result shown | Hold still for next attempt", (0, 255, 255)))
    if last_attempt and state != "recording":
        if "skipped" in last_attempt:
            lines.append(("Last attempt skipped", (0, 180, 255)))
        else:
            result = last_attempt["assessment"]
            if result["passed"] is None:
                lines.append(
                    (
                        f"NOT SCORED | selected {result.get('expected_exercise') or 'auto'} | "
                        f"predicted {result['exercise']} {result['exercise_confidence']:.0%}",
                        (0, 180, 255),
                    )
                )
            else:
                color = (0, 220, 0) if result["passed"] else (0, 0, 255)
                label = "CORRECT" if result["passed"] else "INCORRECT"
                if result.get("exercise_mode") == "selected" and not result.get("conditioned"):
                    label = "PROVISIONAL " + label
                    lines.append(
                        (
                            f"Selected {result['exercise']} | predicted "
                            f"{result['predicted_exercise']} "
                            f"{result['predicted_exercise_confidence']:.0%}",
                            (0, 180, 255),
                        )
                    )
                lines.append(
                    (f"{label} | Score {result['score']:.0f}/100 | {result['exercise']}", color)
                )
                error = result["error"]
                if error:
                    lines.append(
                        (
                            f"Error: {error['error_type']} | {error['body_part'] or 'N/A'} | "
                            f"{error['severity']}",
                            (0, 180, 255),
                        )
                    )
    if is_webcam:
        hint = "Auto capture" if auto_mode else (
            "SPACE: stop" if state == "recording" else "SPACE: start"
        )
        lines.append((f"{hint} | q: quit", (200, 200, 200)))
    return lines


def draw_panel(frame, lines) -> None:
    if not lines:
        return
    width = frame.shape[1]
    scale = max(0.45, min(0.7, width / 1280 * 0.7))
    thickness = 1 if width < 900 else 2
    line_height = int(32 * scale / 0.7)
    box_width = min(
        width - 16,
        max(
            cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
            for text, _ in lines
        )
        + 20,
    )
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (8, 8), (8 + box_width, 24 + line_height * len(lines)), (0, 0, 0), cv2.FILLED
    )
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for index, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (18, 8 + line_height * (index + 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def run(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    descriptions = load_descriptions()
    is_webcam = args.source.isdigit()
    auto_mode = (is_webcam and args.webcam_mode == "auto") or (
        not is_webcam and args.video_mode == "auto"
    )
    if is_webcam and not auto_mode and args.no_display:
        print("Chế độ manual cần cửa sổ hiển thị để nhận phím SPACE.")
        return 2
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        print(f"Không mở được nguồn video: {args.source}")
        return 1
    if not is_webcam and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    orient_meta = int(cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_META", -1)) or 0) if not is_webcam else 0
    orient_auto = bool(cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", -1))) if not is_webcam else True
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(model_complexity=1)
    pose_connections = list(mp.solutions.pose.POSE_CONNECTIONS)
    recorder = SkeletonRecorder(args.min_visibility, args.camera_pitch)
    fallback_recorder = (
        SkeletonRecorder(args.min_visibility, args.camera_pitch)
        if (not is_webcam and auto_mode)
        else None
    )
    detector = (
        AutoAttemptDetector(
            min_attempt_seconds=MIN_CLIP_SECONDS,
            max_attempt_seconds=args.max_seconds,
        )
        if auto_mode
        else None
    )

    if not args.no_display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    state = "idle" if (is_webcam or auto_mode) else "recording"
    countdown_end = 0.0
    attempts: list[dict[str, Any]] = []
    last_attempt: dict[str, Any] | None = None
    frame_index = 0

    def finish_attempt(skip_reason: str | None = None) -> None:
        nonlocal last_attempt
        if skip_reason:
            visible_ratio = recorder.visible_frames / len(recorder) if len(recorder) else 0.0
            last_attempt = {
                "duration_seconds": round(recorder.duration, 2),
                "visible_ratio": round(visible_ratio, 3),
                "skipped": skip_reason,
            }
        else:
            last_attempt = evaluate_attempt(recorder, model, args, descriptions)
        attempts.append(last_attempt)
        print_attempt(len(attempts), last_attempt)
        recorder.reset()

    if is_webcam:
        if auto_mode:
            print(
                "Giữ yên trước webcam khoảng 1 giây; tập và trở về tư thế "
                "ban đầu để tự chấm. Nhấn 'q' để thoát."
            )
        else:
            print("Nhấn SPACE để bắt đầu một lần tập, SPACE lần nữa để kết thúc, 'q' để thoát.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not orient_auto and orient_meta in (90, 180, 270):
                if orient_meta == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif orient_meta == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif orient_meta == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            now = time.monotonic() if is_webcam else frame_index / fps
            frame_index += 1
            # Dùng ảnh chưa lật để trái/phải đúng
            results: Any = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kinect_frame = usable_kinect_frame(
                results, args.min_visibility, args.camera_pitch
            )
            if fallback_recorder is not None:
                fallback_recorder.add_frame(now, kinect_frame)

            if detector is not None:
                was_recording = detector.state == "recording"
                event = detector.update(now, kinect_frame)
                if event == "start":
                    recorder.reset()
                    for frame_time, stored_frame in detector.consume_pre_roll():
                        recorder.add_frame(frame_time, stored_frame)
                elif was_recording:
                    recorder.add_frame(now, kinect_frame)
                if event == "end":
                    finish_attempt()
                elif event == "timeout":
                    finish_attempt("Chưa trở về tư thế ban đầu trước thời gian tối đa")
            else:
                if state == "countdown" and now >= countdown_end:
                    state = "recording"
                    recorder.reset()
                if state == "recording":
                    recorder.add_frame(now, kinect_frame)
                    if recorder.duration >= args.max_seconds:
                        finish_attempt()
                        if not is_webcam:
                            state = "done"
                            break
                        state = "idle"

            if args.no_display:
                continue
            pose_landmarks = getattr(results, "pose_landmarks", None)
            if pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, pose_landmarks, pose_connections
                )
            if is_webcam:
                frame = cv2.flip(frame, 1)  # lật như gương khi hiển thị
            draw_panel(
                frame,
                overlay_lines(
                    detector.state if detector is not None else state,
                    recorder,
                    last_attempt,
                    now,
                    countdown_end,
                    is_webcam,
                    auto_mode,
                ),
            )
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1 if is_webcam else max(1, int(1000 / fps))) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and is_webcam and not auto_mode:
                if state == "recording":
                    finish_attempt()
                    state = "idle"
                elif state == "idle":
                    state = "countdown"
                    countdown_end = now + COUNTDOWN_SECONDS
    except KeyboardInterrupt:
        print("Đã dừng theo yêu cầu.")
    finally:
        cap.release()
        pose.close()
        cv2.destroyAllWindows()

    if detector is not None and detector.state == "recording" and len(recorder):
        if is_webcam:
            finish_attempt("Lần tập chưa kết thúc khi đóng camera")
        else:
            finish_attempt()
    elif state == "recording" and len(recorder):
        finish_attempt()
    if fallback_recorder is not None and not attempts and len(fallback_recorder):
        last_attempt = evaluate_attempt(fallback_recorder, model, args, descriptions)
        attempts.append(last_attempt)
        print_attempt(len(attempts), last_attempt)

    assessed = [
        a["assessment"]
        for a in attempts
        if isinstance(a.get("assessment"), dict) and a["assessment"].get("passed") is not None
    ]
    print("=" * 72)
    print(
        f"TỔNG KẾT: {len(attempts)} lần tập, chấm được {len(assessed)}, "
        f"ĐÚNG {sum(bool(r['passed']) for r in assessed)}"
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(attempts, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã lưu kết quả: {args.report}")
    return 0


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.exercise_mode == "selected" and args.exercise is None:
        parser.error("--exercise-mode selected cần --exercise")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
