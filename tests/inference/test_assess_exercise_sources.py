"""Chọn nguồn webcam/file video và chế độ tách lần tập trong ``assess_exercise.run``."""

from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

import numpy as np

from scripts import assess_exercise


class _FakeCapture:
    """Nguồn video giả: trả về ``frames`` ảnh đen rồi hết."""

    def __init__(self, frames: int = 0, opened: bool = True) -> None:
        self.frames, self.opened = frames, opened

    def isOpened(self) -> bool:
        return self.opened

    def set(self, *_args) -> bool:
        return True

    def get(self, _prop) -> float:
        return 0.0

    def read(self):
        if self.frames == 0:
            return False, None
        self.frames -= 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self) -> None:
        pass


class TestSourceSelection(unittest.TestCase):
    def _run(self, *argv: str, frames: int = 0, opened: bool = True):
        """Chạy ``run`` không cần model, MediaPipe hay camera thật."""
        args = assess_exercise.build_arg_parser().parse_args([*argv, "--no-display"])
        lengths: list[int] = []

        def evaluate(recorder, *_args):
            lengths.append(len(recorder))
            return {"skipped": "giả lập"}

        detector = mock.Mock(state="idle", **{"update.return_value": None})
        with (
            mock.patch.object(assess_exercise, "load_model"),
            mock.patch.object(assess_exercise, "load_descriptions"),
            mock.patch.object(assess_exercise, "print_attempt"),
            mock.patch.object(assess_exercise, "evaluate_attempt", side_effect=evaluate),
            mock.patch.object(assess_exercise, "usable_kinect_frame", return_value=np.zeros((25, 3))),
            mock.patch.object(assess_exercise.mp.solutions.pose, "Pose"),
            mock.patch.object(assess_exercise.cv2, "destroyAllWindows"),
            mock.patch.object(
                assess_exercise.cv2, "VideoCapture", return_value=_FakeCapture(frames, opened)
            ) as capture,
            mock.patch.object(assess_exercise, "AutoAttemptDetector", return_value=detector) as auto,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = assess_exercise.run(args)
        opened_source = capture.call_args.args[0] if capture.called else None
        return code, opened_source, auto.called, lengths

    def test_default_source_is_first_webcam_with_auto_capture(self) -> None:
        self.assertEqual(self._run(), (0, 0, True, []))

    def test_numeric_source_selects_that_webcam(self) -> None:
        self.assertEqual(self._run("--source", "1"), (0, 1, True, []))

    def test_video_file_is_split_into_attempts_by_default(self) -> None:
        code, source, auto, _ = self._run("--source", "attempt.mp4")
        self.assertEqual((code, source, auto), (0, "attempt.mp4", True))

    def test_video_without_detected_attempt_is_assessed_as_a_whole(self) -> None:
        self.assertEqual(self._run("--source", "attempt.mp4", frames=5)[3], [5])

    def test_clip_mode_assesses_whole_video_once_without_detector(self) -> None:
        result = self._run("--source", "attempt.mp4", "--video-mode", "clip", frames=5)
        self.assertEqual(result, (0, "attempt.mp4", False, [5]))

    def test_webcam_and_video_modes_do_not_affect_each_other(self) -> None:
        self.assertTrue(self._run("--source", "0", "--video-mode", "clip")[2])
        self.assertTrue(self._run("--source", "attempt.mp4", "--webcam-mode", "manual")[2])

    def test_manual_webcam_needs_a_window(self) -> None:
        self.assertEqual(self._run("--webcam-mode", "manual"), (2, None, False, []))

    def test_unavailable_source_returns_error(self) -> None:
        self.assertEqual(self._run("--source", "missing.mp4", opened=False)[0], 1)


if __name__ == "__main__":
    unittest.main()
