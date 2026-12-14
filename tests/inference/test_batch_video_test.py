import csv
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from test_all_videos import (  # noqa: E402
    build_table_rows,
    discover_videos,
    find_latest_model,
    infer_expected_exercise,
    make_model_slug,
    render_markdown_report,
    resolve_model_path,
    summarize_rows,
    write_csv_report,
)


class TestBatchVideoScript(unittest.TestCase):
    def test_discover_videos_and_malformed_mp4_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ELK").mkdir()
            (root / "RTK").mkdir()
            v1 = root / "ELK" / "ELK-Danh01-happyCase-v11.-v14mp4"
            v2 = root / "RTK" / "RTK-Danh02.mp4"
            ignored = root / "ELK" / "notes.txt"
            v1.write_bytes(b"fake")
            v2.write_bytes(b"fake")
            ignored.write_text("ignore", encoding="utf-8")

            found = discover_videos(root)
            self.assertEqual(found, [v1, v2])

            filtered = discover_videos(root, allowed_exercises={"RTK"})
            self.assertEqual(filtered, [v2])

    def test_infer_expected_exercise_from_folder_and_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SFE").mkdir()
            nested = root / "SFE" / "clip01.mp4"
            nested.write_bytes(b"fake")
            self.assertEqual(infer_expected_exercise(nested, root), "SFE")

            flat = root / "CTK-stand-01.mp4"
            flat.write_bytes(b"fake")
            self.assertEqual(infer_expected_exercise(flat, root), "CTK")

            removed = root / "SAL-stand-01.mp4"
            removed.write_bytes(b"fake")
            self.assertIsNone(infer_expected_exercise(removed, root))

            unknown = root / "random_video.mp4"
            unknown.write_bytes(b"fake")
            self.assertIsNone(infer_expected_exercise(unknown, root))

    def test_find_latest_model_and_resolve_shorthand(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            artifacts = project / "artifacts"
            (artifacts / "Model v9").mkdir(parents=True)
            (artifacts / "Model v15").mkdir(parents=True)
            ckpt9 = artifacts / "Model v9" / "best_model.pt"
            ckpt15 = artifacts / "Model v15" / "best_model.pt"
            ckpt9.write_bytes(b"v9")
            ckpt15.write_bytes(b"v15")

            self.assertEqual(find_latest_model(artifacts), ckpt15)
            self.assertEqual(resolve_model_path("Model v9", project), ckpt9.resolve())
            self.assertEqual(make_model_slug(ckpt15), "Model_v15")

    def test_build_rows_summary_markdown_and_csv(self):
        records = [
            {
                "video_name": "ELK-01.mp4",
                "relative_path": "ELK/ELK-01.mp4",
                "expected_exercise": "ELK",
                "processing_seconds": 1.2,
                "attempts": [
                    {
                        "duration_seconds": 8.5,
                        "visible_ratio": 0.98,
                        "assessment": {
                            "predicted_exercise": "ELK",
                            "predicted_exercise_confidence": 0.95,
                            "exercise": "ELK",
                            "exercise_confidence": 0.95,
                            "verdict": "ĐÚNG",
                            "passed": True,
                            "score": 92.4,
                            "grade": "Tốt",
                            "correctness": 88.0,
                            "quality": 90.0,
                            "head_predictions": {
                                "global_evaluation": {"label": "Correct", "confidence": 0.91},
                                "error_type": {"label": "none", "confidence": 0.93},
                            },
                            "warnings": [],
                            "error": None,
                        },
                    }
                ],
            },
            {
                "video_name": "RTK-err.mp4",
                "relative_path": "RTK/RTK-err.mp4",
                "expected_exercise": "RTK",
                "processing_seconds": 1.4,
                "attempts": [
                    {
                        "duration_seconds": 7.0,
                        "visible_ratio": 1.0,
                        "assessment": {
                            "predicted_exercise": "RTK",
                            "predicted_exercise_confidence": 0.90,
                            "exercise": "RTK",
                            "exercise_confidence": 0.90,
                            "verdict": "SAI",
                            "passed": False,
                            "score": 45.0,
                            "grade": "Chưa đạt",
                            "correctness": 20.0,
                            "quality": 60.0,
                            "head_predictions": {
                                "global_evaluation": {"label": "Incorrect", "confidence": 0.8},
                                "error_type": {"label": "Error2", "confidence": 0.75},
                            },
                            "warnings": [],
                            "error": {
                                "reason": "Incorrect",
                                "error_type": "Error2",
                                "error_type_confidence": 0.75,
                                "description": "Mức xoay thân chưa đủ",
                                "body_part": "Spine",
                                "body_part_confidence": 0.85,
                                "severity": "LargeError",
                                "severity_confidence": 0.8,
                                "message": "Sai động tác: Mức xoay thân chưa đủ (75%)",
                            },
                        },
                    }
                ],
            },
            {
                "video_name": "SFE-short.mp4",
                "relative_path": "SFE/SFE-short.mp4",
                "expected_exercise": "SFE",
                "processing_seconds": 0.5,
                "attempts": [
                    {
                        "duration_seconds": 1.8,
                        "visible_ratio": 1.0,
                        "skipped": "Lần tập quá ngắn (< 3 giây)",
                    }
                ],
            },
        ]

        rows = build_table_rows(records)
        self.assertEqual(len(rows), 3)
        summary = summarize_rows(records, rows)
        self.assertEqual(summary["overall"]["total_videos"], 3)
        self.assertEqual(summary["overall"]["correct"], 1)
        self.assertEqual(summary["overall"]["incorrect"], 1)
        self.assertEqual(summary["overall"]["skipped"], 1)
        self.assertAlmostEqual(summary["overall"]["mean_score"], 68.7, places=1)

        md = render_markdown_report(
            metadata={
                "model_label": "Model v15",
                "model_path": "artifacts/Model v15/best_model.pt",
                "input_dim": 14,
                "exercise_conditioned": True,
                "video_dir": "video_test",
                "timestamp": "2026-12-06 17:00:00",
                "elapsed_seconds": 3.1,
                "video_mode": "clip",
                "exercise_mode": "verify",
                "scoring_mode": "penalty",
                "pass_score": 40.0,
                "min_error_confidence": 0.4,
                "quality_weight": 0.3,
            },
            summary=summary,
            rows=rows,
        )
        self.assertIn("`ELK-01.mp4`", md)
        self.assertIn("Error2 (75%)", md)
        self.assertIn("Lần tập quá ngắn (< 3 giây)", md)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "out.csv"
            write_csv_report(csv_path, rows)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                parsed = list(csv.reader(f))
            self.assertEqual(len(parsed), 4)
            self.assertEqual(parsed[1][2], "ELK-01.mp4")
            self.assertEqual(parsed[2][17], "Error2")


if __name__ == "__main__":
    unittest.main()
