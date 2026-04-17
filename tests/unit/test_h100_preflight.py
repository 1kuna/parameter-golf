from __future__ import annotations

import unittest
from pathlib import Path

from src.h100_preflight import build_arg_parser, build_torchrun_command, parse_final_metrics, _smoke_env


class H100PreflightTests(unittest.TestCase):
    def test_parse_final_metrics_extracts_expected_values(self) -> None:
        log_text = """
step:2/2 val_loss:4.1000 val_bpb:2.4200 train_time:100ms step_avg:50.00ms lr_scale:1.000000
Total submission size int8+zlib: 3948542 bytes
final_int8_zlib_roundtrip_exact val_loss:4.09068446 val_bpb:2.41866003
"""

        result = parse_final_metrics(log_text)

        self.assertAlmostEqual(result.final_bpb, 2.41866003)
        self.assertAlmostEqual(result.step_avg_ms or 0.0, 50.0)
        self.assertEqual(result.total_submission_size_bytes, 3_948_542)

    def test_parse_final_metrics_requires_final_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing final_int8_zlib_roundtrip_exact line"):
            parse_final_metrics("step:1/1 train_loss:1.0")

    def test_build_torchrun_command_uses_requested_world_size(self) -> None:
        args = build_arg_parser().parse_args([])

        command = build_torchrun_command(
            args,
            spec=type("Spec", (), {"name": "baseline", "nproc_per_node": 8, "use_cmod": False})(),
        )

        self.assertEqual(command, ["torchrun", "--standalone", "--nproc_per_node=8", "train_gpt.py"])

    def test_smoke_env_sets_cmod_knobs_only_for_cmod_runs(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([])
        args.data_path = Path("/tmp/data")
        args.tokenizer_path = Path("/tmp/tokenizer.model")

        baseline_env = _smoke_env(
            args,
            spec=type("Spec", (), {"name": "baseline", "nproc_per_node": 1, "use_cmod": False})(),
            run_id="baseline_test",
        )
        cmod_env = _smoke_env(
            args,
            spec=type("Spec", (), {"name": "cmod", "nproc_per_node": 8, "use_cmod": True})(),
            run_id="cmod_test",
        )

        self.assertNotIn("USE_CMOD", baseline_env)
        self.assertEqual(cmod_env["USE_CMOD"], "1")
        self.assertEqual(cmod_env["CMOD_CHUNK_SIZE"], "32")
        self.assertEqual(cmod_env["CMOD_RECURRENCE_TYPE"], "gru")


if __name__ == "__main__":
    unittest.main()
