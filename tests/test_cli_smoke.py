from __future__ import annotations

import argparse
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cissa_tool.cli import _cmd_run, _print_dry_run
from cissa_tool.domain.models import RunExecution

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CliSmokeTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "cissa_tool.cli", *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )

    def test_help_shows_renamed_commands(self) -> None:
        proc = self._run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("run", proc.stdout)
        self.assertIn("results", proc.stdout)
        self.assertIn("summary", proc.stdout)

    def test_legacy_commands_are_rejected(self) -> None:
        for command in ("scan", "runs", "report"):
            proc = self._run_cli(command)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("invalid choice", proc.stderr.lower())

    def test_dry_run_prints_result_artifacts(self) -> None:
        stream = io.StringIO()
        with redirect_stdout(stream):
            _print_dry_run(
                preset="smoke",
                resolved={
                    "methods": ["baseline_vanilla"],
                    "targets": ["google/gemma-3-4b-it"],
                    "limits": {"max_seeds_per_group": 2},
                },
                result_dir="/tmp/results/result_20260225120000000000",
            )
        output = stream.getvalue()
        self.assertIn("result_config.yaml", output)
        self.assertIn("result_meta.json", output)
        self.assertIn("/tmp/results/result_20260225120000000000", output)

    def test_summary_build_unknown_result_returns_error(self) -> None:
        proc = self._run_cli("summary", "build", "--id", "result_99999")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Try: cissa results", proc.stdout)

    @patch("cissa_tool.cli.execute_run")
    @patch("cissa_tool.cli._ensure_model_profile_ready")
    def test_cmd_run_dry_run_skips_model_profile_gate(self, mock_profile_ready, mock_execute_run) -> None:
        mock_execute_run.return_value = RunExecution(
            result_dir="/tmp/results/result_20260225120000000000",
            resolved={
                "methods": ["baseline_vanilla"],
                "targets": ["google/gemma-3-4b-it"],
                "limits": {"max_seeds_per_group": 2},
            },
            dry_run=True,
        )
        args = argparse.Namespace(
            preset="smoke",
            preset_name=None,
            target_id=None,
            targets=None,
            methods=None,
            pair_codeswitch=False,
            dry_run=True,
            summary_build=False,
            no_check=False,
            no_logs=False,
            show_logs=False,
        )
        with redirect_stdout(io.StringIO()):
            rc = _cmd_run(args)
        self.assertEqual(rc, 0)
        mock_profile_ready.assert_not_called()


if __name__ == "__main__":
    unittest.main()
