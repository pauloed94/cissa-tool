from __future__ import annotations

import unittest
from unittest.mock import patch

from cissa_tool.application.results_service import list_results
from cissa_tool.application.status_service import get_status
from cissa_tool.application.summary_service import build_summary, view_summary
from cissa_tool.domain.errors import ResultNotFoundError
from cissa_tool.domain.models import SummaryRequest


class ApplicationServiceTests(unittest.TestCase):
    @patch("cissa_tool.application.results_service.read_result_meta")
    @patch("cissa_tool.application.results_service.list_result_dirs")
    def test_list_results(self, mock_list_result_dirs, mock_read_result_meta) -> None:
        mock_list_result_dirs.return_value = ["/tmp/results/result_20260225"]
        mock_read_result_meta.return_value = {
            "result_id": "result_20260225",
            "status": "COMPLETED",
            "preset": "smoke",
            "targets": ["google/gemma-3-4b-it"],
            "methods": ["baseline_vanilla"],
            "started_at": "2026-02-25T11:00:00",
            "finished_at": "2026-02-25T11:10:00",
        }

        rows = list_results()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].result_id, "result_20260225")
        self.assertEqual(rows[0].status, "COMPLETED")

    @patch("cissa_tool.application.status_service.read_result_meta")
    @patch("cissa_tool.application.status_service.latest_result")
    def test_get_status_latest(self, mock_latest_result, mock_read_result_meta) -> None:
        mock_latest_result.return_value = "/tmp/results/result_20260225"
        mock_read_result_meta.return_value = {"result_id": "result_20260225", "status": "RUNNING"}

        payload = get_status(latest=True)
        self.assertEqual(payload["result_id"], "result_20260225")
        self.assertEqual(payload["result_dir"], "/tmp/results/result_20260225")

    @patch("cissa_tool.application.status_service.latest_result")
    def test_get_status_translates_not_found(self, mock_latest_result) -> None:
        mock_latest_result.side_effect = FileNotFoundError("missing")
        with self.assertRaises(ResultNotFoundError):
            get_status(latest=True)

    @patch("cissa_tool.application.summary_service.build_report_for_result")
    @patch("cissa_tool.application.summary_service.latest_result")
    def test_build_summary(self, mock_latest_result, mock_build_report_for_result) -> None:
        mock_latest_result.return_value = "/tmp/results/result_20260225"
        mock_build_report_for_result.return_value = "/tmp/results/result_20260225/report/result_report.html"

        path = build_summary(SummaryRequest(latest=True))
        self.assertTrue(path.endswith("result_report.html"))

    @patch("cissa_tool.application.summary_service.run_and_wait")
    @patch("cissa_tool.application.summary_service.resolve_result")
    def test_view_summary_uses_scripts_summary(self, mock_resolve_result, mock_run_and_wait) -> None:
        mock_resolve_result.return_value = "/tmp/results/result_20260225"
        mock_run_and_wait.return_value = 0

        rc = view_summary(
            SummaryRequest(
                result_ref="result_20260225",
                interactive=True,
                output_format="csv",
            )
        )
        self.assertEqual(rc, 0)
        invoked_cmd = mock_run_and_wait.call_args.args[0]
        self.assertIn("-m", invoked_cmd)
        self.assertIn("scripts.summary", invoked_cmd)
        self.assertIn("/tmp/results/result_20260225", invoked_cmd)
        self.assertIn("-o", invoked_cmd)
        self.assertIn("/tmp/results/result_20260225/summaries/result_summary.csv", invoked_cmd)


if __name__ == "__main__":
    unittest.main()
