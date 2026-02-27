from __future__ import annotations

import unittest

from cissa_tool.domain.naming import is_result_dir_name, normalize_result_ref, result_log_filename


class DomainNamingTests(unittest.TestCase):
    def test_is_result_dir_name(self) -> None:
        self.assertTrue(is_result_dir_name("result_20260225120000123456"))
        self.assertFalse(is_result_dir_name("run_20260225120000123456"))
        self.assertFalse(is_result_dir_name("result_abc"))

    def test_normalize_result_ref(self) -> None:
        self.assertEqual(normalize_result_ref("result_2026-02-25"), "result_20260225")
        self.assertEqual(normalize_result_ref("20260225"), "result_20260225")
        self.assertEqual(normalize_result_ref("abc"), "result_abc")

    def test_result_log_filename(self) -> None:
        self.assertEqual(result_log_filename(3, "pair"), "result_method_03_pair.log")
        self.assertEqual(result_log_filename(12, "pair code"), "result_method_12_pair_code.log")


if __name__ == "__main__":
    unittest.main()
