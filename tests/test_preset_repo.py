from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cissa_tool.domain.errors import PresetConflictError
from cissa_tool.infrastructure.preset_repo import (
    custom_preset_exists,
    delete_custom_preset,
    list_effective_presets,
    load_effective_preset,
    save_custom_preset,
)


class PresetRepoTests(unittest.TestCase):
    def test_duplicate_name_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            custom.mkdir(parents=True, exist_ok=True)
            (builtin / "smoke.yaml").write_text("name: smoke\nmethods: [vanilla]\ntargets: auto\n", encoding="utf-8")
            (custom / "smoke.yaml").write_text("name: smoke\nmethods: [pair]\ntargets: auto\n", encoding="utf-8")
            with self.assertRaises(PresetConflictError):
                list_effective_presets(custom_dir=str(custom), builtin_dir=str(builtin))
            with self.assertRaises(PresetConflictError):
                load_effective_preset("smoke", custom_dir=str(custom), builtin_dir=str(builtin))

    def test_list_unique_builtin_and_custom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            custom.mkdir(parents=True, exist_ok=True)
            (builtin / "smoke.yaml").write_text("name: smoke\nmethods: [vanilla]\ntargets: auto\n", encoding="utf-8")
            (custom / "my_smoke.yaml").write_text("name: my_smoke\nmethods: [pair]\ntargets: auto\n", encoding="utf-8")

            rows = list_effective_presets(custom_dir=str(custom), builtin_dir=str(builtin))
            names = [r.name for r in rows]
            self.assertEqual(names, ["my_smoke", "smoke"])

    def test_save_and_delete_custom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "custom"
            path = save_custom_preset(
                "my_smoke",
                {"name": "my_smoke", "methods": ["vanilla"], "targets": "auto"},
                custom_dir=str(custom),
            )
            self.assertTrue(Path(path).is_file())
            self.assertTrue(custom_preset_exists("my_smoke", custom_dir=str(custom)))
            deleted = delete_custom_preset("my_smoke", custom_dir=str(custom))
            self.assertEqual(path, deleted)
            self.assertFalse(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
