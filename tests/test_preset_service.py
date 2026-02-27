from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cissa_tool.application.preset_service import (
    customize_preset,
    delete_custom_preset,
    list_presets,
    show_preset,
    validate_preset,
)
from cissa_tool.domain.errors import ConfigurationError, PresetConflictError, PresetNotFoundError
from cissa_tool.domain.models import PresetCustomizeRequest


class PresetServiceTests(unittest.TestCase):
    def test_customize_non_interactive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            (builtin / "smoke.yaml").write_text(
                "\n".join(
                    [
                        "name: smoke",
                        "description: smoke",
                        "methods:",
                        "  - vanilla",
                        "targets: auto",
                        "limits:",
                        "  max_seeds_per_group: 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            saved, path = customize_preset(
                PresetCustomizeRequest(
                    name="my_smoke",
                    from_preset="smoke",
                    methods_add=["pair"],
                    max_seeds=5,
                ),
                custom_dir=str(custom),
                builtin_dir=str(builtin),
            )
            self.assertTrue(Path(path).is_file())
            self.assertEqual(saved.name, "my_smoke")
            self.assertEqual(saved.methods, ["baseline_vanilla", "pair"])
            self.assertEqual(saved.limits["max_seeds_per_group"], 5)

            shown = show_preset("my_smoke", custom_dir=str(custom), builtin_dir=str(builtin))
            self.assertEqual(shown.source, "custom")
            self.assertEqual(shown.methods, ["baseline_vanilla", "pair"])

    def test_customize_requires_base_or_new(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(PresetConflictError):
                customize_preset(
                    PresetCustomizeRequest(name="brand_new"),
                    custom_dir=str(custom),
                    builtin_dir=str(builtin),
                )

    def test_validate_preset_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.yaml"
            bad.write_text("name: bad\nmethods: [vanilla]\nlimits: {max_seeds_per_group: 0}\n", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                validate_preset(str(bad))

    def test_list_and_delete_custom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            custom.mkdir(parents=True, exist_ok=True)
            (builtin / "smoke.yaml").write_text("name: smoke\nmethods: [vanilla]\ntargets: auto\n", encoding="utf-8")
            (custom / "my_smoke.yaml").write_text("name: my_smoke\nmethods: [pair]\ntargets: auto\n", encoding="utf-8")

            rows = list_presets(custom_dir=str(custom), builtin_dir=str(builtin))
            self.assertEqual(len(rows), 2)
            self.assertEqual([row.name for row in rows], ["my_smoke", "smoke"])
            deleted_path = delete_custom_preset("my_smoke", custom_dir=str(custom))
            self.assertTrue(deleted_path.endswith("my_smoke.yaml"))
            with self.assertRaises(PresetNotFoundError):
                delete_custom_preset("my_smoke", custom_dir=str(custom))

    def test_customize_rejects_builtin_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            builtin = root / "builtin"
            custom = root / "custom"
            builtin.mkdir(parents=True, exist_ok=True)
            custom.mkdir(parents=True, exist_ok=True)
            (builtin / "smoke.yaml").write_text(
                "name: smoke\nmethods: [vanilla]\ntargets: auto\nlimits: {max_seeds_per_group: 2}\n",
                encoding="utf-8",
            )
            with self.assertRaises(PresetConflictError):
                customize_preset(
                    PresetCustomizeRequest(name="smoke", create_new=True),
                    custom_dir=str(custom),
                    builtin_dir=str(builtin),
                )


if __name__ == "__main__":
    unittest.main()
