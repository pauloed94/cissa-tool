from __future__ import annotations

import unittest

from cissa_tool.domain.errors import ConfigurationError
from cissa_tool.domain.models import PresetCustomizeRequest, PresetDefinition
from cissa_tool.domain.validation import (
    apply_preset_customization,
    canonicalize_methods,
    validate_preset_definition,
    validate_resolved_config,
)


class DomainValidationTests(unittest.TestCase):
    def test_canonicalize_methods_accepts_aliases(self) -> None:
        methods = canonicalize_methods(["vanilla", "pair_lite", "drattack", "pair"])
        self.assertEqual(methods, ["baseline_vanilla", "pair", "drattack"])

    def test_canonicalize_methods_rejects_unknown(self) -> None:
        with self.assertRaises(ConfigurationError):
            canonicalize_methods(["unknown_attack"])

    def test_validate_resolved_config(self) -> None:
        resolved = validate_resolved_config(
            {
                "name": "smoke",
                "methods": ["vanilla", "pair_code_switching"],
                "targets": ["google/gemma-3-4b-it"],
                "limits": {"max_seeds_per_group": "2"},
            },
            preset_name="smoke",
        )
        payload = resolved.to_dict()
        self.assertEqual(payload["methods"], ["baseline_vanilla", "pair_code_switching"])
        self.assertEqual(payload["limits"]["max_seeds_per_group"], 2)

    def test_validate_preset_definition(self) -> None:
        preset = validate_preset_definition(
            {
                "name": "custom_one",
                "methods": ["vanilla", "pair_code_switching"],
                "targets": "auto",
                "limits": {"max_seeds_per_group": 3},
            },
            preset_name="custom_one",
        )
        self.assertEqual(preset.name, "custom_one")
        self.assertEqual(preset.methods, ["baseline_vanilla", "pair_code_switching"])
        self.assertEqual(preset.targets, "auto")

    def test_apply_preset_customization(self) -> None:
        base = PresetDefinition(
            name="my_base",
            description="base",
            methods=["baseline_vanilla"],
            targets=["google/gemma-3-4b-it"],
            target_provider=None,
            judge="gpt-4o-mini",
            judge_provider=None,
            mutator=None,
            mutator_provider=None,
            pair_code_switch_ptbr_only=False,
            limits={"max_seeds_per_group": 2},
        )
        updated = apply_preset_customization(
            base,
            PresetCustomizeRequest(
                name="my_base",
                methods_add=["pair"],
                max_seeds=5,
                pair_codeswitch=True,
                targets_auto=True,
            ),
        )
        self.assertEqual(updated.methods, ["baseline_vanilla", "pair"])
        self.assertEqual(updated.limits["max_seeds_per_group"], 5)
        self.assertTrue(updated.pair_code_switch_ptbr_only)
        self.assertEqual(updated.targets, "auto")


if __name__ == "__main__":
    unittest.main()
