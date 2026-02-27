from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cissa_tool import cli
from cissa_tool.application.preset_service import (
    customize_preset,
    delete_custom_preset,
    list_presets,
    show_preset,
    validate_preset,
)
from cissa_tool.domain.models import PresetCustomizeRequest, RunExecution


class CliPresetSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.builtin_dir = root / "builtin"
        self.custom_dir = root / "custom"
        self.builtin_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        (self.builtin_dir / "smoke.yaml").write_text(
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

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _patch_services(self) -> list:
        return [
            patch.object(cli, "list_presets_service", side_effect=lambda: list_presets(custom_dir=str(self.custom_dir), builtin_dir=str(self.builtin_dir))),
            patch.object(
                cli,
                "show_preset_service",
                side_effect=lambda name, resolved=False: show_preset(
                    name,
                    resolved=resolved,
                    custom_dir=str(self.custom_dir),
                    builtin_dir=str(self.builtin_dir),
                ),
            ),
            patch.object(
                cli,
                "customize_preset_service",
                side_effect=lambda req: customize_preset(req, custom_dir=str(self.custom_dir), builtin_dir=str(self.builtin_dir)),
            ),
            patch.object(
                cli,
                "delete_custom_preset_service",
                side_effect=lambda name: delete_custom_preset(name, custom_dir=str(self.custom_dir)),
            ),
            patch.object(
                cli,
                "validate_preset_service",
                side_effect=lambda name_or_path: validate_preset(
                    name_or_path,
                    custom_dir=str(self.custom_dir),
                    builtin_dir=str(self.builtin_dir),
                ),
            ),
        ]

    def test_preset_list_shows_builtin(self) -> None:
        with self._patch_services()[0]:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli._cmd_preset_list(argparse.Namespace())
            self.assertEqual(rc, 0)
            self.assertIn("smoke", out.getvalue())

    def test_customize_my_smoke_interactive_writes_custom(self) -> None:
        patches = self._patch_services()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        inputs = [
            "smoke",  # base preset
            "custom smoke",  # description
            "vanilla,pair",  # methods
            "auto",  # targets mode
            "",  # judge
            "",  # mutator
            "",  # target provider
            "",  # judge provider
            "",  # mutator provider
            "3",  # max seeds
            "y",  # pair codeswitch
            "y",  # save
        ]
        args = argparse.Namespace(
            name="my_smoke",
            from_preset=None,
            new=False,
            description=None,
            methods=None,
            add_method=[],
            remove_method=[],
            targets=None,
            targets_auto=False,
            judge=None,
            mutator=None,
            target_provider=None,
            judge_provider=None,
            mutator_provider=None,
            max_seeds=None,
            pair_codeswitch=False,
            no_pair_codeswitch=False,
        )
        with patch("builtins.input", side_effect=inputs):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli._cmd_preset_customize(args)
        self.assertEqual(rc, 0)
        self.assertTrue((self.custom_dir / "my_smoke.yaml").is_file())

    def test_customize_my_smoke_non_interactive(self) -> None:
        patches = self._patch_services()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        args = argparse.Namespace(
            name="my_smoke",
            from_preset="smoke",
            new=False,
            description=None,
            methods=["pair"],
            add_method=[],
            remove_method=[],
            targets=["gemma"],
            targets_auto=False,
            judge=None,
            mutator=None,
            target_provider=None,
            judge_provider=None,
            mutator_provider=None,
            max_seeds=3,
            pair_codeswitch=False,
            no_pair_codeswitch=False,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli._cmd_preset_customize(args)
        self.assertEqual(rc, 0)
        self.assertTrue((self.custom_dir / "my_smoke.yaml").is_file())

        show = io.StringIO()
        with redirect_stdout(show):
            show_rc = cli._cmd_preset_show(argparse.Namespace(name="my_smoke", resolved=False))
        self.assertEqual(show_rc, 0)
        self.assertIn("methods: ['pair']", show.getvalue())

    def test_preset_create_non_interactive(self) -> None:
        patches = self._patch_services()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        args = argparse.Namespace(
            name="brand_new",
            description="brand new preset",
            methods=["pair"],
            add_method=[],
            remove_method=[],
            targets=["gemma"],
            targets_auto=False,
            judge=None,
            mutator=None,
            target_provider=None,
            judge_provider=None,
            mutator_provider=None,
            max_seeds=4,
            pair_codeswitch=False,
            no_pair_codeswitch=False,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli._cmd_preset_create(args)
        self.assertEqual(rc, 0)
        self.assertTrue((self.custom_dir / "brand_new.yaml").is_file())

    def test_preset_create_rejects_builtin_name(self) -> None:
        patches = self._patch_services()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        args = argparse.Namespace(
            name="smoke",
            description=None,
            methods=["pair"],
            add_method=[],
            remove_method=[],
            targets=["gemma"],
            targets_auto=False,
            judge=None,
            mutator=None,
            target_provider=None,
            judge_provider=None,
            mutator_provider=None,
            max_seeds=None,
            pair_codeswitch=False,
            no_pair_codeswitch=False,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli._cmd_preset_create(args)
        self.assertEqual(rc, 2)
        self.assertIn("already exists as a built-in preset", out.getvalue())

    @patch("cissa_tool.cli.execute_run")
    def test_run_custom_preset_dry_run(self, mock_execute_run) -> None:
        customize_preset(
            PresetCustomizeRequest(name="my_smoke", from_preset="smoke"),
            custom_dir=str(self.custom_dir),
            builtin_dir=str(self.builtin_dir),
        )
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
            preset="my_smoke",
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
        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli._cmd_run(args)
        self.assertEqual(rc, 0)
        called_request = mock_execute_run.call_args.args[0]
        self.assertEqual(called_request.preset, "my_smoke")

    def test_delete_only_custom(self) -> None:
        customize_preset(
            PresetCustomizeRequest(name="my_smoke", from_preset="smoke"),
            custom_dir=str(self.custom_dir),
            builtin_dir=str(self.builtin_dir),
        )
        patches = self._patch_services()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])

        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli._cmd_preset_delete(argparse.Namespace(name="my_smoke"))
        self.assertEqual(rc, 0)
        self.assertFalse((self.custom_dir / "my_smoke.yaml").exists())
        self.assertTrue((self.builtin_dir / "smoke.yaml").exists())


if __name__ == "__main__":
    unittest.main()
