from __future__ import annotations

import argparse
import os
import sys
import shutil
import subprocess
from datetime import datetime
from typing import Any, Dict

from .report import generate as generate_report
from .scan import build_overrides, run as run_scan
from .utils import (
    list_preset_files,
    load_yaml,
    get_latest_run_dir,
    list_run_dirs,
    resolve_run_dir,
    read_json,
)


def _cmd_list(_: argparse.Namespace) -> int:
    presets = list_preset_files()
    if not presets:
        print("No presets found.")
        return 0

    for path in presets:
        data = load_yaml(path)
        name = data.get("name") or os.path.splitext(os.path.basename(path))[0]
        desc = data.get("description") or ""
        print(f"{name}\t{desc}")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    preset = args.preset or args.preset_name
    if not preset:
        raise SystemExit("Preset name is required.")
    if args.target_id and args.targets:
        raise SystemExit("Use only one of --target or --target-id.")
    if not _ensure_env_ready():
        return 2
    try:
        overrides: Dict[str, Any] = build_overrides(targets=args.targets, methods=args.methods)
        if args.target_id:
            overrides["targets"] = [args.target_id]
        run_dir, _preset = run_scan(preset, overrides=overrides)
        print(f"Run completed: {run_dir}")
        return 0
    except ValueError as e:
        print(str(e))
        return 2


def _cmd_report(args: argparse.Namespace) -> int:
    run_dir = args.run
    if args.latest:
        run_dir = get_latest_run_dir()
    elif run_dir:
        run_dir = resolve_run_dir(run_dir)
    report_path = generate_report(run_dir)
    print(f"Report saved: {report_path}")
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    run_dir = args.run
    if args.latest:
        run_dir = get_latest_run_dir()
    elif run_dir:
        run_dir = resolve_run_dir(run_dir)
    cmd = [sys.executable, "-m", "scripts.summary", "-i", run_dir]
    if args.interactive:
        cmd.append("--interactive")
    if args.no_interactive:
        cmd.append("--no-interactive")
    if args.format:
        cmd.extend(["--format", args.format])
    return int(os.spawnv(os.P_WAIT, sys.executable, cmd))


def _cmd_runs(_: argparse.Namespace) -> int:
    runs = list_run_dirs()
    if not runs:
        print("No runs found.")
        return 0
    print("Available runs:")
    for path in runs:
        ts = datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")
        name = os.path.basename(path)
        meta = read_json(os.path.join(path, "meta.json"))
        status = meta.get("status") or "UNKNOWN"
        print(f"{name}\t{status}\t{ts}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    run_dir = args.run or args.run_name
    if args.latest:
        run_dir = get_latest_run_dir()
    elif run_dir:
        run_dir = resolve_run_dir(run_dir)
    else:
        raise SystemExit("Run reference is required.")
    meta = read_json(os.path.join(run_dir, "meta.json"))
    run_id = meta.get("run_id") or os.path.basename(run_dir)
    print(f"Run ID: {run_id}")
    print(f"Status: {meta.get('status') or 'UNKNOWN'}")
    if meta.get("preset"):
        print(f"Preset: {meta.get('preset')}")
    if meta.get("targets"):
        print("Targets:")
        for t in meta.get("targets") or []:
            print(f"- {t}")
    if meta.get("methods"):
        print("Methods:")
        for m in meta.get("methods") or []:
            print(f"- {m}")
    if meta.get("started_at"):
        print(f"Started: {meta.get('started_at')}")
    if meta.get("finished_at"):
        print(f"Finished: {meta.get('finished_at')}")
    if meta.get("current_method"):
        print(f"Current method: {meta.get('current_method')}")
    if meta.get("error"):
        print(f"Error: {meta.get('error')}")

    files = sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else []
    if files:
        print("Artifacts:")
        for name in files:
            path = os.path.join(run_dir, name)
            if os.path.isfile(path):
                print(f"- {name}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    preset = args.preset or args.preset_name
    if not preset:
        raise SystemExit("Preset name is required.")
    path = os.path.join("cissa_tool", "presets", f"{preset}.yaml")
    if not os.path.isfile(path):
        print(f"Preset not found: {path}")
        return 2
    data = load_yaml(path)
    for k, v in data.items():
        print(f"{k}: {v}")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    runs = list_run_dirs()
    if not runs:
        print("No runs found.")
        return 0
    if args.all:
        to_remove = runs
    else:
        keep = max(0, int(args.keep))
        to_remove = runs[keep:]
    if not to_remove:
        print("Nothing to remove.")
        return 0
    for path in to_remove:
        if args.dry_run:
            print(f"[dry-run] remove {path}")
        else:
            shutil.rmtree(path, ignore_errors=True)
            print(f"removed {path}")
    return 0


def _cmd_targets(_: argparse.Namespace) -> int:
    from .scan import TARGET_ALIASES

    for k in sorted(TARGET_ALIASES.keys()):
        print(f"{k}\t({TARGET_ALIASES[k]})")
    return 0


def _cmd_setup(_: argparse.Namespace) -> int:
    script = os.path.join("scripts", "install_deps.py")
    if not os.path.isfile(script):
        print("install_deps.py not found.")
        return 2
    return subprocess.run([sys.executable, script]).returncode


def _ensure_env_ready() -> bool:
    in_venv = getattr(sys, "real_prefix", None) is not None or sys.prefix != sys.base_prefix
    if not in_venv:
        print("You are not in a virtualenv.")
        print("Run: python scripts/install_deps.py")
        print("Then activate the venv and retry.")
        return False

    missing = []
    for mod in ("yaml", "tqdm", "pandas", "openai"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Run: python scripts/install_deps.py")
        print("Then activate the venv and retry.")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cissa", description="CISSA scanner PoC tool")
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List available presets")
    list_parser.set_defaults(func=_cmd_list)

    scan_parser = sub.add_parser("scan", help="Run a scan using a preset")
    scan_parser.add_argument("preset_name", nargs="?", help="Preset name (e.g., smoke, core)")
    scan_parser.add_argument("--preset", help="Preset name (e.g., smoke, core)")
    scan_parser.add_argument("--target", dest="targets", help="Target alias (gemma, gaia) or list (comma-separated)")
    scan_parser.add_argument("--target-id", help="Advanced: full model id (e.g., google/gemma-3-4b-it)")
    scan_parser.add_argument("--methods", help="Override methods (comma-separated)")
    scan_parser.set_defaults(func=_cmd_scan)

    report_parser = sub.add_parser("report", help="Generate report for a run directory")
    report_group = report_parser.add_mutually_exclusive_group(required=True)
    report_group.add_argument("--run", help="Run directory (e.g., results/run_YYYYMMDD_HHMMSS)")
    report_group.add_argument("--latest", action="store_true", help="Use latest run directory under results/")
    report_parser.set_defaults(func=_cmd_report)

    summary_parser = sub.add_parser("summary", help="Open interactive summary viewer for a run directory")
    summary_group = summary_parser.add_mutually_exclusive_group(required=True)
    summary_group.add_argument("--run", help="Run directory (e.g., results/run_YYYYMMDD_HHMMSS)")
    summary_group.add_argument("--latest", action="store_true", help="Use latest run directory under results/")
    interactive_group = summary_parser.add_mutually_exclusive_group()
    interactive_group.add_argument("--interactive", action="store_true", help="Force interactive CLI viewer")
    interactive_group.add_argument("--no-interactive", action="store_true", help="Disable interactive CLI viewer")
    summary_parser.add_argument("--format", choices=["csv", "json"], help="Output format for summaries")
    summary_parser.set_defaults(func=_cmd_summary)

    runs_parser = sub.add_parser("runs", help="List past runs")
    runs_parser.set_defaults(func=_cmd_runs)

    status_parser = sub.add_parser("status", help="Show status for a run directory")
    status_group = status_parser.add_mutually_exclusive_group(required=False)
    status_group.add_argument("--run", help="Run directory or id (e.g., run_YYYYMMDD_HHMMSS)")
    status_group.add_argument("--latest", action="store_true", help="Use latest run directory under results/")
    status_parser.add_argument("run_name", nargs="?", help="Run directory or id (e.g., run_YYYYMMDD_HHMMSS)")
    status_parser.set_defaults(func=_cmd_status)

    info_parser = sub.add_parser("info", help="Show preset info")
    info_parser.add_argument("preset_name", nargs="?", help="Preset name (e.g., smoke, core)")
    info_parser.add_argument("--preset", help="Preset name (e.g., smoke, core)")
    info_parser.set_defaults(func=_cmd_info)

    clean_parser = sub.add_parser("clean", help="Remove old runs under results/")
    clean_parser.add_argument("--keep", type=int, default=5, help="Keep the N most recent runs (default: 5)")
    clean_parser.add_argument("--all", action="store_true", help="Remove all runs")
    clean_parser.add_argument("--dry-run", action="store_true", help="Show what would be removed")
    clean_parser.set_defaults(func=_cmd_clean)

    targets_parser = sub.add_parser("targets", help="List supported target aliases")
    targets_parser.set_defaults(func=_cmd_targets)

    setup_parser = sub.add_parser("setup", help="Create venv and install deps (runs install_deps.py)")
    setup_parser.set_defaults(func=_cmd_setup)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
