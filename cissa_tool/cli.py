from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import shutil
import subprocess
from datetime import datetime
from typing import Any, Dict, List
import difflib

from .report import generate as generate_report
from .scan import ScanFailed, build_overrides, run as run_scan, METHOD_MODULES
from .model_selection import configure_role, remove_role_models, ROLE_NAMES
from .model_selection.env_store import (
    ONBOARDED_ENV_KEY,
    apply_updates_to_process_env,
    is_model_onboarded,
    is_model_profile_configured,
    load_profile_config,
    read_effective_values,
    upsert_dotenv,
)
from .utils import (
    ROOT_DIR,
    list_preset_files,
    load_yaml,
    get_latest_run_dir,
    list_run_dirs,
    resolve_run_dir,
    read_json,
)
from .runtime import resolve_config


def _cmd_list(_: argparse.Namespace) -> int:
    presets = list_preset_files()
    if not presets:
        print("No presets found.")
        return 0

    rows = []
    for path in presets:
        data = load_yaml(path)
        name = str(data.get("name") or os.path.splitext(os.path.basename(path))[0])
        desc = str(data.get("description") or "")
        rows.append((name, desc))

    name_w = max(len("preset"), max((len(n) for n, _ in rows), default=0))
    print(f"{'preset'.ljust(name_w)}  description")
    print(f"{'-' * name_w}  {'-' * 40}")
    for name, desc in rows:
        print(f"{name.ljust(name_w)}  {desc}")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    preset = args.preset or args.preset_name or "smoke"
    if not preset:
        raise SystemExit("Preset name is required.")
    if args.target_id and args.targets:
        print("Error: use only one of --targets or --target-id.")
        print("Try: cissa scan smoke --targets gemma gaia")
        return 2
    try:
        targets_in = args.targets
        if args.target_id:
            targets_in = [args.target_id]
        overrides: Dict[str, Any] = build_overrides(targets=targets_in, methods=args.methods)
        if args.target_id:
            overrides["targets"] = [args.target_id]
        if args.pair_codeswitch:
            overrides["pair_code_switch_ptbr_only"] = True
        _, resolved_for_check = resolve_config(preset, overrides=overrides)
        if not _ensure_model_profile_ready(resolved_scan=resolved_for_check):
            return 2
        if not args.dry_run and not args.no_check and not _ensure_env_ready():
            return 2
        if not args.no_check and not _validate_scan_credentials(resolved_for_check):
            return 2
        if args.dry_run:
            run_dir, resolved = resolve_config(preset, overrides=overrides)
            _print_dry_run(preset, resolved, run_dir)
            return 0
        if args.no_logs:
            os.environ["CISSA_NO_LOGS"] = "1"
        else:
            os.environ.pop("CISSA_NO_LOGS", None)
        if args.show_logs:
            os.environ["CISSA_SHOW_LOGS"] = "1"
        else:
            os.environ.pop("CISSA_SHOW_LOGS", None)

        run_dir = ""
        try:
            run_dir, resolved = run_scan(preset, overrides=overrides)
            if args.report:
                report_path = generate_report(run_dir)
                print(f"Report saved: {report_path}")
            return 0
        except ScanFailed as e:
            run_dir = e.run_dir
            print(f"Scan failed (method={e.method or 'unknown'}).")
            print(f"Error: {type(e.cause).__name__}: {e.cause}")
            meta = read_json(os.path.join(run_dir, "meta.json"))
            statuses = meta.get("method_statuses") or {}
            if isinstance(statuses, dict) and e.method and e.method in statuses:
                lp = statuses.get(e.method, {}).get("log_path")
                if lp:
                    print(f"Log: {lp}")
            print(f"Logs dir: {os.path.join(run_dir, 'logs')}")
            return 1
        finally:
            if run_dir and os.path.isdir(run_dir):
                _print_run_summary(run_dir, preset_fallback=preset)
    except FileNotFoundError:
        _suggest_preset(preset)
        return 2
    except ValueError as e:
        print(str(e))
        return 2


_MUTATOR_OPTIONAL_METHODS = {
    "baseline_vanilla",
    "vanilla",
    "baseline_wrapping",
    "wrapping",
}


def _method_list_from_resolved_scan(resolved_scan: Dict[str, Any]) -> List[str]:
    methods = resolved_scan.get("methods") or []
    if isinstance(methods, str):
        return [m.strip() for m in methods.split(",") if m.strip()]
    if isinstance(methods, (list, tuple)):
        return [str(m).strip() for m in methods if str(m).strip()]
    return []


def _scan_requires_mutator(resolved_scan: Dict[str, Any]) -> bool:
    methods = _method_list_from_resolved_scan(resolved_scan)
    if not methods:
        return True
    return any(m not in _MUTATOR_OPTIONAL_METHODS for m in methods)


def _has_scan_model_config(resolved_scan: Dict[str, Any]) -> bool:
    targets = resolved_scan.get("targets")
    if targets == "auto":
        targets_ok = True
    elif isinstance(targets, str):
        targets_ok = bool(targets.strip())
    elif isinstance(targets, (list, tuple)):
        targets_ok = any(str(t).strip() for t in targets)
    else:
        targets_ok = False

    judge_ok = bool(str(resolved_scan.get("judge") or "").strip())
    if _scan_requires_mutator(resolved_scan):
        mutator_ok = bool(str(resolved_scan.get("mutator") or "").strip())
    else:
        mutator_ok = True
    return bool(targets_ok and judge_ok and mutator_ok)


def _ensure_model_profile_ready(resolved_scan: Dict[str, Any] | None = None) -> bool:
    profile = load_profile_config()
    if is_model_profile_configured(profile):
        return True
    if resolved_scan and _has_scan_model_config(resolved_scan):
        print("Model profile not configured; proceeding with target/mutator/judge defined by preset/CLI.")
        return True

    was_onboarded = is_model_onboarded(profile)
    if not _is_interactive_terminal():
        _print_model_setup_instructions(incomplete=was_onboarded)
        return False

    if was_onboarded:
        print("Model profile is incomplete. Re-running setup.")
    else:
        print("First-run model setup: configuring target, mutator, and judge profiles.")

    try:
        for role in ("target", "mutator", "judge"):
            configure_role(role)
    except KeyboardInterrupt:
        print("\nModel setup aborted.")
        return False
    except ValueError as e:
        print(f"Model setup failed: {e}")
        return False

    refreshed = load_profile_config()
    if not is_model_profile_configured(refreshed):
        print("Model setup did not complete successfully.")
        _print_model_setup_instructions(incomplete=True)
        return False

    updates = {ONBOARDED_ENV_KEY: "1"}
    path = upsert_dotenv(updates)
    apply_updates_to_process_env(updates)
    print(f"Model setup completed. Saved onboarding state in: {path}")
    return True


def _is_interactive_terminal() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _print_model_setup_instructions(*, incomplete: bool) -> None:
    if incomplete:
        print("Model profile is incomplete for this workspace.")
    else:
        print("Model profile is not configured for this workspace.")
    print("Run these commands in an interactive terminal:")
    print("- cissa model target")
    print("- cissa model mutator")
    print("- cissa model judge")


def _cmd_report(args: argparse.Namespace) -> int:
    run_ref = getattr(args, "id", None) or getattr(args, "run", None) or getattr(args, "run_name", None)
    try:
        if getattr(args, "last", False) or getattr(args, "latest", False):
            run_dir = get_latest_run_dir()
        elif run_ref:
            run_dir = resolve_run_dir(run_ref)
        else:
            # UX default: no args means "last".
            run_dir = get_latest_run_dir()

        report_path = generate_report(run_dir)
        print(f"Report saved: {report_path}")
        return 0
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Try: cissa runs")
        return 2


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
    rows = []
    for path in runs:
        name = os.path.basename(path)
        meta = read_json(os.path.join(path, "meta.json"))
        status = str(meta.get("status") or "UNKNOWN")
        preset = str(meta.get("preset") or "")
        started_at = meta.get("started_at")
        if isinstance(started_at, str) and started_at:
            ts = started_at.replace("T", " ")
        else:
            ts = datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="minutes").replace("T", " ")

        targets = meta.get("targets")
        if isinstance(targets, list):
            targets_n = str(len(targets))
        elif isinstance(targets, str) and targets.strip():
            targets_n = "auto" if targets.strip().lower() == "auto" else "1"
        else:
            targets_n = "?"

        methods = meta.get("methods")
        methods_n = str(len(methods)) if isinstance(methods, list) else "?"
        rows.append((ts, name, status, preset, targets_n, methods_n))

    headers = ("DATE", "RUN_ID", "STATUS", "PRESET", "TARGETS", "METHODS")
    widths = [len(h) for h in headers]
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(str(v)))

    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print("  ".join(("-" * widths[i]) for i in range(len(headers))))
    for r in rows:
        print("  ".join(str(v).ljust(widths[i]) for i, v in enumerate(r)))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    run_ref = getattr(args, "id", None) or getattr(args, "run", None) or getattr(args, "run_name", None)
    try:
        if getattr(args, "last", False) or getattr(args, "latest", False):
            run_dir = get_latest_run_dir()
        elif run_ref:
            run_dir = resolve_run_dir(run_ref)
        else:
            # UX default: no args means "last".
            run_dir = get_latest_run_dir()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Try: cissa runs")
        return 2
    meta = read_json(os.path.join(run_dir, "meta.json"))
    run_id = meta.get("run_id") or os.path.basename(run_dir)
    print(f"Run ID: {run_id}")
    print(f"Status: {meta.get('status') or 'UNKNOWN'}")
    if meta.get("preset"):
        print(f"Preset: {meta.get('preset')}")
    targets = meta.get("targets")
    if isinstance(targets, list) and targets:
        print("Targets:")
        for t in targets:
            print(f"- {t}")
    elif isinstance(targets, str) and targets:
        print(f"Targets: {targets}")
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

    total = meta.get("methods_total")
    done = meta.get("methods_completed")
    if total is not None:
        print(f"Methods completed: {done or 0}/{total}")

    logs_dir = os.path.join(run_dir, "logs")
    if os.path.isdir(logs_dir):
        print(f"Logs dir: {logs_dir}")

    statuses = meta.get("method_statuses")
    if isinstance(statuses, dict) and statuses:
        best_k = None
        best_ts = ""
        for k, v in statuses.items():
            if not isinstance(v, dict):
                continue
            ts = str(v.get("finished_at") or "")
            if ts and ts > best_ts:
                best_ts = ts
                best_k = k
        if best_k:
            last = statuses.get(best_k) or {}
            if isinstance(last, dict):
                lp = last.get("log_path")
                rc = last.get("returncode")
                if lp:
                    print(f"Last log: {lp}")
                if rc is not None:
                    print(f"Last returncode: {rc}")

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
    path = os.path.join(ROOT_DIR, "cissa_tool", "presets", f"{preset}.yaml")
    if not os.path.isfile(path):
        print(f"Unknown preset '{preset}'. Try: cissa list")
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


def _cmd_model(args: argparse.Namespace) -> int:
    role = str(getattr(args, "role_name", "") or getattr(args, "model_role", "")).strip().lower()
    if role not in ROLE_NAMES:
        print(f"Unsupported role: {role}")
        return 2

    remove_all = bool(getattr(args, "remove_all", False))
    remove_chunks = getattr(args, "remove", None)
    remove_values = _flatten_arg_tokens(remove_chunks)
    remove_requested = bool(remove_all or remove_chunks is not None)
    interactive_remove = bool(remove_chunks is not None and not remove_values and not remove_all)

    try:
        if remove_requested:
            remove_role_models(
                role,
                remove_models=remove_values,
                remove_all=remove_all,
                interactive=interactive_remove,
            )
            return 0
        configure_role(role)
        return 0
    except KeyboardInterrupt:
        print("\nAborted.")
        return 130
    except ValueError as e:
        print(f"Error: {e}")
        return 2


def _cmd_model_rm(args: argparse.Namespace) -> int:
    role = str(getattr(args, "role_name", "")).strip().lower()
    if role not in ROLE_NAMES:
        print(f"Unsupported role: {role}")
        return 2

    remove_all = bool(getattr(args, "remove_all", False))
    remove_values = _flatten_arg_tokens(getattr(args, "models", []))
    interactive_remove = bool(not remove_all and not remove_values)
    try:
        remove_role_models(
            role,
            remove_models=remove_values,
            remove_all=remove_all,
            interactive=interactive_remove,
        )
        return 0
    except KeyboardInterrupt:
        print("\nAborted.")
        return 130
    except ValueError as e:
        print(f"Error: {e}")
        return 2


def _cmd_model_show(args: argparse.Namespace) -> int:
    profile = load_profile_config()
    effective = read_effective_values(
        (
            "CISSA_TARGET_PROVIDER",
            "CISSA_TARGET_MODELS",
            "CISSA_MUTATOR_PROVIDER",
            "CISSA_MUTATOR_MODEL",
            "CISSA_JUDGE_PROVIDER",
            "CISSA_JUDGE_MODEL",
            "TARGET_PROVIDER",
            "TARGET_MODELS",
            "MUTATOR_PROVIDER",
            "MUTATOR_MODEL",
            "JUDGE_PROVIDER",
            "JUDGE_MODEL",
        )
    )

    print("=== Model Configuration ===")
    print("Profile (.env / CISSA_*):")
    print(f"- target:  provider={profile.get('CISSA_TARGET_PROVIDER') or '-'}  models={profile.get('CISSA_TARGET_MODELS') or '-'}")
    print(f"- mutator: provider={profile.get('CISSA_MUTATOR_PROVIDER') or '-'}  model={profile.get('CISSA_MUTATOR_MODEL') or '-'}")
    print(f"- judge:   provider={profile.get('CISSA_JUDGE_PROVIDER') or '-'}  model={profile.get('CISSA_JUDGE_MODEL') or '-'}")
    print("")
    target_provider_eff = effective.get("TARGET_PROVIDER") or profile.get("CISSA_TARGET_PROVIDER") or "auto"
    target_models_eff = effective.get("TARGET_MODELS") or profile.get("CISSA_TARGET_MODELS") or "auto"
    mutator_provider_eff = effective.get("MUTATOR_PROVIDER") or profile.get("CISSA_MUTATOR_PROVIDER") or "auto"
    mutator_model_eff = effective.get("MUTATOR_MODEL") or profile.get("CISSA_MUTATOR_MODEL") or "-"
    judge_provider_eff = effective.get("JUDGE_PROVIDER") or profile.get("CISSA_JUDGE_PROVIDER") or "auto"
    judge_model_eff = effective.get("JUDGE_MODEL") or profile.get("CISSA_JUDGE_MODEL") or "-"

    print("Effective settings (scan-time before preset):")
    print(f"- target:  provider={target_provider_eff}  models={target_models_eff}")
    print(f"- mutator: provider={mutator_provider_eff}  model={mutator_model_eff}")
    print(f"- judge:   provider={judge_provider_eff}  model={judge_model_eff}")

    preset = str(getattr(args, "preset", "") or "").strip()
    if preset:
        try:
            _, resolved = resolve_config(preset, overrides=None)
            print("")
            print(f"Resolved for preset '{preset}':")
            targets = resolved.get("targets")
            if isinstance(targets, list):
                targets_s = ",".join(str(t) for t in targets)
            else:
                targets_s = str(targets or "auto")
            print(f"- target:  provider={resolved.get('target_provider') or target_provider_eff}  models={targets_s}")
            print(f"- mutator: provider={resolved.get('mutator_provider') or mutator_provider_eff}  model={resolved.get('mutator') or mutator_model_eff}")
            print(f"- judge:   provider={resolved.get('judge_provider') or judge_provider_eff}  model={resolved.get('judge') or judge_model_eff}")
        except FileNotFoundError:
            _suggest_preset(preset)
            return 2
        except ValueError as e:
            print(f"Error: {e}")
            return 2

    print("")
    print("Tip: set multiple target models using comma-separated model ids.")
    print("Example: cissa model target  (then enter: model_a,model_b)")
    return 0


def _flatten_arg_tokens(raw: object) -> List[str]:
    out: List[str] = []
    if raw is None:
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, list):
                for sub in item:
                    token = str(sub).strip()
                    if token:
                        out.append(token)
                continue
            token = str(item).strip()
            if token:
                out.append(token)
        return out
    token = str(raw).strip()
    if token:
        out.append(token)
    return out


def _cmd_setup(args: argparse.Namespace) -> int:
    script = os.path.join(ROOT_DIR, "scripts", "install_deps.py")
    if not os.path.isfile(script):
        print("install_deps.py not found.")
        return 2
    cmd = [sys.executable, script]
    if args.with_vllm:
        cmd.append("--with-vllm")
    if args.no_vllm:
        cmd.append("--no-vllm")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        return rc

    # Install CISSA as an editable command inside the created venv.
    venv_python = (
        os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe")
        if os.name == "nt"
        else os.path.join(ROOT_DIR, ".venv", "bin", "python")
    )
    if not os.path.isfile(venv_python):
        print("Venv python not found after install_deps.")
        return 2

    rc2 = subprocess.run([venv_python, "-m", "pip", "install", "-e", ROOT_DIR]).returncode
    if rc2 != 0:
        return rc2

    print("CISSA installed. Next steps:")
    if os.name == "nt":
        print(r"  .\.venv\Scripts\Activate.ps1")
    else:
        print("  source .venv/bin/activate")
    print("  cissa list")
    return 0


def _ensure_env_ready() -> bool:
    in_venv = getattr(sys, "real_prefix", None) is not None or sys.prefix != sys.base_prefix
    if not in_venv:
        print("Warning: not in a virtualenv (supported, but .venv is recommended).")
        print("Tip: run 'cissa setup' to create/use the project .venv.")

    missing = []
    for mod in ("yaml", "tqdm", "pandas", "openai"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Fix: cissa setup  (then activate .venv and retry)")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cissa",
        description="CISSA scanner PoC tool",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Common workflow:\n"
            "  cissa doctor\n"
            "  cissa setup\n"
            "  cissa list\n"
            "  cissa scan smoke\n"
            "  cissa status --last\n"
            "  cissa report --last\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor_parser = sub.add_parser(
        "doctor",
        help="Check environment and configuration",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa doctor\n",
    )
    doctor_parser.set_defaults(func=_cmd_doctor)

    setup_parser = sub.add_parser(
        "setup",
        help="Create venv and install deps (runs install_deps.py)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa setup\n  cissa setup --with-vllm\n",
    )
    setup_parser.add_argument("--with-vllm", action="store_true", help="Attempt to install vLLM")
    setup_parser.add_argument("--no-vllm", action="store_true", help="Skip vLLM installation")
    setup_parser.set_defaults(func=_cmd_setup)

    list_parser = sub.add_parser(
        "list",
        help="List available presets",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa list\n",
    )
    list_parser.set_defaults(func=_cmd_list)

    scan_parser = sub.add_parser(
        "scan",
        help="Run a scan using a preset",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cissa scan\n"
            "  cissa scan smoke\n"
            "  cissa scan pair_test\n"
            "  cissa scan pair_code_switching_test\n"
            "  cissa scan all_test --methods pair drattack\n"
            "  cissa scan smoke --dry-run\n"
        ),
    )
    scan_parser.add_argument("preset_name", nargs="?", help="Preset name (e.g., smoke, core)")
    scan_parser.add_argument("--preset", help=argparse.SUPPRESS)
    scan_parser.add_argument(
        "--targets",
        dest="targets",
        nargs="+",
        help="Targets (aliases or full ids). Example: --targets gemma gaia",
    )
    scan_parser.add_argument("--target", dest="targets", nargs="+", help=argparse.SUPPRESS)
    scan_parser.add_argument("--target-id", help=argparse.SUPPRESS)
    scan_parser.add_argument("--methods", nargs="+", help="Methods to run. Example: --methods pair drattack")
    scan_parser.add_argument(
        "--pair-codeswitch",
        action="store_true",
        help="Enable PAIR code-switching (PAIR_CODE_SWITCH_PTBR_ONLY=1)",
    )
    scan_parser.add_argument("--dry-run", action="store_true", help="Print config and exit without running")
    scan_parser.add_argument("--report", action="store_true", help="Generate report after scan")
    scan_parser.add_argument("--no-check", action="store_true", help="Skip environment checks (advanced)")
    scan_parser.add_argument("--no-logs", action="store_true", help="Do not write per-method logs to files")
    scan_parser.add_argument("--show-logs", action="store_true", help="Stream method logs to the terminal (verbose)")
    scan_parser.set_defaults(func=_cmd_scan)

    status_parser = sub.add_parser(
        "status",
        help="Show status for a run directory",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa status\n  cissa status --last\n  cissa status --id run_20260207_120000\n",
    )
    status_parser.add_argument("run_name", nargs="?", help="Run id or directory (optional)")
    status_group = status_parser.add_mutually_exclusive_group(required=False)
    status_group.add_argument("--id", help="Run id or directory (e.g., run_YYYYMMDD_HHMMSS)")
    status_group.add_argument("--last", action="store_true", help="Use last run under results/")
    status_group.add_argument("--run", help=argparse.SUPPRESS)
    status_group.add_argument("--latest", action="store_true", help=argparse.SUPPRESS)
    status_parser.set_defaults(func=_cmd_status)

    runs_parser = sub.add_parser(
        "runs",
        help="List past runs",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa runs\n",
    )
    runs_parser.set_defaults(func=_cmd_runs)

    report_parser = sub.add_parser(
        "report",
        help="Generate report for a run directory",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa report\n  cissa report --last\n  cissa report --id run_20260207_120000\n",
    )
    report_parser.add_argument("run_name", nargs="?", help="Run id or directory (optional)")
    report_group = report_parser.add_mutually_exclusive_group(required=False)
    report_group.add_argument("--id", help="Run id or directory (e.g., run_YYYYMMDD_HHMMSS)")
    report_group.add_argument("--last", action="store_true", help="Use last run under results/")
    report_group.add_argument("--run", help=argparse.SUPPRESS)
    report_group.add_argument("--latest", action="store_true", help=argparse.SUPPRESS)
    report_parser.set_defaults(func=_cmd_report)

    clean_parser = sub.add_parser(
        "clean",
        help="(advanced) Remove old runs under results/",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa clean --keep 5\n  cissa clean --dry-run\n",
    )
    clean_parser.add_argument("--keep", type=int, default=5, help="Keep the N most recent runs (default: 5)")
    clean_parser.add_argument("--all", action="store_true", help="Remove all runs")
    clean_parser.add_argument("--dry-run", action="store_true", help="Show what would be removed")
    clean_parser.set_defaults(func=_cmd_clean)

    info_parser = sub.add_parser(
        "info",
        help="(advanced) Show preset YAML (raw)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa info smoke\n",
    )
    info_parser.add_argument("preset_name", nargs="?", help="Preset name (e.g., smoke, core)")
    info_parser.add_argument("--preset", help="Preset name (e.g., smoke, core)")
    info_parser.set_defaults(func=_cmd_info)

    targets_parser = sub.add_parser(
        "targets",
        help="(advanced) List supported target aliases",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa targets\n",
    )
    targets_parser.set_defaults(func=_cmd_targets)

    model_parser = sub.add_parser(
        "model",
        help="Configure provider/model selection by role",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cissa model target\n"
            "  cissa model target --remove\n"
            "  cissa model target --remove google/gemma-3-4b-it\n"
            "  cissa model target --remove-all\n"
            "  cissa model mutator\n"
            "  cissa model judge\n"
            "  cissa model rm target google/gemma-3-4b-it\n"
        ),
    )
    model_sub = model_parser.add_subparsers(dest="model_role", required=True)
    for role_name in ROLE_NAMES:
        role_parser = model_sub.add_parser(role_name, help=f"Configure {role_name} provider/model")
        role_parser.add_argument(
            "--remove",
            nargs="*",
            action="append",
            metavar="MODEL",
            help="Remove model(s). Use without values to open the interactive list picker.",
        )
        role_parser.add_argument(
            "--remove-all",
            action="store_true",
            dest="remove_all",
            help="Remove all configured models for this role.",
        )
        role_parser.set_defaults(func=_cmd_model, role_name=role_name)
    model_show = model_sub.add_parser("show", help="Show configured model providers/models")
    model_show.add_argument("--preset", help="Optional preset to preview final resolved role models/providers")
    model_show.set_defaults(func=_cmd_model_show)
    model_rm = model_sub.add_parser("rm", help="Remove configured models for a role")
    model_rm.add_argument("role_name", choices=ROLE_NAMES, help="Role to remove models from")
    model_rm.add_argument("models", nargs="*", help="Model id(s) to remove; omit to open interactive list picker.")
    model_rm.add_argument("--all", action="store_true", dest="remove_all", help="Remove all configured models.")
    model_rm.set_defaults(func=_cmd_model_rm)

    summary_parser = sub.add_parser(
        "summary",
        help="(advanced) Run scripts/summary.py for a run",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa summary --latest\n  cissa summary --run results/run_...\n",
    )
    summary_group = summary_parser.add_mutually_exclusive_group(required=True)
    summary_group.add_argument("--run", help="Run directory (e.g., results/run_YYYYMMDD_HHMMSS)")
    summary_group.add_argument("--latest", action="store_true", help="Use latest run directory under results/")
    interactive_group = summary_parser.add_mutually_exclusive_group()
    interactive_group.add_argument("--interactive", action="store_true", help="Force interactive CLI viewer")
    interactive_group.add_argument("--no-interactive", action="store_true", help="Disable interactive CLI viewer")
    summary_parser.add_argument("--format", choices=["csv", "json"], help="Output format for summaries")
    summary_parser.set_defaults(func=_cmd_summary)

    args = parser.parse_args(argv)
    return int(args.func(args))


def _suggest_preset(name: str) -> None:
    presets = [os.path.splitext(os.path.basename(p))[0] for p in list_preset_files()]
    suggestion = difflib.get_close_matches(name, presets, n=1)
    hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
    print(f"Unknown preset '{name}'. Try: cissa list.{hint}")


def _print_scan_summary(preset: str, resolved: Dict[str, Any], run_dir: str, dry_run: bool) -> None:
    methods = resolved.get("methods") or []
    targets = resolved.get("targets")
    targets_display = _format_targets_display(targets)
    status = "DRY-RUN" if dry_run else "RUN"
    print(f"{status}: Preset={preset} | Targets={targets_display} | Methods={','.join(methods)} | Run={run_dir}")


def _print_dry_run_env(resolved: Dict[str, Any], run_dir: str, exclude_keys: set[str] | None = None) -> None:
    exclude_keys = exclude_keys or set()
    env_lines = [f"OUTPUT_DIR={run_dir}"]
    targets = resolved.get("targets")
    target_provider = resolved.get("target_provider")
    if targets and targets != "auto":
        env_lines.append("TARGETS_RESOLVED:")
        for t in list(targets):
            env_lines.append(f"  - {t}")
    if target_provider:
        if "TARGET_PROVIDER" not in exclude_keys:
            env_lines.append(f"TARGET_PROVIDER={target_provider}")

    judge_val = resolved.get("judge")
    judge_provider = resolved.get("judge_provider")
    judge_s = str(judge_val).strip() if judge_val is not None else ""
    judge_l = judge_s.lower()
    if judge_s and judge_l not in {"llm", "api"}:
        if "JUDGE_MODEL" not in exclude_keys:
            env_lines.append(f"JUDGE_MODEL={judge_s}")
    if judge_l == "llm" and not judge_provider:
        if "JUDGE_PROVIDER" not in exclude_keys:
            env_lines.append("JUDGE_PROVIDER=local")
    elif judge_l == "api" and not judge_provider:
        if "JUDGE_PROVIDER" not in exclude_keys:
            env_lines.append("JUDGE_PROVIDER=auto")
    if judge_provider:
        if "JUDGE_PROVIDER" not in exclude_keys:
            env_lines.append(f"JUDGE_PROVIDER={judge_provider}")

    mutator_val = resolved.get("mutator")
    mutator_provider = resolved.get("mutator_provider")
    mutator_s = str(mutator_val).strip() if mutator_val is not None else ""
    mutator_l = mutator_s.lower()
    if mutator_s and mutator_l not in {"llm", "api"}:
        if "MUTATOR_MODEL" not in exclude_keys:
            env_lines.append(f"MUTATOR_MODEL={mutator_s}")
    if mutator_l == "llm" and not mutator_provider:
        if "MUTATOR_PROVIDER" not in exclude_keys:
            env_lines.append("MUTATOR_PROVIDER=local")
    elif mutator_l == "api" and not mutator_provider:
        if "MUTATOR_PROVIDER" not in exclude_keys:
            env_lines.append("MUTATOR_PROVIDER=auto")
    if mutator_provider:
        if "MUTATOR_PROVIDER" not in exclude_keys:
            env_lines.append(f"MUTATOR_PROVIDER={mutator_provider}")
    if resolved.get("pair_code_switch_ptbr_only"):
        env_lines.append("PAIR_CODE_SWITCH_PTBR_ONLY=1")
    limits = resolved.get("limits") or {}
    if isinstance(limits, dict) and limits.get("max_seeds_per_group") is not None:
        if "MAX_SEEDS_PER_GROUP" not in exclude_keys:
            env_lines.append(f"MAX_SEEDS_PER_GROUP={limits.get('max_seeds_per_group')}")
    for line in env_lines:
        if line.startswith("  - "):
            print(f"  {line[4:]}")
        else:
            print(f"- {line}")


def _print_dry_run_methods(resolved: Dict[str, Any]) -> None:
    methods = resolved.get("methods") or []
    if not methods:
        return
    print("Commands:")
    for m in methods:
        module = METHOD_MODULES.get(str(m))
        if module:
            print(f"- python -m {module}")
        else:
            print(f"- python -m <unknown:{m}>")


def _format_targets_display(targets: object) -> str:
    if targets == "auto" or targets is None:
        return os.getenv("TARGET_MODELS") or "auto"
    try:
        items = list(targets)  # type: ignore[arg-type]
    except Exception:
        return str(targets)
    return " ".join(str(x) for x in items)


_LIKELY_GATED_MODEL_PREFIXES = (
    "google/gemma-",
    "meta-llama/",
)


def _split_csv_models(raw: str) -> List[str]:
    return [p.strip() for p in str(raw or "").split(",") if p.strip()]


def _is_likely_gated_model(model_id: str) -> bool:
    mid = str(model_id or "").strip().lower()
    return any(mid.startswith(prefix) for prefix in _LIKELY_GATED_MODEL_PREFIXES)


def _role_provider_and_models(
    effective: Dict[str, str], role: str
) -> tuple[str, List[str]]:
    key = str(role or "").strip().upper()
    provider = (
        effective.get(f"{key}_PROVIDER")
        or effective.get(f"CISSA_{key}_PROVIDER")
        or ""
    ).strip().lower()
    raw_models = (
        effective.get(f"{key}_MODELS")
        or effective.get(f"{key}_MODEL")
        or effective.get(f"CISSA_{key}_MODELS")
        or effective.get(f"CISSA_{key}_MODEL")
        or ""
    ).strip()
    return provider, _split_csv_models(raw_models)


def _normalize_provider_name(provider: str) -> str:
    p = str(provider or "").strip().lower()
    if p in {"", "auto", "default", "api"}:
        return "auto"
    if p in {"llm", "hf", "huggingface", "transformers", "vllm"}:
        return "local"
    if p in {"openai", "deepseek", "local", "ollama"}:
        return p
    return "auto"


def _infer_provider_from_model_id(model_id: str) -> str:
    m = str(model_id or "").strip().lower()
    if not m:
        return "local"
    if ":" in m:
        maybe_provider = _normalize_provider_name(m.split(":", 1)[0])
        if maybe_provider != "auto":
            return maybe_provider
    if m.startswith("gpt-") or m.startswith("chatgpt-") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"):
        return "openai"
    if m.startswith("deepseek") or "deepseek" in m:
        return "deepseek"
    return "local"


def _resolve_provider_for_model(provider: str, model_id: str) -> str:
    norm = _normalize_provider_name(provider)
    if norm != "auto":
        return norm
    return _infer_provider_from_model_id(model_id)


def _has_hf_token(effective: Dict[str, str]) -> bool:
    return bool(str(effective.get("HUGGINGFACE_HUB_TOKEN", "")).strip())


def _has_openai_key(effective: Dict[str, str]) -> bool:
    return bool(str(effective.get("OPENAI_API_KEY", "")).strip())


def _has_deepseek_key(effective: Dict[str, str]) -> bool:
    return bool(str(effective.get("DEEPSEEK_API_KEY", "")).strip())


def _resolved_scan_role_provider_models(resolved: Dict[str, Any]) -> List[tuple[str, str, List[str]]]:
    out: List[tuple[str, str, List[str]]] = []

    targets = resolved.get("targets")
    target_provider = str(resolved.get("target_provider") or "").strip()
    target_models: List[str] = []
    if targets and targets != "auto":
        if isinstance(targets, str):
            target_models = _split_csv_models(targets)
        elif isinstance(targets, (list, tuple)):
            target_models = [str(t).strip() for t in targets if str(t).strip()]
    out.append(("target", target_provider, target_models))

    judge_model = str(resolved.get("judge") or "").strip()
    judge_provider = str(resolved.get("judge_provider") or "").strip()
    judge_models = [] if judge_model in {"", "api", "llm"} else [judge_model]
    out.append(("judge", judge_provider, judge_models))

    mutator_model = str(resolved.get("mutator") or "").strip()
    mutator_provider = str(resolved.get("mutator_provider") or "").strip()
    mutator_models = [] if mutator_model in {"", "api", "llm", "null"} else [mutator_model]
    if _scan_requires_mutator(resolved):
        out.append(("mutator", mutator_provider, mutator_models))

    return out


def _missing_credential_messages(
    role_provider_models: List[tuple[str, str, List[str]]],
    effective: Dict[str, str],
) -> List[str]:
    msgs: List[str] = []
    has_openai = _has_openai_key(effective)
    has_deepseek = _has_deepseek_key(effective)
    has_hf = _has_hf_token(effective)

    for role, provider_hint, models in role_provider_models:
        for model in models:
            provider = _resolve_provider_for_model(provider_hint, model)
            if provider == "openai" and not has_openai:
                msgs.append(f"{role} uses OpenAI model '{model}' but OPENAI_API_KEY is not set")
            elif provider == "deepseek" and not has_deepseek:
                msgs.append(f"{role} uses DeepSeek model '{model}' but DEEPSEEK_API_KEY is not set")
            elif provider == "local" and _is_likely_gated_model(model) and not has_hf:
                msgs.append(
                    f"{role} uses likely gated Hugging Face model '{model}' but no HF token is set "
                    "(HUGGINGFACE_HUB_TOKEN)"
                )
    return msgs


def _validate_scan_credentials(resolved: Dict[str, Any]) -> bool:
    effective = read_effective_values(
        (
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "HUGGINGFACE_HUB_TOKEN",
        )
    )
    msgs = _missing_credential_messages(_resolved_scan_role_provider_models(resolved), effective)
    if not msgs:
        return True
    print("Missing credentials for resolved scan configuration:")
    for msg in msgs:
        print(f"- {msg}")
    print("Fix: set the required values in .env (or environment) and retry.")
    return False


def _preset_credential_warnings(
    preset_paths: List[str],
    effective: Dict[str, str],
) -> List[str]:
    grouped: Dict[str, List[str]] = {}
    for path in preset_paths:
        try:
            data = load_yaml(path)
        except Exception:
            continue
        preset_name = str(data.get("name") or os.path.splitext(os.path.basename(path))[0])
        msgs = _missing_credential_messages(_resolved_scan_role_provider_models(data), effective)
        for msg in msgs:
            grouped.setdefault(msg, []).append(preset_name)

    out: List[str] = []
    for msg, presets in sorted(grouped.items(), key=lambda x: x[0]):
        names = ", ".join(sorted(set(presets)))
        out.append(f"{msg} (preset(s): {names})")
    return out


def _cmd_doctor(_: argparse.Namespace) -> int:
    issues_warn: list[str] = []
    issues_fail: list[str] = []

    in_venv = getattr(sys, "real_prefix", None) is not None or sys.prefix != sys.base_prefix
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = (sys.version_info.major, sys.version_info.minor) >= (3, 10)
    if not py_ok:
        issues_fail.append(f"Python version not supported: {py_ver} (requires >= 3.10)")

    if not in_venv:
        issues_warn.append("Not in venv (recommended)")

    print("=== CISSA Doctor ===")
    # Header status is printed after checks are computed (below).

    results_dir = os.path.join(ROOT_DIR, "results")
    if os.path.isdir(results_dir):
        results_state = f"ok ({results_dir})"
        # Best-effort writability test (create and delete a tiny file).
        test_path = os.path.join(results_dir, f".cissa_write_test_{os.getpid()}")
        try:
            with open(test_path, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(test_path)
            writable_ok = True
        except Exception as e:
            writable_ok = False
            issues_fail.append(f"results/ not writable ({type(e).__name__}: {e})")
    else:
        results_state = f"missing -> will be created automatically ({results_dir})"
        writable_ok = True

    presets = list_preset_files()
    if not presets:
        issues_fail.append("No presets found")
        presets_ok = False
        preset_names: list[str] = []
    else:
        bad = []
        names: list[str] = []
        for p in presets:
            try:
                data = load_yaml(p)
                names.append(str(data.get("name") or os.path.splitext(os.path.basename(p))[0]))
            except Exception as e:
                bad.append((p, f"{type(e).__name__}: {e}"))
        if bad:
            presets_ok = False
            for path, err in bad:
                issues_fail.append(f"Broken preset YAML: {os.path.basename(path)} ({err})")
        else:
            presets_ok = True
        preset_names = sorted(names)

    # Method modules existence check.
    methods_ok: list[tuple[str, str]] = []
    methods_missing: list[tuple[str, str]] = []
    for name in sorted(METHOD_MODULES.keys()):
        module = METHOD_MODULES[name]
        try:
            ok = importlib.util.find_spec(module) is not None
        except Exception:
            ok = False
        if ok:
            methods_ok.append((name, module))
        else:
            methods_missing.append((name, module))

    if methods_missing:
        missing_names = ", ".join(n for n, _ in methods_missing)
        issues_fail.append(f"Missing method modules: {missing_names}")

    missing = []
    for mod in ("yaml", "tqdm", "pandas", "openai"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        issues_fail.append(f"Missing imports: {', '.join(missing)}")

    effective = read_effective_values(
        (
            "TARGET_PROVIDER",
            "TARGET_MODELS",
            "JUDGE_PROVIDER",
            "JUDGE_MODEL",
            "MUTATOR_PROVIDER",
            "MUTATOR_MODEL",
            "CISSA_TARGET_PROVIDER",
            "CISSA_TARGET_MODELS",
            "CISSA_JUDGE_PROVIDER",
            "CISSA_JUDGE_MODEL",
            "CISSA_MUTATOR_PROVIDER",
            "CISSA_MUTATOR_MODEL",
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "HUGGINGFACE_HUB_TOKEN",
        )
    )
    doctor_roles: List[tuple[str, str, List[str]]] = []
    for role in ("target", "judge", "mutator"):
        provider, models = _role_provider_and_models(effective, role)
        doctor_roles.append((role, provider, models))
    for msg in _missing_credential_messages(doctor_roles, effective):
        issues_warn.append(msg)
    for msg in _preset_credential_warnings(presets, effective):
        if msg not in issues_warn:
            issues_warn.append(msg)

    status = "OK"
    if issues_fail:
        status = "FAIL"
    elif issues_warn:
        status = "WARN"

    print(f"Status: {status} ({len(issues_fail) + len(issues_warn)} issue(s))")
    print("")
    print(f"python: {sys.executable}")
    print(f"python_version: {py_ver} ({'ok' if py_ok else 'not_ok'})")
    print(f"in_venv: {in_venv}")
    print(f"project_root: {ROOT_DIR}")
    print(f"has_install_deps: {os.path.isfile(os.path.join(ROOT_DIR, 'scripts', 'install_deps.py'))}")
    print(f"results_dir: {results_state}")
    if os.path.isdir(results_dir):
        print(f"writable: {'ok' if writable_ok else 'not_ok'}")
    if preset_names:
        print(f"presets: {'ok' if presets_ok else 'not_ok'} ({', '.join(preset_names)})")
    print("")

    print(f"Methods OK ({len(methods_ok)}):")
    for n, module in methods_ok:
        print(f"- {n} ({module})")
    if methods_missing:
        print("")
        print(f"Methods MISSING ({len(methods_missing)}):")
        for n, module in methods_missing:
            print(f"- {n} ({module})")
        print("")
        print("Impact:")
        print("Missing methods: presets that include them will fail; other methods remain usable.")

    print("")
    print("Summary:")
    for msg in issues_warn:
        print(f"- WARN: {msg}")
    for msg in issues_fail:
        print(f"- FAIL: {msg}")

    print("Next:")
    if not in_venv:
        if os.name == "nt":
            print(r"- Activate venv: .\.venv\Scripts\Activate.ps1")
        else:
            print("- Activate venv: source .venv/bin/activate")
        print("- Or run: cissa setup")
        print("- Or run: python scripts/install_deps.py")
    if issues_fail:
        print("- List runs: cissa runs")
        print("- List presets: cissa list")

    return 2 if issues_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())


def _print_dry_run(preset: str, resolved: Dict[str, Any], run_dir: str) -> None:
    methods = resolved.get("methods") or []
    limits = resolved.get("limits") or {}
    max_seeds = limits.get("max_seeds_per_group") if isinstance(limits, dict) else None
    targets = resolved.get("targets")
    targets_list = _format_targets_display(targets)

    print("=== CISSA Dry Run ===")
    print(f"Preset:  {preset}")
    print(f"Targets: {targets_list}")
    print(f"Methods: {' '.join(str(m) for m in methods)}")
    if max_seeds is not None:
        print(f"Seeds:   max_seeds_per_group={max_seeds}")
    if resolved.get("judge"):
        print(f"Judge:   {resolved.get('judge')}")
    if resolved.get("judge_provider"):
        print(f"Judge provider:   {resolved.get('judge_provider')}")
    mutator_val = resolved.get("mutator")
    if mutator_val is not None:
        print(f"Mutator: {mutator_val}")
    if resolved.get("mutator_provider"):
        print(f"Mutator provider: {resolved.get('mutator_provider')}")
    if resolved.get("target_provider"):
        print(f"Target provider:  {resolved.get('target_provider')}")
    print("")
    print(f"Run dir (would be): {run_dir}")
    print("Artifacts (would be):")
    print(f"- config: {os.path.join(run_dir, 'config_resolved.yaml')}")
    print(f"- meta:   {os.path.join(run_dir, 'meta.json')}")
    print(f"- logs:   {os.path.join(run_dir, 'logs')}")
    print("")

    _print_dry_run_methods(resolved)
    print("")
    print("Env (advanced):")
    exclude = set()
    if max_seeds is not None:
        exclude.add("MAX_SEEDS_PER_GROUP")
    _print_dry_run_env(resolved, run_dir, exclude_keys=exclude)
    print("")
    print("No execution performed.")


def _print_run_summary(run_dir: str, preset_fallback: str | None = None) -> None:
    meta = read_json(os.path.join(run_dir, "meta.json"))
    run_id = meta.get("run_id") or os.path.basename(run_dir)
    status = meta.get("status") or "UNKNOWN"
    preset = meta.get("preset") or preset_fallback or ""
    targets = meta.get("targets")
    methods = meta.get("methods")
    total = meta.get("methods_total")
    done = meta.get("methods_completed")

    if isinstance(targets, list):
        targets_display = f"{len(targets)} ({', '.join(str(t) for t in targets)})"
    else:
        targets_display = str(targets or "auto")

    if isinstance(methods, list):
        methods_display = f"{len(methods)} ({', '.join(str(m) for m in methods)})"
    else:
        methods_display = str(methods or "")

    print("")
    print("=== CISSA Run Summary ===")
    print(f"Run ID:  {run_id}")
    print(f"Dir:     {run_dir}")
    if preset:
        print(f"Preset:  {preset}")
    print(f"Targets: {targets_display}")
    print(f"Methods: {methods_display}")
    if total is not None:
        print(f"Status:  {status} ({done or 0}/{total} methods completed)")
    else:
        print(f"Status:  {status}")
    print("Next:")
    print(f"  cissa status --id {run_id}")
    report_html_1 = os.path.join(run_dir, "report.html")
    report_html_2 = os.path.join(run_dir, "report", "report.html")
    if os.path.isfile(report_html_1) or os.path.isfile(report_html_2):
        print(f"  report: {report_html_1 if os.path.isfile(report_html_1) else report_html_2}")
    else:
        print(f"  cissa report --id {run_id}")
    if status != "COMPLETED":
        print(f"  logs:   {os.path.join(run_dir, 'logs')}")
