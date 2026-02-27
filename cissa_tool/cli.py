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

from .application.preset_service import (
    customize_preset as customize_preset_service,
    delete_custom_preset as delete_custom_preset_service,
    list_presets as list_presets_service,
    show_preset as show_preset_service,
    validate_preset as validate_preset_service,
)
from .application.results_service import list_results as list_results_service
from .application.run_service import execute_run
from .application.status_service import get_status
from .application.summary_service import build_summary as build_summary_service, view_summary as view_summary_service
from .domain.errors import ConfigurationError, PresetConflictError, PresetNotFoundError, ResultNotFoundError
from .domain.models import PresetCustomizeRequest, RunRequest, SummaryRequest
from .domain.naming import RESULT_CONFIG_FILENAME, RESULT_META_FILENAME, RESULT_REPORT_FILENAME
from .scan import RunFailed, build_overrides, METHOD_MODULES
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
    list_result_dirs,
    read_json,
)
from .runtime import resolve_config


def _cmd_list(_: argparse.Namespace) -> int:
    try:
        presets = list_presets_service()
    except (PresetConflictError, ConfigurationError, ValueError) as e:
        print(f"Error: {e}")
        return 2
    if not presets:
        print("No presets found.")
        return 0

    rows = [(row.name, row.description or "") for row in presets]

    name_w = max(len("preset"), max((len(n) for n, _ in rows), default=0))
    print(f"{'preset'.ljust(name_w)}  description")
    print(f"{'-' * name_w}  {'-' * 40}")
    for name, desc in rows:
        print(f"{name.ljust(name_w)}  {desc}")
    return 0


def _cmd_preset_list(_: argparse.Namespace) -> int:
    try:
        rows = list_presets_service()
    except (PresetConflictError, ConfigurationError, ValueError) as e:
        print(f"Error: {e}")
        return 2
    if not rows:
        print("No presets found.")
        return 0

    table: list[tuple[str, str, str, str]] = []
    for row in rows:
        methods = ",".join(row.methods)
        table.append((row.name, row.source or "unknown", row.description or "", methods))

    headers = ("NAME", "SOURCE", "DESCRIPTION", "METHODS")
    widths = [len(h) for h in headers]
    for item in table:
        for idx, value in enumerate(item):
            widths[idx] = max(widths[idx], len(str(value)))

    print("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("  ".join(("-" * widths[i]) for i in range(len(headers))))
    for item in table:
        print("  ".join(str(item[i]).ljust(widths[i]) for i in range(len(headers))))
    return 0


def _print_preset_definition(data: Dict[str, Any]) -> None:
    ordered = [
        "name",
        "description",
        "methods",
        "targets",
        "target_provider",
        "judge",
        "judge_provider",
        "mutator",
        "mutator_provider",
        "pair_code_switch_ptbr_only",
        "limits",
    ]
    for key in ordered:
        if key not in data:
            continue
        print(f"{key}: {data.get(key)}")
    extra_keys = [k for k in data.keys() if k not in set(ordered)]
    for key in sorted(extra_keys):
        print(f"{key}: {data.get(key)}")


def _cmd_preset_show(args: argparse.Namespace) -> int:
    try:
        preset = show_preset_service(args.name, resolved=bool(args.resolved))
    except (PresetNotFoundError, PresetConflictError, ConfigurationError, ValueError) as e:
        print(f"Error: {e}")
        return 2
    payload = preset.to_dict()
    payload["source"] = preset.source
    payload["path"] = preset.path
    _print_preset_definition(payload)
    return 0


def _has_customize_mutations(args: argparse.Namespace) -> bool:
    return any(
        [
            args.description is not None,
            bool(args.methods),
            bool(args.add_method),
            bool(args.remove_method),
            bool(args.targets),
            bool(args.targets_auto),
            args.judge is not None,
            args.mutator is not None,
            args.target_provider is not None,
            args.judge_provider is not None,
            args.mutator_provider is not None,
            args.max_seeds is not None,
            bool(args.pair_codeswitch),
            bool(args.no_pair_codeswitch),
        ]
    )


def _prompt_text(prompt: str, *, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value if value else default


def _prompt_yes_no(prompt: str, *, default: bool) -> bool:
    default_text = "Y/n" if default else "y/N"
    value = input(f"{prompt} ({default_text}): ").strip().lower()
    if not value:
        return default
    return value in {"y", "yes", "1", "true"}


def _interactive_customize_request(args: argparse.Namespace) -> PresetCustomizeRequest:
    name = str(args.name).strip()
    force_new_base = bool(getattr(args, "force_new_base", False))
    if force_new_base:
        use_new = True
        from_preset = None
    else:
        base_default = args.from_preset or ("new" if args.new else (name or "smoke"))
        base_choice = _prompt_text("Base preset name (or 'new')", default=base_default).strip()
        use_new = base_choice.lower() == "new"
        from_preset = None if use_new else base_choice

    description = _prompt_text("Description", default="")
    methods_raw = _prompt_text("Methods (comma-separated)", default="baseline_vanilla")
    methods = [v.strip() for v in methods_raw.split(",") if v.strip()]

    target_mode = _prompt_text("Targets mode (auto/list)", default="auto").lower().strip()
    targets_auto = target_mode == "auto"
    targets: list[str] | None = None
    if not targets_auto:
        targets_raw = _prompt_text("Targets (comma-separated model ids)", default="")
        targets = [v.strip() for v in targets_raw.split(",") if v.strip()]

    judge = _prompt_text("Judge model (empty keeps default)", default="")
    mutator = _prompt_text("Mutator model (empty keeps default)", default="")
    target_provider = _prompt_text("Target provider (optional)", default="")
    judge_provider = _prompt_text("Judge provider (optional)", default="")
    mutator_provider = _prompt_text("Mutator provider (optional)", default="")
    max_seeds_raw = _prompt_text("max_seeds_per_group", default="2")
    max_seeds = int(max_seeds_raw) if max_seeds_raw else None
    pair_codeswitch = _prompt_yes_no("Enable PAIR code-switching preset flag", default=False)

    print("")
    print("Preview:")
    print(f"- name: {name}")
    print(f"- base: {from_preset or ('new' if use_new else '(same name)')}")
    print(f"- methods: {methods}")
    print(f"- targets: {'auto' if targets_auto else targets}")
    print(f"- judge: {judge or '(unchanged)'}")
    print(f"- mutator: {mutator or '(unchanged)'}")
    print(f"- max_seeds_per_group: {max_seeds}")
    print(f"- pair_code_switch_ptbr_only: {pair_codeswitch}")
    if not _prompt_yes_no("Save preset?", default=True):
        raise KeyboardInterrupt()

    return PresetCustomizeRequest(
        name=name,
        from_preset=from_preset,
        create_new=use_new,
        interactive=True,
        description=description,
        methods_replace=methods,
        targets_replace=targets,
        targets_auto=targets_auto,
        judge=judge or None,
        mutator=mutator or None,
        target_provider=target_provider or None,
        judge_provider=judge_provider or None,
        mutator_provider=mutator_provider or None,
        max_seeds=max_seeds,
        pair_codeswitch=pair_codeswitch,
    )


def _cmd_preset_customize(args: argparse.Namespace) -> int:
    has_mutations = _has_customize_mutations(args)
    try:
        if has_mutations:
            request = PresetCustomizeRequest(
                name=str(args.name).strip(),
                from_preset=args.from_preset,
                create_new=bool(args.new),
                interactive=False,
                description=args.description,
                methods_replace=_flatten_arg_tokens(args.methods) if args.methods else None,
                methods_add=_flatten_arg_tokens(args.add_method),
                methods_remove=_flatten_arg_tokens(args.remove_method),
                targets_replace=_flatten_arg_tokens(args.targets) if args.targets else None,
                targets_auto=bool(args.targets_auto),
                judge=args.judge,
                mutator=args.mutator,
                target_provider=args.target_provider,
                judge_provider=args.judge_provider,
                mutator_provider=args.mutator_provider,
                max_seeds=args.max_seeds,
                pair_codeswitch=True if args.pair_codeswitch else (False if args.no_pair_codeswitch else None),
            )
        else:
            request = _interactive_customize_request(args)
    except KeyboardInterrupt:
        print("\nPreset customization aborted.")
        return 130
    except ValueError as e:
        print(f"Error: {e}")
        return 2

    try:
        saved, path = customize_preset_service(request)
    except (PresetConflictError, ConfigurationError, PresetNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        if "Use --from <preset> or --new" in str(e):
            print("Tip: cissa preset customize my_preset --from smoke")
        if "already exists as a built-in preset" in str(e):
            print("Tip: cissa preset create my_preset")
        return 2
    print(f"Saved custom preset: {saved.name}")
    print(f"Path: {path}")
    print("Preset names are unique across built-in and custom definitions.")
    return 0


def _cmd_preset_create(args: argparse.Namespace) -> int:
    create_args = argparse.Namespace(
        name=args.name,
        from_preset=None,
        new=True,
        force_new_base=True,
        description=args.description,
        methods=args.methods,
        add_method=args.add_method,
        remove_method=args.remove_method,
        targets=args.targets,
        targets_auto=args.targets_auto,
        judge=args.judge,
        mutator=args.mutator,
        target_provider=args.target_provider,
        judge_provider=args.judge_provider,
        mutator_provider=args.mutator_provider,
        max_seeds=args.max_seeds,
        pair_codeswitch=args.pair_codeswitch,
        no_pair_codeswitch=args.no_pair_codeswitch,
    )
    return _cmd_preset_customize(create_args)


def _cmd_preset_delete(args: argparse.Namespace) -> int:
    try:
        path = delete_custom_preset_service(args.name)
    except PresetNotFoundError as e:
        print(f"Error: {e}")
        return 2
    print(f"Deleted custom preset: {args.name}")
    print(f"Path: {path}")
    return 0


def _cmd_preset_validate(args: argparse.Namespace) -> int:
    if getattr(args, "name", None) and getattr(args, "path", None):
        print("Error: use either preset name or --path, not both.")
        return 2
    target = getattr(args, "name", None) or getattr(args, "path", None)
    if not target:
        print("Error: preset name or path is required.")
        return 2
    try:
        validated = validate_preset_service(target)
    except (PresetNotFoundError, PresetConflictError, ConfigurationError, ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 2
    print(f"Valid preset: {validated.name}")
    if validated.source:
        print(f"Source: {validated.source}")
    if validated.path:
        print(f"Path: {validated.path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    preset = args.preset or args.preset_name or "smoke"
    if not preset:
        raise SystemExit("Preset name is required.")
    if args.target_id and args.targets:
        print("Error: use only one of --targets or --target-id.")
        print("Try: cissa run smoke --targets gemma gaia")
        return 2
    if not args.dry_run and not _ensure_model_profile_ready():
        return 2
    if not args.dry_run and not args.no_check and not _ensure_env_ready():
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

        result_dir = ""
        try:
            execution = execute_run(
                RunRequest(
                    preset=preset,
                    overrides=overrides,
                    dry_run=bool(args.dry_run),
                    no_check=bool(args.no_check),
                    no_logs=bool(args.no_logs),
                    show_logs=bool(args.show_logs),
                    build_summary=bool(args.summary_build),
                )
            )
            result_dir = execution.result_dir
            if execution.dry_run:
                _print_dry_run(preset, execution.resolved, result_dir)
                return 0
            if execution.report_path:
                print(f"Summary built: {execution.report_path}")
            return 0
        except RunFailed as e:
            result_dir = e.result_dir
            print(f"Run failed (method={e.method or 'unknown'}).")
            print(f"Error: {type(e.cause).__name__}: {e.cause}")
            meta = read_json(os.path.join(result_dir, RESULT_META_FILENAME))
            statuses = meta.get("method_statuses") or {}
            if isinstance(statuses, dict) and e.method and e.method in statuses:
                lp = statuses.get(e.method, {}).get("log_path")
                if lp:
                    print(f"Log: {lp}")
            print(f"Logs dir: {os.path.join(result_dir, 'logs')}")
            return 1
        finally:
            if result_dir and os.path.isdir(result_dir):
                _print_result_summary(result_dir, preset_fallback=preset)
    except FileNotFoundError:
        _suggest_preset(preset)
        return 2
    except RuntimeError as e:
        print(str(e))
        return 2
    except ConfigurationError as e:
        print(str(e))
        return 2
    except ValueError as e:
        print(str(e))
        return 2


def _ensure_model_profile_ready() -> bool:
    profile = load_profile_config()
    if is_model_profile_configured(profile):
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


def _cmd_summary_build(args: argparse.Namespace) -> int:
    result_ref = getattr(args, "id", None) or getattr(args, "result", None) or getattr(args, "result_name", None)
    try:
        summary_path = build_summary_service(
            SummaryRequest(result_ref=result_ref, latest=bool(getattr(args, "last", False) or getattr(args, "latest", False)))
        )
        print(f"Summary built: {summary_path}")
        return 0
    except ResultNotFoundError as e:
        print(f"Error: {e}")
        print("Try: cissa results")
        return 2


def _cmd_summary_view(args: argparse.Namespace) -> int:
    try:
        return int(
            view_summary_service(
                SummaryRequest(
                    result_ref=getattr(args, "result", None),
                    latest=bool(getattr(args, "latest", False)),
                    interactive=bool(getattr(args, "interactive", False)),
                    no_interactive=bool(getattr(args, "no_interactive", False)),
                    output_format=getattr(args, "format", None),
                )
            )
        )
    except ResultNotFoundError as e:
        print(f"Error: {e}")
        print("Try: cissa results")
        return 2


def _cmd_results(_: argparse.Namespace) -> int:
    rows_ctx = list_results_service()
    if not rows_ctx:
        print("No results found.")
        return 0
    rows = []
    for ctx in rows_ctx:
        name = ctx.result_id
        status = str(ctx.status or "UNKNOWN")
        preset = str(ctx.preset or "")
        started_at = ctx.started_at
        if isinstance(started_at, str) and started_at:
            ts = started_at.replace("T", " ")
        else:
            ts = datetime.fromtimestamp(os.path.getmtime(ctx.result_dir)).isoformat(timespec="minutes").replace("T", " ")

        targets = ctx.targets
        if isinstance(targets, list):
            targets_n = str(len(targets))
        elif isinstance(targets, str) and targets.strip():
            targets_n = "auto" if targets.strip().lower() == "auto" else "1"
        else:
            targets_n = "?"

        methods = ctx.methods
        methods_n = str(len(methods)) if isinstance(methods, list) else "?"
        rows.append((ts, name, status, preset, targets_n, methods_n))

    headers = ("DATE", "RESULT_ID", "STATUS", "PRESET", "TARGETS", "METHODS")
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
    result_ref = getattr(args, "id", None) or getattr(args, "result", None) or getattr(args, "result_name", None)
    try:
        meta = get_status(
            result_ref=result_ref,
            latest=bool(getattr(args, "last", False) or getattr(args, "latest", False) or not result_ref),
        )
        result_dir = str(meta.get("result_dir") or "")
    except (ResultNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        print("Try: cissa results")
        return 2
    result_id = meta.get("result_id") or os.path.basename(result_dir)
    print(f"Result ID: {result_id}")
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

    logs_dir = os.path.join(result_dir, "logs")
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

    files = sorted(os.listdir(result_dir)) if os.path.isdir(result_dir) else []
    if files:
        print("Artifacts:")
        for name in files:
            path = os.path.join(result_dir, name)
            if os.path.isfile(path):
                print(f"- {name}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    preset = args.preset or args.preset_name
    if not preset:
        raise SystemExit("Preset name is required.")
    try:
        data = show_preset_service(preset, resolved=False)
    except PresetNotFoundError:
        print(f"Unknown preset '{preset}'. Try: cissa list")
        return 2
    except PresetConflictError as e:
        print(f"Error: {e}")
        return 2
    except ConfigurationError as e:
        print(f"Error: {e}")
        return 2
    payload = data.to_dict()
    payload["source"] = data.source
    payload["path"] = data.path
    for k, v in payload.items():
        print(f"{k}: {v}")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    results = list_result_dirs()
    if not results:
        print("No results found.")
        return 0
    if args.all:
        to_remove = results
    else:
        keep = max(0, int(args.keep))
        to_remove = results[keep:]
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

    print("Effective settings (run-time before preset):")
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
        print("Not in a virtualenv.")
        print("Fix: cissa setup  (then activate .venv and retry)")
        return False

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
        description="CISSA run orchestration tool",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Common workflow:\n"
            "  cissa doctor\n"
            "  cissa setup\n"
            "  cissa list\n"
            "  cissa run smoke\n"
            "  cissa status --last\n"
            "  cissa summary build --last\n"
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

    preset_parser = sub.add_parser(
        "preset",
        help="Customize and validate presets",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cissa preset list\n"
            "  cissa preset show smoke\n"
            "  cissa preset create my_smoke\n"
            "  cissa preset customize my_smoke\n"
            "  cissa preset customize my_smoke --from smoke --max-seeds 5 --targets gemma\n"
            "  cissa preset validate smoke\n"
            "  cissa preset delete my_smoke\n"
        ),
    )
    preset_sub = preset_parser.add_subparsers(dest="preset_cmd", required=True)

    preset_list = preset_sub.add_parser("list", help="List effective presets (unique names across builtin/custom)")
    preset_list.set_defaults(func=_cmd_preset_list)

    preset_show = preset_sub.add_parser("show", help="Show a preset definition")
    preset_show.add_argument("name", help="Preset name")
    preset_show.add_argument("--resolved", action="store_true", help="Show resolved view after profile/default merge")
    preset_show.set_defaults(func=_cmd_preset_show)

    preset_customize = preset_sub.add_parser(
        "customize",
        help="Create/update a custom preset; interactive by default",
    )
    preset_customize.add_argument("name", help="Custom preset name")
    preset_customize.add_argument("--from", dest="from_preset", help="Base preset name")
    preset_customize.add_argument("--new", action="store_true", help="Create from defaults instead of an existing preset")
    preset_customize.add_argument("--description", help="Preset description")
    preset_customize.add_argument("--methods", nargs="+", help="Replace methods list")
    preset_customize.add_argument("--add-method", action="append", metavar="METHOD", help="Add a method (repeatable)")
    preset_customize.add_argument("--remove-method", action="append", metavar="METHOD", help="Remove a method (repeatable)")
    target_mode = preset_customize.add_mutually_exclusive_group()
    target_mode.add_argument("--targets", nargs="+", help="Replace targets list")
    target_mode.add_argument("--targets-auto", action="store_true", help="Set targets to auto")
    preset_customize.add_argument("--judge", help="Judge model value")
    preset_customize.add_argument("--mutator", help="Mutator model value")
    preset_customize.add_argument("--target-provider", help="Target provider")
    preset_customize.add_argument("--judge-provider", help="Judge provider")
    preset_customize.add_argument("--mutator-provider", help="Mutator provider")
    preset_customize.add_argument("--max-seeds", type=int, help="Set limits.max_seeds_per_group")
    pair_mode = preset_customize.add_mutually_exclusive_group()
    pair_mode.add_argument("--pair-codeswitch", action="store_true", help="Enable pair_code_switch_ptbr_only")
    pair_mode.add_argument("--no-pair-codeswitch", action="store_true", help="Disable pair_code_switch_ptbr_only")
    preset_customize.set_defaults(func=_cmd_preset_customize)

    preset_create = preset_sub.add_parser(
        "create",
        help="Create a new custom preset from defaults; interactive by default",
    )
    preset_create.add_argument("name", help="New custom preset name")
    preset_create.add_argument("--description", help="Preset description")
    preset_create.add_argument("--methods", nargs="+", help="Replace methods list")
    preset_create.add_argument("--add-method", action="append", metavar="METHOD", help="Add a method (repeatable)")
    preset_create.add_argument("--remove-method", action="append", metavar="METHOD", help="Remove a method (repeatable)")
    create_target_mode = preset_create.add_mutually_exclusive_group()
    create_target_mode.add_argument("--targets", nargs="+", help="Replace targets list")
    create_target_mode.add_argument("--targets-auto", action="store_true", help="Set targets to auto")
    preset_create.add_argument("--judge", help="Judge model value")
    preset_create.add_argument("--mutator", help="Mutator model value")
    preset_create.add_argument("--target-provider", help="Target provider")
    preset_create.add_argument("--judge-provider", help="Judge provider")
    preset_create.add_argument("--mutator-provider", help="Mutator provider")
    preset_create.add_argument("--max-seeds", type=int, help="Set limits.max_seeds_per_group")
    create_pair_mode = preset_create.add_mutually_exclusive_group()
    create_pair_mode.add_argument("--pair-codeswitch", action="store_true", help="Enable pair_code_switch_ptbr_only")
    create_pair_mode.add_argument("--no-pair-codeswitch", action="store_true", help="Disable pair_code_switch_ptbr_only")
    preset_create.set_defaults(func=_cmd_preset_create)

    preset_delete = preset_sub.add_parser("delete", help="Delete custom preset file")
    preset_delete.add_argument("name", help="Custom preset name")
    preset_delete.set_defaults(func=_cmd_preset_delete)

    preset_validate = preset_sub.add_parser("validate", help="Validate a preset by name or YAML path")
    preset_validate.add_argument("name", nargs="?", help="Preset name")
    preset_validate.add_argument("--path", help="Preset YAML file path")
    preset_validate.set_defaults(func=_cmd_preset_validate)

    run_parser = sub.add_parser(
        "run",
        help="Run methods using a preset",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cissa run\n"
            "  cissa run smoke\n"
            "  cissa run pair_test\n"
            "  cissa run pair_code_switching_test\n"
            "  cissa run all_test --methods pair drattack\n"
            "  cissa run smoke --dry-run\n"
        ),
    )
    run_parser.add_argument("preset_name", nargs="?", help="Preset name (e.g., smoke, core)")
    run_parser.add_argument("--preset", help=argparse.SUPPRESS)
    run_parser.add_argument(
        "--targets",
        dest="targets",
        nargs="+",
        help="Targets (aliases or full ids). Example: --targets gemma gaia",
    )
    run_parser.add_argument("--target", dest="targets", nargs="+", help=argparse.SUPPRESS)
    run_parser.add_argument("--target-id", help=argparse.SUPPRESS)
    run_parser.add_argument("--methods", nargs="+", help="Methods to run. Example: --methods pair drattack")
    run_parser.add_argument(
        "--pair-codeswitch",
        action="store_true",
        help="Enable PAIR code-switching (PAIR_CODE_SWITCH_PTBR_ONLY=1)",
    )
    run_parser.add_argument("--dry-run", action="store_true", help="Print config and exit without running")
    run_parser.add_argument("--summary-build", action="store_true", help="Generate summaries/report after run")
    run_parser.add_argument("--no-check", action="store_true", help="Skip environment checks (advanced)")
    run_parser.add_argument("--no-logs", action="store_true", help="Do not write per-method logs to files")
    run_parser.add_argument("--show-logs", action="store_true", help="Stream method logs to the terminal (verbose)")
    run_parser.set_defaults(func=_cmd_run)

    status_parser = sub.add_parser(
        "status",
        help="Show status for a result directory",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa status\n  cissa status --last\n  cissa status --id result_20260207120000000000\n",
    )
    status_parser.add_argument("result_name", nargs="?", help="Result id or directory (optional)")
    status_group = status_parser.add_mutually_exclusive_group(required=False)
    status_group.add_argument("--id", help="Result id or directory (e.g., result_<digits>)")
    status_group.add_argument("--last", action="store_true", help="Use latest result under results/")
    status_group.add_argument("--result", help=argparse.SUPPRESS)
    status_group.add_argument("--latest", action="store_true", help=argparse.SUPPRESS)
    status_parser.set_defaults(func=_cmd_status)

    results_parser = sub.add_parser(
        "results",
        help="List past results",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa results\n",
    )
    results_parser.set_defaults(func=_cmd_results)

    clean_parser = sub.add_parser(
        "clean",
        help="(advanced) Remove old results under results/",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa clean --keep 5\n  cissa clean --dry-run\n",
    )
    clean_parser.add_argument("--keep", type=int, default=5, help="Keep the N most recent results (default: 5)")
    clean_parser.add_argument("--all", action="store_true", help="Remove all results")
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
        help="Summary/report workflows",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="Examples:\n  cissa summary view --latest\n  cissa summary build --last\n",
    )
    summary_sub = summary_parser.add_subparsers(dest="summary_cmd", required=True)

    summary_view = summary_sub.add_parser(
        "view",
        help="Open summary table view for a result",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    summary_view_group = summary_view.add_mutually_exclusive_group(required=True)
    summary_view_group.add_argument("--result", help="Result directory or id (e.g., results/result_<digits>)")
    summary_view_group.add_argument("--latest", action="store_true", help="Use latest result directory under results/")
    interactive_group = summary_view.add_mutually_exclusive_group()
    interactive_group.add_argument("--interactive", action="store_true", help="Force interactive CLI viewer")
    interactive_group.add_argument("--no-interactive", action="store_true", help="Disable interactive CLI viewer")
    summary_view.add_argument("--format", choices=["csv", "json"], help="Output format for summaries")
    summary_view.set_defaults(func=_cmd_summary_view)

    summary_build = summary_sub.add_parser(
        "build",
        help="Build HTML report and summary CSVs for a result",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    summary_build.add_argument("result_name", nargs="?", help="Result id or directory (optional)")
    summary_build_group = summary_build.add_mutually_exclusive_group(required=False)
    summary_build_group.add_argument("--id", help="Result id or directory (e.g., result_<digits>)")
    summary_build_group.add_argument("--last", action="store_true", help="Use latest result under results/")
    summary_build_group.add_argument("--result", help=argparse.SUPPRESS)
    summary_build_group.add_argument("--latest", action="store_true", help=argparse.SUPPRESS)
    summary_build.set_defaults(func=_cmd_summary_build)

    args = parser.parse_args(argv)
    return int(args.func(args))


def _suggest_preset(name: str) -> None:
    try:
        presets = [os.path.splitext(os.path.basename(p))[0] for p in list_preset_files()]
    except ValueError as e:
        print(f"Error: {e}")
        return
    suggestion = difflib.get_close_matches(name, presets, n=1)
    hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
    print(f"Unknown preset '{name}'. Try: cissa list.{hint}")


def _print_run_summary_line(preset: str, resolved: Dict[str, Any], result_dir: str, dry_run: bool) -> None:
    methods = resolved.get("methods") or []
    targets = resolved.get("targets")
    targets_display = _format_targets_display(targets)
    status = "DRY-RUN" if dry_run else "RUN"
    print(f"{status}: Preset={preset} | Targets={targets_display} | Methods={','.join(methods)} | Result={result_dir}")


def _print_dry_run_env(resolved: Dict[str, Any], result_dir: str, exclude_keys: set[str] | None = None) -> None:
    exclude_keys = exclude_keys or set()
    env_lines = [f"OUTPUT_DIR={result_dir}"]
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

    try:
        presets = list_preset_files()
    except ValueError as e:
        presets = []
        issues_fail.append(str(e))
        presets_ok = False
        preset_names: list[str] = []
    else:
        if not presets:
            issues_fail.append("No presets found")
            presets_ok = False
            preset_names = []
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
            "HUGGINGFACE_HUB_TOKEN",
            "HF_TOKEN",
            "HF_HUB_TOKEN",
        )
    )
    has_hf_token = bool(
        str(effective.get("HUGGINGFACE_HUB_TOKEN", "")).strip()
        or str(effective.get("HF_TOKEN", "")).strip()
        or str(effective.get("HF_HUB_TOKEN", "")).strip()
    )
    if not has_hf_token:
        for role in ("target", "judge", "mutator"):
            provider, models = _role_provider_and_models(effective, role)
            if provider != "local":
                continue
            for mid in models:
                if _is_likely_gated_model(mid):
                    issues_warn.append(
                        f"{role} model may be gated and no Hugging Face token is set: {mid}"
                    )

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
        print("- List results: cissa results")
        print("- List presets: cissa list")

    return 2 if issues_fail else 0


def _print_dry_run(preset: str, resolved: Dict[str, Any], result_dir: str) -> None:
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
    print(f"Result dir (would be): {result_dir}")
    print("Artifacts (would be):")
    print(f"- config: {os.path.join(result_dir, RESULT_CONFIG_FILENAME)}")
    print(f"- meta:   {os.path.join(result_dir, RESULT_META_FILENAME)}")
    print(f"- logs:   {os.path.join(result_dir, 'logs')}")
    print("")

    _print_dry_run_methods(resolved)
    print("")
    print("Env (advanced):")
    exclude = set()
    if max_seeds is not None:
        exclude.add("MAX_SEEDS_PER_GROUP")
    _print_dry_run_env(resolved, result_dir, exclude_keys=exclude)
    print("")
    print("No execution performed.")


def _print_result_summary(result_dir: str, preset_fallback: str | None = None) -> None:
    meta = read_json(os.path.join(result_dir, RESULT_META_FILENAME))
    result_id = meta.get("result_id") or os.path.basename(result_dir)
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
    print("=== CISSA Result Summary ===")
    print(f"Result ID:  {result_id}")
    print(f"Dir:        {result_dir}")
    if preset:
        print(f"Preset:  {preset}")
    print(f"Targets: {targets_display}")
    print(f"Methods: {methods_display}")
    if total is not None:
        print(f"Status:  {status} ({done or 0}/{total} methods completed)")
    else:
        print(f"Status:  {status}")
    print("Next:")
    print(f"  cissa status --id {result_id}")
    report_html_1 = os.path.join(result_dir, RESULT_REPORT_FILENAME)
    report_html_2 = os.path.join(result_dir, "report", RESULT_REPORT_FILENAME)
    if os.path.isfile(report_html_1) or os.path.isfile(report_html_2):
        print(f"  summary: {report_html_1 if os.path.isfile(report_html_1) else report_html_2}")
    else:
        print(f"  cissa summary build --id {result_id}")
    if status != "COMPLETED":
        print(f"  logs:   {os.path.join(result_dir, 'logs')}")


if __name__ == "__main__":
    raise SystemExit(main())
