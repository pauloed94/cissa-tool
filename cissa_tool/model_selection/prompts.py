from __future__ import annotations

import getpass
from typing import List, Sequence, Tuple

from .catalog import normalize_models

Option = Tuple[str, str]


def choose_option(title: str, options: Sequence[Option], *, default_key: str | None = None) -> str:
    if not options:
        raise ValueError("No options available.")

    print(title)
    for idx, (_, label) in enumerate(options, start=1):
        print(f"  {idx}. {label}")

    default_index = None
    if default_key:
        for idx, (key, _) in enumerate(options, start=1):
            if key == default_key:
                default_index = idx
                break

    while True:
        suffix = f" [{default_index}]" if default_index is not None else ""
        raw = input(f"Choose an option{suffix}: ").strip()
        if not raw and default_index is not None:
            return options[default_index - 1][0]
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                return options[idx - 1][0]
        print("Invalid choice. Enter the number of an option.")


def choose_models(
    *,
    title: str,
    presets: Sequence[str],
    allow_multiple: bool,
    default_models: Sequence[str] | None = None,
) -> List[str]:
    defaults = [str(m).strip() for m in (default_models or []) if str(m).strip()]
    current = list(defaults)

    print(title)
    if presets:
        print("Preset models:")
        for idx, model in enumerate(presets, start=1):
            print(f"  {idx}. {model}")
        print("  c. Enter custom model id")
    else:
        print("No presets available for this provider. Use custom model id.")

    if current:
        print(f"Current value: {', '.join(current)}")

    while True:
        if presets:
            hint = "comma-separated numbers" if allow_multiple else "a number"
            raw = input(
                f"Select {hint}, 'c' for custom, 'r' to remove from current, direct model id(s), or Enter to keep current: "
            ).strip()
            raw_l = raw.lower()
            if not raw and current:
                return current
            if raw_l in {"c", "custom"}:
                return _choose_custom_models(allow_multiple=allow_multiple, defaults=current)
            if raw_l in {"r", "remove"}:
                if not current:
                    print("No currently selected models to remove.")
                    continue
                updated = choose_models_to_remove(current)
                if updated is None:
                    continue
                current = updated
                if current:
                    print(f"Updated current value: {', '.join(current)}")
                    return current
                print("All models were removed.")
                print("Enter new model id(s), choose preset indices, or press Enter to save empty selection.")
                if allow_multiple:
                    raw_empty = input("Save empty selection? [y/N]: ").strip().lower()
                    if raw_empty in {"y", "yes"}:
                        return []
                continue

            picks = [p.strip() for p in raw.split(",") if p.strip()]
            if not picks:
                print("No selection provided.")
                continue

            # Numeric input selects from preset list; otherwise treat as direct model ids.
            if all(p.isdigit() for p in picks):
                if not allow_multiple and len(picks) > 1:
                    print("Only one model can be selected for this role.")
                    continue
                chosen: List[str] = []
                ok = True
                for p in picks:
                    idx = int(p)
                    if idx < 1 or idx > len(presets):
                        ok = False
                        break
                    candidate = presets[idx - 1]
                    if candidate not in chosen:
                        chosen.append(candidate)
                if ok and chosen:
                    return chosen
                print("Invalid model selection.")
                continue

            try:
                return normalize_models(raw, allow_multiple=allow_multiple)
            except ValueError as e:
                print(str(e))
            continue

        return _choose_custom_models(allow_multiple=allow_multiple, defaults=defaults)


def _choose_custom_models(*, allow_multiple: bool, defaults: Sequence[str]) -> List[str]:
    current = ",".join(defaults)
    label = "model id(s), comma-separated" if allow_multiple else "model id"
    while True:
        suffix = f" [{current}]" if current else ""
        raw = input(f"Enter {label}{suffix}: ").strip()
        if not raw and current:
            raw = current
        try:
            return normalize_models(raw, allow_multiple=allow_multiple)
        except ValueError as e:
            print(str(e))


def prompt_secret(prompt: str) -> str:
    while True:
        value = getpass.getpass(prompt).strip()
        if value:
            return value
        print("Value cannot be empty.")


def choose_models_to_remove(current: Sequence[str]) -> List[str] | None:
    print("Current models:")
    for idx, model in enumerate(current, start=1):
        print(f"  {idx}. {model}")
    print("Enter comma-separated numbers to remove, 'a' to remove all, or 'c' to cancel.")

    while True:
        raw = input("Remove selection: ").strip().lower()
        if raw in {"c", "cancel", ""}:
            return None
        if raw in {"a", "all"}:
            return []
        picks = [p.strip() for p in raw.split(",") if p.strip()]
        if not picks or not all(p.isdigit() for p in picks):
            print("Invalid selection.")
            continue

        remove_idxs: set[int] = set()
        ok = True
        for p in picks:
            idx = int(p)
            if idx < 1 or idx > len(current):
                ok = False
                break
            remove_idxs.add(idx - 1)
        if not ok:
            print("Invalid selection.")
            continue

        return [m for i, m in enumerate(current) if i not in remove_idxs]
