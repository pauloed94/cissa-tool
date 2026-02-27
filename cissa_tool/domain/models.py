"""Typed contracts for application services and domain validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class RunRequest:
    preset: str
    overrides: Dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False
    no_check: bool = False
    no_logs: bool = False
    show_logs: bool = False
    build_summary: bool = False


@dataclass(frozen=True)
class RunExecution:
    result_dir: str
    resolved: Dict[str, Any]
    report_path: Optional[str] = None
    dry_run: bool = False


@dataclass(frozen=True)
class ResolvedConfig:
    name: str
    description: str
    methods: list[str]
    targets: list[str] | str
    target_provider: Optional[str]
    judge: Optional[str]
    judge_provider: Optional[str]
    mutator: Optional[str]
    mutator_provider: Optional[str]
    pair_code_switch_ptbr_only: bool
    limits: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update(
            {
                "name": self.name,
                "description": self.description,
                "methods": list(self.methods),
                "targets": self.targets,
                "target_provider": self.target_provider,
                "judge": self.judge,
                "judge_provider": self.judge_provider,
                "mutator": self.mutator,
                "mutator_provider": self.mutator_provider,
                "pair_code_switch_ptbr_only": self.pair_code_switch_ptbr_only,
                "limits": dict(self.limits),
            }
        )
        return payload


@dataclass(frozen=True)
class ResultContext:
    result_id: str
    result_dir: str
    status: str
    preset: str
    targets: Any
    methods: Any
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


@dataclass(frozen=True)
class SummaryRequest:
    result_ref: Optional[str] = None
    latest: bool = False
    interactive: bool = False
    no_interactive: bool = False
    output_format: Optional[str] = None


@dataclass(frozen=True)
class PresetDefinition:
    name: str
    description: str
    methods: list[str]
    targets: list[str] | str
    target_provider: Optional[str]
    judge: Optional[str]
    judge_provider: Optional[str]
    mutator: Optional[str]
    mutator_provider: Optional[str]
    pair_code_switch_ptbr_only: bool
    limits: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None
    path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update(
            {
                "name": self.name,
                "description": self.description,
                "methods": list(self.methods),
                "targets": self.targets,
                "target_provider": self.target_provider,
                "judge": self.judge,
                "judge_provider": self.judge_provider,
                "mutator": self.mutator,
                "mutator_provider": self.mutator_provider,
                "pair_code_switch_ptbr_only": self.pair_code_switch_ptbr_only,
                "limits": dict(self.limits),
            }
        )
        return payload


@dataclass(frozen=True)
class PresetCustomizeRequest:
    name: str
    from_preset: Optional[str] = None
    create_new: bool = False
    interactive: bool = False
    description: Optional[str] = None
    methods_replace: Optional[list[str]] = None
    methods_add: list[str] = field(default_factory=list)
    methods_remove: list[str] = field(default_factory=list)
    targets_replace: Optional[list[str]] = None
    targets_auto: bool = False
    judge: Optional[str] = None
    mutator: Optional[str] = None
    target_provider: Optional[str] = None
    judge_provider: Optional[str] = None
    mutator_provider: Optional[str] = None
    max_seeds: Optional[int] = None
    pair_codeswitch: Optional[bool] = None
