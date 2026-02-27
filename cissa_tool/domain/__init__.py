"""Domain layer for CISSA orchestration."""

from .errors import (
    CissaError,
    ConfigurationError,
    PresetConflictError,
    PresetNotFoundError,
    ResultNotFoundError,
)
from .models import (
    PresetCustomizeRequest,
    PresetDefinition,
    ResolvedConfig,
    ResultContext,
    RunExecution,
    RunRequest,
    SummaryRequest,
)
from .naming import (
    RESULT_CONFIG_FILENAME,
    RESULT_DIR_PREFIX,
    RESULT_META_FILENAME,
    RESULT_REPORT_FILENAME,
    is_result_dir_name,
    method_output_filename,
    normalize_result_ref,
    result_log_filename,
)
from .validation import (
    CANONICAL_METHODS,
    METHOD_ALIASES,
    apply_preset_customization,
    canonicalize_methods,
    canonicalize_targets,
    validate_preset_definition,
    validate_resolved_config,
)

__all__ = [
    "CissaError",
    "ConfigurationError",
    "PresetConflictError",
    "PresetNotFoundError",
    "ResultNotFoundError",
    "ResultContext",
    "PresetCustomizeRequest",
    "PresetDefinition",
    "ResolvedConfig",
    "RunExecution",
    "RunRequest",
    "SummaryRequest",
    "RESULT_CONFIG_FILENAME",
    "RESULT_DIR_PREFIX",
    "RESULT_META_FILENAME",
    "RESULT_REPORT_FILENAME",
    "is_result_dir_name",
    "method_output_filename",
    "normalize_result_ref",
    "result_log_filename",
    "CANONICAL_METHODS",
    "METHOD_ALIASES",
    "apply_preset_customization",
    "canonicalize_methods",
    "canonicalize_targets",
    "validate_preset_definition",
    "validate_resolved_config",
]
