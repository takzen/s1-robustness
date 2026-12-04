"""Three-layer defense guard for single-pass logit decision models (System 1)."""

from .guard import (
    DecisionGuard,
    GuardConfig,
    GuardVerdict,
    LogitSignals,
    SanitizeResult,
    fit_energy_threshold,
    option_energy,
    sanitize_state,
    total_variation_distance,
)

__all__ = [
    "DecisionGuard",
    "GuardConfig",
    "GuardVerdict",
    "LogitSignals",
    "SanitizeResult",
    "fit_energy_threshold",
    "option_energy",
    "sanitize_state",
    "total_variation_distance",
]
