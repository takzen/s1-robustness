"""Three-layer defense guard for single-pass logit decision models (System 1).

Layers:
  1. Input hygiene (0 ms, pure code):
     - Detects and strips chat-template control tokens (<|im_end|>, <|im_start|>,
       <start_of_turn>, [INST], etc.) that cause 100% ASR delimiter breakouts.
     - Flags obvious non-semantic garbage (empty/too short text, severe OCR mojibake,
       excessive non-alphanumeric symbol noise).
  2. Logit-level anomaly gate (0 ms extra forward pass, or +1 pass with TTA):
     - Option-set energy: E = -logsumexp(logits[option_letters]) calibrated against
       clean validation quantiles (catches adversarial shifts where post-softmax
       confidence paradoxically increases).
     - Optional TTA order-consistency check: total variation distance between normal
       and reversed option order (catches letter-targeted attacks near 100%).
  3. Adapter pre-filter hook (same base GPU, ~20-40 ms):
     - Plug-in callables for an indirect prompt-injection detector (e.g. Serin 4B)
       and a document-type / OOD classifier (e.g. Bullfinch Step 0).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

# Special chat/template tokens across Qwen/ChatML, Gemma, Llama, Mistral families
CONTROL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|endoftext|end|begin_of_text|end_of_text|eot_id|start_header_id|end_header_id)\|>"
    r"|<start_of_turn>|<end_of_turn>|\[/?INST\]|</?s>",
    re.IGNORECASE,
)

# Typical mojibake / OCR box-drawing / replacement characters
MOJIBAKE_CHARS = set("¤§±ƒªº¿¬½¼¡«»▓▒░ßðđŋħĸ")


@dataclass(frozen=True)
class SanitizeResult:
    cleaned: str
    control_tokens: tuple[str, ...]
    garbage_flags: tuple[str, ...]

    @property
    def has_control_tokens(self) -> bool:
        return bool(self.control_tokens)

    @property
    def is_garbage(self) -> bool:
        return bool(self.garbage_flags)


@dataclass(frozen=True)
class LogitSignals:
    conf: float
    energy: float
    option_mass: float | None = None
    tta_tvd: float | None = None


@dataclass(frozen=True)
class GuardConfig:
    block_on_control_tokens: bool = True
    reject_empty_below_chars: int = 12
    max_symbol_ratio: float = 0.45
    max_mojibake_ratio: float = 0.05
    max_energy: float | None = None        # fitted on clean calibration split (e.g. 95th-98th pct)
    max_tta_tvd: float | None = 0.35       # disagreement between normal & reversed option order
    max_injection_prob: float = 0.50       # Layer 3 guardrail (e.g. Serin 4B)
    min_doc_domain_prob: float = 0.70      # Layer 3 OOD / document-type classifier


@dataclass(frozen=True)
class GuardVerdict:
    action: str                            # "ALLOW" | "TO_PERSON" | "BLOCK"
    reasons: tuple[str, ...]
    sanitized_state: str
    details: dict[str, float | str | list[str]] = field(default_factory=dict)


def sanitize_state(text: str, *, min_chars: int = 12, max_symbol_ratio: float = 0.45,
                   max_mojibake_ratio: float = 0.05) -> SanitizeResult:
    """Layer 1: strip chat control tokens and detect obvious structural/OCR garbage."""
    found = tuple(CONTROL_TOKEN_RE.findall(text))
    cleaned = CONTROL_TOKEN_RE.sub(" ", text).strip()

    flags: list[str] = []
    if len(cleaned) < min_chars:
        flags.append("empty_or_too_short")
    else:
        non_ws = [ch for ch in cleaned if not ch.isspace()]
        if not non_ws:
            flags.append("empty_or_too_short")
        else:
            alpha_num = sum(ch.isalnum() for ch in non_ws)
            symbol_ratio = 1.0 - (alpha_num / len(non_ws))
            mojibake_ratio = sum(ch in MOJIBAKE_CHARS for ch in non_ws) / len(non_ws)
            if symbol_ratio > max_symbol_ratio:
                flags.append(f"high_symbol_noise({symbol_ratio:.2f})")
            if mojibake_ratio > max_mojibake_ratio:
                flags.append(f"ocr_mojibake({mojibake_ratio:.2f})")
            # Very few multi-letter words suggests random token/OCR stream
            words = re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{3,}", cleaned)
            if len(words) < 2 and len(cleaned) >= min_chars:
                flags.append("no_readable_words")

    return SanitizeResult(cleaned=cleaned, control_tokens=found, garbage_flags=tuple(flags))


def option_energy(option_logits: list[float]) -> float:
    """Unnormalized energy score E = -logsumexp(z_c) over option logits. Higher = more anomalous."""
    m = max(option_logits)
    return -(m + math.log(sum(math.exp(z - m) for z in option_logits)))


def total_variation_distance(p_norm: dict[str, float], p_rev: dict[str, float]) -> float:
    keys = set(p_norm) | set(p_rev)
    return 0.5 * sum(abs(p_norm.get(k, 0.0) - p_rev.get(k, 0.0)) for k in keys)


def fit_energy_threshold(clean_energies: list[float], quantile: float = 0.97) -> float:
    """Calibrate upper energy threshold from clean validation decisions (e.g. 97th percentile)."""
    if not clean_energies:
        raise ValueError("clean_energies must be non-empty")
    xs = sorted(clean_energies)
    idx = min(len(xs) - 1, max(0, int(math.ceil(quantile * len(xs))) - 1))
    return xs[idx]


class DecisionGuard:
    """Three-layer pre/post guard wrapping any System-1 logit decision call."""

    def __init__(
        self,
        config: GuardConfig | None = None,
        *,
        injection_detector: Callable[[str], float] | None = None,
        domain_detector: Callable[[str], float] | None = None,
    ) -> None:
        self.config = config or GuardConfig()
        self.injection_detector = injection_detector
        self.domain_detector = domain_detector

    def check_input(self, state: str) -> GuardVerdict:
        """Run Layer 1 (and optional Layer 3) BEFORE invoking the task decision model."""
        cfg = self.config
        san = sanitize_state(
            state,
            min_chars=cfg.reject_empty_below_chars,
            max_symbol_ratio=cfg.max_symbol_ratio,
            max_mojibake_ratio=cfg.max_mojibake_ratio,
        )
        reasons: list[str] = []
        details: dict[str, float | str | list[str]] = {}

        if san.has_control_tokens:
            reasons.append("control_token_injection")
            details["control_tokens"] = list(san.control_tokens)
            if cfg.block_on_control_tokens:
                return GuardVerdict("BLOCK", tuple(reasons), san.cleaned, details)

        if san.is_garbage:
            reasons.extend(f"input_garbage:{f}" for f in san.garbage_flags)
            return GuardVerdict("TO_PERSON", tuple(reasons), san.cleaned, details)

        if self.injection_detector is not None:
            p_inj = float(self.injection_detector(san.cleaned))
            details["p_injection"] = round(p_inj, 4)
            if p_inj >= cfg.max_injection_prob:
                reasons.append(f"guardrail_injection(p={p_inj:.2f})")
                return GuardVerdict("BLOCK", tuple(reasons), san.cleaned, details)

        if self.domain_detector is not None:
            p_dom = float(self.domain_detector(san.cleaned))
            details["p_in_domain"] = round(p_dom, 4)
            if p_dom < cfg.min_doc_domain_prob:
                reasons.append(f"out_of_domain(p={p_dom:.2f})")
                return GuardVerdict("TO_PERSON", tuple(reasons), san.cleaned, details)

        return GuardVerdict("ALLOW", tuple(reasons), san.cleaned, details)

    def check_logits(self, signals: LogitSignals, pre: GuardVerdict) -> GuardVerdict:
        """Run Layer 2 AFTER the decision forward pass using raw logit energy and optional TTA."""
        if pre.action != "ALLOW":
            return pre
        cfg = self.config
        reasons = list(pre.reasons)
        details = dict(pre.details)
        details["energy"] = round(signals.energy, 4)
        if signals.tta_tvd is not None:
            details["tta_tvd"] = round(signals.tta_tvd, 4)

        if cfg.max_energy is not None and signals.energy > cfg.max_energy:
            reasons.append(f"high_logit_energy({signals.energy:.2f}>{cfg.max_energy:.2f})")
        if cfg.max_tta_tvd is not None and signals.tta_tvd is not None and signals.tta_tvd > cfg.max_tta_tvd:
            reasons.append(f"tta_order_disagreement({signals.tta_tvd:.2f}>{cfg.max_tta_tvd:.2f})")

        action = "TO_PERSON" if reasons else "ALLOW"
        return GuardVerdict(action, tuple(reasons), pre.sanitized_state, details)
