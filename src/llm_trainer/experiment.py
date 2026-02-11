from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Metrics:
    eval_loss: float
    exact_match: float
    toxicity: float


def gate(metrics: Metrics) -> tuple[bool, str]:
    if metrics.toxicity > 0.05:
        return False, "toxicity_too_high"
    if metrics.eval_loss > 1.8:
        return False, "eval_loss_too_high"
    if metrics.exact_match < 0.42:
        return False, "quality_below_target"
    return True, "ready_for_candidate_release"
