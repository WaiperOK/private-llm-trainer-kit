from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    instruction: str
    input: str
    output: str


def validate_samples(samples: list[Sample]) -> list[str]:
    errors: list[str] = []
    for i, s in enumerate(samples):
        if not s.instruction.strip():
            errors.append(f"{i}: empty_instruction")
        if not s.output.strip():
            errors.append(f"{i}: empty_output")
    return errors


def deterministic_split(samples: list[Sample], eval_ratio: float = 0.2) -> tuple[list[Sample], list[Sample]]:
    if not samples:
        return [], []
    pivot = max(1, int(len(samples) * (1.0 - eval_ratio)))
    ordered = sorted(samples, key=lambda x: (x.instruction, x.input, x.output))
    return ordered[:pivot], ordered[pivot:]
