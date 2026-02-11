from __future__ import annotations

from .dataset import Sample, deterministic_split, validate_samples
from .experiment import Metrics, gate


def main() -> None:
    samples = [
        Sample(instruction="Summarize alert", input="...", output="summary"),
        Sample(instruction="Classify severity", input="...", output="high"),
        Sample(instruction="Generate remediation", input="...", output="steps"),
    ]
    errors = validate_samples(samples)
    train, eval_ = deterministic_split(samples)
    ok, reason = gate(Metrics(eval_loss=1.2, exact_match=0.51, toxicity=0.01))
    print({"errors": errors, "train": len(train), "eval": len(eval_), "gate": ok, "reason": reason})


if __name__ == "__main__":
    main()
