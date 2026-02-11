# private-llm-trainer-kit

Offline-friendly training pipeline utilities for private LLM fine-tuning workflows.

## Architecture Intent

Python modules validate instruction datasets, create deterministic train/eval splits, and gate experiments by metric thresholds.

## Implemented Vertical Slice

- Deterministic core decision engine
- Small API/CLI surface for integration
- Unit tests for regression safety
- CI workflow for every push/PR

## Quickstart

```bash
python -m llm_trainer.demo
```

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```
