import unittest

from llm_trainer.dataset import Sample, deterministic_split, validate_samples
from llm_trainer.experiment import Metrics, gate


class TestTrainer(unittest.TestCase):
    def test_dataset_and_gate(self) -> None:
        samples = [
            Sample(instruction="a", input="x", output="y"),
            Sample(instruction="b", input="x", output="y"),
            Sample(instruction="c", input="x", output="y"),
            Sample(instruction="d", input="x", output="y"),
        ]
        errors = validate_samples(samples)
        self.assertEqual(errors, [])
        train, eval_ = deterministic_split(samples, eval_ratio=0.25)
        self.assertEqual(len(train), 3)
        self.assertEqual(len(eval_), 1)
        ok, reason = gate(Metrics(eval_loss=1.1, exact_match=0.5, toxicity=0.01))
        self.assertTrue(ok, reason)


if __name__ == "__main__":
    unittest.main()
