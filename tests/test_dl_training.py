"""Check weight updates and reproducibility in the demand-model training loop."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("The demand-model tests require PyTorch.")

import torch
from torch import nn

from ers.dl.training import train_model


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.model.weight)
        self.loss_function = nn.MSELoss()
        self.inputs = torch.tensor([[1.0], [2.0], [3.0]])
        self.targets = 2 * self.inputs

    def test_training_updates_weights_and_reduces_loss(self):
        self.model.eval()
        initial_weight = self.model.weight.detach().clone()
        with torch.no_grad():
            initial_loss = self.loss_function(self.model(self.inputs), self.targets).item()

        with redirect_stdout(StringIO()):
            train_model(self.model, self.loss_function, self.inputs, self.targets,
                        epochs=12, learning_rate=0.1, batch_size=2, seed=42)

        with torch.no_grad():
            final_loss = self.loss_function(self.model(self.inputs), self.targets).item()
        self.assertTrue(self.model.training)
        self.assertFalse(torch.equal(self.model.weight, initial_weight))
        self.assertLess(final_loss, initial_loss)

    def test_same_seed_reproduces_the_weight_updates(self):
        second_model = nn.Linear(1, 1, bias=False)
        second_model.load_state_dict(self.model.state_dict())

        with redirect_stdout(StringIO()):
            for model in (self.model, second_model):
                train_model(model, self.loss_function, self.inputs, self.targets,
                            epochs=3, learning_rate=0.1, batch_size=2, seed=42)

        torch.testing.assert_close(self.model.weight, second_model.weight, rtol=0, atol=0)

    def test_training_requires_at_least_one_epoch(self):
        with self.assertRaisesRegex(ValueError, "At least one training epoch"):
            train_model(self.model, self.loss_function, self.inputs, self.targets,
                        epochs=0, learning_rate=0.1, batch_size=2, seed=42)


if __name__ == "__main__":
    unittest.main()
