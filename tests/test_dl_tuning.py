"""Check that grid search scores each combination and keeps the best model."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import tempfile
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("The demand-model tests require PyTorch.")

import torch

from ers.dl.data_preprocessing import DataPreprocessor
from ers.dl.tuning import grid_search, tuning_scenario_paths


class TuningTests(unittest.TestCase):
    def test_grid_search_returns_the_minimum_validation_mse_and_its_model(self):
        preprocessor = DataPreprocessor({"nodes": []})
        training_data = (torch.zeros(3, 20), torch.ones(3, 6))
        validation_data = (torch.ones(2, 20), torch.zeros(2, 6))
        config = {"hidden_size": 16, "learning_rate": 0.005, "batch_size": 2,
                  "epochs": 2, "seed": 42}
        grid = {"hidden_size": [4, 8], "learning_rate": [0.001, 0.01]}

        with redirect_stdout(StringIO()):
            trainer, metadata = grid_search(preprocessor, training_data, validation_data, config, grid)

        trials = metadata["tuning_trials"]
        actual_settings = [(trial["settings"]["hidden_size"], trial["settings"]["learning_rate"])
                           for trial in trials]
        self.assertEqual(actual_settings, [(4, 0.001), (4, 0.01), (8, 0.001), (8, 0.01)])
        winner = min(trials, key=lambda trial: trial["validation_mse"])
        self.assertEqual(metadata["selected_trial"], winner["trial"])
        for name, value in winner["settings"].items():
            self.assertEqual(metadata["config"][name], value)
        mse, mae = trainer.validate(*validation_data)
        self.assertEqual((mse, mae), (winner["validation_mse"], winner["validation_mae"]))
        self.assertEqual(config["hidden_size"], 16)
        self.assertEqual(config["learning_rate"], 0.005)

    def test_grid_search_uses_train_and_validation_days_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            scenarios = Path(directory)
            splits = scenarios / "splits.csv"
            splits.write_text(
                "scenario,split\nTrainDay,training\nValidationDay,validation\nEvalDay,evaluation\n",
                encoding="utf-8",
            )
            training, validation = tuning_scenario_paths(scenarios)
            self.assertEqual(training, [scenarios / "TrainDay"])
            self.assertEqual(validation, [scenarios / "ValidationDay"])

            splits.write_text("scenario,split\nTrainDay,training\nTrainDay,validation\n",
                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "folders overlap"):
                tuning_scenario_paths(scenarios)


if __name__ == "__main__":
    unittest.main()
