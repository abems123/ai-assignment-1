from pathlib import Path

import torch

from ers.dl.data_preprocessing import DataPreprocessor, DAY_SECONDS
from ers.dl.model_trainer import ModelTrainer


class DemandPredictor:

    def __init__(self, checkpoint_path: Path, city_graph: dict):
        self.preprocessor = DataPreprocessor(city_graph)

        # Restore the winning architecture and trained parameters
        trainer, config = ModelTrainer.from_checkpoint(
            checkpoint_path,
            self.preprocessor
        )

        self.model = trainer.model
        self.prediction_window = config["prediction_window"]

        # Set the model to evaluation mode to disable dropout and batch normalization
        self.model.eval()

    def predict(
        self,
        released_incidents: list[dict],
        now: float
    ) -> list[float] | None:

        if now + self.prediction_window > DAY_SECONDS:
            return None

        # Extract the last ten released incidents
        features = self.preprocessor.build_input(
            released_incidents, now
        )

        if features is None:
            return None

        # Perform inference without calculating gradients
        with torch.no_grad():
            predictions = self.model(features) # Perform forward propagation

        # Convert the output tensor into a regular Python list
        return predictions.tolist()