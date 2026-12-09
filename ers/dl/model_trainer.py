from collections.abc import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ers.dl.data_preprocessing import DataPreprocessor
from ers.dl.model import DemandModel


class ModelTrainer:
    def __init__(self, model: DemandModel, preprocessor: DataPreprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self.loss_function = nn.MSELoss()

    def prepare_data(self, incident_days: Iterable[Iterable[dict]],
                     prediction_window: float) -> tuple[torch.Tensor, torch.Tensor]:
        days = [self.preprocessor.build_training_data(incidents, prediction_window)
                for incidents in incident_days]
        if not days:
            raise ValueError("Provide at least one training day.")
        inputs, targets = zip(*days)
        return torch.cat(inputs), torch.cat(targets)

    def train(self, X_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 10, *,
              learning_rate: float = 0.001, batch_size: int = 32, seed: int = 42) -> None:
        if epochs < 1:
            raise ValueError("At least one training epoch is required.")

        batches = DataLoader(
            TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.model.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for inputs, targets in batches:
                optimizer.zero_grad()
                loss = self.loss_function(self.model(inputs), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(inputs)
            print(f"Epoch {epoch}/{epochs}  Training MSE {total_loss / len(X_train):.4f}")
