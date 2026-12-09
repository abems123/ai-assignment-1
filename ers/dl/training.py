"""Fit the demand model in batches."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_model(
    model: nn.Module,
    loss_function: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    verbose: bool = True,
) -> None:
    if epochs < 1:
        raise ValueError("At least one training epoch is required.")

    batches = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for inputs, targets in batches:
            optimizer.zero_grad()
            loss = loss_function(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(inputs)
        if verbose:
            print(f"Epoch {epoch}/{epochs}  Training MSE {total_loss / len(X_train):.4f}")
