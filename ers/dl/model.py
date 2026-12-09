import torch
from torch import nn

from .data_preprocessing import DAY_SECONDS, DISTRICT_COUNT, HISTORY_SIZE, INPUT_SIZE


class DemandModel(nn.Module):
    def __init__(self, hidden_size: int = 16):
        super().__init__()
        # Scale the district IDs and timestamps to comparable ranges.
        self.register_buffer(
            "input_scale",
            torch.tensor([DISTRICT_COUNT - 1, DAY_SECONDS] * HISTORY_SIZE, dtype=torch.float32),
        )

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, DISTRICT_COUNT),
            nn.Softplus()
        )

    def forward(self, x):
        return self.network(x / self.input_scale)
