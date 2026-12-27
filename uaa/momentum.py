from typing import Optional

import torch


class MomentumTracker:
    def __init__(self, ratio: float):
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"Momentum ratio must be in [0, 1], got {ratio}")
        self.ratio = float(ratio)
        self.value: Optional[torch.Tensor] = None

    def blend(self, sample: torch.Tensor, *, mean: float = 0.0) -> torch.Tensor:
        """Shift a draw from N(mean, Sigma) without scaling its noise (Eq. 5)."""
        if self.value is None:
            return sample
        return sample + self.ratio * (self.value - mean)

    def update(self, value: torch.Tensor) -> None:
        self.value = value.detach().clone()

    def reset(self) -> None:
        self.value = None
