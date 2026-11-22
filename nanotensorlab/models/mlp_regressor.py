from typing import Sequence

import torch

from nanotensorlab.models.base import Regressor, mlp


class MLPRegressor(Regressor):
    """
    Plain fully-connected regressor trained with the mean squared error.

    Minimising the MSE fits the conditional mean E[y | x], so on a noisy
    target the best achievable test MSE is the variance of the noise.
    """

    def __init__(
        self,
        dim: int = 1,
        dim_out: int = 1,
        hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out
        self.net = mlp(dim, dim_out, hidden, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
