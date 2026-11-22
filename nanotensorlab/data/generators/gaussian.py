import math
from typing import Tuple

import torch

from nanotensorlab.data.generators.base import Generator


class GaussianGenerator(Generator):
    """
    Isotropic Gaussian in arbitrary dimension:

        x ~ N(mean * 1, std^2 * I)

    The simplest possible density-estimation target: it is exactly
    representable by an affine flow, which makes it a useful sanity check.
    """

    task = "density"

    def __init__(self, dim: int = 2, mean: float = 0.0, std: float = 1.0):
        self.dim = dim
        self.mean = mean
        self.std = std

    def sample(self, n: int) -> Tuple[torch.Tensor]:
        x = self.mean + self.std * torch.randn(n, self.dim)
        return (x,)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Exact log-density, useful as a reference value for the model NLL."""
        var = self.std ** 2
        log_norm = -0.5 * self.dim * math.log(2 * math.pi * var)
        quad = -0.5 * torch.sum((x - self.mean) ** 2, dim=-1) / var
        return log_norm + quad
