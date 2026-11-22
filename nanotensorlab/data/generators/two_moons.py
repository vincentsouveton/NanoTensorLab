import math
from typing import Tuple

import torch

from nanotensorlab.data.generators.base import Generator


class TwoMoonsGenerator(Generator):
    """
    The classic "two moons" distribution in 2D: two interleaved half-circles
    with Gaussian noise.

    Strongly non-Gaussian and multimodal, so an affine flow cannot fit it.
    It is the natural counterpart of `gaussian` when showing what a more
    expressive model (e.g. a coupling flow) buys you.
    """

    task = "density"
    dim = 2

    def __init__(self, noise: float = 0.1, scale: float = 1.0):
        self.noise = noise
        self.scale = scale

    def sample(self, n: int) -> Tuple[torch.Tensor]:
        # Half of the points on each moon.
        n_a = n // 2
        n_b = n - n_a

        angle_a = math.pi * torch.rand(n_a)
        moon_a = torch.stack([torch.cos(angle_a), torch.sin(angle_a)], dim=1)

        angle_b = math.pi * torch.rand(n_b)
        moon_b = torch.stack(
            [1.0 - torch.cos(angle_b), 0.5 - torch.sin(angle_b)], dim=1
        )

        x = torch.cat([moon_a, moon_b], dim=0)
        x = self.scale * x + self.noise * torch.randn_like(x)

        # Shuffle so that the two moons are not ordered in the train/val/test split.
        return (x[torch.randperm(n)],)
