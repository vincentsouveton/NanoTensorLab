from typing import Tuple

import torch

from nanotensorlab.data.generators.base import Generator


class SineGenerator(Generator):
    """
    1D noisy regression target:

        x ~ U(x_min, x_max)
        y = amplitude * sin(frequency * x) + sigma(x) * eps,   eps ~ N(0, 1)
        sigma(x) = noise + noise_slope * |x|

    With noise_slope = 0 the noise is constant (homoscedastic). With
    noise_slope > 0 it grows away from the origin (heteroscedastic): a plain
    regressor still finds the mean, but only a probabilistic model such as a
    conditional flow can capture how the spread of y changes with x.

    The noiseless curve is the MSE-optimal predictor, so the test MSE of a
    well-fitted model should converge towards E[sigma(x)^2].
    """

    task = "regression"
    dim = 1
    dim_out = 1

    def __init__(
        self,
        x_min: float = -3.0,
        x_max: float = 3.0,
        amplitude: float = 1.0,
        frequency: float = 2.0,
        noise: float = 0.1,
        noise_slope: float = 0.0,
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.amplitude = amplitude
        self.frequency = frequency
        self.noise = noise
        self.noise_slope = noise_slope

    def sample(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.x_min + (self.x_max - self.x_min) * torch.rand(n, 1)
        y = self.target(x) + self.noise_std(x) * torch.randn(n, 1)
        return (x, y)

    def target(self, x: torch.Tensor) -> torch.Tensor:
        """Noiseless ground-truth function, i.e. E[y | x]."""
        return self.amplitude * torch.sin(self.frequency * x)

    def noise_std(self, x: torch.Tensor) -> torch.Tensor:
        """Ground-truth standard deviation of y given x."""
        return self.noise + self.noise_slope * torch.abs(x)
