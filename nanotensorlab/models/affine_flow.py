from typing import Sequence, Tuple

import torch
import torch.nn as nn

from nanotensorlab.models.base import Flow, mlp


class AffineFlow(Flow):
    """
    Diagonal affine flow (also called a location-scale flow).

    A single, element-wise affine transform of a standard normal:

        z ~ N(0, I)
        x = exp(log_scale) * z + shift

    Unconditional mode (context_dim = 0)
    ------------------------------------
    `shift` and `log_scale` are free parameters. Calling this a "normalizing
    flow" is correct but generous: it is the simplest invertible map with a
    tractable Jacobian, and its push-forward of N(0, I) is exactly a diagonal
    Gaussian. Maximum likelihood is then just fitting the empirical mean and
    standard deviation, which has a closed-form solution.

    Use it as a sanity check (on `gaussian` data it should reach the NLL of
    the true distribution), and as a baseline showing what an expressive flow
    such as `coupling_flow` adds on non-Gaussian data.

    Conditional mode (context_dim > 0)
    ----------------------------------
    `shift(x)` and `log_scale(x)` are the outputs of a small network fed with
    the context x, so that

        y | x ~ N(shift(x), exp(log_scale(x))^2)

    This is heteroscedastic Gaussian regression: the model learns the mean of
    y AND how noisy y is, as a function of x.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int = 0,
        hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ):
        super().__init__(dim, context_dim)

        if context_dim > 0:
            self.net = mlp(context_dim, 2 * dim, hidden, activation)
        else:
            self.shift = nn.Parameter(torch.zeros(dim))
            self.log_scale = nn.Parameter(torch.zeros(dim))

    def _params(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(shift, log_scale), either free parameters or functions of the context."""
        if self.context_dim > 0:
            shift, log_scale = self.net(context).chunk(2, dim=-1)
            return shift, log_scale
        return self.shift, self.log_scale

    def generate(self, z: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        """z -> x (sampling direction)."""
        shift, log_scale = self._params(context)
        return torch.exp(log_scale) * z + shift

    def normalize(
        self, x: torch.Tensor, context: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x -> z, together with log |det dz/dx| = -sum(log_scale)."""
        shift, log_scale = self._params(context)
        z = (x - shift) * torch.exp(-log_scale)
        log_det = -log_scale.sum(dim=-1).expand(x.shape[0])
        return z, log_det
