import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn


def unpack(batch):
    """Return the tuple of tensors of a batch, whatever the DataLoader gave us."""
    if isinstance(batch, (list, tuple)):
        return tuple(batch)
    return (batch,)


def mlp(dim_in: int, dim_out: int, hidden: Sequence[int], activation="tanh") -> nn.Module:
    """Small fully-connected network, shared by every model of the library."""
    activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU}
    if activation not in activations:
        raise ValueError(
            "Unknown activation '{}'. Available: {}".format(
                activation, sorted(activations)
            )
        )

    layers = []
    sizes = [dim_in] + list(hidden)
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), activations[activation]()]
    layers.append(nn.Linear(sizes[-1], dim_out))
    return nn.Sequential(*layers)


# =====================================================================
# Common interface
# =====================================================================

class BaseModel(nn.Module):
    """
    Every model in nanotensorlab derives from this class.

    The single contract with the Trainer is:

        model.loss(batch) -> scalar tensor

    `task` tells the evaluation code what the model does, and therefore
    which metrics and figures make sense:

    - "density"    : the model learns p(x); it implements sample() and log_prob()
    - "regression" : the model learns x -> y; it implements predict().
                     Probabilistic regressors (conditional flows) learn the
                     whole p(y | x) and also implement sample(context=x).
    """

    task: str = None

    def loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


# =====================================================================
# Normalizing flows: density estimation, or regression when conditional
# =====================================================================

class Flow(BaseModel):
    """
    Base class for normalizing flows with a standard normal base distribution.

    A flow is an invertible map between a latent variable z ~ N(0, I) and a
    variable x whose distribution we want to model. Subclasses only implement
    the two directions:

    - `generate(z, context) -> x`            : used for sampling
    - `normalize(x, context) -> z, log_det`  : used for the likelihood, where
                                               log_det = log |det dz/dx|

    The change-of-variables formula then gives everything else:

        log p(x | context) = log N(z; 0, I) + log |det dz/dx|

    Two modes, chosen by `context_dim`:

    - context_dim = 0 (default): unconditional flow, task = "density".
      Batches are (x,) and the model learns p(x).

    - context_dim > 0: conditional flow, task = "regression".
      Batches are (x, y); the transformation depends on x (the "context") and
      the model learns the whole conditional distribution p(y | x) -- not only
      its mean, like a regressor trained with the MSE, but also its spread.
      In this mode `dim` is the dimension of y and `context_dim` that of x.
    """

    def __init__(self, dim: int, context_dim: int = 0):
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim
        self.task = "regression" if context_dim > 0 else "density"

    # --- to be implemented by subclasses ------------------------------

    def generate(self, z: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        raise NotImplementedError

    def normalize(
        self, x: torch.Tensor, context: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    # --- provided for free --------------------------------------------

    def log_prob(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        z, log_det = self.normalize(x, context)
        log_base = -0.5 * torch.sum(z ** 2, dim=-1) - 0.5 * self.dim * math.log(
            2 * math.pi
        )
        return log_base + log_det

    def loss(self, batch) -> torch.Tensor:
        """Negative log-likelihood, i.e. the Monte-Carlo estimate of
        KL(data || model) up to the (constant) entropy of the data."""
        if self.task == "density":
            (x,) = unpack(batch)
            return -self.log_prob(x).mean()

        # Regression: y is the modelled variable, x conditions the transformation.
        x, y = unpack(batch)
        return -self.log_prob(y, context=x).mean()

    @torch.no_grad()
    def sample(self, n: int = None, context: torch.Tensor = None) -> torch.Tensor:
        """
        Unconditional: sample(n) returns n samples of x.
        Conditional:   sample(context=x) returns one sample of y for each row of x.
        """
        if context is not None:
            context = context.to(self.device)
            n = context.shape[0]
        z = torch.randn(n, self.dim, device=self.device)
        return self.generate(z, context)

    @torch.no_grad()
    def sample_many(self, context: torch.Tensor, n_samples: int) -> torch.Tensor:
        """
        n_samples draws of y for each row of x: tensor (n_samples, len(x), dim).

        The same latent draws z are reused for every x ("common random
        numbers"): Monte Carlo estimates such as the mean or the quantiles of
        y | x then vary smoothly with x instead of being jagged by independent
        noise at each point. To get independent draws across x, use
        sample(context=x).
        """
        context = context.to(self.device)
        n = context.shape[0]
        z = torch.randn(n_samples, 1, self.dim, device=self.device).expand(-1, n, -1)
        y = self.generate(z.reshape(-1, self.dim), context.repeat(n_samples, 1))
        return y.view(n_samples, n, self.dim)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, n_samples: int = 256) -> torch.Tensor:
        """
        Point prediction of a conditional flow: the mean of p(y | x), estimated
        by Monte Carlo. It is the MSE-optimal prediction, which makes the flow
        directly comparable to a plain regressor.
        """
        if self.task != "regression":
            raise RuntimeError("predict() needs a conditional flow (context_dim > 0).")
        return self.sample_many(x, n_samples).mean(dim=0)


# =====================================================================
# Regression models
# =====================================================================

class Regressor(BaseModel):
    """
    Base class for regression models.

    Subclasses implement `forward(x) -> y_pred`; the mean squared error loss
    and the `predict` helper come for free.
    """

    task = "regression"

    def loss(self, batch) -> torch.Tensor:
        x, y = unpack(batch)
        return torch.mean((self(x) - y) ** 2)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self(x.to(self.device))
