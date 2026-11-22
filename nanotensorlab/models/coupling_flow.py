from typing import Sequence, Tuple

import torch
import torch.nn as nn

from nanotensorlab.models.base import Flow, mlp


class CouplingLayer(nn.Module):
    """
    One affine coupling layer (RealNVP).

    The input is split in two by a binary mask. The masked half goes through
    unchanged and conditions an affine transform of the other half:

        x_masked   = z_masked
        x_free     = z_free * exp(s(z_masked, c)) + t(z_masked, c)

    where c is the (optional) context. Because the transform of `x_free` does
    not depend on `x_free` itself, the Jacobian is triangular and its
    log-determinant is simply sum(s). The scale goes through a tanh to keep
    exp(s) in a sane range.
    """

    def __init__(self, dim, context_dim, hidden, mask, activation):
        super().__init__()
        # `mask` is not a parameter but must follow the model across devices.
        self.register_buffer("mask", mask)
        self.net = mlp(dim + context_dim, 2 * dim, hidden, activation)

    def _params(self, x_masked, context):
        inputs = x_masked if context is None else torch.cat([x_masked, context], dim=-1)
        s, t = self.net(inputs).chunk(2, dim=-1)
        free = 1.0 - self.mask
        return free * torch.tanh(s), free * t

    def generate(self, z, context=None):
        z_masked = self.mask * z
        s, t = self._params(z_masked, context)
        return z_masked + (1.0 - self.mask) * (z * torch.exp(s) + t)

    def normalize(self, x, context=None):
        x_masked = self.mask * x
        s, t = self._params(x_masked, context)
        z = x_masked + (1.0 - self.mask) * (x - t) * torch.exp(-s)
        return z, -s.sum(dim=-1)


class CouplingFlow(Flow):
    """
    A stack of affine coupling layers with alternating masks (RealNVP).

    Unlike `affine_flow`, this model is expressive: with enough layers it can
    fit multimodal, curved distributions such as `two_moons`, while keeping an
    exact likelihood and exact sampling.

    With context_dim > 0 every layer also receives the context x, and the flow
    models p(y | x) (see `Flow`).

    Coupling layers need at least two dimensions to have something to split.
    The one exception is a conditional flow on a 1D target: every layer then
    transforms y as a whole, conditioned on x only. Note that this stack of
    maps, each affine in y, is itself affine in y -- equivalent to a
    conditional `affine_flow`.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int = 0,
        n_layers: int = 6,
        hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ):
        super().__init__(dim, context_dim)

        if dim < 2 and context_dim == 0:
            raise ValueError(
                "coupling_flow needs dim >= 2 (a coupling layer splits the "
                "input in two); use affine_flow for 1D data."
            )

        if dim == 1:
            # Nothing to split: every layer transforms y, conditioned on x only.
            masks = [torch.zeros(1) for _ in range(n_layers)]
        else:
            # Alternating masks: even dimensions, then odd dimensions, and so on.
            masks = [((torch.arange(dim) + i) % 2).float() for i in range(n_layers)]

        self.layers = nn.ModuleList(
            [CouplingLayer(dim, context_dim, hidden, m, activation) for m in masks]
        )

    def generate(self, z: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        x = z
        for layer in self.layers:
            x = layer.generate(x, context)
        return x

    def normalize(
        self, x: torch.Tensor, context: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = x
        log_det = torch.zeros(x.shape[0], device=x.device)
        # The inverse direction runs through the layers backwards.
        for layer in reversed(self.layers):
            z, ld = layer.normalize(z, context)
            log_det = log_det + ld
        return z, log_det
