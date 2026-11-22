from typing import Tuple

import torch


class Generator:
    """
    Base class for all synthetic data generators.

    A generator is fully described by its `task` and its `sample` method:

    - task = "density"    -> sample(n) returns (x,)
                             the model must learn the distribution of x
    - task = "regression" -> sample(n) returns (x, y)
                             the model must learn the mapping x -> y

    Returning a tuple in both cases is what allows the rest of the library
    (datasets, trainer, evaluation) to treat every task the same way.
    """

    task: str = "density"

    # Dimension of x, and of y for regression tasks (None otherwise).
    dim: int = 1
    dim_out = None

    def sample(self, n: int) -> Tuple[torch.Tensor, ...]:
        raise NotImplementedError
