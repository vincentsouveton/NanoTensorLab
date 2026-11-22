from typing import Dict

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def average_loss(model, dataset, batch_size: int = 512, device: str = "cpu") -> float:
    """Training objective averaged over a dataset (NLL or MSE, depending on the model)."""
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total = 0.0
    for batch in loader:
        batch = tuple(b.to(device) for b in batch)
        total += model.loss(batch).item()

    return total / len(loader)


def energy_distance(x: torch.Tensor, y: torch.Tensor, max_samples: int = 2000) -> float:
    """
    Energy distance between two samples, a simple two-sample discrepancy:

        E = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||

    It is zero if and only if the two distributions coincide, and needs no
    density -- only samples. Cost is quadratic, hence the subsampling.
    """
    x = x[:max_samples]
    y = y[:max_samples]

    d_xy = torch.cdist(x, y).mean()
    d_xx = torch.cdist(x, x).mean()
    d_yy = torch.cdist(y, y).mean()

    return (2 * d_xy - d_xx - d_yy).item()


@torch.no_grad()
def density_metrics(model, x_test: torch.Tensor, x_model: torch.Tensor) -> Dict[str, float]:
    """Quality metrics for a density model: likelihood of the test data, and how
    close a batch of model samples is to that data."""
    x_test, x_model = x_test.cpu(), x_model.cpu()

    return {
        "nll": -model.log_prob(x_test.to(model.device)).mean().item(),
        "energy_distance": energy_distance(x_model, x_test),
        "mean_error": torch.norm(x_model.mean(0) - x_test.mean(0)).item(),
        "std_error": torch.norm(x_model.std(0) - x_test.std(0)).item(),
    }


@torch.no_grad()
def regression_metrics(y_test: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, float]:
    """Standard regression metrics, from the true and predicted values."""
    y_test, y_pred = y_test.cpu(), y_pred.cpu()

    mse = torch.mean((y_pred - y_test) ** 2)
    var = torch.mean((y_test - y_test.mean(0)) ** 2)

    return {
        "mse": mse.item(),
        "rmse": mse.sqrt().item(),
        "mae": torch.mean(torch.abs(y_pred - y_test)).item(),
        "r2": (1.0 - mse / var).item(),
    }


@torch.no_grad()
def probabilistic_metrics(
    model, x_test: torch.Tensor, y_test: torch.Tensor, y_draws: torch.Tensor, level: float = 0.9
) -> Dict[str, float]:
    """
    Extra metrics for a model of the whole p(y | x), such as a conditional flow.

    - nll:          -log p(y | x) averaged over the test set
    - coverage_90:  fraction of test points falling inside the central 90%
                    predictive interval. A calibrated model gives about 0.90:
                    lower means over-confident, higher means under-confident.

    `y_draws` holds model samples, shape (n_draws, n_points, dim_out).
    """
    y_test, y_draws = y_test.cpu(), y_draws.cpu()
    alpha = (1.0 - level) / 2
    lower = torch.quantile(y_draws, alpha, dim=0)
    upper = torch.quantile(y_draws, 1.0 - alpha, dim=0)
    inside = ((y_test >= lower) & (y_test <= upper)).float()

    nll = -model.log_prob(y_test.to(model.device), context=x_test.to(model.device))
    return {
        "nll": nll.mean().item(),
        "coverage_{}".format(int(round(100 * level))): inside.mean().item(),
    }
