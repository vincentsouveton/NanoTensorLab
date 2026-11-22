"""Evaluate a trained model: metrics on the test set and figures.

    python scripts/evaluate.py --config configs/gaussian_2d_affine_flow.yaml

The test split is read back from `outputs/<experiment>/datasets.pt`, written by
`train.py`, so it is exactly the data held out during training. Metrics and
figures are written next to it, in `outputs/<experiment>/`.
"""

import argparse
import csv
import json
import os

import torch
import yaml

from nanotensorlab.data.datasets import build_generator, load_datasets
from nanotensorlab.evaluation import metrics as M
from nanotensorlab.evaluation import plots as P
from nanotensorlab.models.registry import build_model


def read_history(path):
    """Read the per-epoch losses written by the Trainer, if they exist."""
    if not os.path.exists(path):
        return None

    with open(path, "r") as f:
        rows = list(csv.reader(f))[1:]  # skip the header

    return [(int(r[0]), float(r[1]), float(r[2])) for r in rows]


def evaluate_density(model, generator, test_tensors, output_dir, n_samples):
    """Metrics and figures for a model that learns a distribution p(x)."""
    (x_test,) = test_tensors
    x_model = model.sample(n_samples or x_test.shape[0]).cpu()

    scores = M.density_metrics(model, x_test, x_model)

    # The exact NLL of the true distribution is the best any model can reach.
    if hasattr(generator, "log_prob"):
        scores["nll_ground_truth"] = -generator.log_prob(x_test).mean().item()

    P.plot_samples(x_test, x_model, os.path.join(output_dir, "samples.png"))
    if x_test.shape[1] > 1:
        P.plot_marginals(x_test, x_model, os.path.join(output_dir, "marginals.png"))

    return scores


def gaussian_interval(mean, std, level=0.9):
    """Central interval of N(mean, std^2) at the given level."""
    q = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.5 + level / 2))
    return mean - q * std, mean + q * std


def evaluate_regression(model, generator, test_tensors, output_dir, n_draws):
    """
    Metrics and figures for a model that learns a mapping x -> y.

    A plain regressor only gives a point prediction. A probabilistic one (a
    conditional flow) gives samples of y | x: they provide the prediction (their
    mean), a predictive interval, and a direct comparison with the test data.
    """
    x_test, y_test = test_tensors
    probabilistic = hasattr(model, "sample")

    if probabilistic:
        y_draws = model.sample_many(x_test, n_draws).cpu()  # (n_draws, n, dim_out)
        y_pred = y_draws.mean(dim=0)
    else:
        y_pred = model.predict(x_test).cpu()

    scores = M.regression_metrics(y_test, y_pred)
    if probabilistic:
        scores.update(M.probabilistic_metrics(model, x_test, y_test, y_draws))

    # Ground-truth references, when the generator provides them: the
    # irreducible MSE, and the NLL of the true (Gaussian) conditional.
    has_truth = hasattr(generator, "target") and hasattr(generator, "noise_std")
    if has_truth:
        std = generator.noise_std(x_test)
        scores["mse_noise_floor"] = torch.mean(std ** 2).item()
        if probabilistic:
            true_nll = -torch.distributions.Normal(generator.target(x_test), std).log_prob(y_test)
            scores["nll_ground_truth"] = true_nll.mean().item()

    # --- Figures ------------------------------------------------------------
    P.plot_parity(y_test, y_pred, os.path.join(output_dir, "parity.png"))

    if x_test.shape[1] == 1 and y_test.shape[1] == 1:
        # A regular grid gives smooth curves instead of a cloud of points.
        lo, hi = x_test.min().item(), x_test.max().item()
        x_grid = torch.linspace(lo, hi, 400).unsqueeze(1)

        y_true = generator.target(x_grid) if has_truth else None
        true_band = gaussian_interval(y_true, generator.noise_std(x_grid)) if has_truth else None

        if probabilistic:
            grid_draws = model.sample_many(x_grid, n_draws).cpu()
            grid_pred = grid_draws.mean(dim=0)
            band = (torch.quantile(grid_draws, 0.05, dim=0),
                    torch.quantile(grid_draws, 0.95, dim=0))
            # One independent draw of y per test x, to compare with the test pairs.
            P.plot_conditional_samples(
                x_test, y_test, model.sample(context=x_test).cpu(),
                os.path.join(output_dir, "samples.png"),
            )
        else:
            grid_pred, band = model.predict(x_grid).cpu(), None

        P.plot_regression_1d(
            x_test, y_test, x_grid, grid_pred,
            os.path.join(output_dir, "regression.png"),
            y_true=y_true, band=band, true_band=true_band,
        )

    return scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained nanotensorlab model.")
    parser.add_argument("--config", required=True, help="path to the experiment YAML")
    parser.add_argument("--checkpoint", default=None, help="default: <output_dir>/best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--n_samples", type=int, default=None,
                        help="density: number of model samples (default: size of the split); "
                             "probabilistic regression: draws of y per x (default: 256)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    exp_name = os.path.splitext(os.path.basename(args.config))[0]
    output_dir = os.path.join(args.output_dir, exp_name)

    # --- Read back the data and the weights of the experiment -------------
    data_path = os.path.join(output_dir, "datasets.pt")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "{} not found: run scripts/train.py on this config first.".format(data_path)
        )

    datasets = load_datasets(data_path)
    generator = build_generator(config["data"])  # only used for ground-truth references
    model = build_model(config["model"]).to(args.device)

    checkpoint_path = args.checkpoint or os.path.join(output_dir, "best.pt")
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = datasets[args.split]

    # --- Metrics and figures ----------------------------------------------
    scores = {"{}_loss".format(args.split): M.average_loss(model, dataset, device=args.device)}

    if model.task == "density":
        scores.update(evaluate_density(
            model, generator, dataset.tensors, output_dir, args.n_samples
        ))
    else:
        scores.update(evaluate_regression(
            model, generator, dataset.tensors, output_dir, args.n_samples or 256
        ))

    history = read_history(os.path.join(output_dir, "history.csv"))
    if history:
        P.plot_history(
            history, os.path.join(output_dir, "history.png"),
            ylabel="NLL" if hasattr(model, "log_prob") else "MSE",
        )

    # --- Report -------------------------------------------------------------
    print("Experiment: {}  (split: {}, checkpoint: {})".format(
        exp_name, args.split, os.path.basename(checkpoint_path)
    ))
    for key, value in scores.items():
        print("  {:<18} {:.4f}".format(key, value))

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(dict(scores, split=args.split), f, indent=2)

    print("Metrics and figures written to {}/".format(output_dir))


if __name__ == "__main__":
    main()
