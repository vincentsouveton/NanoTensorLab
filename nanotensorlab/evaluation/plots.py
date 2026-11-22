"""
Figures comparing what the model produces to the test data.

All functions take tensors (or numpy arrays), write a PNG and return its path.
Two colours only, used consistently everywhere:
    blue   = reference (test data, ground truth, training loss)
    orange = model (samples, predictions, validation loss)
"""

import itertools
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")  # non-interactive backend: figures are written to disk
import matplotlib.pyplot as plt  # noqa: E402  (must come after the backend choice)

DATA_COLOR = "#2f6fdb"
MODEL_COLOR = "#e8722c"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else x


def _finish(fig, path):
    """Apply the shared styling, save and close."""
    for ax in fig.axes:
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("0.6")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _shared_limits(a, b, margin=0.08):
    """Common axis limits so that two panels are visually comparable."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    pad = margin * (hi - lo + 1e-12)
    return lo - pad, hi + pad


# ---------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------

def plot_history(history, path, ylabel="loss"):
    """Train and validation loss against epochs (history: list of (epoch, train, val))."""
    epochs = [h[0] for h in history]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h[1] for h in history], color=DATA_COLOR, lw=2, label="train")
    ax.plot(epochs, [h[2] for h in history], color=MODEL_COLOR, lw=2, label="validation")

    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title("Training history")
    ax.legend(frameon=False)
    return _finish(fig, path)


# ---------------------------------------------------------------------
# Density models: model samples vs test data
# ---------------------------------------------------------------------

def plot_samples(x_data, x_model, path, max_points=4000):
    """
    Compare a batch of model samples to the test data.

    The layout adapts to the dimension: overlaid histograms in 1D, side-by-side
    scatter plots in 2D, and all three 2D projections in 3D. Above 3D, use
    `plot_marginals`.
    """
    x_data, x_model = _numpy(x_data), _numpy(x_model)
    dim = x_data.shape[1]

    if dim == 1:
        return _plot_samples_1d(x_data, x_model, path)
    if dim == 2:
        return _plot_samples_2d(x_data, x_model, path, max_points)
    if dim == 3:
        return _plot_samples_3d(x_data, x_model, path, max_points)

    return plot_marginals(x_data, x_model, path)


def _plot_samples_1d(x_data, x_model, path, bins=60):
    fig, ax = plt.subplots(figsize=(6, 4))
    lo, hi = _shared_limits(x_data, x_model)

    for x, color, label in (
        (x_data, DATA_COLOR, "test data"),
        (x_model, MODEL_COLOR, "model samples"),
    ):
        ax.hist(
            x[:, 0], bins=bins, range=(lo, hi), density=True,
            color=color, alpha=0.45, label=label,
        )
        ax.hist(x[:, 0], bins=bins, range=(lo, hi), density=True,
                histtype="step", color=color, lw=2)

    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title("Model samples vs test data")
    ax.legend(frameon=False)
    return _finish(fig, path)


def _scatter(ax, x, i, j, color, max_points):
    ax.scatter(
        x[:max_points, i], x[:max_points, j],
        s=6, alpha=0.35, color=color, edgecolors="none",
    )


def _plot_samples_2d(x_data, x_model, path, max_points,
                     labels=("$x_1$", "$x_2$"), equal_aspect=True):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)

    for ax, x, color, title in (
        (axes[0], x_data, DATA_COLOR, "Test data"),
        (axes[1], x_model, MODEL_COLOR, "Model samples"),
    ):
        _scatter(ax, x, 0, 1, color, max_points)
        ax.set_title(title)
        ax.set_xlabel(labels[0])
        if equal_aspect:
            ax.set_aspect("equal", adjustable="box")

    axes[0].set_ylabel(labels[1])
    axes[0].set_xlim(*_shared_limits(x_data[:, 0], x_model[:, 0]))
    axes[0].set_ylim(*_shared_limits(x_data[:, 1], x_model[:, 1]))
    return _finish(fig, path)


def plot_conditional_samples(x, y_data, y_model, path, max_points=4000):
    """
    For a probabilistic regressor: the test pairs (x, y) next to pairs
    (x, y_model) where y_model ~ p(y | x) is drawn by the model at the same x.
    If the model is right, the two clouds are indistinguishable -- including
    the spread of y, not only its mean.
    """
    x, y_data, y_model = _numpy(x), _numpy(y_data), _numpy(y_model)
    return _plot_samples_2d(
        np.concatenate([x, y_data], axis=1),
        np.concatenate([x, y_model], axis=1),
        path, max_points, labels=("x", "y"), equal_aspect=False,
    )


def _plot_samples_3d(x_data, x_model, path, max_points):
    pairs = list(itertools.combinations(range(3), 2))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex="col", sharey="col")

    for row, (x, color, name) in enumerate(
        ((x_data, DATA_COLOR, "Test data"), (x_model, MODEL_COLOR, "Model samples"))
    ):
        for col, (i, j) in enumerate(pairs):
            ax = axes[row, col]
            _scatter(ax, x, i, j, color, max_points)
            ax.set_ylabel("$x_{}$".format(j + 1))
            if row == 1:  # only the bottom row carries the shared x labels
                ax.set_xlabel("$x_{}$".format(i + 1))

        # One title per row identifies what the whole row shows.
        axes[row, 1].set_title("{} (2D projections)".format(name))

    return _finish(fig, path)


def plot_marginals(x_data, x_model, path, bins=50, max_dims=8):
    """One histogram per dimension: works in any dimension, including above 3."""
    x_data, x_model = _numpy(x_data), _numpy(x_model)
    dim = min(x_data.shape[1], max_dims)

    fig, axes = plt.subplots(1, dim, figsize=(3.2 * dim, 3.2), squeeze=False)

    for d in range(dim):
        ax = axes[0, d]
        lo, hi = _shared_limits(x_data[:, d], x_model[:, d])
        ax.hist(x_data[:, d], bins=bins, range=(lo, hi), density=True,
                histtype="step", color=DATA_COLOR, lw=2, label="test data")
        ax.hist(x_model[:, d], bins=bins, range=(lo, hi), density=True,
                histtype="step", color=MODEL_COLOR, lw=2, label="model samples")
        ax.set_xlabel("$x_{}$".format(d + 1))

    axes[0, 0].set_ylabel("density")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Marginal distributions")
    return _finish(fig, path)


# ---------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------

def plot_regression_1d(x_test, y_test, x_grid, y_pred, path, y_true=None,
                       band=None, true_band=None, level=90):
    """
    Test points, model prediction and (when available) the noiseless target.

    For a probabilistic model, `band` = (lower, upper) is its predictive
    interval on the grid, drawn as a shaded area; `true_band` is the same
    interval for the true distribution, drawn as dotted lines.
    """
    x_test, y_test = _numpy(x_test), _numpy(y_test)
    x_grid, y_pred = _numpy(x_grid), _numpy(y_pred)
    g = x_grid[:, 0]

    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    if band is not None:
        ax.fill_between(g, _numpy(band[0])[:, 0], _numpy(band[1])[:, 0],
                        color=MODEL_COLOR, alpha=0.18, lw=0,
                        label="model {}% interval".format(level))

    ax.scatter(x_test[:, 0], y_test[:, 0], s=8, alpha=0.3,
               color=DATA_COLOR, edgecolors="none", label="test data")

    if y_true is not None:
        ax.plot(g, _numpy(y_true)[:, 0], color="0.35", lw=2,
                ls="--", label="ground truth")

    if true_band is not None:
        for k, bound in enumerate(true_band):
            ax.plot(g, _numpy(bound)[:, 0], color="0.35", lw=1, ls=":",
                    label="true {}% interval".format(level) if k == 0 else None)

    ax.plot(g, y_pred[:, 0], color=MODEL_COLOR, lw=2.5, label="model")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Model prediction vs test data")
    # Below the plot, so that it never hides the data or the intervals.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    return _finish(fig, path)


def plot_parity(y_test, y_pred, path):
    """Predicted against true values; a perfect model lies on the diagonal."""
    y_test, y_pred = _numpy(y_test), _numpy(y_pred)

    fig, ax = plt.subplots(figsize=(5, 5))
    lo, hi = _shared_limits(y_test, y_pred)

    ax.plot([lo, hi], [lo, hi], color="0.35", lw=1.5, ls="--", label="perfect model")
    ax.scatter(y_test.ravel(), y_pred.ravel(), s=8, alpha=0.3,
               color=MODEL_COLOR, edgecolors="none", label="predictions")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("true y")
    ax.set_ylabel("predicted y")
    ax.set_title("Parity plot")
    ax.legend(frameon=False)
    return _finish(fig, path)
