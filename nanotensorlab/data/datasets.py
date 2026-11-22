from typing import Dict, Tuple

import torch
from torch.utils.data import TensorDataset

from nanotensorlab.data.generators.base import Generator
from nanotensorlab.data.generators.gaussian import GaussianGenerator
from nanotensorlab.data.generators.sine import SineGenerator
from nanotensorlab.data.generators.two_moons import TwoMoonsGenerator

# ---------------------------------------------------------------------
# Available generators. Add a new entry here to expose a new dataset.
# ---------------------------------------------------------------------

GENERATOR_REGISTRY = {
    "gaussian": GaussianGenerator,
    "two_moons": TwoMoonsGenerator,
    "sine": SineGenerator,
}


def build_generator(config: dict) -> Generator:
    """Instantiate the generator described by the `data` section of a config."""
    name = config["generator"].lower()

    if name not in GENERATOR_REGISTRY:
        raise ValueError(
            "Unknown generator '{}'. Available: {}".format(
                name, sorted(GENERATOR_REGISTRY)
            )
        )

    return GENERATOR_REGISTRY[name](**config.get("params", {}))


def build_dataset(config: dict) -> Tuple[Dict[str, TensorDataset], Generator]:
    """
    Build the train / val / test datasets described by a config.

    Every generator returns a tuple of tensors, so the same code handles
    density estimation (x,) and regression (x, y).

    Returns:
        datasets:  {"train": ..., "val": ..., "test": ...}
        generator: the generator itself, kept for evaluation (ground truth).
    """
    if "seed" in config:
        torch.manual_seed(config["seed"])

    generator = build_generator(config)

    # --- Sampling -----------------------------------------------------
    n_samples = config["sampling"]["n_samples"]
    tensors = generator.sample(n_samples)

    # --- Split --------------------------------------------------------
    split = config["split"]
    n_train = int(split["train"] * n_samples)
    n_val = int(split["val"] * n_samples)

    slices = {
        "train": slice(0, n_train),
        "val": slice(n_train, n_train + n_val),
        "test": slice(n_train + n_val, n_samples),
    }

    datasets = {
        name: TensorDataset(*[t[s] for t in tensors]) for name, s in slices.items()
    }

    return datasets, generator


# ---------------------------------------------------------------------
# Persistence: the data of an experiment is saved once, at training time,
# and read back by the evaluation. Nothing is ever regenerated, so the
# test split is guaranteed to be the one held out during training.
# ---------------------------------------------------------------------

def save_datasets(datasets: Dict[str, TensorDataset], path: str) -> None:
    torch.save({name: ds.tensors for name, ds in datasets.items()}, path)


def load_datasets(path: str) -> Dict[str, TensorDataset]:
    tensors = torch.load(path, map_location="cpu")
    return {name: TensorDataset(*t) for name, t in tensors.items()}
