"""Train a model described by a YAML configuration file.

    python scripts/train.py --config configs/gaussian_2d_affine_flow.yaml
"""

import argparse
import os
import shutil

import yaml

from nanotensorlab.data.datasets import build_dataset, save_datasets
from nanotensorlab.models.registry import build_model
from nanotensorlab.training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train a nanotensorlab model.")
    parser.add_argument("--config", required=True, help="path to the experiment YAML")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # --- Data and model ------------------------------------------------
    datasets, generator = build_dataset(config["data"])
    model = build_model(config["model"])

    print("Experiment  : {}".format(os.path.basename(args.config)))
    print("Generator   : {} ({} task)".format(config["data"]["generator"], generator.task))
    print("Split       : {} train / {} val / {} test".format(
        *[len(datasets[k]) for k in ("train", "val", "test")]
    ))
    print("Model       : {} ({} parameters)".format(
        config["model"]["name"], sum(p.numel() for p in model.parameters())
    ))

    if model.task != generator.task:
        raise ValueError(
            "Model task '{}' does not match data task '{}'.".format(
                model.task, generator.task
            )
        )

    # --- Output directory ----------------------------------------------
    exp_name = os.path.splitext(os.path.basename(args.config))[0]
    output_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    # Keep the config and the generated data next to the checkpoints: the
    # evaluation reads the splits back instead of regenerating them.
    shutil.copy(args.config, os.path.join(output_dir, "config.yaml"))
    save_datasets(datasets, os.path.join(output_dir, "datasets.pt"))

    # --- Training -------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_dataset=datasets["train"],
        val_dataset=datasets["val"],
        config=config["training"],
        device=args.device,
        output_dir=output_dir,
    )
    trainer.fit()

    print("Checkpoints written to {}/".format(output_dir))


if __name__ == "__main__":
    main()
