import csv
import os

import torch
from torch.utils.data import DataLoader


class Trainer:
    """
    Generic training loop.

    The Trainer knows nothing about the task (density estimation, regression,
    ...) nor about the structure of a batch. Its only contract with the model is:

        model.loss(batch) -> scalar tensor

    Artefacts written to `output_dir`:
        best.pt      checkpoint with the lowest validation loss
        last.pt      checkpoint at the end of training
        history.csv  per-epoch train and validation losses
    """

    def __init__(
        self,
        model,
        train_dataset,
        val_dataset,
        config,
        device="cpu",
        output_dir="outputs",
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.history = []

        os.makedirs(self.output_dir, exist_ok=True)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["lr"])

        self.train_loader = DataLoader(
            train_dataset, batch_size=config["batch_size"], shuffle=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=config["batch_size"], shuffle=False
        )

    # --------------------------------------------------
    # One pass over a data loader
    # --------------------------------------------------

    def _to_device(self, batch):
        if isinstance(batch, (list, tuple)):
            return tuple(b.to(self.device) for b in batch)
        return batch.to(self.device)

    def train_one_epoch(self) -> float:
        self.model.train()
        total = 0.0

        for batch in self.train_loader:
            loss = self.model.loss(self._to_device(batch))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total += loss.item()

        return total / len(self.train_loader)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total = 0.0

        for batch in self.val_loader:
            total += self.model.loss(self._to_device(batch)).item()

        return total / len(self.val_loader)

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    def fit(self):
        best_val_loss = float("inf")
        epochs = self.config["epochs"]
        log_every = self.config.get("log_every", 1)

        for epoch in range(1, epochs + 1):
            train_loss = self.train_one_epoch()
            val_loss = self.validate()
            self.history.append((epoch, train_loss, val_loss))

            if epoch % log_every == 0 or epoch == epochs:
                print(
                    "[Epoch {:>4}/{}] train {:.4f} | val {:.4f}".format(
                        epoch, epochs, train_loss, val_loss
                    )
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint("best.pt")

        self.save_checkpoint("last.pt")
        self.save_history()

        print("Best validation loss: {:.4f}".format(best_val_loss))
        return self.history

    # --------------------------------------------------
    # Persistence
    # --------------------------------------------------

    def save_checkpoint(self, filename):
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
            },
            os.path.join(self.output_dir, filename),
        )

    def save_history(self, filename="history.csv"):
        with open(os.path.join(self.output_dir, filename), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss"])
            writer.writerows(self.history)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
