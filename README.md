# 🧪 nanotensorlab

**nanotensorlab** is a minimalist, educational framework for defining, training and
evaluating small neural models on synthetic data.

Everything runs from a single YAML file describing the data, the model and the
training loop. No code development is needed to run an experiment. It is, however,
easy to extend the library with your own models and data if needed.

You can read the [Manifesto](MANIFESTO.md).

> 📄 **Theory.** The mathematical background (normalizing flows, likelihood,
> change of variables, regression) is covered in a companion PDF available on my
> personal page (https://vincentsouveton.github.io). This repository only documents the code.

---

## 🎯 Goals

- Provide **clean and minimal implementations**
- Enable **rapid experimentation**
- Foster **collaborative research and education**

---

## 🧩 What is inside

Every experiment is the same three objects: a **generator** producing synthetic data,
a **model** learning from it, and a **trainer** running the optimisation loop.

### Generators (`nanotensorlab/data/generators/`)

| name | task | description |
|------|------|-------------|
| `gaussian` | density | isotropic Gaussian in any dimension |
| `two_moons` | density | two interleaved half-circles in 2D, multimodal |
| `sine` | regression | noisy 1D sine, `y = sin(ωx) + σ(x) ε`; the noise σ(x) can grow with \|x\| (`noise_slope`) |

### Models (`nanotensorlab/models/`)

| name | task | description |
|------|------|-------------|
| `affine_flow` | density or regression | diagonal affine (location-scale) flow — the simplest flow, equivalent to fitting a diagonal Gaussian |
| `coupling_flow` | density or regression | stack of affine coupling layers (RealNVP), expressive, exact likelihood |
| `mlp_regressor` | regression | fully-connected network trained with the MSE |

A model declares a `task` (`density` or `regression`) and implements a single method,
`loss(batch)`. That is the only contract with the trainer, which is why sampling and
regression models live side by side in one registry and share one training loop.

- **density** models learn `p(x)`; they provide `sample(n)` and `log_prob(x)`
- **regression** models learn `x -> y`; they provide `predict(x)`

**Flows in regression mode.** Any flow becomes a regression model by giving it a
`context_dim`: its transformation then depends on `x`, and it learns the conditional
distribution `p(y | x)` instead of `p(x)`. A regressor trained with the MSE only
finds the mean of `y` given `x` while a conditional flow also learns how spread out
`y` is, which gives uncertainty intervals.

```yaml
model:
  name: affine_flow
  params:
    dim: 1          # dimension of y, the modelled variable
    context_dim: 1  # dimension of x, the conditioning variable
```

In this mode the flow provides `log_prob(y, context=x)`, `sample(context=x)` and
`predict(x)` (the mean of `p(y | x)`, estimated by Monte Carlo).

---

## 🚀 Installation

```bash
git clone https://github.com/vincentsouveton/nanotensorlab.git
cd nanotensorlab

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e .
```

---

## ⚙️ Running an experiment

An experiment is a `.yaml` file describing the data, the model and the training.
Examples are in [configs/](configs/).

```bash
python scripts/train.py    --config configs/two_moons_coupling_flow.yaml
python scripts/evaluate.py --config configs/two_moons_coupling_flow.yaml
```

Everything is written to `outputs/<experiment_name>/`:

```
outputs/two_moons_coupling_flow/
├── config.yaml       copy of the configuration, for reproducibility
├── datasets.pt       the generated train / val / test tensors
├── best.pt           checkpoint with the lowest validation loss
├── last.pt           checkpoint at the end of training
├── history.csv       per-epoch train and validation losses
├── metrics.json      metrics on the evaluated split
├── history.png       training curves
├── samples.png       model samples vs test data
└── marginals.png     per-dimension histograms
```

`train.py` saves the data it generated, and `evaluate.py` reads it back rather than
regenerating it: the evaluated split is bit-for-bit the one held out during training,
whatever the machine or the PyTorch version. You can reload it yourself with

```python
from nanotensorlab.data.datasets import load_datasets
datasets = load_datasets("outputs/two_moons_coupling_flow/datasets.pt")
(x_test,) = datasets["test"].tensors
```

Useful options for `evaluate.py`: `--checkpoint` (defaults to `best.pt`), `--split`
(`train`, `val` or `test`, defaults to `test`), `--device`, `--n_samples`.

### What you get

For a **density** model, figures compare samples drawn from the model to the held-out
test data — overlaid histograms in 1D, side-by-side scatter plots in 2D, all three
projections in 3D, and per-dimension marginals above that. Metrics report the test
NLL, the [energy distance](https://en.wikipedia.org/wiki/Energy_distance) between the
two samples, and the error on the first two moments. When the generator knows its own
density, the NLL of the true distribution is printed as the best reachable value.

For a **regression** model, figures show the prediction against the test points and
the noiseless ground truth (`regression.png`, in 1D) plus a parity plot. Metrics report
MSE, RMSE, MAE and R², alongside the irreducible MSE when the generator knows its noise.

A **conditional flow** adds what only a probabilistic model can give: its 90%
predictive interval drawn on `regression.png` next to the true one, a `samples.png`
comparing test pairs `(x, y)` to pairs `(x, y_model)` drawn from the model, the test
NLL (with the true NLL as reference) and the 90% coverage — the fraction of test
points inside the predictive interval, about 0.90 for a well-calibrated model.

### Suggested first runs

**Expressiveness.** Run the same data through both flows and compare the two
`samples.png`:

```bash
for cfg in two_moons_affine_flow two_moons_coupling_flow; do
    python scripts/train.py    --config configs/$cfg.yaml
    python scripts/evaluate.py --config configs/$cfg.yaml
done
```

The affine flow can only produce a Gaussian blob (test NLL around 2.8); the coupling
flow follows the crescents (around 1.2).

**Uncertainty.** Do the same with `sine_1d_mlp` and `sine_1d_affine_flow`, which share
a sine whose noise grows with |x|. Both reach the same MSE — the noise floor, around
0.046 — so both find the mean curve. But only the flow's `regression.png` shows a
predictive interval that widens with the noise and matches the true one, with a 90%
coverage around 0.89.

---

## 🔧 Extending the library

Adding a generator or a model means writing one small class and registering it.

**A new generator** — subclass `Generator`, set `task`, return a tuple of tensors:

```python
# nanotensorlab/data/generators/my_data.py
from nanotensorlab.data.generators.base import Generator

class MyGenerator(Generator):
    task = "density"          # or "regression"

    def __init__(self, dim=2):
        self.dim = dim

    def sample(self, n):
        return (torch.rand(n, self.dim),)   # (x,) — or (x, y) for regression
```

Then add `"my_data": MyGenerator` to `GENERATOR_REGISTRY` in `data/datasets.py`.

**A new model** — subclass `Flow` (implement `generate(z, context)` and
`normalize(x, context)`; the density and regression modes then both come for free),
`Regressor` (implement `forward`), or `BaseModel` directly (implement `loss`), then add
it to `MODEL_REGISTRY` in `models/registry.py`. Nothing else has to change: the
trainer, the metrics and the figures pick it up from its `task`.

---

## 📂 Project structure

```
nanotensorlab/
├── data/
│   ├── datasets.py          generator registry, sampling and train/val/test split
│   └── generators/          gaussian.py, two_moons.py, sine.py
├── models/
│   ├── base.py              BaseModel, Flow, Regressor — the shared interface
│   ├── registry.py          model registry
│   └── affine_flow.py, coupling_flow.py, mlp_regressor.py
├── training/
│   └── trainer.py           task-agnostic training loop
└── evaluation/
    ├── metrics.py           NLL, energy distance, MSE, R², ...
    └── plots.py             figures comparing the model to the test data
configs/                     example experiments
scripts/                     train.py, evaluate.py
```

---

## 📌 How to cite

```bibtex
@software{nanotensorlab,
  title  = {nanotensorlab: A minimalist lab for neural sampling and regression},
  author = {{Vincent Souveton}},
  year   = {2026},
  url    = {https://github.com/vincentsouveton/nanotensorlab}
}
```

You may also cite it in plain text as:

> nanotensorlab, an open-source educational framework for neural modeling.

---

## 📜 License

This project is released under the **MIT License**.
See the [License](LICENSE) file for details.
We acknowledge the use of Claude Opus 5.5 for enhancing the documentation and refactoring the code.
