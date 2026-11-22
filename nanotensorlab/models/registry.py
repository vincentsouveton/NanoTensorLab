from nanotensorlab.models.affine_flow import AffineFlow
from nanotensorlab.models.base import BaseModel
from nanotensorlab.models.coupling_flow import CouplingFlow
from nanotensorlab.models.mlp_regressor import MLPRegressor

# ---------------------------------------------------------------------
# Available models. Add a new entry here to expose a new model.
#
# Every model shares the same interface (see models/base.py), so density
# models and regressors are built and trained by exactly the same code.
# ---------------------------------------------------------------------

MODEL_REGISTRY = {
    "affine_flow": AffineFlow,
    "coupling_flow": CouplingFlow,
    "mlp_regressor": MLPRegressor,
}


def build_model(config: dict) -> BaseModel:
    """Instantiate the model described by the `model` section of a config."""
    name = config["name"].lower()

    if name not in MODEL_REGISTRY:
        raise ValueError(
            "Unknown model '{}'. Available: {}".format(name, sorted(MODEL_REGISTRY))
        )

    return MODEL_REGISTRY[name](**config.get("params", {}))
