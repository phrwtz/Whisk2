"""Model backend factory and checkpoint-type helpers."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Tuple

from .model import WhiskPolicyValueModel

MODEL_BACKEND_TABULAR = "tabular"
MODEL_BACKEND_MLP = "mlp"
SUPPORTED_MODEL_BACKENDS = {MODEL_BACKEND_TABULAR, MODEL_BACKEND_MLP}


class UnsupportedModelBackendError(ValueError):
    pass


def normalize_model_backend(raw: object) -> str:
    backend = str(raw or MODEL_BACKEND_TABULAR).strip().lower()
    if backend not in SUPPORTED_MODEL_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_MODEL_BACKENDS))
        raise UnsupportedModelBackendError(f"Unsupported model backend '{backend}'. Supported: {supported}")
    return backend


def create_model(backend: str, seed: int = 0) -> Any:
    backend = normalize_model_backend(backend)
    if backend == MODEL_BACKEND_TABULAR:
        return WhiskPolicyValueModel()
    if backend == MODEL_BACKEND_MLP:
        from .model_mlp import WhiskMLPModel

        return WhiskMLPModel(seed=seed)
    raise UnsupportedModelBackendError(backend)


def detect_checkpoint_backend(path: Path) -> str:
    """Return model backend for a checkpoint path.

    Legacy tabular checkpoints have no explicit marker and default to tabular.
    """
    with path.open("rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict):
        marker = payload.get("__whisk_model_type__")
        if isinstance(marker, str):
            marker = marker.lower()
            if marker.startswith("mlp"):
                return MODEL_BACKEND_MLP
            if marker.startswith("tabular"):
                return MODEL_BACKEND_TABULAR
        return MODEL_BACKEND_TABULAR

    return MODEL_BACKEND_TABULAR


def load_model(path: Path, backend: str | None = None) -> Any:
    if backend is None:
        backend = detect_checkpoint_backend(path)
    backend = normalize_model_backend(backend)

    if backend == MODEL_BACKEND_TABULAR:
        return WhiskPolicyValueModel.load(path)

    from .model_mlp import WhiskMLPModel

    return WhiskMLPModel.load(path)


def load_model_with_backend(path: Path, backend: str | None = None) -> Tuple[str, Any]:
    resolved = normalize_model_backend(backend) if backend is not None else detect_checkpoint_backend(path)
    return resolved, load_model(path, backend=resolved)
