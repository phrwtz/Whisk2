import pickle
from pathlib import Path

from backend.app.agents.model import WhiskPolicyValueModel
from backend.app.agents.model_factory import (
    MODEL_BACKEND_TABULAR,
    detect_checkpoint_backend,
    load_model_with_backend,
    normalize_model_backend,
)


def test_normalize_model_backend_defaults_to_tabular():
    assert normalize_model_backend(None) == MODEL_BACKEND_TABULAR
    assert normalize_model_backend("TABULAR") == MODEL_BACKEND_TABULAR


def test_detect_checkpoint_backend_for_legacy_and_current_tabular(tmp_path: Path):
    model = WhiskPolicyValueModel()
    current = tmp_path / "current.pkl"
    model.save(current)
    assert detect_checkpoint_backend(current) == MODEL_BACKEND_TABULAR

    legacy = tmp_path / "legacy.pkl"
    with legacy.open("wb") as f:
        pickle.dump(model.table, f)
    assert detect_checkpoint_backend(legacy) == MODEL_BACKEND_TABULAR


def test_load_model_with_backend_tabular_roundtrip(tmp_path: Path):
    path = tmp_path / "roundtrip.pkl"
    model = WhiskPolicyValueModel()
    model.save(path)

    backend, loaded = load_model_with_backend(path)

    assert backend == MODEL_BACKEND_TABULAR
    assert isinstance(loaded, WhiskPolicyValueModel)
