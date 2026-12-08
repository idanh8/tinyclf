import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tinyclf.data import make_dataset
from tinyclf.features import FEATURE_NAMES
from tinyclf.model import METADATA_FILE, load, predict_proba, save, train


@pytest.fixture(scope="module")
def trained():
    """Build data and train once; every test in this file reuses the result."""
    X, y = make_dataset(400, seed=0)
    model = train(X, y, seed=0)
    return X, y, model


def test_predict_proba_shape_and_range(trained):
    X, _, model = trained
    p = predict_proba(model, X)
    assert p.shape == (len(X),)
    assert np.all((p >= 0) & (p <= 1))


def test_training_is_deterministic(trained):
    X, y, model = trained
    again = train(X, y, seed=0)
    np.testing.assert_array_equal(predict_proba(model, X), predict_proba(again, X))


def test_save_load_round_trip(trained, tmp_path):
    X, _, model = trained
    save(model, tmp_path, {"seed": 0})
    loaded, metadata = load(tmp_path)
    np.testing.assert_array_equal(predict_proba(model, X), predict_proba(loaded, X))
    assert metadata["seed"] == 0
    assert metadata["feature_names"] == FEATURE_NAMES


def test_load_rejects_different_feature_order(trained, tmp_path):
    _, _, model = trained
    save(model, tmp_path)
    path = tmp_path / METADATA_FILE
    metadata = json.loads(path.read_text())
    metadata["feature_names"] = metadata["feature_names"][::-1]  # same names, reversed order
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="feature order"):
        load(tmp_path)


def test_train_rejects_wrong_number_of_features():
    X = np.zeros((20, 10), dtype=np.float32)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="expected 258 features"):
        train(X, y)


def test_model_beats_chance_on_fresh_data(trained):
    _, _, model = trained
    X_new, y_new = make_dataset(200, seed=1)  # different seed = samples the model never saw
    assert roc_auc_score(y_new, predict_proba(model, X_new)) > 0.8

def test_caller_metadata_cannot_replace_feature_names(trained, tmp_path):
    _, _, model = trained
    save(model, tmp_path, {"feature_names": ["something_else"]})
    _, metadata = load(tmp_path)
    assert metadata["feature_names"] == FEATURE_NAMES