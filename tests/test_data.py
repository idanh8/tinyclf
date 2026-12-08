import numpy as np
import pytest

from tinyclf.data import make_dataset


@pytest.mark.parametrize("seed", [0,1,2])
def test_identical_outputs_data(seed):
    X_1, y_1 = make_dataset(100, seed)
    X_2, y_2 = make_dataset(100, seed)
    np.testing.assert_array_equal(X_1, X_2)
    np.testing.assert_array_equal(y_1, y_2)

@pytest.mark.parametrize("seed", [0,1,2])
def test_differing_outputs_data(seed):
    X_1, y_1 = make_dataset(100, seed)
    X_2, y_2 = make_dataset(100, seed+1)
    with np.testing.assert_raises(AssertionError):
        np.testing.assert_array_equal(X_1, X_2)
    with np.testing.assert_raises(AssertionError):    
        np.testing.assert_array_equal(y_1, y_2)

def test_shapes_data():
    X, y = make_dataset(100, 1)
    assert X.shape == (100, 258)
    assert y.shape == (100,)

def test_classes_data():
    _, y = make_dataset(100, 1)
    np.testing.assert_array_equal(np.unique(y), [0, 1])

def test_min_data_size():
        with pytest.raises(ValueError):
            make_dataset(1, 1)