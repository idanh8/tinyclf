import numpy as np
import pytest

from tinyclf.features import entropy

def test_constant_bytes_zero_entropy():
    assert entropy(b"\x00" * 100) == 0.0

def test_all_256_values_once_give_8_bits():
    assert entropy(bytes(range(256))) == pytest.approx(8.0)

def test_two_equally_common_values():
    assert entropy(b"ab" * 50) == pytest.approx(1.0)

def test_empty_input_zero():
    assert entropy(b"") == 0.0

@pytest.mark.parametrize("seed", [0,1,2])
def test_edg_outputs_random_bytes(seed):
    data = np.random.default_rng(seed).integers(0, 256, size=1000, dtype=np.uint8).tobytes()
    assert 0.0 <= entropy(data) <= 8.0

def test_text():
    with pytest.raises(TypeError):
        entropy("hello")
