import numpy as np
import pytest

from tinyclf.features import entropy, byte_histogram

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

def test_empty_input_hist():
    np.testing.assert_array_equal(byte_histogram(b""), np.zeros(256))

def test_output_length_hist():
    assert len(byte_histogram(b"AABBCA")) == 256

@pytest.mark.parametrize("seed", [0,1,2])
def test_sum_1_hist(seed):
    data = np.random.default_rng(seed).integers(0, 256, size=1000, dtype=np.uint8).tobytes()
    assert sum(byte_histogram(data)) == pytest.approx(1.0)

def test_single_letter_hist():
    out = byte_histogram(b"AAAA")
    assert out[65] == pytest.approx(1.0)
    assert np.count_nonzero(out) == 1

def test_even_split_hist():
    out = byte_histogram(b"AB")
    assert out[65] == pytest.approx(0.5)
    assert out[66] == pytest.approx(0.5)

def test_text_hist():
    with pytest.raises(TypeError):
        byte_histogram('hello')
