import numpy as np
import pytest

from tinyclf.features import (
    FEATURE_NAMES,
    byte_histogram,
    entropy,
    extract,
    printable_ratio,
)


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

@pytest.mark.parametrize("value, expected",[(31, 0.0), (32, 1.0), (126, 1.0), (127, 0.0), (200, 0.0)],)
def test_boundaries_of_printable_range(value, expected):
    assert printable_ratio(bytes([value])) == expected


@pytest.mark.parametrize("whitespace", [b"\t", b"\n", b"\r"])
def test_tab_newline_and_carriage_return_count_as_printable(whitespace):
    assert printable_ratio(whitespace) == 1.0


def test_plain_text_is_fully_printable():
    assert printable_ratio(b"hello world") == 1.0


def test_half_printable_gives_half():
    assert printable_ratio(b"ab\x00\x00") == pytest.approx(0.5)


def test_control_bytes_are_not_printable():
    assert printable_ratio(b"\x00\x01\x02") == 0.0


def test_empty_input_gives_zero():
    assert printable_ratio(b"") == 0.0


def test_text_input_raises_type_error():
    with pytest.raises(TypeError):
        printable_ratio("hello")

def test_extract_length_matches_feature_names():
    assert extract(b"hello").shape == (len(FEATURE_NAMES),)


def test_extract_returns_float32():
    assert extract(b"hello").dtype == np.float32


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_extract_follows_the_documented_order():
    data = b"hello world\n"
    vector = extract(data)
    first_byte = FEATURE_NAMES.index("byte_0")
    last_byte = FEATURE_NAMES.index("byte_255")
    assert vector[FEATURE_NAMES.index("entropy")] == pytest.approx(entropy(data), rel=1e-6)
    np.testing.assert_allclose(vector[first_byte:last_byte + 1], byte_histogram(data), rtol=1e-6)
    assert vector[FEATURE_NAMES.index("printable_ratio")] == pytest.approx(printable_ratio(data))


def test_extract_of_empty_input_is_all_zeros():
    assert not extract(b"").any()


def test_extract_rejects_text():
    with pytest.raises(TypeError):
        extract("hello")
