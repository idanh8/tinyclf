import numpy as np

FEATURE_NAMES = ["entropy"] + [f"byte_{i}" for i in range(256)] + ["printable_ratio"]

def entropy(data: bytes) -> float:
    """ Shannon entropy of a byte string. Empty input returns 0.0 """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(F"expected bytes, got {type(data).__name__}")
    if len(data) == 0:
        return 0.0
    values = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(values, minlength=256)
    p = counts[counts > 0] / len(values)
    return float(-(p*np.log2(p)).sum())

def byte_histogram(data: bytes) -> np.ndarray:
    """ Share of a file made up of each byte value """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(F"expected bytes, got {type(data).__name__}")
    if len(data) == 0:
        return np.zeros(256)
    values = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(values, minlength=256)
    return counts/len(values)

def printable_ratio(data: bytes) -> float:
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(F"expected bytes, got {type(data).__name__}")
    if len(data) == 0:
        return 0.0
    values = np.frombuffer(data, dtype=np.uint8)
    printable = ((values >= 32) & (values <= 126)) | np.isin(values, [9, 10, 13])
    return float(printable.mean())


def extract(data: bytes) -> np.ndarray:
    """Feature vector in the order of FEATURE_NAMES, as float32."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"expected bytes, got {type(data).__name__}")
    vector = np.concatenate(([entropy(data)], byte_histogram(data), [printable_ratio(data)]))
    return vector.astype(np.float32)