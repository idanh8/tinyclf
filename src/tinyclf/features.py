import numpy as np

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