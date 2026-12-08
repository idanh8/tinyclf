import numpy as np

from tinyclf.features import FEATURE_NAMES, extract

_TEXT_ALPHABET = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz      .,\n", dtype=np.uint8)

def _text_like(rng: np.random.Generator, size: int) -> bytes:
    return rng.choice(_TEXT_ALPHABET, size=size).tobytes()

def _random_bytes(rng: np.random.Generator, size: int) -> bytes:
    return rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()

def make_dataset(n: int, seed: int, overlap: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) with n samples: about half benign (y=0), half malicious (y=1).

    Benign samples look like text and malicious ones like random (packed) bytes,
    except that a share `overlap` of each class looks like the other class, so
    the classes are not perfectly separable.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n - n // 2) + [1] * (n // 2))
    rng.shuffle(y)
    X = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i, label in enumerate(y):
        size = int(rng.integers(200, 2000))
        swap_look = rng.random() < overlap
        looks_malicious = (label == 1) if not swap_look else (label == 0)
        data = _random_bytes(rng, size) if looks_malicious else _text_like(rng, size)
        X[i] = extract(data)
    return X, y