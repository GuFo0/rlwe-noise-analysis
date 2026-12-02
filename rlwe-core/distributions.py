import random

import numpy as np

_INT64_SAFE_LIMIT = 1 << 61


def __centered_interval(modulus: int) -> tuple[int, int]:
    return (-((modulus - 1) >> 1), (modulus >> 1))


class RingSampler:
    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed) or np.random.default_rng(seed)
        self.sigma = 3.19

    def set_sigma(self, new_sigma: np.float32) -> None:
        self.sigma = new_sigma

    def secret_binary(self, n: int) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}.")
        low, high = __centered_interval(2)

        return self.rng.integers(low, high + 1, size=n, dtype=np.int64)

    # ! to sample plaintexts use unfirom_ring(n, modulus=t)
    def uniform_ring(self, n: int, modulus) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}.")

        low, high = __centered_interval(modulus)

        if modulus <= _INT64_SAFE_LIMIT:
            return self.rng.integers(low, high + 1, size=n, dtype=np.int64)

        if self._py_rng is None:
            py_seed = int(self.rng.integers(0, 1 << 63))
            self._py_rng = random.Random(py_seed)

        return np.array(
            [self._py_rng.randint(low, high) for _ in range(n)], dtype=object
        )

    # TODO: def discrete_guassian():
