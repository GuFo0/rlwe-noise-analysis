import math
import random

import numpy as np

_INT64_SAFE_LIMIT = 1 << 61


def _centered_interval(modulus: int) -> tuple[int, int]:
    return (-((modulus - 1) >> 1), (modulus >> 1))


class RingSampler:
    def __init__(self, seed: int | None = None, default_sigma: float = 3.2) -> None:
        if default_sigma <= 0.0:
            raise ValueError(f"default_sigma must be > 0, got {default_sigma}.")
        self.rng = np.random.default_rng(seed)
        self.default_sigma = float(default_sigma)
        self._py_rng: random.Random | None = None
        self._gaussian_cache: dict[
            tuple[float, float], tuple[np.ndarray, np.ndarray]
        ] = {}

    def secret_binary(self, n: int) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}.")
        low, high = _centered_interval(2)

        return self.rng.integers(low, high + 1, size=n, dtype=np.int64)

    # ! to sample plaintexts use unfirom_ring(n, modulus=t)
    def uniform_ring(self, n: int, modulus: int) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}.")

        if modulus <= 0:
            raise ValueError(f"modulus must be positive, got {modulus}.")

        low, high = _centered_interval(modulus)

        if modulus <= _INT64_SAFE_LIMIT:
            return self.rng.integers(low, high + 1, size=n, dtype=np.int64)

        if self._py_rng is None:
            py_seed = int(self.rng.integers(0, 1 << 63))
            self._py_rng = random.Random(py_seed)

        return np.array(
            [self._py_rng.randint(low, high) for _ in range(n)], dtype=object
        )

    def discrete_gaussian(
        self, n: int, input_sigma: float | None = None, tail_mult: float = 10.0
    ) -> np.ndarray:
        sigma = self.default_sigma if input_sigma is None else float(input_sigma)
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        if n <= 0.0:
            raise ValueError(f"n must be positive, got {n}.")
        if tail_mult <= 0.0:
            raise ValueError(f"tail_mult must be positive, got {tail_mult}.")

        # ? CACHE to avoid recomputing distributition over the same tuple (sigma, tail_mult)
        key = (float(sigma), float(tail_mult))
        if key not in self._gaussian_cache:
            b = math.ceil(tail_mult * sigma)
            support = np.arange(-b, b + 1, dtype=np.int64)
            weights = np.exp(-0.5 * (support / sigma) ** 2)
            pmf = weights / weights.sum()
            self._gaussian_cache[key] = (support, pmf)

        support, pmf = self._gaussian_cache[key]
        return self.rng.choice(support, size=n, p=pmf)
