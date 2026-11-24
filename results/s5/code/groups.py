"""Construct and consistently relabel finite-group composition tables."""

from itertools import permutations

import numpy as np


def composition_table(group: str) -> np.ndarray:
    """Return table[a, b] = a∘b in canonical order."""
    if group in ("C5", "C113"):
        labels = np.arange(int(group[1:]))
        return (labels[:, None] + labels[None, :]) % labels.size
    if group != "S5":
        raise ValueError(f"Unknown group {group!r}")

    elements = list(permutations(range(5)))
    index = {element: i for i, element in enumerate(elements)}
    return np.array(
        [[index[tuple(a[position] for position in b)] for b in elements] for a in elements],
        dtype=np.int64,
    )


def relabel_table(table: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Replace input and output IDs using the same random bijection."""
    label_to_canonical = np.random.default_rng(seed).permutation(len(table))
    canonical_to_label = np.argsort(label_to_canonical)
    relabeled = canonical_to_label[table[np.ix_(label_to_canonical, label_to_canonical)]]
    return relabeled, label_to_canonical


def split_pairs(size: int, train_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ordered pairs by their flattened row-major indices."""
    indices = np.random.default_rng(seed).permutation(size**2)
    train_size = int(size**2 * train_fraction)
    if not 0 < train_size < len(indices):
        raise ValueError("The split must have both training and held-out pairs.")
    return np.sort(indices[:train_size]), np.sort(indices[train_size:])
