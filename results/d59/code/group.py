"""D59 group law only. No representations or characters enter training."""

import numpy as np


def build_group(p=59):
    """Canonical label a+p*b is r**a s**b; multiply left to right."""
    labels = np.arange(2*p)
    a, b = labels % p, labels // p
    table = ((a[:, None] + (1-2*b[:, None])*a[None, :]) % p
             + p*((b[:, None]+b[None, :]) % 2))
    inverse = np.argmax(table == 0, axis=1)
    assert np.array_equal(table[0], labels)
    assert np.array_equal(table[:, 0], labels)
    assert np.all(table[labels, inverse] == 0)
    assert np.all(table[inverse, labels] == 0)
    for g in labels:
        assert np.array_equal(table[table[g, :, None], labels[None, :]], table[g, table])
    # Independent faithful permutation action on polygon vertices.
    vertices = np.arange(p)
    permutations = (a[:, None] + (1-2*b[:, None])*vertices[None, :]) % p
    for g in labels:
        assert np.array_equal(permutations[g, permutations], permutations[table[g]])
    assert np.unique(permutations, axis=0).shape[0] == 2*p
    return table, inverse


def relabel_table(table, seed=4):
    labels = np.random.default_rng(seed).permutation(len(table))
    reverse = np.argsort(labels)
    return reverse[table[labels[:, None], labels[None, :]]], labels


def split_pairs(n, fraction=.3, seed=5):
    permutation = np.random.default_rng(seed).permutation(n*n)
    cutoff = int(fraction*n*n)
    train, heldout = permutation[:cutoff], permutation[cutoff:]
    assert len(np.intersect1d(train, heldout)) == 0
    assert len(np.unique(np.concatenate([train, heldout]))) == n*n
    return train, heldout


if __name__ == '__main__':
    table, inverse = build_group()
    print(f'Validated D59: {len(table)} elements; full associativity and faithful polygon action.')
