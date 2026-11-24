"""Exact PSL(2,7) multiplication with independently checked projective action."""
from itertools import product

import numpy as np


def canonical(matrix):
    entries = tuple(int(v) % 7 for v in np.asarray(matrix).flat)
    return min(entries, tuple((-v) % 7 for v in entries))


def make_dataset(config):
    representatives = sorted({
        canonical(np.array([a, b, c, d]).reshape(2, 2))
        for a, b, c, d in product(range(7), repeat=4)
        if (a * d - b * c) % 7 == 1
    })
    order = np.random.default_rng(config["label_seed"]).permutation(len(representatives))
    elements = np.array([representatives[i] for i in order], dtype=np.int64).reshape(-1, 2, 2)
    lookup = {canonical(g): i for i, g in enumerate(elements)}
    table = np.array([[lookup[canonical(g @ h)] for h in elements] for g in elements])
    identity = lookup[canonical(np.eye(2, dtype=int))]
    checks = validate_group(elements, table, identity)
    pairs = np.indices(table.shape).reshape(2, -1).T.copy()
    labels = table.reshape(-1).copy()
    permutation = np.random.default_rng(config["split_seed"]).permutation(len(pairs))
    n_train = round(len(pairs) * config["train_fraction"])
    n_val = round(len(pairs) * config["validation_fraction"])
    indices = {
        "train_indices": permutation[:n_train],
        "validation_indices": permutation[n_train:n_train + n_val],
        "test_indices": permutation[n_train + n_val:],
    }
    assert len(np.unique(np.concatenate(list(indices.values())))) == len(pairs)
    for name, idx in indices.items():
        assert len(np.unique(labels[idx])) == len(elements), name
        for position in range(2):
            assert len(np.unique(pairs[idx, position])) == len(elements), name
    return dict(elements=elements, table=table, identity=identity,
                pairs=pairs, labels=labels, **indices), checks


def validate_group(elements, table, identity):
    n = len(elements)
    assert n == 168 and len(set(map(canonical, elements))) == n
    ids = np.arange(n)
    np.testing.assert_array_equal(table[identity], ids)
    np.testing.assert_array_equal(table[:, identity], ids)
    np.testing.assert_array_equal(np.sort(table, axis=0), np.tile(ids[:, None], (1, n)))
    np.testing.assert_array_equal(np.sort(table, axis=1), np.tile(ids, (n, 1)))
    for g in range(n):
        np.testing.assert_array_equal(table[table[g, :, None], ids[None, :]], table[g, table])
        inverse = np.flatnonzero(table[g] == identity)
        assert len(inverse) == 1 and table[inverse[0], g] == identity
    orders = []
    for g in range(n):
        power = identity
        for k in range(1, n + 1):
            power = table[power, g]
            if power == identity:
                orders.append(k)
                break
    values, counts = np.unique(orders, return_counts=True)
    order_counts = dict(zip(map(int, values), map(int, counts)))
    assert order_counts == {1: 1, 2: 21, 3: 56, 4: 42, 7: 48}
    assert np.any(table != table.T)
    # Independent action on P^1(F_7), with infinity represented by 7.
    permutations = []
    for g in elements:
        a, b, c, d = map(int, g.flat)
        action = []
        for x in range(8):
            numerator, denominator = (a, c) if x == 7 else ((a*x+b) % 7, (c*x+d) % 7)
            action.append(7 if denominator == 0 else numerator * pow(denominator, -1, 7) % 7)
        permutations.append(action)
    permutations = np.array(permutations)
    assert len(np.unique(permutations, axis=0)) == n
    for g in range(n):
        np.testing.assert_array_equal(permutations[g][permutations], permutations[table[g]])
    return {"order": n, "ordered_pairs": n*n, "associative_triples_checked": n**3,
            "projective_action_products_checked": n*n, "element_order_counts": order_counts}
