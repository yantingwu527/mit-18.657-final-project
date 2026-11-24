"""Exact Borel subgroup of PSL3(F3), with a checked action on 13 projective points.

The standard Borel consists of determinant-one upper triangular matrices.
See Murnaghan, MAT445 notes, Chapter 4, page 51:
https://www.math.toronto.edu/murnaghan/courses/mat445/notes.pdf#page=51
The center of SL3(F3) is trivial, so this matrix group equals its projective image.
"""

from itertools import product

import numpy as np


def canonical(matrix):
    """A matrix has a unique representative because no scalar quotient remains."""
    return tuple(int(value) % 3 for value in np.asarray(matrix).flat)


def canonical_elements():
    elements = []
    for first, second in product((1, 2), repeat=2):
        third = pow(first * second % 3, -1, 3)
        for upper_left, upper_right, upper_middle in product(range(3), repeat=3):
            elements.append((
                first, upper_left, upper_right,
                0, second, upper_middle,
                0, 0, third,
            ))
    return np.array(sorted(elements), dtype=np.int64).reshape(-1, 3, 3)


def projective_action(elements):
    """Act on lines in F3^3, normalizing each first nonzero entry to one."""
    lines = set()
    for entries in product(range(3), repeat=3):
        if not any(entries):
            continue
        point = np.array(entries, dtype=np.int64)
        pivot = int(point[np.flatnonzero(point)[0]])
        lines.add(tuple(point * pow(pivot, -1, 3) % 3))
    points = np.array(sorted(lines), dtype=np.int64)
    lookup = {tuple(point): index for index, point in enumerate(points)}
    permutations = []
    for matrix in elements:
        images = points @ matrix.T % 3
        pivots = np.argmax(images != 0, axis=1)
        # Each nonzero field value equals its inverse in F3.
        scales = images[np.arange(len(images)), pivots]
        images = images * scales[:, None] % 3
        permutations.append([lookup[tuple(image)] for image in images])
    return points, np.array(permutations, dtype=np.int64)


def validate_group(elements, table, identity):
    size = len(table)
    identity = int(identity)
    labels = np.arange(size)
    assert size == 108 and len({canonical(matrix) for matrix in elements}) == size
    assert np.all(np.tril(elements, k=-1) == 0)
    assert np.all(np.prod(np.diagonal(elements, axis1=1, axis2=2), axis=1) % 3 == 1)
    np.testing.assert_array_equal(table[identity], labels)
    np.testing.assert_array_equal(table[:, identity], labels)
    np.testing.assert_array_equal(np.sort(table, axis=0), np.tile(labels[:, None], (1, size)))
    np.testing.assert_array_equal(np.sort(table, axis=1), np.tile(labels, (size, 1)))
    inverses = np.argmax(table == identity, axis=1)
    np.testing.assert_array_equal(table[inverses, labels], identity)
    for element in range(size):
        np.testing.assert_array_equal(
            table[table[element, :, None], labels], table[element, table]
        )

    points, permutations = projective_action(elements)
    assert len(points) == 13 and len(np.unique(permutations, axis=0)) == size
    for element in range(size):
        np.testing.assert_array_equal(
            permutations[element][permutations], permutations[table[element]]
        )

    orders = np.zeros(size, dtype=np.int64)
    powers = np.full(size, identity)
    for exponent in range(1, size + 1):
        powers = table[powers, labels]
        orders[(orders == 0) & (powers == identity)] = exponent
    values, counts = np.unique(orders, return_counts=True)
    order_counts = dict(zip(map(int, values), map(int, counts)))
    assert order_counts == {1: 1, 2: 27, 3: 26, 6: 54}
    return {
        "order": size,
        "ordered_pairs": size * size,
        "associative_triples_checked": size**3,
        "projective_points": len(points),
        "projective_action_products_checked": size * size,
        "projective_action_faithful": True,
        "element_order_counts": order_counts,
    }


def make_dataset(config):
    representatives = canonical_elements()
    order = np.random.default_rng(config["label_seed"]).permutation(len(representatives))
    elements = representatives[order]
    lookup = {canonical(matrix): index for index, matrix in enumerate(elements)}
    table = np.array([
        [lookup[canonical(left @ right)] for right in elements]
        for left in elements
    ], dtype=np.int64)
    identity = np.asarray(lookup[canonical(np.eye(3, dtype=int))], dtype=np.int64)
    checks = validate_group(elements, table, identity)
    pairs = np.indices(table.shape).reshape(2, -1).T.copy()
    labels = table.ravel().copy()
    permutation = np.random.default_rng(config["split_seed"]).permutation(len(pairs))
    train_count = round(len(pairs) * config["train_fraction"])
    validation_count = round(len(pairs) * config["validation_fraction"])
    if min(train_count, validation_count, len(pairs) - train_count - validation_count) < 1:
        raise ValueError("Train, validation, and test splits must each contain pairs")
    indices = {
        "train_indices": permutation[:train_count],
        "validation_indices": permutation[train_count:train_count + validation_count],
        "test_indices": permutation[train_count + validation_count:],
    }
    assert len(np.unique(np.concatenate(list(indices.values())))) == len(pairs)
    for split in indices.values():
        assert len(np.unique(labels[split])) == len(elements)
        for operand in range(2):
            assert len(np.unique(pairs[split, operand])) == len(elements)
    return {
        "elements": elements,
        "table": table,
        "identity": identity,
        "label_to_canonical": order,
        "pairs": pairs,
        "labels": labels,
        **indices,
    }, checks
