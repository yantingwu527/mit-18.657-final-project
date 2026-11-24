"""Recover the complete real character table of Borel(SL3(F3)) from its group table.

A generic Hermitian central convolution splits the regular representation into
isotypic spaces. A dimension-d irreducible has a d²-dimensional space in this
decomposition. Character values recovered numerically are rounded only after
checking their integer values, exact orthogonality, and exact projector laws.
"""

import numpy as np


def group_structure(table):
    table = np.asarray(table, dtype=np.int64)
    size = len(table)
    identities = np.flatnonzero(np.all(table == np.arange(size), axis=1))
    if len(identities) != 1:
        raise ValueError("The multiplication table must have one identity")
    identity = int(identities[0])
    inverse = np.argmax(table == identity, axis=1)
    unused = set(range(size))
    classes = []
    while unused:
        representative = min(unused)
        conjugates = np.unique(table[table[:, representative], inverse])
        classes.append(conjugates)
        unused.difference_update(map(int, conjugates))
    membership = np.empty(size, dtype=np.int64)
    for index, conjugates in enumerate(classes):
        membership[conjugates] = index
    return identity, inverse, classes, membership


def build_reference_data(table):
    table = np.asarray(table, dtype=np.int64)
    size = len(table)
    if size != 108:
        raise ValueError("Borel(SL3(F3)) has order 108")
    identity, inverse, classes, membership = group_structure(table)
    rng = np.random.default_rng(20261124)
    values = (rng.normal(size=len(classes)) + 1j * rng.normal(size=len(classes)))[membership]
    values = (values + values[inverse].conj()) / 2
    kernel = values[table[inverse[:, None], np.arange(size)]]
    np.testing.assert_allclose(kernel, kernel.conj().T, atol=1e-12)
    eigenvalues, vectors = np.linalg.eigh(kernel)
    tolerance = 1e-8 * max(1, np.abs(eigenvalues).max())
    boundaries = np.r_[0, np.flatnonzero(np.diff(eigenvalues) > tolerance) + 1, size]
    entries = []
    representatives = [conjugates[0] for conjugates in classes]
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        dimension = round(np.sqrt(last - first))
        if dimension**2 != last - first:
            raise ValueError("The central convolution did not separate irreducible types")
        basis = vectors[:, first:last]
        projector = basis @ basis.conj().T
        character = size / dimension * projector[:, identity]
        rounded = np.rint(character.real).astype(np.int64)
        np.testing.assert_allclose(character, rounded, atol=1e-9)
        entries.append((dimension, rounded))
    # Pin the trivial character first. Equal-dimensional types have a stable
    # ordering by their values on the table's ordered conjugacy classes.
    entries.sort(key=lambda row: (
        not np.all(row[1] == 1),
        row[0],
        tuple(row[1][representatives]),
    ))
    dimensions = np.array([entry[0] for entry in entries], dtype=np.int64)
    characters = np.stack([entry[1] for entry in entries], axis=1)
    np.testing.assert_array_equal(dimensions, [1, 1, 1, 1, 2, 2, 2, 2, 4, 6, 6])
    np.testing.assert_array_equal(characters.T @ characters, size * np.eye(len(entries), dtype=np.int64))
    np.testing.assert_array_equal(characters[identity], dimensions)
    np.testing.assert_array_equal(characters[inverse], characters)

    differences = table[:, inverse]
    integer_projectors = dimensions[:, None, None] * characters.T[:, differences]
    for projector in integer_projectors:
        np.testing.assert_array_equal(projector @ projector, size * projector)
    np.testing.assert_array_equal(
        integer_projectors.sum(axis=0), size * np.eye(size, dtype=np.int64)
    )
    squares = table[np.arange(size), np.arange(size)]
    fs_numerators = characters[squares].sum(axis=0)
    np.testing.assert_array_equal(fs_numerators, np.full(len(entries), size))
    projectors = integer_projectors.astype(float) / size
    for element in range(size):
        np.testing.assert_array_equal(
            integer_projectors[:, table[element, :, None], table[element, None, :]],
            integer_projectors,
        )
        np.testing.assert_array_equal(
            integer_projectors[:, table[:, element, None], table[None, :, element]],
            integer_projectors,
        )

    names = []
    occurrences = {}
    for index, dimension in enumerate(dimensions):
        if index == 0:
            names.append("trivial")
            continue
        occurrences[dimension] = occurrences.get(dimension, 0) + 1
        names.append(f"{dimension}d_{occurrences[dimension]}")
    kernels = characters.T == dimensions[:, None]
    return {
        "names": names,
        "dimensions": dimensions,
        "characters": characters,
        "projectors": projectors,
        "kernels_per_irrep": kernels,
        "kernel_sizes": kernels.sum(axis=1),
        "frobenius_schur": fs_numerators // size,
        "identity": identity,
        "inverse": inverse,
        "class_membership": membership,
        "class_representatives": np.asarray(representatives, dtype=np.int64),
        "class_sizes": np.asarray([len(conjugates) for conjugates in classes], dtype=np.int64),
        "conjugacy_classes": classes,
        "verification": {
            "construction": "Hermitian central convolution of the regular representation",
            "character_rounding_tolerance": 1e-9,
            "exact_integer_character_orthogonality": True,
            "exact_integer_projector_laws": True,
            "exact_left_and_right_projector_invariance": True,
            "all_characters_real": True,
            "all_frobenius_schur_positive": True,
        },
    }
