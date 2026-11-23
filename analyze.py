"""Extract group representations from saved training checkpoints."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


FEATURES = ("effective_left", "effective_right", "unembed", "embed_left", "embed_right", "embed_shared")
SEPARATE_KEYS = ("embed_left.weight", "embed_right.weight")
SHARED_KEY = "embed_shared.weight"


@dataclass
class Reference:
    """Known irreps used for benchmarking after the blind extraction."""

    names: list[str]
    dimensions: np.ndarray
    projectors: np.ndarray
    characters: np.ndarray | None
    frequencies: np.ndarray | None
    logit_names: list[str] | None = None
    logit_dimensions: np.ndarray | None = None


def psl2_reference(table, differences):
    """PSL2(F7) characters, with its conjugate 3d types merged for real features.

    Class values follow Table 1 in Jones and Zvonkin, arXiv:2012.07107,
    https://www.labri.fr/perso/zvonkin/Research/hurwitz-arXiv.pdf#page=12
    (the authors' GAP computation agrees with ATLAS L2(7)).
    The table alone identifies every class except that the names of the two
    order-seven classes can be interchanged. This swaps 3 and 3bar, leaving the
    real projector, energies, and reconstructions unchanged.
    """
    actions = build_actions(np.asarray(table, dtype=int))
    size = len(table)
    if size != 168:
        raise ValueError("PSL2F7 must have 168 elements")
    orders = np.zeros(size, dtype=int)
    power = np.full(size, actions.identity)
    labels = np.arange(size)
    for exponent in range(1, 8):
        power = actions.table[power, labels]
        orders[(orders == 0) & (power == actions.identity)] = exponent
    values, counts = np.unique(orders, return_counts=True)
    if dict(zip(values, counts)) != {1: 1, 2: 21, 3: 56, 4: 42, 7: 48}:
        raise ValueError("The table does not have the PSL2F7 element orders")
    representative = np.flatnonzero(orders == 7)[0]
    seven_a = np.unique(actions.table[actions.table[:, representative], actions.inverse])
    seven_b = np.setdiff1d(np.flatnonzero(orders == 7), seven_a)
    if len(seven_a) != 24 or len(seven_b) != 24:
        raise ValueError("The order-seven classes must each have 24 elements")

    character_values = np.array([
        [1, 1, 1, 1, 1, 1],
        [3, -1, 0, 1, (-1 + 1j * np.sqrt(7)) / 2, (-1 - 1j * np.sqrt(7)) / 2],
        [3, -1, 0, 1, (-1 - 1j * np.sqrt(7)) / 2, (-1 + 1j * np.sqrt(7)) / 2],
        [6, 2, 0, 0, -1, -1],
        [7, -1, 1, -1, 0, 0],
        [8, 0, -1, 0, 1, 1],
    ], dtype=complex)
    classes = [np.flatnonzero(orders == order) for order in (1, 2, 3, 4)] + [seven_a, seven_b]
    membership = np.empty(size, dtype=int)
    for index, conjugacy_class in enumerate(classes):
        membership[conjugacy_class] = index
    characters = character_values[:, membership].T
    complex_dimensions = np.array([1, 3, 3, 6, 7, 8])
    np.testing.assert_allclose(characters.conj().T @ characters / size, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(characters[actions.inverse], characters.conj(), atol=1e-12)
    complex_projectors = (
        complex_dimensions[:, None, None] * characters.T[:, differences] / size
    )
    projectors = np.stack((
        complex_projectors[0],
        complex_projectors[1] + complex_projectors[2],
        *complex_projectors[3:],
    )).real
    np.testing.assert_allclose(projectors.sum(axis=0), np.eye(size), atol=1e-12)
    return Reference(
        ["trivial", "3+3bar", "6d", "7d", "8d"],
        np.array([1, 6, 6, 7, 8]),
        projectors,
        characters,
        None,
        ["trivial", "3d", "3d_conjugate", "6d", "7d", "8d"],
        complex_dimensions,
    )


def build_reference(group, label_to_canonical, differences, table=None):
    size = len(label_to_canonical)
    if group == "PSL2F7":
        if table is None:
            raise ValueError("PSL2F7 reference construction requires the multiplication table")
        return psl2_reference(np.asarray(table), differences)
    if group.startswith("C"):
        frequencies = np.arange(size // 2 + 1)
        dimensions = np.full(len(frequencies), 2)
        dimensions[0] = 1
        if size % 2 == 0:
            dimensions[-1] = 1
        angles = (2 * np.pi / size) * frequencies[:, None, None] * label_to_canonical[differences]
        return Reference(
            ["trivial"] + [f"k={k}" for k in frequencies[1:]],
            dimensions,
            dimensions[:, None, None] * np.cos(angles) / size,
            None,
            frequencies,
        )

    if group != "S5":
        raise ValueError(f"Known representations for {group} are unavailable")

    from itertools import permutations

    canonical = np.array(list(permutations(range(5))))
    permutations_by_label = canonical[label_to_canonical]
    positions = np.arange(5)
    fixed = np.sum(permutations_by_label == positions, axis=1)
    squares = np.take_along_axis(permutations_by_label, permutations_by_label, axis=1)
    fixed_square = np.sum(squares == positions, axis=1)
    i, j = np.triu_indices(5, k=1)
    sign = (-1) ** np.sum(permutations_by_label[:, i] > permutations_by_label[:, j], axis=1)
    standard = fixed - 1
    standard_square = fixed_square - 1
    # Sym²(standard) = trivial ⊕ standard ⊕ 5d; ∧²(standard) = 6d.
    five = (standard**2 + standard_square) // 2 - 1 - standard
    six = (standard**2 - standard_square) // 2
    names = ["trivial", "sign", "standard", "standard_sign", "5d", "5d_sign", "6d"]
    dimensions = np.array([1, 1, 4, 4, 5, 5, 6])
    characters = np.stack([np.ones(size), sign, standard, standard * sign, five, five * sign, six], axis=1)
    assert np.array_equal(characters.T @ characters, size * np.eye(len(names)))
    kernels = characters.T[:, differences]
    return Reference(names, dimensions, dimensions[:, None, None] * kernels / size, characters, None)


@dataclass
class GroupActions:
    table: np.ndarray
    left: np.ndarray
    right: np.ndarray
    inverse: np.ndarray
    identity: int
    left_orbits: np.ndarray
    right_orbits: np.ndarray


def build_actions(table):
    size = len(table)
    labels = np.arange(size)
    identity = int(np.flatnonzero(np.all(table == labels, axis=1)).item())
    inverse = np.argmax(table == identity, axis=1)
    # L_h f(g) = f(h⁻¹g), R_h f(g) = f(gh). Both families represent G
    # in multiplication order, and every L_h commutes with every R_k.
    return GroupActions(
        table, table[inverse, :], table.T, inverse, identity, table[inverse, :], table[:, inverse]
    )


def normalized_weights(model):
    if "E" in model:
        return {
            SHARED_KEY: model["E"],
            "hidden.weight": model["W"].T,
            "unembed.weight": model["U"].T,
        }
    if "E_left" in model:
        return {
            SEPARATE_KEYS[0]: model["E_left"],
            SEPARATE_KEYS[1]: model["E_right"],
            "hidden.weight": model["W"].T,
            "unembed.weight": model["U"].T,
        }
    embedding_keys = (SHARED_KEY,) if SHARED_KEY in model else SEPARATE_KEYS
    keys = (*embedding_keys, "hidden.weight", "unembed.weight")
    return {key: model[key] for key in keys}


def load_checkpoint(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as checkpoint:
            return int(checkpoint["step"].item()), normalized_weights(checkpoint)

    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = {key: value.detach().numpy() for key, value in checkpoint["model"].items()}
    return int(checkpoint["step"]), normalized_weights(model)


def model_features(weights):
    weights = {key: np.asarray(weight, dtype=np.float64) for key, weight in weights.items()}
    if SHARED_KEY in weights:
        embed_left = embed_right = weights[SHARED_KEY]
        embeddings = {"embed_shared": embed_left}
    else:
        embed_left, embed_right = (weights[key] for key in SEPARATE_KEYS)
        embeddings = {"embed_left": embed_left, "embed_right": embed_right}
    hidden = weights["hidden.weight"]
    embed_dim = embed_left.shape[1]
    effective_left = embed_left @ hidden[:, :embed_dim].T
    effective_right = embed_right @ hidden[:, embed_dim:].T
    return {
        "effective_left": effective_left,
        "effective_right": effective_right,
        "unembed": weights["unembed.weight"],
        **embeddings,
    }


def average_projector(projector, orbit_ids):
    # Simultaneous translation partitions pairs (x,y) into orbits of size |G|.
    # The orbit key is x^-1 y for left translation and x y^-1 for right.
    orbit_means = np.bincount(orbit_ids.ravel(), weights=projector.ravel()) / len(projector)
    return orbit_means[orbit_ids]


def action_residual(projector, projected_average, rank):
    """RMS fraction of translated basis vectors outside their original span."""
    if rank == 0:
        return 0.0
    remaining = 1 - np.sum(projector * projected_average) / rank
    if remaining <= 16 * np.finfo(float).eps:
        return 0.0
    return float(np.sqrt(min(remaining, 1)))


def represented_actions(basis, actions):
    left = basis.T @ basis[actions.left]
    right = basis.T @ basis[actions.right]
    return left, right


def action_kernel(left_rep):
    rank = left_rep.shape[-1]
    if rank == 0:
        return np.arange(len(left_rep))
    difference = np.linalg.norm(left_rep - np.eye(rank), axis=(1, 2)) / np.sqrt(rank)
    return np.flatnonzero(difference < 1e-7)


def representation_error(representation, table):
    """Maximum normalized Frobenius error in the full multiplication law."""
    rank = representation.shape[-1]
    if not rank:
        return 0.0
    error = 0.0
    for first, targets in zip(representation, table):
        difference = first @ representation - representation[targets]
        error = max(error, np.linalg.norm(difference, axis=(1, 2)).max())
    return float(error / np.sqrt(rank))


def corrected_basis(averaged):
    values, vectors = np.linalg.eigh(averaged)
    return vectors[:, values >= 0.5 - 1e-12], float(np.min(np.abs(values - 0.5)))


def recovery_metrics(recovered, projector, rank, centered, total_energy):
    rank_recovered = recovered.shape[1]
    rank_sum = rank + rank_recovered
    distance = np.linalg.norm(projector - recovered @ recovered.T) / np.sqrt(rank_sum) if rank_sum else 0.0
    energy = np.linalg.norm(recovered.T @ centered) ** 2 / total_energy if rank else 0.0
    return rank_recovered, float(distance), float(energy)


def extract_feature(feature, actions, shuffle, energy_target, rank_cap, side=None):
    """Recover a low-dimensional invariant space using learned features and the table."""
    centered = feature - feature.mean(axis=0, keepdims=True)
    singular_vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    total_energy = float(singular_values @ singular_values)
    rank = 0
    retained_energy = 0.0
    if np.linalg.norm(centered) > 16 * np.finfo(float).eps * np.linalg.norm(feature):
        cumulative_energy = np.cumsum(singular_values**2) / total_energy
        rank = min(int(np.searchsorted(cumulative_energy, energy_target)) + 1, rank_cap)
        retained_energy = float(cumulative_energy[rank - 1])

    basis = singular_vectors[:, :rank]
    projector = basis @ basis.T
    left_avg = average_projector(projector, actions.left_orbits)
    right_avg = average_projector(projector, actions.right_orbits)
    # The two group averages commute. Applying both gives a projector average
    # that commutes with the whole left and right regular actions.
    averaged = average_projector(left_avg, actions.right_orbits)
    corrected, threshold_gap = corrected_basis(averaged)
    corrected_projector = corrected @ corrected.T
    rank_corrected, distance, corrected_energy = recovery_metrics(corrected, projector, rank, centered, total_energy)

    null_basis = basis[shuffle]
    null_projector = null_basis @ null_basis.T
    left_rep, _ = represented_actions(corrected, actions)
    kernel = action_kernel(left_rep)
    metrics = {
        "rank": rank,
        "rank_corrected": rank_corrected,
        "retained_energy": retained_energy,
        "left_residual": action_residual(projector, left_avg, rank),
        "right_residual": action_residual(projector, right_avg, rank),
        "corrected_left_residual": action_residual(
            corrected_projector, average_projector(corrected_projector, actions.left_orbits), rank_corrected
        ),
        "corrected_right_residual": action_residual(
            corrected_projector, average_projector(corrected_projector, actions.right_orbits), rank_corrected
        ),
        "projector_distance": float(distance),
        "corrected_energy": corrected_energy,
        "threshold_gap": threshold_gap,
        "null_left_residual": action_residual(
            null_projector, average_projector(null_projector, actions.left_orbits), rank
        ),
        "null_right_residual": action_residual(
            null_projector, average_projector(null_projector, actions.right_orbits), rank
        ),
        "kernel_size": len(kernel),
        "faithful": len(kernel) == 1,
    }
    side_basis = None
    side_metrics = {
        "side": side,
        "side_rank_corrected": None,
        "side_projector_distance": None,
        "side_corrected_energy": None,
        "side_threshold_gap": None,
        "side_kernel_size": None,
        "side_faithful": None,
    }
    if side:
        side_avg = left_avg if side == "left" else right_avg
        side_permutations = actions.left if side == "left" else actions.right
        side_basis, side_gap = corrected_basis(side_avg)
        side_rank, side_distance, side_energy = recovery_metrics(
            side_basis, projector, rank, centered, total_energy
        )
        side_kernel = action_kernel(side_basis.T @ side_basis[side_permutations])
        side_metrics = {
            "side": side,
            "side_rank_corrected": side_rank,
            "side_projector_distance": side_distance,
            "side_corrected_energy": side_energy,
            "side_threshold_gap": side_gap,
            "side_kernel_size": len(side_kernel),
            "side_faithful": len(side_kernel) == 1,
        }
    return {**metrics, **side_metrics}, corrected, side_basis


def reference_energy(feature, corrected, reference, side_basis=None):
    """Compare the extracted subspace to the known isotypic blocks."""
    norm_squared = np.linalg.norm(feature) ** 2
    centered = feature - feature.mean(axis=0, keepdims=True)
    centered_norm_squared = np.linalg.norm(centered) ** 2
    for name, dimension, projector in zip(reference.names, reference.dimensions, reference.projectors):
        energy = np.linalg.norm(projector @ feature) ** 2 / norm_squared if norm_squared else 0.0
        # For cyclic groups each nonreal character and its conjugate form one
        # two-dimensional real block. PSL2F7's 3+3bar pair is similarly one
        # real 6d irrep with coefficient-space rank 18, hence multiplicity 3.
        # For S5 this is the ordinary irrep dimension itself.
        multiplicity = np.linalg.norm(projector @ corrected) ** 2 / dimension
        result = {
            "irrep": name,
            "dimension": int(dimension),
            "energy": float(energy),
            "recovered_multiplicity": int(round(multiplicity)),
            "side_recovered_multiplicity": (
                int(round(np.linalg.norm(projector @ side_basis) ** 2 / dimension))
                if side_basis is not None else None
            ),
        }
        if reference.logit_names is not None:
            result["centered_energy"] = (
                float(np.linalg.norm(projector @ centered) ** 2 / centered_norm_squared)
                if centered_norm_squared else 0.0
            )
        yield result


@dataclass
class TranslationProbe:
    fit_sources: np.ndarray
    heldout_sources: np.ndarray
    shuffled_labels: np.ndarray
    relation_pairs: np.ndarray
    rank_cap: int
    energy: float
    fixed_rank: bool
    ridge: float


def build_translation_probe(size, args):
    # A seed independent of supervised training fixes the same split, null,
    # and relation sample at each checkpoint and for each architecture.
    split_rng, shuffle_rng, relation_rng = (
        np.random.default_rng(seed) for seed in np.random.SeedSequence(args.probe_seed).spawn(3)
    )
    source_order = split_rng.permutation(size)
    fit_count = min(size - 1, max(4, 2 * size // 3))
    if size * size <= args.probe_relation_samples:
        relation_pairs = np.arange(size * size)
    else:
        relation_pairs = np.sort(relation_rng.choice(size * size, args.probe_relation_samples, replace=False))
    return TranslationProbe(
        np.sort(source_order[:fit_count]),
        np.sort(source_order[fit_count:]),
        shuffle_rng.permutation(size),
        relation_pairs,
        min(args.probe_rank_cap, fit_count // 2),
        args.energy,
        args.probe_fixed_rank,
        args.probe_ridge,
    )


def probe_svd(feature, fit_sources):
    center = feature[fit_sources].mean(axis=0)
    centered = feature - center
    fit_centered = centered[fit_sources]
    _, singular_values, directions = np.linalg.svd(fit_centered, full_matrices=False)
    tolerance = max(
        1e-10 * singular_values[0],
        np.finfo(float).eps * max(fit_centered.shape) * np.linalg.norm(feature[fit_sources]),
    )
    return centered, singular_values, directions, np.count_nonzero(singular_values > tolerance)


def probe_coordinates(svd, rank, fit_count):
    centered, singular_values, directions, _ = svd
    # Whitening sets empirical fit-source variance to one on each kept axis.
    scales = np.sqrt(fit_count) / singular_values[:rank]
    return (centered @ directions[:rank].T) * scales


def fit_probe_actions(coordinates, destinations, probe, original_scale):
    """Regress translated coordinates from source coordinates, before correction."""
    rank = coordinates.shape[1]
    sources = np.column_stack((coordinates, np.ones(len(coordinates))))
    fit_sources = sources[probe.fit_sources]
    fit_targets = coordinates[destinations[:, probe.fit_sources]]
    # X contains one row per source and a final intercept column. Solve
    # (XᵀX + nλ diag(I,0)) C_h = Xᵀ Y_h. The intercept keeps exact actions
    # attainable when the fitted center differs from the group-wide mean.
    penalty = np.diag([probe.ridge] * rank + [0.0]) * len(fit_sources)
    gram = fit_sources.T @ fit_sources + penalty
    coefficients = np.linalg.solve(gram, fit_sources.T @ fit_targets)

    def relative_error(indices, scale=1):
        target = coordinates[destinations[:, indices]]
        target_norm = np.linalg.norm(target * scale)
        error = np.linalg.norm((sources[indices] @ coefficients - target) * scale)
        return float(error / target_norm) if target_norm else None

    actions = np.zeros((len(coordinates), rank + 1, rank + 1))
    actions[:, :rank, :] = coefficients.swapaxes(1, 2)
    actions[:, rank, rank] = 1
    return actions, {
        "fit_relative_rmse": relative_error(probe.fit_sources),
        "heldout_relative_rmse": relative_error(probe.heldout_sources),
        "heldout_original_scale_relative_rmse": relative_error(probe.heldout_sources, original_scale),
    }


def probe_defects(coordinates, actions, probe, original_scale):
    size, rank = coordinates.shape
    first, second = np.divmod(probe.relation_pairs, size)
    fitted = {}
    errors = {}
    # For column coordinates, h acts by g -> hg on the left or g -> g h^-1
    # on the right. This gives the same h,k -> hk composition on both sides.
    for side, destinations in (("left", actions.table), ("right", actions.right[actions.inverse])):
        matrices, errors[side] = fit_probe_actions(coordinates, destinations, probe, original_scale)
        fitted[side] = matrices
        errors[side]["identity_error"] = float(np.linalg.norm(matrices[actions.identity] - np.eye(rank + 1))
                                                / np.sqrt(rank))
        product = matrices[first] @ matrices[second]
        target = matrices[actions.table[first, second]]
        errors[side]["composition_error"] = float(np.linalg.norm(product - target) / np.sqrt(len(first) * rank))

    left, right = fitted["left"][first], fitted["right"][second]
    commutation = float(np.linalg.norm(left @ right - right @ left) / np.sqrt(len(first) * rank))
    for metrics in errors.values():
        metrics["commutation_error"] = commutation
    return errors


def probe_feature(feature, actions, probe):
    svd = probe_svd(feature, probe.fit_sources)
    null_svd = probe_svd(feature[probe.shuffled_labels], probe.fit_sources)
    rank = min(svd[3], null_svd[3], probe.rank_cap)
    energy = svd[1] ** 2
    if rank and not probe.fixed_rank:
        rank = min(rank, int(np.searchsorted(np.cumsum(energy) / energy.sum(), probe.energy)) + 1)

    if rank:
        count = len(probe.fit_sources)
        measured = probe_defects(probe_coordinates(svd, rank, count), actions, probe, svd[1][:rank])
        null = probe_defects(probe_coordinates(null_svd, rank, count), actions, probe, null_svd[1][:rank])
        retained_energy = float(energy[:rank].sum() / energy.sum())
    else:
        unavailable = dict.fromkeys((
            "fit_relative_rmse", "heldout_relative_rmse", "heldout_original_scale_relative_rmse",
            "identity_error", "composition_error", "commutation_error",
        ))
        measured = null = {"left": unavailable, "right": unavailable}
        retained_energy = 0.0

    for side, metrics in measured.items():
        yield {
            "side": side,
            "rank": int(rank),
            "retained_energy": retained_energy,
            "fit_source_count": len(probe.fit_sources),
            "heldout_source_count": len(probe.heldout_sources),
            **metrics,
            **{f"null_{key}": value for key, value in null[side].items()},
        }


def select_characters(coefficient, minimum_fraction):
    amplitude = np.abs(coefficient)
    return (amplitude > 0) & (amplitude >= minimum_fraction * amplitude.max())


def relative_reconstruction_error(coefficients, energies, mean, dimensions, coefficient_weights=None):
    # Characters are orthonormal in the normalized inner product. For cyclic
    # groups the omitted conjugate frequency has the same squared contribution.
    target_energy = energies.sum()
    if not target_energy:
        return 0.0
    weights = coefficient_weights
    if weights is None:
        weights = dimensions if np.iscomplexobj(mean) else np.ones_like(dimensions)
    shared_energy = np.sum(weights * np.abs(mean) ** 2)
    cross = np.real(coefficients.sum(axis=0) @ (weights * mean.conj()))
    error = target_energy - 2 * cross + len(coefficients) * shared_energy
    return float(np.sqrt(max(0.0, error) / target_energy))


def predicted_scores(coefficient, reference, size):
    if reference.frequencies is not None:
        return np.fft.irfft(coefficient * size, n=size)
    return np.real_if_close(reference.characters @ coefficient, tol=1000)


def logit_characters(features, actions, label_to_canonical, train_mask, reference, batch_size, min_fraction):
    """Fit shared coefficients of χ(ghx⁻¹) to the model's scores as in the notes."""
    table, inverse = actions.table, actions.inverse
    size = len(table)
    canonical_to_label = np.argsort(label_to_canonical)
    effective_left = features["effective_left"]
    effective_right = features["effective_right"]
    unembed = features["unembed"]
    pair_count = size * size
    aligned_logits = np.empty((pair_count, size))
    energies = np.empty(pair_count)
    is_cyclic = reference.frequencies is not None
    names = reference.logit_names or reference.names
    dimensions = reference.logit_dimensions if reference.logit_dimensions is not None else reference.dimensions
    weights = dimensions if is_cyclic else np.ones(len(names))
    is_complex = is_cyclic or np.iscomplexobj(reference.characters)
    coefficients = np.empty((pair_count, len(names)), dtype=np.complex128 if is_complex else float)

    for first in range(0, pair_count, batch_size):
        end = min(first + batch_size, pair_count)
        g, h = np.divmod(np.arange(first, end), size)
        logits = np.maximum(effective_left[g] + effective_right[h], 0) @ unembed.T
        logits -= logits.mean(axis=1, keepdims=True)
        result = table[g, h]
        # Use z = ghx⁻¹ as the independent variable. Then x = z⁻¹gh,
        # which reindexes each vector of model scores by the same group law.
        aligned = np.take_along_axis(logits, table[inverse[None, :], result[:, None]], axis=1)
        aligned_logits[first:end] = aligned
        energies[first:end] = np.mean(aligned**2, axis=1)
        if is_cyclic:
            coefficients[first:end] = np.fft.rfft(aligned[:, canonical_to_label], axis=1) / size
        else:
            coefficients[first:end] = (aligned @ reference.characters.conj()) / size

    means = coefficients.mean(axis=0)
    variances = (np.abs(coefficients - means) ** 2).mean(axis=0)
    selected = select_characters(means, min_fraction)
    means_selected = np.where(selected, means, 0)
    residual = relative_reconstruction_error(coefficients, energies, means_selected, dimensions, weights)
    training_coefficients = coefficients[train_mask]
    train_means = training_coefficients.mean(axis=0)
    train_means = np.where(select_characters(train_means, min_fraction), train_means, 0)
    heldout_residual = relative_reconstruction_error(
        coefficients[~train_mask], energies[~train_mask], train_means, dimensions, weights
    )
    all_scores = predicted_scores(means_selected, reference, size)
    if is_cyclic:
        all_scores = all_scores[label_to_canonical]
    wrong_labels = np.arange(size) != actions.identity
    identity_margin = all_scores[actions.identity] - all_scores[wrong_labels].max()
    centered_residual = aligned_logits - all_scores
    centered_mae = np.mean(np.abs(centered_residual))
    centered_mse = np.mean(centered_residual**2)
    for name, dimension, mean, var, keep in zip(names, dimensions, means, variances, selected):
        yield {
            "irrep": name,
            "dimension": int(dimension),
            "mean": float(mean.real),
            "mean_imag": float(mean.imag),
            "mean_abs": float(abs(mean)),
            "variance": float(var),
            "selected": bool(keep),
            "relative_residual": residual,
            "heldout_relative_residual": heldout_residual,
            "centered_mae": float(centered_mae),
            "centered_mse": float(centered_mse),
            "identity_margin": float(identity_margin),
        }


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_run(args):
    run_dir = args.run_directory
    metadata = json.loads((run_dir / "metadata.json").read_text())
    group = metadata["group"]
    actions = build_actions(np.array(metadata["table"]))
    size = len(actions.table)
    label_to_canonical = np.array(metadata["label_to_canonical"])
    reference = build_reference(group, label_to_canonical, actions.right_orbits, actions.table)
    rank_cap = min(args.rank_cap or size // 2, size - 2)
    shuffle = np.random.default_rng(0).permutation(size)
    train_mask = np.zeros(size * size, dtype=bool)
    train_mask[metadata["train_pair_indices"]] = True

    checkpoint_dir = run_dir / "checkpoints"
    paths = {}
    for suffix in (".npz", ".pt"):
        for path in checkpoint_dir.glob(f"step_*{suffix}"):
            paths[int(path.stem.removeprefix("step_"))] = path
    if not paths:
        raise ValueError(f"No checkpoints found in {checkpoint_dir}")
    steps = sorted(paths)
    if args.latest:
        steps = steps[-1:]

    diagnostics, energies, logits, translation_probes = [], [], [], []
    probe = build_translation_probe(size, args) if args.translation_probe else None
    feature_names = args.features
    final_rep = {"step": np.array(steps[-1])}
    for index, saved_step in enumerate(steps):
        step, weights = load_checkpoint(paths[saved_step])
        features = model_features(weights)
        if feature_names is None:
            feature_names = list(features)
        for name in feature_names:
            if name not in features:
                raise ValueError(f"Feature {name} is unavailable at step {step}. Choose from {', '.join(features)}")
            side = None if name in ("unembed", "embed_shared") else name.rsplit("_", maxsplit=1)[-1]
            measures, corrected, side_basis = extract_feature(
                features[name], actions, shuffle, args.energy, rank_cap, side
            )
            diagnostics.append({"step": step, "feature": name, **measures})
            for info in reference_energy(features[name], corrected, reference, side_basis):
                energies.append({"step": step, "feature": name, **info})
            if probe is not None and (index % args.probe_stride == 0 or saved_step == steps[-1]):
                for probes in probe_feature(features[name], actions, probe):
                    translation_probes.append({"step": step, "feature": name, **probes})
            diagnostics[-1].update(
                left_representation_error=None, right_representation_error=None, side_representation_error=None
            )
            if saved_step == steps[-1]:
                left_rep, right_rep = represented_actions(corrected, actions)
                diagnostics[-1]["left_representation_error"] = representation_error(left_rep, actions.table)
                diagnostics[-1]["right_representation_error"] = representation_error(right_rep, actions.table)
                final_rep[f"{name}_basis"] = corrected
                final_rep[f"{name}_left_action"] = left_rep
                final_rep[f"{name}_right_action"] = right_rep
                if side_basis is not None:
                    permutations = actions.left if side == "left" else actions.right
                    side_rep = side_basis.T @ side_basis[permutations]
                    diagnostics[-1]["side_representation_error"] = representation_error(side_rep, actions.table)
                    final_rep[f"{name}_side_basis"] = side_basis
                    final_rep[f"{name}_side_action"] = side_rep
        if not args.skip_logits:
            for entry in logit_characters(
                features, actions, label_to_canonical, train_mask, reference, args.logit_batch_size, args.character_threshold
            ):
                logits.append({"step": step, **entry})
        if args.verbose:
            print(f"Analyzed step {step}", flush=True)

    save_csv(run_dir / "analysis.csv", diagnostics)
    save_csv(run_dir / "irrep_energy.csv", energies)
    if logits:
        save_csv(run_dir / "logits_characters.csv", logits)
    if translation_probes:
        save_csv(run_dir / "translation_probe.csv", translation_probes)
    np.savez_compressed(run_dir / "extracted_representations.npz", **final_rep)
    summary = {
        "group": group,
        "steps_analyzed": steps,
        "features": feature_names,
        "energy_target": args.energy,
        "rank_cap": rank_cap,
        "projector_eigenvalue_threshold": 0.5,
        "logit_character_relative_threshold": None if args.skip_logits else args.character_threshold,
        "null": "Fixed random permutation of the learned feature rows",
        "final_features": [row for row in diagnostics if row["step"] == steps[-1]],
        "final_irreps": [
            row for row in energies
            if row["step"] == steps[-1] and (row["recovered_multiplicity"] or row["side_recovered_multiplicity"])
        ],
    }
    if probe is not None:
        summary["translation_probe"] = {
            "seed": args.probe_seed,
            "fit_source_labels": probe.fit_sources.tolist(),
            "heldout_source_labels": probe.heldout_sources.tolist(),
            "null_label_permutation": probe.shuffled_labels.tolist(),
            "relation_pair_count": len(probe.relation_pairs),
            "rank_cap": probe.rank_cap,
            "fit_energy_target": None if probe.fixed_rank else probe.energy,
            "ridge": probe.ridge,
            "checkpoint_stride": args.probe_stride,
            "coordinates": "Truncated SVD and whitening fitted on fit-source rows",
            "translation_targets": {"left": "h g", "right": "g h^-1"},
            "regression": "Affine ridge with unpenalized intercept, fit by source labels",
            "prediction_error": "Frobenius prediction error divided by Frobenius target norm",
            "original_scale_error": "Held-out relative error after undoing whitening in the retained PCs",
            "relation_error": "RMS Frobenius defect of affine actions divided by square root of retained rank",
        }
    (run_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Analyzed {len(steps)} checkpoints in {run_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--features", nargs="+", choices=FEATURES, help="Features to analyze (default: all available)")
    parser.add_argument("--energy", type=float, default=0.99, help="Target fraction of centered SVD energy")
    parser.add_argument("--rank-cap", type=int, help="Maximum SVD rank (default: half the group order)")
    parser.add_argument("--character-threshold", type=float, default=0.05, help="Minimum coefficient relative to the largest")
    parser.add_argument("--logit-batch-size", type=int, default=512)
    parser.add_argument("--latest", action="store_true", help="Analyze the last checkpoint only")
    parser.add_argument("--skip-logits", action="store_true", help="Skip the logit reconstruction diagnostic")
    parser.add_argument("--translation-probe", action="store_true", help="Fit and test pre-correction translation actions")
    parser.add_argument("--probe-rank-cap", type=int, default=32, help="Maximum rank for the translation probe")
    parser.add_argument("--probe-fixed-rank", action="store_true", help="Use the probe rank cap instead of the SVD energy target")
    parser.add_argument("--probe-ridge", type=float, default=1e-6, help="Ridge penalty in whitened probe coordinates")
    parser.add_argument("--probe-seed", type=int, default=11011, help="Seed for the source split, shuffle, and relation sample")
    parser.add_argument("--probe-relation-samples", type=int, default=1024, help="Maximum ordered pairs in relation estimates")
    parser.add_argument("--probe-stride", type=int, default=1, help="Probe every Kth checkpoint and the final checkpoint")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not 0 < args.energy <= 1:
        parser.error("--energy must be in (0, 1]")
    if args.rank_cap is not None and args.rank_cap < 1:
        parser.error("--rank-cap must be positive")
    if not 0 <= args.character_threshold <= 1:
        parser.error("--character-threshold must be in [0, 1]")
    if args.logit_batch_size < 1:
        parser.error("--logit-batch-size must be positive")
    if min(args.probe_rank_cap, args.probe_stride, args.probe_relation_samples) < 1:
        parser.error("Probe rank cap, stride, and relation sample count must be positive")
    if not np.isfinite(args.probe_ridge) or args.probe_ridge < 0 or args.probe_seed < 0:
        parser.error("Probe ridge must be a finite nonnegative number and the seed must be nonnegative")
    return args


if __name__ == "__main__":
    analyze_run(parse_args())
