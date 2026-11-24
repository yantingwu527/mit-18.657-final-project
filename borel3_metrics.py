"""Frozen-weight diagnostics matching Tables 3--7 of the project report."""

import numpy as np

from analyze import build_actions, extract_feature, model_features, normalized_weights


def feature_maps(weights_or_features):
    """Use label-by-feature matrices, with unembedding shaped (group order, width)."""
    required = ("effective_left", "effective_right", "unembed")
    if all(key in weights_or_features for key in required):
        return {key: np.asarray(value, dtype=float) for key, value in weights_or_features.items()}
    weights = {}
    for key, value in weights_or_features.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        weights[key] = np.asarray(value)
    return model_features(normalized_weights(weights))


def score_logits(logits, labels):
    prediction = logits.argmax(axis=1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]
    correct = int(np.count_nonzero(prediction == labels))
    return {
        "correct": correct,
        "count": len(labels),
        "accuracy": correct / len(labels),
        "loss": float(losses.mean()),
    }


def logits_for_pairs(features, pairs):
    left = features["effective_left"][pairs[:, 0]]
    right = features["effective_right"][pairs[:, 1]]
    return np.maximum(left + right, 0) @ features["unembed"].T


def logit_diagnostics(features_or_weights, table, train_indices, eval_indices,
                      reference, batch_size=512, cutoff=0.05):
    """Fit shared characters on training pairs and evaluate the report's two errors.

    For centered aligned logits f, coefficients are <f,chi> in the inner product
    |G|^-1 sum_g. The two report denominators are respectively ||f|| and
    ||Proj_class f||. Signed scores are training coefficient means / train RMS.
    Only train_indices and eval_indices are read, even when the table is complete.
    """
    features = feature_maps(features_or_weights)
    table = np.asarray(table, dtype=np.int64)
    size = len(table)
    characters = np.asarray(reference["characters"], dtype=float)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    eval_indices = np.asarray(eval_indices, dtype=np.int64)
    if len(train_indices) == 0 or len(eval_indices) == 0:
        raise ValueError("Both training and evaluation pairs are required")
    if np.intersect1d(train_indices, eval_indices).size:
        raise ValueError("Training and evaluation pairs must be disjoint")
    indices = np.r_[train_indices, eval_indices]
    if indices.min() < 0 or indices.max() >= size * size:
        raise ValueError("Pair indices are outside the group multiplication table")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    inverse = reference["inverse"]
    coefficients = np.empty((len(indices), len(reference["names"])))
    logit_energy = np.empty(len(indices))
    correct = np.empty(len(indices), dtype=bool)
    losses = np.empty(len(indices))
    for first in range(0, len(indices), batch_size):
        last = min(first + batch_size, len(indices))
        left, right = np.divmod(indices[first:last], size)
        pairs = np.column_stack((left, right))
        labels = table[left, right]
        logits = logits_for_pairs(features, pairs)
        correct[first:last] = logits.argmax(axis=1) == labels
        shifted = logits - logits.max(axis=1, keepdims=True)
        losses[first:last] = (
            np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]
        )
        centered = logits - logits.mean(axis=1, keepdims=True)
        order = table[inverse[None, :], labels[:, None]]
        aligned = np.take_along_axis(centered, order, axis=1)
        coefficients[first:last] = aligned @ characters / size
        logit_energy[first:last] = np.mean(aligned**2, axis=1)

    train_count = len(train_indices)
    training = coefficients[:train_count]
    evaluation = coefficients[train_count:]
    means = training.mean(axis=0)
    train_rms = float(np.sqrt(logit_energy[:train_count].mean()))
    class_energy = float(np.mean(np.sum(evaluation**2, axis=1)))
    total_energy = float(logit_energy[train_count:].mean())
    nonclass_error = np.sqrt(max(0.0, total_energy - class_energy) / total_energy) if total_energy else None
    class_difference = float(np.mean(np.sum((evaluation - means)**2, axis=1)))
    class_error = np.sqrt(class_difference / class_energy) if class_energy else None
    scores = means / train_rms if train_rms else np.zeros(len(means))
    selected = [
        name for name, score in zip(reference["names"], scores) if score >= cutoff
    ]

    output = {
        "nonclass_error": float(nonclass_error) if nonclass_error is not None else None,
        "class_error": float(class_error) if class_error is not None else None,
        "train_rms": train_rms,
        "eval_rms": float(np.sqrt(total_energy)),
        "eval_class_rms": float(np.sqrt(class_energy)),
        "mean_coefficients_train": means.tolist(),
        "mean_coefficients_eval": evaluation.mean(axis=0).tolist(),
        "coefficient_std_eval": evaluation.std(axis=0).tolist(),
        "signed_scores": scores.tolist(),
        "key_irreps": selected,
        "cutoff": float(cutoff),
        "irrep_names": list(reference["names"]),
        "dimensions": reference["dimensions"].tolist(),
    }
    for split, selection in (
        ("train", slice(0, train_count)), ("eval", slice(train_count, None))
    ):
        count = len(correct[selection])
        split_correct = int(np.count_nonzero(correct[selection]))
        output.update({
            f"{split}_correct": split_correct,
            f"{split}_count": count,
            f"{split}_accuracy": split_correct / count,
            f"{split}_loss": float(losses[selection].mean()),
        })
    return output


# This name also supports callers using the initial implementation proposal.
evaluate_logits = logit_diagnostics


def constituent_agreement(constituents, signed_scores, reference):
    """Compute the report's positive-cutoff interval and joint faithfulness."""
    names = list(reference["names"])
    constituents = [name for name in names if name in set(constituents)]
    selected = np.array([name in constituents for name in names])
    kernels = reference["kernels_per_irrep"]
    joint_kernel = np.all(kernels[selected], axis=0)
    output = {
        "constituents": constituents,
        "kernel_size": int(joint_kernel.sum()),
        "faithful": bool(joint_kernel.sum() == 1),
        "cutoff_exists": False,
        "cutoff_lower": None,
        "cutoff_upper": None,
    }
    if signed_scores is None or not constituents:
        return output
    scores = np.asarray(signed_scores, dtype=float)
    lower = max(0.0, float(scores[~selected].max())) if np.any(~selected) else 0.0
    upper = float(scores[selected].min())
    output.update(
        cutoff_exists=bool(lower < upper),
        cutoff_lower=lower,
        cutoff_upper=upper,
    )
    return output


def _feature_extractions(feature, actions, energy_target, rank_cap):
    # Character information is deliberately absent from rank selection and
    # projector averaging. It is used only after each corrected space is fixed.
    shuffled = np.random.default_rng(0).permutation(len(feature))
    left_metrics, joint_basis, left_basis = extract_feature(
        feature, actions, shuffled, energy_target, rank_cap, side="left"
    )
    right_metrics, _, right_basis = extract_feature(
        feature, actions, shuffled, energy_target, rank_cap, side="right"
    )
    return left_metrics, right_metrics, {
        "left": left_basis, "right": right_basis, "both": joint_basis,
    }


def extraction_projectors(features_or_weights, table, energy_target=0.99, rank_cap=None):
    features = feature_maps(features_or_weights)
    actions = build_actions(np.asarray(table, dtype=np.int64))
    rank_cap = min(rank_cap or len(table) // 2, len(table) - 2)
    output = {}
    for name, feature in features.items():
        _, _, bases = _feature_extractions(feature, actions, energy_target, rank_cap)
        for mode, basis in bases.items():
            output[(name, mode)] = basis @ basis.T
    return output


def analyze_features(features_or_weights, data, reference, signed_scores=None,
                     energy_target=0.99, rank_cap=None):
    """Return report rows for left, right, and joint corrections of each feature."""
    features = feature_maps(features_or_weights)
    table = np.asarray(data["table"], dtype=np.int64)
    actions = build_actions(table)
    rank_cap = min(rank_cap or len(table) // 2, len(table) - 2)
    rows = []
    for name, feature in features.items():
        left, right, bases = _feature_extractions(feature, actions, energy_target, rank_cap)
        centered = feature - feature.mean(axis=0, keepdims=True)
        total = np.linalg.norm(centered) ** 2
        known_energies = {
            irrep: float(np.linalg.norm(projector @ centered) ** 2 / total) if total else 0.0
            for irrep, projector in zip(reference["names"], reference["projectors"])
        }
        for mode, basis in bases.items():
            source = right if mode == "right" else left
            prefix = "" if mode == "both" else "side_"
            multiplicities = {
                irrep: int(round(np.linalg.norm(projector @ basis) ** 2 / dimension))
                for irrep, dimension, projector in zip(
                    reference["names"], reference["dimensions"], reference["projectors"]
                )
            }
            constituents = [irrep for irrep, copies in multiplicities.items() if copies]
            corrected_energy = source[f"{prefix}corrected_energy"]
            agreement = constituent_agreement(constituents, signed_scores, reference)
            rows.append({
                "feature": name,
                "mode": mode,
                "rank_before": int(source["rank"]),
                "rank_after": int(basis.shape[1]),
                "initial_energy": float(source["retained_energy"]),
                "corrected_energy": float(corrected_energy),
                "energy_loss_pp": float(100 * (source["retained_energy"] - corrected_energy)),
                "projector_distance": float(source[f"{prefix}projector_distance"]),
                "left_residual": float(source["left_residual"]),
                "right_residual": float(source["right_residual"]),
                "multiplicities": multiplicities,
                "centered_irrep_energy": known_energies,
                "energy_target": float(energy_target),
                "rank_cap": int(rank_cap),
                **agreement,
            })
    return rows


def projection_interventions(features_or_weights, table, eval_indices, projector,
                             batch_size=512):
    """Keep or remove a label-space projector in both effective inputs and output."""
    features = feature_maps(features_or_weights)
    table = np.asarray(table, dtype=np.int64)
    indices = np.asarray(eval_indices, dtype=np.int64)
    if not len(indices):
        raise ValueError("Evaluation pairs are required")
    result = {}
    for mode, operator in (
        ("original", np.eye(len(table))),
        ("keep_only", projector),
        ("remove", np.eye(len(table)) - projector),
    ):
        projected = {
            key: operator @ features[key]
            for key in ("effective_left", "effective_right", "unembed")
        }
        total_loss = 0.0
        total_correct = 0
        for first in range(0, len(indices), batch_size):
            batch = indices[first:first + batch_size]
            left, right = np.divmod(batch, len(table))
            logits = logits_for_pairs(projected, np.column_stack((left, right)))
            score = score_logits(logits, table[left, right])
            total_loss += score["loss"] * score["count"]
            total_correct += score["correct"]
        result[mode] = {
            "correct": total_correct,
            "count": len(indices),
            "accuracy": total_correct / len(indices),
            "loss": total_loss / len(indices),
        }
    return result
