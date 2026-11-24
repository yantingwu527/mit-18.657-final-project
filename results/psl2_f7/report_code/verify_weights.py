"""Verify the curated separate-embedding models without training or raw checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def dataset_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(data[key].tobytes())
    return digest.hexdigest()


def evaluate(weights, data, split):
    indices = data[f"{split}_indices"]
    g, h = data["pairs"][indices].T
    target = data["labels"][indices]
    left, right, hidden, output = (
        np.asarray(weights[key], dtype=np.float64)
        for key in ("E_left", "E_right", "W", "U")
    )
    correct, total_loss = 0, 0.0
    for start in range(0, len(target), 512):
        labels = target[start:start + 512]
        inputs = np.concatenate((left[g[start:start + 512]], right[h[start:start + 512]]), axis=1)
        logits = np.maximum(inputs @ hidden, 0) @ output
        maximum = logits.max(axis=1)
        total_loss += np.sum(
            maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
            - logits[np.arange(len(labels)), labels]
        )
        correct += np.count_nonzero(logits.argmax(axis=1) == labels)
    return int(correct), float(total_loss / len(target))


def class_diagnostics(weights, data):
    """Average directly over conjugacy classes; no characters or archive code."""
    table = data["table"]
    n = len(table)
    identity = int(data["identity"])
    inverse = np.argmax(table == identity, axis=1)
    unseen, classes = set(range(n)), []
    while unseen:
        element = min(unseen)
        conjugates = np.unique(table[table[:, element], inverse])
        classes.append(conjugates)
        unseen.difference_update(conjugates.tolist())
    assert sorted(map(len, classes)) == [1, 21, 24, 24, 42, 56]
    sizes = np.array([len(indices) for indices in classes])
    left, right, hidden, output = (
        np.asarray(weights[key], dtype=np.float64)
        for key in ("E_left", "E_right", "W", "U")
    )

    def batches(split):
        indices = data[f"{split}_indices"]
        g, h = data["pairs"][indices].T
        for start in range(0, len(indices), 512):
            first, second = g[start:start + 512], h[start:start + 512]
            inputs = np.concatenate((left[first], right[second]), axis=1)
            logits = np.maximum(inputs @ hidden, 0) @ output
            product = table[first, second]
            # x = z^{-1}gh, so the true output is at aligned z = identity.
            candidates = table[inverse[None, :], product[:, None]]
            aligned = np.take_along_axis(logits, candidates, axis=1)
            aligned -= aligned.mean(axis=1, keepdims=True)
            means = np.stack([aligned[:, indices].mean(axis=1) for indices in classes], axis=1)
            yield aligned, means

    train_sum = np.zeros(len(classes))
    for _, means in batches("train"):
        train_sum += means.sum(axis=0)
    train_mean = train_sum / len(data["train_indices"])
    total, class_total, nonclass_total, error_total = 0.0, 0.0, 0.0, 0.0
    for aligned, means in batches("validation"):
        total += np.sum(aligned ** 2)
        class_total += np.sum(means ** 2 * sizes)
        error_total += np.sum((means - train_mean) ** 2 * sizes)
        for column, indices in enumerate(classes):
            nonclass_total += np.sum((aligned[:, indices] - means[:, column, None]) ** 2)
    return {
        "nonclass_relative_total": float(np.sqrt(nonclass_total / total)),
        "shared_relative_class": float(np.sqrt(error_total / class_total)),
    }


def verify(root):
    root = root.resolve()
    manifest = json.loads((root / "file_manifest.json").read_text())
    for relative, record in manifest.items():
        path = (root.parent / relative).resolve()
        assert path.is_relative_to(root.parent)
        assert path.stat().st_size == record["bytes"], relative
        with path.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == record["sha256"], relative
    with np.load(root / "dataset.npz", allow_pickle=False) as archive:
        data = dict(archive)
    metadata = json.loads((root / "dataset_metadata.json").read_text())
    assert dataset_digest(data) == metadata["dataset_sha256"]
    checked, report_checks = 0, []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["dataset_sha256"] == metadata["dataset_sha256"]
        expected = json.loads((directory / "independent_evaluation.json").read_text())
        with np.load(directory / "final_model_weights.npz", allow_pickle=False) as archive:
            weights = dict(archive)
        assert int(weights["step"]) == summary["step"] == expected["step"]
        for split in ("train", "validation"):
            correct, loss = evaluate(weights, data, split)
            assert correct == expected[split]["correct"], (directory.name, split)
            assert abs(loss - expected[split]["loss"]) < 1e-10, (directory.name, split)
        if expected["reserved_test_evaluated"]:
            with np.load(directory / "selected_test_weights.npz", allow_pickle=False) as archive:
                selected = dict(archive)
            assert all(np.array_equal(value, selected[key]) for key, value in weights.items())
            correct, loss = evaluate(selected, data, "test")
            assert correct == expected["test"]["correct"]
            assert abs(loss - expected["test"]["loss"]) < 1e-10
        with (directory / "prediction_measurements.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == summary["prediction_measurements"]
        assert int(rows[-1]["step"]) == summary["step"]
        for split in ("train", "validation"):
            crossing = next((int(row["step"]) for row in rows if float(row[f"{split}_accuracy"]) >= 0.99), None)
            assert crossing == summary[f"first_recorded_{split}_99"]
        diagnostic = directory / "report_endpoint_diagnostics.json"
        if diagnostic.exists():
            report = json.loads(diagnostic.read_text())
            assert report["sha256"] == summary["source"]["checkpoint_sha256"]
            assert report["logits"]["eval_correct"] == expected["validation"]["correct"]
            measured = class_diagnostics(weights, data)
            differences = {}
            for key, value in measured.items():
                differences[key] = abs(value - report["logits"][key])
                assert differences[key] < 1e-9, (directory.name, key)
            report_checks.append({
                "run": directory.name, "step": summary["step"], **measured,
                "reference_nonclass_relative_total": report["logits"]["nonclass_relative_total"],
                "reference_shared_relative_class": report["logits"]["shared_relative_class"],
                "maximum_absolute_error": max(differences.values()),
            })
        checked += 1
        print(f"{directory.name}: verified step {summary['step']:,}, validation "
              f"{expected['validation']['correct']}/{expected['validation']['count']}")
    assert checked == 14, checked
    assert len(report_checks) == 12, len(report_checks)
    output = root / "class_diagnostic_verification.json"
    comparison = {
        "method": "Independent CPU NumPy float64 native direct-concatenation logits and direct conjugacy-class averaging; no character table or archive analysis code.",
        "alignment": "z = gh x^-1; candidate x = z^-1 gh; per-pair output mean subtracted.",
        "class_error_target": "Mean of training-pair class projections, fitted on training pairs only.",
        "tolerance": 1e-9,
        "all_match_publisher_diagnostics": True,
        "maximum_absolute_error": max(row["maximum_absolute_error"] for row in report_checks),
        "table_3_separate_endpoints_verified": [
            "expanded_m128_d64_continue_100k_seed17", "base0_exp18_continued",
            "base0_exp19_continued", "base1_exp17_continued", "base1_full",
        ],
        "runs": report_checks,
    }
    if output.exists():
        stored = json.loads(output.read_text())
        for actual, recorded in zip(report_checks, stored["runs"], strict=True):
            assert actual["run"] == recorded["run"]
            for key in ("nonclass_relative_total", "shared_relative_class"):
                assert abs(actual[key] - recorded[key]) < 1e-12
    else:
        output.write_text(json.dumps(comparison, indent=2) + "\n")
    print("Verified all 14 curated stages; no training or new test selection performed.")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "report_runs")
    verify(parser.parse_args().root)


if __name__ == "__main__":
    main()
