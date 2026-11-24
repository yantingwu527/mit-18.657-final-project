"""Independently verify the extracted D59/S5 report-evidence release.

No producer code from the archive is executed. PyTorch checkpoints are loaded
with weights_only=True; predictions and diagnostics use NumPy float64.
"""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch

SOURCE_RELEASE = "https://github.com/yantingwu527/mit-18.657-final-project/releases/tag/repsnn-d59-s5-evidence-2026-11-24"
SOURCE_ARCHIVE_SHA256 = (
    "5e62162548adec88761af526569c990dc3cad671bfe73d0b669447080ecc1ad1"
)
SOURCE_PDF_SHA256 = "253da01ace41c20867f160d6042ee19a19b2d9eb7db4ff1d18797a0ce9d0a410"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a, b, tol=1e-10):
    if not np.allclose(a, b, atol=tol, rtol=tol):
        raise AssertionError((a, b))


def chars_s5(labels):
    p = np.array(list(itertools.permutations(range(5))))[labels]
    fixed = (p == np.arange(5)).sum(1)
    p2 = np.take_along_axis(p, p, axis=1)
    sq = (p2 == np.arange(5)).sum(1) - 1
    i, j = np.triu_indices(5, 1)
    sign = (-1.0) ** (p[:, i] > p[:, j]).sum(1)
    std = fixed - 1
    five = (std**2 + sq) / 2 - 1 - std
    six = (std**2 - sq) / 2
    return (
        ["trivial", "sign", "standard", "standard_sign", "5d", "5d_sign", "6d"],
        np.stack([np.ones(len(p)), sign, std, std * sign, five, five * sign, six], 1),
        np.array([1, 1, 4, 4, 5, 5, 6]),
    )


def group(meta):
    n = meta["order"]
    labels = np.array(meta["label_to_canonical"])
    reverse = np.argsort(labels)
    table = np.array(meta["table"])
    ident = np.flatnonzero(np.all(table == np.arange(n), axis=1))[0]
    inv = np.argmax(table == ident, axis=1)
    assert np.array_equal(table[:, ident], np.arange(n))
    for g in range(n):
        assert np.array_equal(
            table[table[g, :, None], np.arange(n)[None, :]], table[g, table]
        )
    if n == 118:
        a = np.arange(n) % 59
        b = np.arange(n) // 59
        canonical = (a[:, None] + (1 - 2 * b[:, None]) * a[None, :]) % 59 + 59 * (
            (b[:, None] + b[None, :]) % 2
        )
        names = ["trivial", "sign"] + [f"rho_{k}" for k in range(1, 30)]
        chars = np.ones((n, 31))
        chars[:, 1] = 1 - 2 * (labels // 59)
        chars[:, 2:] = np.where(
            (labels // 59)[:, None] == 0,
            2 * np.cos(2 * np.pi * (labels % 59)[:, None] * np.arange(1, 30) / 59),
            0,
        )
        dims = np.array([1, 1] + [2] * 29)
    else:
        perms = list(itertools.permutations(range(5)))
        index = {p: i for i, p in enumerate(perms)}
        canonical = np.array(
            [[index[tuple(a[b[i]] for i in range(5))] for b in perms] for a in perms]
        )
        names, chars, dims = chars_s5(labels)
    assert np.array_equal(table, reverse[canonical[np.ix_(labels, labels)]])
    close(chars.T @ chars / n, np.eye(len(names)))
    assert np.array_equal(
        labels, np.random.default_rng(meta["label_seed"]).permutation(n)
    )
    train = np.array(meta["train_pair_indices"])
    held = np.setdiff1d(np.arange(n * n), train)
    split = np.random.default_rng(meta["split_seed"]).permutation(n * n)[: len(train)]
    assert np.array_equal(np.sort(train), np.sort(split))
    # Independently build conjugacy classes directly from multiplication.
    classids = np.full(n, -1)
    for x in range(n):
        if classids[x] < 0:
            members = np.unique(table[table[:, x], inv])
            classids[members] = x
    assert len(np.unique(classids)) == len(names)
    return table, ident, inv, names, chars, dims, train, held, classids


def native(cp):
    w = {k: v.double().numpy() for k, v in cp["model"].items()}
    if "W" in w:
        left = w.get("W_shared", w.get("W_x"))
        right = w.get("W_shared", w.get("W_y"))
        W = w["W"]
        U = w["W_U"]
    else:
        left = right = w["embed_shared.weight"]
        W = w["hidden.weight"].T
        U = w["unembed.weight"].T
    return left, right, W, U


def diagnostics(cp, ctx):
    table, ident, inv, names, chars, dims, train, held, classids = ctx
    n = len(table)
    left, right, W, U = native(cp)
    d = left.shape[1]
    efL = left @ W[:d]
    efR = right @ W[d:]
    logits = (np.maximum(efL[:, None, :] + efR[None, :, :], 0) @ U).reshape(n * n, n)
    target = table.ravel()
    correct = logits.argmax(1) == target
    out = {}
    for name, ids in [("train", train), ("eval", held)]:
        z = logits[ids]
        m = z.max(1)
        loss = (
            np.log(np.exp(z - m[:, None]).sum(1))
            + m
            - z[np.arange(len(ids)), target[ids]]
        ).mean()
        out[f"{name}_correct"] = int(correct[ids].sum())
        out[f"{name}_count"] = len(ids)
        out[f"{name}_loss"] = float(loss)
    centered = logits - logits.mean(1, keepdims=True)
    # z = (g h) x^-1, hence candidate x = z^-1 (g h).
    aligned = np.take_along_axis(centered, table[inv[:, None], target].T, axis=1)
    coefficients = aligned @ chars / n
    projected = np.empty_like(aligned)
    for c in np.unique(classids):
        projected[:, classids == c] = aligned[:, classids == c].mean(1, keepdims=True)
    close(projected, coefficients @ chars.T, 1e-9)
    trainmean = coefficients[train].mean(0)
    template = trainmean @ chars.T
    rms = float(np.sqrt(np.mean(aligned[train] ** 2)))
    out.update(
        nonclass_relative_total=float(
            np.linalg.norm(aligned[held] - projected[held])
            / np.linalg.norm(aligned[held])
        ),
        shared_relative_class=float(
            np.linalg.norm(projected[held] - template) / np.linalg.norm(projected[held])
        ),
        train_logit_rms=rms,
        eval_logit_rms=float(np.sqrt(np.mean(aligned[held] ** 2))),
        scores={name: float(v) for name, v in zip(names[1:], trainmean[1:] / rms)},
    )
    return (
        out,
        coefficients,
        {
            "raw_left": left,
            "raw_right": right,
            "raw_shared": left,
            "effective_left": efL,
            "effective_right": efR,
            "output": U.T,
        },
    )


def extraction(F, side, ctx):
    table, ident, inv, names, chars, dims, *_ = ctx
    n = len(table)
    X = F - F.mean(0)
    Q, s, _ = np.linalg.svd(X, full_matrices=False)
    rank = min(
        int(np.searchsorted(np.cumsum(s * s) / np.sum(s * s), 0.99)) + 1, n // 2, n - 2
    )
    Q = Q[:, :rank]
    P = Q @ Q.T
    perms = {"left": table[inv, :], "right": table.T}

    def avg(p, mode):
        return np.mean([p[np.ix_(t, t)] for t in perms[mode]], axis=0)

    averaged = avg(P, side) if side != "both" else avg(avg(P, "left"), "right")
    ev, V = np.linalg.eigh(averaged)
    basis = V[:, ev >= 0.5 - 1e-12]
    Pnew = basis @ basis.T
    tr = np.array(
        [
            np.trace(basis.T @ basis[t])
            for t in perms["right" if side == "right" else "left"]
        ]
    )
    mult = np.rint(chars.T @ tr / n).astype(int)
    close(chars.T @ tr / n, mult, 1e-8)
    kernel = []
    maxlaw = 0.0
    action = basis.T @ basis[perms["right" if side == "right" else "left"]]
    for i in range(n):
        maxlaw = max(
            maxlaw, float(np.max(np.abs(action[i] @ action - action[table[i]])))
        )
    kernel = np.flatnonzero(
        np.linalg.norm(action - np.eye(len(basis.T)), axis=(1, 2)) < 1e-7
    ).tolist()
    return {
        "rank_initial": rank,
        "rank_corrected": basis.shape[1],
        "eta_initial": float(np.linalg.norm(Q.T @ X) ** 2 / np.linalg.norm(X) ** 2),
        "eta_corrected": float(
            np.linalg.norm(basis.T @ X) ** 2 / np.linalg.norm(X) ** 2
        ),
        "projector_distance": float(
            np.linalg.norm(P - Pnew) / np.sqrt(rank + basis.shape[1])
        ),
        "block_dimensions": {a: int(b * c) for a, b, c in zip(names, mult, dims) if b},
        "kernel_size": len(kernel),
        "group_law_max_abs": maxlaw,
        "constituents": [a for a, b in zip(names, mult) if b],
    }, Pnew


def verify(evidence_root, archive=None):
    """Check all source hashes, 171 checkpoints and final extracted spaces."""
    root = evidence_root.resolve()
    if archive is not None:
        assert sha(archive) == SOURCE_ARCHIVE_SHA256
    files = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        assert (root / name).resolve().is_relative_to(root.resolve())
        assert not (root / name).is_symlink()
        assert sha(root / name) == digest
        files[name] = digest
    assert len(files) == 273
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert set(files) == {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    measurements = json.loads((root / "report/measurements.json").read_text())
    runpaths = {
        "D59 separate": "d59/separate-seed2",
        "D59 shared": "d59/shared-seed2",
        "S5 shared": "s5/shared-seed2-crossing-116700",
    }
    result = {
        "source_release": SOURCE_RELEASE,
        "archive_sha256": SOURCE_ARCHIVE_SHA256,
        "archive_file_checked": archive is not None,
        "source_pdf_sha256": SOURCE_PDF_SHA256,
        "manifest_entries_verified": len(files),
        "archive_safe_paths_no_symlinks": True,
        "runs": {},
        "measurement_checkpoints_verified": 0,
        "remaining_report_mismatches": [],
    }
    for name, path in runpaths.items():
        run_root = root / path
        meta = json.loads((run_root / "metadata.json").read_text())
        ctx = group(meta)
        metrics = list(csv.DictReader((run_root / "metrics.csv").open()))
        first = {
            k: next(int(x["step"]) for x in metrics if float(x[k]) >= 0.99)
            for k in ["train_accuracy", "heldout_accuracy"]
        }
        checkpoints = list((run_root / "checkpoints").glob("*.pt"))
        assert len(checkpoints) == 57
        selected = [x for x in measurements if x["run"] == name]
        assert len(selected) == 57
        maxerr = 0.0
        for record in selected:
            assert record["source"] in files
            cp = torch.load(
                root / record["source"], map_location="cpu", weights_only=True
            )
            assert cp["step"] == record["step"]
            assert sha(root / record["source"]) == record["sha256"]
            diag, coeff, features = diagnostics(cp, ctx)
            for k in ["train_correct", "train_count", "eval_correct", "eval_count"]:
                assert diag[k] == record["logits"][k], (name, k)
            for k in [
                "train_loss",
                "eval_loss",
                "nonclass_relative_total",
                "shared_relative_class",
                "train_logit_rms",
                "eval_logit_rms",
            ]:
                e = abs(diag[k] - record["logits"][k])
                maxerr = max(maxerr, e)
                close(diag[k], record["logits"][k], 1e-8)
            for k, v in diag["scores"].items():
                close(v, record["logits"]["scores"][k], 1e-8)
            result["measurement_checkpoints_verified"] += 1
            if record["step"] == 250000:
                finaldiag = diag
                finalfeatures = features
                finalrecord = record
                with np.load(
                    root / "report/pair_coefficients" / f"{name.replace(' ', '_')}.npz",
                    allow_pickle=False,
                ) as a:
                    assert np.array_equal(a["train_pairs"], ctx[6])
                    assert np.array_equal(a["eval_pairs"], ctx[7])
                    close(a["train_coefficients"], coeff[ctx[6]], 1e-9)
                    close(a["eval_coefficients"], coeff[ctx[7]], 1e-9)
                    close(a["normalization"], diag["train_logit_rms"])
        print(name, "all57checks passed", flush=True)
        extractions = {}
        with np.load(
            root / "report/bases" / f"{name.replace(' ', '_')}.npz", allow_pickle=False
        ) as a:
            for feature, record in finalrecord["embeddings"].items():
                side = (
                    "right"
                    if feature in ["raw_right", "raw_shared_right", "effective_right"]
                    else "left"
                    if feature in ["raw_left", "raw_shared_left", "effective_left"]
                    else "both"
                )
                basefeature = (
                    "raw_shared" if feature.startswith("raw_shared") else feature
                )
                value, P = extraction(finalfeatures[basefeature], side, ctx)
                for k in ["rank_initial", "rank_corrected"]:
                    assert value[k] == record[k], (
                        name,
                        feature,
                        k,
                        value[k],
                        record[k],
                    )
                for k in ["eta_initial", "eta_corrected", "projector_distance"]:
                    close(value[k], record[k], 1e-8)
                assert value["block_dimensions"] == record["block_dimensions"]
                close(P, a[feature + "_basis"] @ a[feature + "_basis"].T, 1e-8)
                scores = finaldiag["scores"]
                inside = value["constituents"]
                low = max([0] + [v for k, v in scores.items() if k not in inside])
                upper = min(scores[k] for k in inside)
                cutoff = finalrecord["cutoff_comparison"][feature]
                close(low, cutoff["maximum_excluded_score"])
                close(upper, cutoff["minimum_included_score"])
                assert (low < upper) == cutoff[
                    "positive_cutoff_exists_for_nonempty_support"
                ]
                assert value["kernel_size"] == cutoff["admissible_joint_kernel_size"]
                value["cutoff_interval"] = [low, upper] if low < upper else None
                extractions[feature] = value
        result["runs"][name] = {
            "relative_path": path,
            "config": {
                k: meta[k]
                for k in [
                    "order",
                    "embedding_dim",
                    "hidden_dim",
                    "seed",
                    "label_seed",
                    "split_seed",
                    "train_count",
                    "heldout_count",
                ]
            },
            "all_checkpoint_weights_loaded_safely": 57,
            "max_diag_difference": maxerr,
            "first_train99": first["train_accuracy"],
            "first_heldout99": first["heldout_accuracy"],
            "metrics_rows": len(metrics),
            "final": finaldiag,
            "extractions": extractions,
        }
        if name == "D59 separate":
            plateau = [x for x in metrics if 25000 <= int(x["step"]) <= 250000]
            assert len(plateau) == 226
            assert all(float(x["heldout_accuracy"]) == 1 for x in plateau)
            result["figure4"] = {
                "perfect_plateau_rows": 226,
                "class_error": {
                    str(x["step"]): x["logits"]["shared_relative_class"]
                    for x in selected
                    if x["step"] in [25000, 50000, 250000]
                },
            }
    assert "does not identify any additional shared PSL2(F7) runs." in (
        root / "README.md"
    ).read_text().replace("\n", " ")
    result["release_readme_extra_shared_psl_runs"] = False
    result["remaining_report_mismatches"] = [
        {
            "item": "Table2 last expanded row",
            "issue": "PDF labels 0/17,1/17,0/18,0/19 as Shared. Evidence provides only shared0/17; the other published routes are Separate. Evidence README explicitly says it does not identify additional shared PSL2 runs.",
            "required_resolution": "Correct PDF architecture row labels, or supply actual missing shared runs; do not invent shared evidence.",
        }
    ]
    check_pdf_values(result, measurements)
    return result


def check_pdf_values(result, measurements):
    """Check PDF values at their printed precision, separately from raw data."""
    expected = {
        "D59 separate": (
            500,
            22000,
            70.59,
            12.42,
            {
                "raw_left": (18, 14, 99.02, 98.45, 0.357),
                "raw_right": (18, 14, 99.01, 98.44, 0.359),
            },
            (0.01861, 0.18356),
        ),
        "D59 shared": (
            500,
            23000,
            64.58,
            14.49,
            {"raw_shared": (22, 29, 99.04, 98.90, 0.373)},
            (0.01940, 0.17519),
        ),
        "S5 shared": (
            400,
            116700,
            21.49,
            2.69,
            {"raw_shared": (31, 17, 99.01, 98.53, 0.540)},
            (0.00311, 0.49898),
        ),
    }
    for name, (
        train99,
        heldout99,
        nonclass,
        class_error,
        features,
        interval,
    ) in expected.items():
        run = result["runs"][name]
        assert (run["first_train99"], run["first_heldout99"]) == (train99, heldout99)
        assert round(run["final"]["nonclass_relative_total"] * 100, 2) == nonclass
        assert round(run["final"]["shared_relative_class"] * 100, 2) == class_error
        for feature, values in features.items():
            row = run["extractions"][feature]
            actual = (
                row["rank_initial"],
                row["rank_corrected"],
                round(row["eta_initial"] * 100, 2),
                round(row["eta_corrected"] * 100, 2),
                round(row["projector_distance"], 3),
            )
            assert actual == values
            assert tuple(round(v, 5) for v in row["cutoff_interval"]) == interval
        run["pdf_tables_1_3_4_5_7_match_displayed_precision"] = True
    s5 = {r["step"]: r for r in measurements if r["run"] == "S5 shared"}
    assert round(s5[100000]["logits"]["shared_relative_class"] * 100, 2) == 52.50
    assert round(s5[150000]["logits"]["shared_relative_class"] * 100, 2) == 2.96
    result["figure3_s5_text_match"] = {
        "100000_class_percent": 52.50,
        "150000_class_percent": 2.96,
    }
    plateau = result["figure4"]["class_error"]
    assert all(
        round(plateau[str(step)] * 100, 2) == value
        for step, value in [(25000, 21.43), (50000, 12.38), (250000, 12.42)]
    )
    result["figure4"]["matches_pdf_class_readings_to_2_decimals"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence_root",
        type=Path,
        help="Directory containing the safely extracted release's SHA256SUMS",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Verification JSON destination"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optionally also check the original ZIP against the published digest",
    )
    args = parser.parse_args()
    result = verify(args.evidence_root, args.archive)
    result["verification_script"] = "reports/verify_source_evidence.py"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"Verified {result['measurement_checkpoints_verified']} checkpoints; wrote {args.output}"
    )


if __name__ == "__main__":
    main()
