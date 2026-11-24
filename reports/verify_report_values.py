"""Check the draft PDF's printed experiment values against curated repo data.

Expected values are transcribed from the eight-page report with SHA256
253da01ace41c20867f160d6042ee19a19b2d9eb7db4ff1d18797a0ce9d0a410.
This checks numeric consistency and figure-data availability. It does not certify
all prose, and deliberately reports the Table 2 architecture-label mismatch.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

PDF_SHA256 = "253da01ace41c20867f160d6042ee19a19b2d9eb7db4ff1d18797a0ce9d0a410"
PSL_ROOT = "results/psl2_f7/report_runs"
ENDPOINTS = {
    "C113 separate": ("C113 separate", 250000),
    "D59 separate": ("D59 separate", 250000),
    "D59 shared": ("D59 shared", 250000),
    "S5 separate": ("S5 separate", 250000),
    "S5 shared": ("S5 shared", 250000),
    "PSL shared 0/17": ("PSL shared expanded", 1120000),
    "PSL separate 0/17": ("PSL expanded_m128_d64_continue_100k_seed17", 1120000),
    "PSL separate 0/18": ("PSL base0_exp18_continued", 1120000),
    "PSL separate 0/19": ("PSL base0_exp19_continued", 1120000),
    "PSL separate 1/17": ("PSL base1_exp17_continued", 1120000),
    "PSL separate base1": ("PSL base1_full", 1000000),
}


def verify(repo):
    fingerprints = {}

    def load(path, csv_file=False):
        file = repo / path
        fingerprints[path] = hashlib.sha256(file.read_bytes()).hexdigest()
        return (
            list(csv.DictReader(file.open()))
            if csv_file
            else json.loads(file.read_text())
        )

    diagnostics = load("reports/repsnn_experimental_diagnostics.json")
    evidence = load("reports/source_evidence/measurements.json")
    records = diagnostics + evidence
    endpoints = {}
    for label, (name, step) in ENDPOINTS.items():
        candidates = [
            x
            for x in records
            if x["run"] == name and x["step"] == step and x["endpoint"]
        ]
        assert len(candidates) == 1, (label, "ambiguous endpoint", len(candidates))
        endpoints[label] = candidates[0]
    result = {
        "source_pdf_sha256": PDF_SHA256,
        "scope": "Printed numeric table values and numeric figure sources; not all report prose.",
        "tables": {},
        "figures": {},
        "remaining_issues": [],
    }

    # Table 1: use raw prediction measurements to recover first logged crossings.
    baselines = {
        "C113 separate": (
            "results/c113/curve_measurements.csv",
            3830,
            8939,
            300,
            27100,
        ),
        "D59 separate": (
            "results/d59/separate-seed2/learning_measurements.csv",
            4177,
            9747,
            500,
            22000,
        ),
        "D59 shared": (
            "results/d59/shared-seed2/learning_measurements.csv",
            4177,
            9747,
            500,
            23000,
        ),
        "S5 separate": ("results/s5/curve_measurements.csv", 5760, 8640, 400, 68800),
        "S5 shared": (
            "results/s5/shared-seed2-crossing-116700/learning_measurements.csv",
            5760,
            8640,
            400,
            116700,
        ),
    }
    curves = {}
    table1 = []
    for name, (path, train_count, eval_count, train99, eval99) in baselines.items():
        metadata = load((Path(path).parent / "metadata.json").as_posix())
        assert (metadata["embedding_dim"], metadata["hidden_dim"]) == (256, 128)
        assert (metadata["seed"], metadata["label_seed"], metadata["split_seed"]) == (
            2,
            4,
            5,
        )
        assert metadata["learning_rate"] == 0.001 and metadata["weight_decay"] == 1
        assert metadata["betas"] == [0.9, 0.98]
        rows = load(path, True)
        curves[name] = rows
        observed = [
            next(int(x["step"]) for x in rows if float(x[key]) >= 0.99)
            for key in ("train_accuracy", "heldout_accuracy")
        ]
        assert observed == [train99, eval99], (name, observed)
        assert int(rows[-1]["step"]) == 250000
        assert (
            float(rows[-1]["train_accuracy"])
            == float(rows[-1]["heldout_accuracy"])
            == 1
        )
        d = endpoints[name]["logits"]
        assert (
            d["train_correct"],
            d["train_count"],
            d["eval_correct"],
            d["eval_count"],
        ) == (train_count, train_count, eval_count, eval_count)
        table1.append(
            {
                "row": name,
                "train_correct": train_count,
                "heldout_correct": eval_count,
                "first_train99": train99,
                "first_heldout99": eval99,
                "delay": eval99 - train99,
            }
        )
    result["tables"]["1"] = {"matched_rows": table1, "numeric_match": True}

    # Table 2 has correct numeric outcomes but an unsupported shared label.
    shared_summary = load("results/psl2_f7_shared/summary.json")
    small = shared_summary["shared"]["small"]
    assert small["final_step"] == 1000000 and small["validation"]["correct"] == 1243
    assert round(1243 / 2822 * 100, 4) == 44.0468
    expected_psl = {
        "m64_d32_1m_seed0": (1000000, 1977, 70.0567),
        "base1_full": (1000000, 2817, 99.8228),
        "goal_expand_m128_d64_20k_seed17": (1020000, 2821, 99.9646),
        "base0_exp18_expanded": (1020000, 2821, 99.9646),
        "base0_exp19_expanded": (1020000, 2821, 99.9646),
        "base1_exp17_expanded": (1020000, 2822, 100.0000),
        "expanded_m128_d64_continue_100k_seed17": (1120000, 2822, 100.0000),
        "base0_exp18_continued": (1120000, 2822, 100.0000),
        "base0_exp19_continued": (1120000, 2822, 100.0000),
        "base1_exp17_continued": (1120000, 2822, 100.0000),
        "fresh_m128_d64_1200k_seed17": (1200000, 8, 0.2835),
    }
    summaries, psl_curves = {}, {}
    for name, (step, count, accuracy_percent) in expected_psl.items():
        summary = load(f"{PSL_ROOT}/{name}/summary.json")
        summaries[name] = summary
        assert summary["architecture"] == "separate"
        assert (
            summary["step"] == step
            and summary["metrics"]["validation"]["correct"] == count
        )
        assert round(count / 2822 * 100, 4) == accuracy_percent
        psl_curves[name] = load(f"{PSL_ROOT}/{name}/prediction_measurements.csv", True)
    expanded_shared = shared_summary["shared"]["expanded"]
    assert (
        expanded_shared["final_step"] == 1120000
        and expanded_shared["validation"]["correct"] == 2822
    )
    assert (small["parameter_count"], expanded_shared["parameter_count"]) == (
        20224,
        48640,
    )
    dataset = load(f"{PSL_ROOT}/dataset_metadata.json")
    assert (
        dataset["train_count"],
        dataset["validation_count"],
        dataset["test_count"],
    ) == (11290, 2822, 14112)
    assert (dataset["label_seed"], dataset["split_seed"]) == (2, 1)
    for run, d, m, parameter_count in [
        ("m64_d32_1m_seed0", 32, 64, 25600),
        ("expanded_m128_d64_continue_100k_seed17", 64, 128, 59392),
    ]:
        config = load(f"{PSL_ROOT}/{run}/config.json")
        assert (config["d"], config["m"]) == (d, m)
        assert 2 * 168 * d + 2 * d * m + m * 168 == parameter_count
    assert (
        summaries["m64_d32_1m_seed0"]["first_recorded_train_99"],
        summaries["base1_full"]["first_recorded_train_99"],
        summaries["base1_full"]["first_recorded_validation_99"],
    ) == (123000, 43000, 112400)
    shared_curve = load("results/psl2_f7_shared/curve_measurements.csv", True)
    assert [
        next(int(x["step"]) for x in shared_curve if float(x[k]) >= 0.99)
        for k in ["train_accuracy", "validation_accuracy"]
    ] == [1000100, 1012800]
    assert (
        summaries["goal_expand_m128_d64_20k_seed17"]["first_recorded_validation_99"]
        == 1010300
    )
    # The separate model's reported test belongs to step 1.02M, not Table 3's 1.12M endpoint.
    shared_test = load("results/psl2_f7_shared/test_evaluation.json")
    separate_test = load(
        f"{PSL_ROOT}/goal_expand_m128_d64_20k_seed17/reserved_test_evaluation.json"
    )
    assert shared_test["checkpoint"]["step"] == 1087000
    assert (shared_test["test"]["correct"], shared_test["test"]["total"]) == (
        14112,
        14112,
    )
    assert f"{shared_test['test']['loss']:.3e}" == "1.669e-05"
    assert separate_test["step"] == 1020000
    assert (
        separate_test["metrics"]["test"]["correct"],
        separate_test["metrics"]["test"]["count"],
    ) == (14105, 14112)
    assert f"{separate_test['metrics']['test']['loss']:.3e}" == "2.127e-03"
    result["tables"]["2"] = {
        "numeric_match_for_identified_runs": True,
        "architecture_labels_match_as_written": False,
        "additional_routes_are": "separate",
        "shared_route_identified": "0/17",
        "validation_count": 2822,
        "reserved_test_correct": {
            "shared_selected_1087000": 14112,
            "separate_selected_1020000": 14105,
        },
        "matched_separate_runs": list(expected_psl),
    }
    result["remaining_issues"].append(
        {
            "item": "Table 2 last expanded row",
            "kind": "architecture_label_mismatch",
            "detail": "Only shared 0/17 is supplied. Runs 1/17, 0/18 and 0/19 with the stated 1.12M numeric outcomes are documented separate models. No additional shared runs are identified by the evidence release.",
            "resolution": "Correct the PDF architecture row labels or supply the missing shared-run evidence.",
        }
    )

    # Table 3: explicitly select the intended eleven endpoints, excluding selected-test and 1.02M models.
    expected_errors = [
        (0.0, 18.90),
        (70.59, 12.42),
        (64.58, 14.49),
        (41.09, 2.81),
        (21.49, 2.69),
        (79.0, 7.50),
        (85.21, 10.53),
        (84.90, 9.61),
        (81.23, 4.56),
        (78.23, 4.45),
        (84.82, 9.96),
    ]
    table3 = []
    for (name, record), errors in zip(endpoints.items(), expected_errors):
        d = record["logits"]
        actual = (
            round(d["nonclass_relative_total"] * 100, 2),
            round(d["shared_relative_class"] * 100, 2),
        )
        assert actual == errors, (name, actual, errors)
        assert d["eval_correct"] / d["eval_count"] >= 0.95
        table3.append(
            {
                "row": name,
                "diagnostic_run": record["run"],
                "step": record["step"],
                "nonclass_percent": actual[0],
                "class_percent": actual[1],
            }
        )
    assert len(table3) == 11
    result["tables"]["3"] = {"matched_rows": table3, "numeric_match": True}

    # Table 4 uses signed train-RMS scores with cutoff .05, not absolute/relative scores.
    expected_support = [
        [f"k=±{k}" for k in [2, 3, 8, 12, 25, 40, 44]],
        [f"rho_{k}" for k in [4, 8, 10, 13, 14, 21, 26]],
        ["sign"] + [f"rho_{k}" for k in [2, 6, 9, 14, 17, 18, 22]],
        ["sign", "standard"],
        ["sign", "standard"],
        ["7"],
        ["6", "7"],
        ["7"],
        ["7"],
        ["6"],
        ["6"],
    ]
    for record, expected in zip(endpoints.values(), expected_support):
        actual = record["logits"]["support_at_cutoff"]["0.05"]
        assert set(actual) == set(expected), (record["run"], actual, expected)
    result["tables"]["4"] = {
        "matched_rows": 11,
        "signed_cutoff": 0.05,
        "numeric_match": True,
    }

    def feature_check(name, feature, expected):
        f = endpoints[name]["embeddings"][feature]
        actual = (
            f["rank_initial"],
            f["rank_corrected"],
            round(f["eta_initial"] * 100, 2),
            round(f["eta_corrected"] * 100, 2),
            round(f["signed_energy_change"] * 100, 2),
            round(f["projector_distance"], 3),
        )
        assert actual == expected, (name, feature, actual, expected)
        return {
            "run": name,
            "feature": feature,
            "rank_initial": actual[0],
            "rank_corrected": actual[1],
            "initial_energy_percent": actual[2],
            "corrected_energy_percent": actual[3],
            "loss_pp": actual[4],
            "distance": actual[5],
        }

    raw_rows = [
        ("C113 separate", "raw_left", (14, 14, 99.06, 98.45, 0.60, 0.107)),
        ("C113 separate", "raw_right", (13, 12, 99.12, 95.67, 3.45, 0.216)),
        ("D59 separate", "raw_left", (18, 14, 99.02, 98.45, 0.57, 0.357)),
        ("D59 separate", "raw_right", (18, 14, 99.01, 98.44, 0.57, 0.359)),
        ("D59 shared", "raw_shared", (22, 29, 99.04, 98.90, 0.14, 0.373)),
        ("S5 separate", "raw_left", (9, 9, 99.26, 99.26, 0.0, 0.0)),
        ("S5 separate", "raw_right", (9, 9, 99.26, 99.26, 0.0, 0.0)),
        ("S5 shared", "raw_shared", (31, 17, 99.01, 98.53, 0.48, 0.540)),
        ("PSL shared 0/17", "raw_shared", (26, 0, 99.04, 0.0, 99.04, 1.0)),
        ("PSL separate 0/17", "raw_left", (33, 20, 99.02, 92.30, 6.72, 0.655)),
        ("PSL separate 0/17", "raw_right", (32, 20, 99.05, 93.80, 5.25, 0.527)),
    ]
    result["tables"]["5"] = {
        "matched_rows": [feature_check(*r) for r in raw_rows],
        "numeric_match": True,
    }
    assert all(
        endpoints["S5 separate"]["embeddings"][f]["projector_distance"] < 2.3e-4
        for f in ["raw_left", "raw_right"]
    )
    table6 = [
        ("PSL shared 0/17", "raw_shared", (26, 0, 99.04, 0.0, 99.04, 1.0)),
        ("PSL shared 0/17", "raw_shared_left", (26, 7, 99.04, 54.17, 44.87, 0.759)),
        ("PSL shared 0/17", "raw_shared_right", (26, 7, 99.04, 54.30, 44.75, 0.759)),
        ("PSL shared 0/17", "effective_left", (12, 7, 99.35, 94.45, 4.90, 0.513)),
        ("PSL shared 0/17", "effective_right", (12, 7, 99.33, 94.45, 4.88, 0.513)),
        ("PSL shared 0/17", "output", (50, 49, 99.22, 97.86, 1.36, 0.128)),
        ("PSL separate 0/17", "effective_left", (14, 14, 99.37, 94.92, 4.45, 0.536)),
        ("PSL separate 0/17", "effective_right", (18, 14, 99.49, 94.86, 4.63, 0.354)),
    ]
    interventions = load("results/psl2_f7_shared/expanded/independent_evaluation.json")[
        "irrep_ablations"
    ]
    v7 = next(r for r in interventions["components"] if r["irrep"] == "7d")
    assert (v7["keep_only_correct"], v7["remove_correct"]) == (2822, 21)
    result["tables"]["6"] = {
        "matched_rows": [feature_check(*r) for r in table6],
        "numeric_match": True,
        "v7_keep_remove_correct": [2822, 21],
    }

    # Table 7 can lack a positive interval while its recovered representation is faithful.
    c113_all = expected_support[0]
    c113_right = [x for x in c113_all if x != "k=±8"]
    table7 = [
        ("C113 separate", ["raw_left"], c113_all, (0.03217, 0.05611)),
        ("C113 separate", ["raw_right"], c113_right, (0.05611, 0.28235)),
        (
            "D59 separate",
            ["raw_left", "raw_right"],
            expected_support[1],
            (0.01861, 0.18356),
        ),
        ("D59 shared", ["raw_shared"], expected_support[2], (0.01940, 0.17519)),
        (
            "S5 separate",
            ["raw_left", "raw_right"],
            ["sign", "standard"],
            (0.00215, 0.49323),
        ),
        ("S5 shared", ["raw_shared"], ["sign", "standard"], (0.00311, 0.49898)),
        (
            "PSL shared 0/17",
            ["effective_left", "effective_right"],
            ["7"],
            (0.00391, 0.61485),
        ),
        ("PSL shared 0/17", ["output"], ["7"], (0.00391, 0.61485)),
        (
            "PSL separate 0/17",
            ["raw_left", "raw_right"],
            ["6", "7"],
            (0.00430, 0.07304),
        ),
        (
            "PSL separate 0/17",
            ["effective_left", "effective_right"],
            ["7"],
            (0.07304, 0.52034),
        ),
        ("PSL separate 1/17", ["raw_left", "raw_right"], ["6", "7"], None),
        (
            "PSL separate 1/17",
            ["effective_left", "effective_right"],
            ["6"],
            (0.00129, 0.62337),
        ),
    ]
    for name, features, constituents, interval in table7:
        for feature in features:
            record = endpoints[name]
            c = record["cutoff_comparison"][feature]
            assert set(record["embeddings"][feature]["block_dimensions"]) == set(
                constituents
            )
            assert c["admissible_joint_kernel_size"] == 1
            assert c["positive_cutoff_exists_for_nonempty_support"] == (
                interval is not None
            )
            if interval is not None:
                actual = (
                    round(c["maximum_excluded_score"], 5),
                    round(c["minimum_included_score"], 5),
                )
                assert actual == interval, (name, feature, actual, interval)
    scores = endpoints["PSL separate 1/17"]["logits"]["scores"]
    assert scores["8"] > scores["7"]
    result["tables"]["7"] = {
        "matched_printed_rows": 12,
        "matched_feature_cases": sum(len(r[1]) for r in table7),
        "numeric_match": True,
        "no_cutoff_case_preserved": "PSL separate 1/17 raw L/R",
    }

    # Figures: preserve numeric inputs for every plotted trajectory, not pixel identity.
    result["figures"]["1"] = {
        "data_available": True,
        "trajectories": {
            name: len(curves[name])
            for name in ["D59 separate", "D59 shared", "S5 separate", "S5 shared"]
        },
    }
    result["figures"]["2"] = {
        "data_available": True,
        "shared_prediction_rows": len(shared_curve),
        "separate_prediction_rows": sum(
            len(psl_curves[n])
            for n in [
                "m64_d32_1m_seed0",
                "goal_expand_m128_d64_20k_seed17",
                "expanded_m128_d64_continue_100k_seed17",
            ]
        ),
    }
    expansion = load("reports/source_evidence/psl2-expansion-0-19.csv", True)
    assert [int(r["total_updates"]) for r in expansion] == list(
        range(1000000, 1120001, 1000)
    )
    assert round(float(expansion[0]["class_error"]) * 100, 2) == 27.79
    assert round(int(expansion[0]["validation_correct"]) / 2822 * 100, 2) == 70.06
    assert (
        int(expansion[-1]["validation_correct"]) == 2822
        and round(float(expansion[-1]["class_error"]) * 100, 2) == 4.56
    )
    first99 = (
        summaries["base0_exp19_expanded"]["first_recorded_validation_99"] - 1000000
    )
    assert first99 == 11500
    series = {
        name: [r for r in records if r["run"] == name]
        for name in ["D59 separate", "D59 shared", "S5 shared", "PSL base1_full"]
    }
    assert all(len(v) >= 50 for v in series.values())
    s5 = {r["step"]: r for r in series["S5 shared"]}
    assert [
        round(s5[s]["logits"]["shared_relative_class"] * 100, 2)
        for s in [100000, 150000]
    ] == [52.50, 2.96]
    result["figures"]["3"] = {
        "data_available": True,
        "saved_weight_series_rows": {k: len(v) for k, v in series.items()},
        "expansion_curve_rows": len(expansion),
        "expansion_first99_after_updates": 11500,
    }
    plateau = load("reports/source_evidence/d59-separate-heldout-accuracy.csv", True)
    assert [int(x["step"]) for x in plateau] == list(range(25000, 250001, 1000))
    assert all(float(x["heldout_accuracy"]) == 1 for x in plateau)
    d59 = {r["step"]: r for r in series["D59 separate"]}
    assert [
        round(d59[s]["logits"]["shared_relative_class"] * 100, 2)
        for s in [25000, 50000, 250000]
    ] == [21.43, 12.38, 12.42]
    result["figures"]["4"] = {
        "data_available": True,
        "perfect_accuracy_rows": len(plateau),
        "class_error_percent_at_25k_50k_250k": [21.43, 12.38, 12.42],
    }
    result["all_checked_numeric_values_match_printed_precision"] = True
    result["all_figure_numeric_sources_available"] = True
    result["report_matches_as_written"] = False
    result["input_sha256"] = fingerprints
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.repo)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Numeric checks passed for Tables 1–7 and Figure 1–4 data; Table 2 labels remain flagged."
    )


if __name__ == "__main__":
    main()
