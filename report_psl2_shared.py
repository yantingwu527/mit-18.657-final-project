"""Report a shared-embedding PSL2(F7) small-to-expanded training route."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from plot_results import label_steps, plt, style_axis


REFERENCE_ROOT = Path(__file__).resolve().parent / "runs/psl2_f7_reference/psl2_f7_reproducible"
REFERENCE_RUNS = {
    "small": ("m64_d32_1m_seed0",),
    "expanded": ("goal_expand_m128_d64_20k_seed17", "expanded_m128_d64_continue_100k_seed17"),
}
REFERENCE_DATASET_HASH = "cf29e6c4e897a4e78209e7014e69aa11b36d1f8d217f9b8770d3a98cd63fb5b2"
COLORS = {"shared": "#BC4D23", "separate": "#255D99"}
FEATURE_LABELS = {"embed_shared": "Raw shared E", "effective_left": "Effective left",
                  "effective_right": "Effective right", "unembed": "Output"}


def read_history(paths):
    by_step = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row["step"] = int(row["step"])
                for split in ("train", "validation"):
                    for name in ("loss", "accuracy"):
                        if not math.isfinite(float(row[split][name])):
                            raise ValueError(f"Non-finite {split} {name} in {path}.")
                by_step[row["step"]] = row
    return [by_step[step] for step in sorted(by_step)]


def first_99(rows, split):
    return next((row["step"] for row in rows if row[split]["accuracy"] >= 0.99), None)


def split_metrics(row, split, total):
    logged = row[split]
    correct = logged.get("correct", round(logged["accuracy"] * total))
    return {"correct": int(correct), "total": total, "accuracy": logged["accuracy"], "loss": logged["loss"]}


def portable_config(config, shared):
    config = dict(config)
    if config.get("source_checkpoint"):
        config["source_checkpoint"] = str(Path("small" if shared else "checkpoints") /
                                         Path(config["source_checkpoint"]).name)
    return config


def stage_summary(rows, config, split_sizes, *, shared, dataset_sha256):
    config = portable_config(config, shared)
    final = rows[-1]
    d, m = config["d"], config["m"]
    parameters = (168 if shared else 336) * d + 2 * d * m + 168 * m
    first_train, first_val = first_99(rows, "train"), first_99(rows, "validation")
    return {
        "config": config,
        "dataset_sha256": dataset_sha256,
        "matches_reference_dataset": dataset_sha256 == REFERENCE_DATASET_HASH,
        "parameter_count": parameters,
        "completed": final["step"] == config["updates"],
        "first_recorded_step": rows[0]["step"],
        "final_step": final["step"],
        "recorded_measurements": len(rows),
        "first_recorded_train_99_step": first_train,
        "first_recorded_validation_99_step": first_val,
        "train": split_metrics(final, "train", split_sizes["train"]),
        "validation": split_metrics(final, "validation", split_sizes["validation"]),
        "split_sizes": split_sizes,
    }


def dataset_info(path):
    with np.load(path, allow_pickle=False) as dataset:
        digest = hashlib.sha256()
        for key in sorted(dataset.files):
            digest.update(key.encode())
            digest.update(dataset[key].tobytes())
        split_sizes = {name: len(dataset[f"{name}_indices"]) for name in ("train", "validation", "test")}
        if len(dataset["table"]) != 168 or sum(split_sizes.values()) != 168**2:
            raise ValueError(f"Unexpected group or split dimensions in {path}.")
    return split_sizes, digest.hexdigest()


def add_analysis(summary, path):
    if not path.is_file():
        return
    analysis = json.loads(path.read_text())
    last_step = summary["final_step"]
    summary["analysis"] = {
        "steps_analyzed": analysis.get("steps_analyzed", []),
        "final_checkpoint_matches_training": bool(analysis.get("steps_analyzed"))
        and analysis["steps_analyzed"][-1] == last_step,
        "energy_target": analysis.get("energy_target"),
        "rank_cap": analysis.get("rank_cap"),
        "projector_eigenvalue_threshold": analysis.get("projector_eigenvalue_threshold"),
        "final_features": [row for row in analysis.get("final_features", []) if row["step"] == last_step],
        "final_irreps": [row for row in analysis.get("final_irreps", []) if row["step"] == last_step],
    }


def load_shared(root):
    histories, stages = {}, {}
    for stage in REFERENCE_RUNS:
        path = root / stage
        if not (path / "metrics.jsonl").is_file():
            continue
        rows = read_history([path / "metrics.jsonl"])
        if not rows:
            continue
        config = json.loads((path / "config.json").read_text())
        if config.get("shared_embedding") is not True:
            raise ValueError(f"{path} does not describe a shared-embedding run.")
        split_sizes, digest = dataset_info(path / "dataset.npz")
        summary = stage_summary(rows, config, split_sizes, shared=True, dataset_sha256=digest)
        status_path = path / "status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text())
            summary["state"] = status.get("state")
            summary["best_validation"] = status.get("best_validation")
        add_analysis(summary, path / "analysis_summary.json")
        histories[stage], stages[stage] = rows, summary
    if not stages:
        raise ValueError(f"No shared training measurements found under {root}.")
    hashes = {stage["dataset_sha256"] for stage in stages.values()}
    if len(hashes) != 1:
        raise ValueError("The shared stages use different datasets.")
    return histories, stages


def load_reference(root):
    histories, stages = {}, {}
    sizes = {"train": 11290, "validation": 2822, "test": 14112}
    for stage, names in REFERENCE_RUNS.items():
        rows = read_history([root / "logs/runs" / name / "metrics.jsonl" for name in names])
        source_configs = []
        for name in names:
            config_path = Path("configs") / f"{name}.json"
            source_configs.append({
                "run": name,
                "metrics_path": str(Path("logs/runs") / name / "metrics.jsonl"),
                "config_path": str(config_path),
                "config": portable_config(json.loads((root / config_path).read_text()), shared=False),
            })
        config = dict(source_configs[0]["config"])
        config["updates"] = source_configs[-1]["config"]["updates"]
        if stage == "expanded":
            config["source_step"] = source_configs[0]["config"]["source_step"]
            config["adaptation_updates"] = config["updates"] - config["source_step"]
        summary = stage_summary(rows, config, sizes, shared=False, dataset_sha256=REFERENCE_DATASET_HASH)
        summary["source_runs"] = list(names)
        summary["source_configs"] = source_configs
        histories[stage], stages[stage] = rows, summary
    return histories, stages


def route_summary(histories):
    rows = {row["step"]: row for stage in ("small", "expanded") for row in histories.get(stage, [])}
    rows = [rows[step] for step in sorted(rows)]
    train_step, validation_step = first_99(rows, "train"), first_99(rows, "validation")
    return {
        "final_step": rows[-1]["step"],
        "first_recorded_train_99_step": train_step,
        "first_recorded_validation_99_step": validation_step,
        "validation_minus_train_99_steps": (
            validation_step - train_step if train_step is not None and validation_step is not None else None
        ),
    }


def plot_route(output, histories, shared_stages, metric):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    metric_label = "accuracy" if metric == "accuracy" else "cross-entropy"
    expansion_step = shared_stages.get("expanded", {}).get("config", {}).get(
        "source_step", shared_stages.get("small", {}).get("config", {}).get("updates", 1_000_000)
    )
    full_steps = [row["step"] for model in histories.values() for stage in model.values() for row in stage]
    positive_losses = all(row[split]["loss"] > 0 for model in histories.values()
                          for stage in model.values() for row in stage for split in ("train", "validation"))
    expanded_steps = []
    for name, stages in histories.items():
        for split in ("train", "validation"):
            style = "--" if split == "train" else "-"
            merged = {row["step"]: row for stage in ("small", "expanded") for row in stages.get(stage, [])}
            rows = [merged[step] for step in sorted(merged)]
            axes[0].plot([row["step"] for row in rows], [row[split][metric] for row in rows],
                         color=COLORS[name], linestyle=style, linewidth=1.6)
            if "expanded" in stages:
                rows = stages["expanded"]
                relative_steps = [row["step"] - expansion_step for row in rows]
                expanded_steps.extend(relative_steps)
                axes[1].plot(relative_steps, [row[split][metric] for row in rows],
                             color=COLORS[name], linestyle=style, linewidth=1.6)
    style_axis(axes[0], full_steps, metric_label.capitalize(), fraction=metric == "accuracy")
    axes[0].axvline(expansion_step, color="#8592A1", linewidth=1, linestyle=":")
    axes[0].set_title("Complete small-to-expanded trajectory", loc="left", fontsize=11)
    label_steps(axes[0], full_steps)
    style_axis(axes[1], expanded_steps or [0], metric_label.capitalize(), fraction=metric == "accuracy")
    axes[1].set_xscale("linear")
    axes[1].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[1].set_xlabel("Updates after expansion")
    axes[1].set_title("Expanded model", loc="left", fontsize=11)
    if metric == "loss" and positive_losses:
        for ax in axes:
            ax.set_yscale("log")
    if metric == "accuracy":
        for ax in axes:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    keys = [Line2D([], [], color=color, label=name.capitalize(), linewidth=2) for name, color in COLORS.items()]
    keys += [Line2D([], [], color="#586579", label=split.capitalize(),
                    linestyle="--" if split == "train" else "-") for split in ("train", "validation")]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, frameon=False)
    scale = " (log loss axis)" if metric == "loss" and positive_losses else ""
    fig.suptitle(f"PSL2(F7) shared and separate embeddings\nTraining and validation {metric_label}{scale}", fontsize=13)
    path = output / ("learning_curves.png" if metric == "accuracy" else "loss_curves.png")
    fig.savefig(path, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(path)


def observed(value):
    return f"{value:,}" if value is not None else "Not recorded"


def percentage(value):
    return f"{100 * value:.4f}%"


def analysis_text(stage, summary):
    analysis = summary.get("analysis", {})
    rows = analysis.get("final_features", [])
    if not rows:
        return []
    text = [
        f"Final {stage} checkpoint features use an SVD energy target of "
        f"{analysis.get('energy_target')} and rank cap {analysis.get('rank_cap')}. "
        "The residuals below measure the feature space before projector correction.",
        "",
        "| Feature | SVD rank | Retained centered energy | Left residual | Right residual |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        text.append(f"| {FEATURE_LABELS.get(row['feature'], row['feature'])} | {row['rank']} | "
                    f"{percentage(row['retained_energy'])} | {row['left_residual']:.5g} | "
                    f"{row['right_residual']:.5g} |")
    text += ["", "The raw shared table is tested under both actions. Effective inputs are also "
             "reported separately because their learned linear maps can emphasize different directions.", ""]
    return text


def write_readme(path, summary):
    shared, reference = summary["shared"], summary["reference"]
    small = shared.get("small", next(iter(shared.values())))
    config = small["config"]
    sizes = small["split_sizes"]
    text = [
        "# Shared embeddings for PSL2(F7)",
        "",
        "A bias-free ReLU network learns multiplication from randomly labeled group elements. "
        "Both operands use the same learned table E, with independent maps A and B into the hidden layer. "
        "We train a small model and then enlarge its learned state.",
        "",
    ]
    if not summary["completed"]:
        text += ["The shared training route is in progress. Its measurements below are partial results.", ""]
    text += [
        "| Architecture and stage | Embedding d | Hidden m | Parameters | Last recorded total step | Train correct | Validation correct | Validation accuracy | Validation cross-entropy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage in ("small", "expanded"):
        for architecture, stages in (("Shared", shared), ("Separate reference", reference)):
            if stage not in stages:
                continue
            row = stages[stage]
            cfg, train, validation = row["config"], row["train"], row["validation"]
            text.append(f"| {architecture}, {stage} | {cfg['d']} | {cfg['m']} | {row['parameter_count']:,} | "
                        f"{row['final_step']:,} | {train['correct']:,}/{train['total']:,} | "
                        f"{validation['correct']:,}/{validation['total']:,} | {percentage(validation['accuracy'])} | "
                        f"{validation['loss']:.7g} |")
    text += [
        "",
        "| Complete trajectory | First recorded train ≥99% | First recorded validation ≥99% | Difference in steps |",
        "| --- | ---: | ---: | ---: |",
    ]
    for architecture, route in summary["routes"].items():
        text.append(f"| {architecture.capitalize()} | {observed(route['first_recorded_train_99_step'])} | "
                    f"{observed(route['first_recorded_validation_99_step'])} | "
                    f"{observed(route['validation_minus_train_99_steps'])} |")
    text += ["", "| Expanded model | Updates after expansion | Validation correct | Validation accuracy |",
             "| --- | ---: | ---: | ---: |"]
    for architecture, rows in summary["expanded_milestones"].items():
        for row in rows:
            score = row["validation"]
            text.append(f"| {architecture.capitalize()} | {row['adaptation_step']:,} | "
                        f"{score['correct']:,}/{score['total']:,} | {percentage(score['accuracy'])} |")
    text += [
        "",
        "Threshold steps are the first logged measurements at or above 99%. A missing crossing "
        "is recorded as null in the machine-readable summary. Correct counts in the training-history "
        "table are reconstructed by rounding logged accuracy times split size.",
        "",
        f"The data comprise 168 group elements and 28,224 ordered pairs, split into "
        f"{sizes['train']:,} training, {sizes['validation']:,} validation, and "
        f"{sizes['test']:,} reserved test examples. Label seed is {config['label_seed']} "
        f"and split seed is {config['split_seed']}. "
        f"The shared dataset SHA-256 is `{small['dataset_sha256']}`.",
        "",
        f"Training uses full-batch AdamW with learning rate {config['learning_rate']:g}, "
        f"betas {tuple(config['betas'])}, epsilon {config.get('eps', 1e-8):g}, "
        f"and weight decay {config['weight_decay']:g}. "
        f"The initial shared run uses seed {config['initialization_seed']}, "
        f"device {config['device']}, and dtype {config.get('dtype', 'float32')}.",
        "",
        "Initialization uses Gaussian E, W, and U entries with standard deviations "
        "1/√d, 1/√(2d), and 1/√m. W contains the independent operand maps. "
        "For a matching seed and size, shared E equals the reference left table initially, "
        "and W and U use the same random draws as the separate model. "
        "The shared table replaces the two separate lookup tables.",
        "",
    ]
    if "expanded" in shared:
        cfg = shared["expanded"]["config"]
        text += [
            f"Expansion starts at total step {cfg.get('source_step', 1_000_000):,} and uses "
            f"expansion seed {cfg.get('expansion_seed', 17)}. Old parameter blocks and Adam "
            "moments are copied, including their step counters. Added embedding coordinates and "
            "incoming hidden weights are random. Connections from new coordinates into old "
            "hidden units and outgoing weights of new hidden units start at zero. "
            "The expanded network initially preserves the smaller model's predictions. "
            "Added coordinates have zero Adam moments and inherit their enlarged tensors' counters.",
            "",
        ]
    same_data = all(stage["matches_reference_dataset"] for stage in shared.values())
    text += [
        "The mathematical dataset matches the archived reference byte for byte."
        if same_data else "The shared dataset differs from the archived reference; the comparison uses different examples.",
        "",
        "This is one initialization and one data split for each architecture. Sharing changes "
        "parameter count and the factorization affected by weight decay. Expansion changes "
        "capacity while retaining training and optimizer history. The observations do not isolate "
        "a causal effect of embedding dimension or establish a seed-averaged architecture advantage.",
        "",
        "The shared runner uses functional embedding gathers; the archived separate runner uses "
        "advanced indexing. Their mathematical forward and gradient calculations are equivalent, "
        "but float32 GPU reduction order can differ. These are independently trained trajectories, "
        "and the comparison does not establish a bitwise-controlled numerical ablation.",
        "",
    ]
    for stage, row in shared.items():
        if not row["completed"]:
            text += [f"The shared {stage} run has reached {row['final_step']:,} of its "
                     f"{row['config']['updates']:,} planned total steps.", ""]
        text += analysis_text(stage, row)
    test = summary.get("test_evaluation")
    if test is None:
        text += ["A reserved-test evaluation has not been included in this report.", ""]
    else:
        row = test["test"]
        total = row.get("total", row.get("count", row.get("n")))
        selection = test.get("selection_rule", "Selection details are stored in summary.json.")
        text += [
            f"The selected shared checkpoint at total step {test['checkpoint']['step']:,} scored "
            f"{row['correct']:,}/{total:,} on the reserved test set "
            f"({percentage(row['accuracy'])}), with cross-entropy {row['loss']:.7g}. "
            f"Selection rule: {selection}.",
            "",
        ]
    text += [
        "The archived separate model's validation-selected checkpoint at 1,020,000 steps "
        "was reported to achieve 14,105/14,112 reserved-test correct (99.9504%). "
        "Its 1,120,000-step checkpoint was evaluated on validation only.",
        "",
        "[Accuracy curves](learning_curves.png) · [Loss curves](loss_curves.png) · "
        "[Machine-readable summary](summary.json)",
        "",
        "The separate reference histories come from the "
        "[original reproducibility archive](../psl2_f7/README.md). "
        "The report stores aggregate measurements and figures. "
        "Full training histories and checkpoints remain in the local run directories.",
        "",
    ]
    path.write_text("\n".join(text))


def report(root, output, reference_root):
    shared_history, shared = load_shared(root)
    reference_history, reference = load_reference(reference_root)
    summary = {
        "group": "PSL2(F7)",
        "order": 168,
        "completed": "expanded" in shared and all(stage["completed"] for stage in shared.values()),
        "architecture": "ReLU(E[g] @ W_left + E[h] @ W_right) @ U",
        "count_rule": "Correct counts rounded from logged accuracy times split size unless logged explicitly.",
        "threshold_rule": "First recorded step with top-1 accuracy >= 0.99; null if not recorded.",
        "reference_dataset_sha256": REFERENCE_DATASET_HASH,
        "shared": shared,
        "reference": reference,
        "routes": {"shared": route_summary(shared_history), "separate": route_summary(reference_history)},
        "expanded_milestones": {},
    }
    for name, histories, stages in (("shared", shared_history, shared),
                                   ("separate", reference_history, reference)):
        stage = stages.get("expanded")
        if stage is None:
            continue
        source_step = stage["config"]["source_step"]
        summary["expanded_milestones"][name] = [
            {"step": row["step"], "adaptation_step": row["step"] - source_step,
             "validation": split_metrics(row, "validation", stage["split_sizes"]["validation"])}
            for row in histories["expanded"] if row["step"] - source_step in (20_000, 120_000)
        ]
    test_path = root / "test_evaluation.json"
    if test_path.is_file():
        summary["test_evaluation"] = json.loads(test_path.read_text())
        test_hash = summary["test_evaluation"].get("dataset_sha256")
        if test_hash is not None and test_hash != next(iter(shared.values()))["dataset_sha256"]:
            raise ValueError("The reserved-test evaluation refers to a different dataset.")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path)
    histories = {"shared": shared_history, "separate": reference_history}
    plot_route(output, histories, shared, "accuracy")
    plot_route(output, histories, shared, "loss")
    write_readme(output / "README.md", summary)
    print(output / "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    args = parser.parse_args()
    report(args.run_root, args.output, args.reference_root)


if __name__ == "__main__":
    main()
