"""Build compact tables and figures for shared/separate Borel PSL3(F3) runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from plot_results import plt


COLORS = {"shared": "#BC4D23", "separate": "#255D99"}
RUN_NAMES = [f"{mode}_seed{seed}" for seed in (0, 1) for mode in COLORS]
FEATURE_NAMES = {"embed_shared": "Raw E", "embed_left": "Raw E_L", "embed_right": "Raw E_R",
                 "effective_left": "Effective left", "effective_right": "Effective right", "unembed": "Output"}


def portable(value):
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return Path(value).name
    return value


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def read_rows(path):
    rows = {}
    if path.is_file():
        text = path.read_text()
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines) - 1 and not text.endswith("\n"):
                        break
                    raise
                rows[int(row["step"])] = row
    return [rows[step] for step in sorted(rows)]


def dataset_info(path):
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(data.files):
            digest.update(name.encode())
            digest.update(data[name].tobytes())
        counts = {split: len(data[f"{split}_indices"]) for split in ("train", "validation", "test")}
    return counts, digest.hexdigest()


def first_crossing(rows, split, threshold=0.99):
    return next((int(row["step"]) for row in rows if row[split]["accuracy"] >= threshold), None)


def stable_ceiling(rows):
    """Start of the last suffix whose recorded validation accuracies are all 100%."""
    if rows[-1]["validation"]["accuracy"] < 1.0:
        return None
    imperfect = [index for index, row in enumerate(rows) if row["validation"]["accuracy"] < 1.0]
    return int(rows[imperfect[-1] + 1 if imperfect else 0]["step"])


def load_run(path):
    config = read_json(path / "config.json")
    metrics = read_rows(path / "metrics.jsonl")
    if config is None or not metrics:
        return None
    if config["group"] != "B_PSL3_F3" or config["embedding"] not in COLORS:
        raise ValueError(f"Unexpected group or embedding architecture in {path}.")
    counts, digest = dataset_info(path / "dataset.npz")
    final = metrics[-1]
    n, d, m = config["n"], config["d"], config["m"]
    parameters = n * d * (1 if config["embedding"] == "shared" else 2) + 2 * d * m + n * m
    first_train = first_crossing(metrics, "train")
    first_validation = first_crossing(metrics, "validation")
    training_metrics = {}
    for split in ("train", "validation"):
        measurement = final[split]
        training_metrics[split] = {
            "correct": int(measurement.get("correct", round(measurement["accuracy"] * counts[split]))),
            "count": counts[split], "accuracy": measurement["accuracy"], "loss": measurement["loss"],
        }
    analysis = read_json(path / "final_report.json")
    test = read_json(path / "test_evaluation.json")
    for report in (analysis, test):
        if report and report.get("dataset_sha256", digest) != digest:
            raise ValueError(f"A report in {path} refers to a different dataset.")
    summary = {
        "run_name": path.name, "config": portable(config), "dataset_sha256": digest, "split_sizes": counts,
        "parameter_count": parameters, "final_step": int(final["step"]), "planned_steps": config["updates"],
        "completed": int(final["step"]) == config["updates"], "final_metrics": training_metrics,
        "analysis_matches_last_training_step": bool(analysis) and int(analysis["step"]) == int(final["step"]),
        "first_recorded_train_99_step": first_train, "first_recorded_validation_99_step": first_validation,
        "validation_minus_train_99_steps": (
            first_validation - first_train if first_train is not None and first_validation is not None else None
        ),
        "recorded_perfect_validation_suffix_start": stable_ceiling(metrics),
        "final_report": portable(analysis), "test_evaluation": portable(test),
        "independent_evaluation": portable(
            read_json(path / "independent_evaluation.json") or read_json(path / "independent_final_evaluation.json")
        ),
    }
    return {"summary": summary, "metrics": metrics, "curve": read_rows(path / "report_curve.jsonl")}


def role_rows(features):
    selected = {("embed_shared", "both"), ("embed_left", "left"), ("embed_right", "right"),
                ("effective_left", "left"), ("effective_right", "right"), ("unembed", "both")}
    return [row for row in features if (row["feature"], row["mode"]) in selected]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def exports(output, runs):
    baselines, coefficients, features, interventions, checkpoints = [], [], [], [], []
    for run in runs:
        summary = run["summary"]
        name = summary["run_name"]
        row = {key: summary[key] for key in (
            "run_name", "parameter_count", "final_step", "planned_steps", "completed",
            "first_recorded_train_99_step", "first_recorded_validation_99_step", "validation_minus_train_99_steps"
        )}
        row.update(embedding=summary["config"]["embedding"],
                   initialization_seed=summary["config"]["initialization_seed"],
                   embedding_dim=summary["config"]["d"], hidden_dim=summary["config"]["m"])
        for split, values in summary["final_metrics"].items():
            row.update({f"{split}_{key}": value for key, value in values.items()})
        test = summary["test_evaluation"]
        if test:
            row["selected_test_step"] = test.get("checkpoint", {}).get("step", test.get("step"))
            row.update({f"test_{key}": value for key, value in test.get("test", {}).items()})
        analysis = summary["final_report"]
        if analysis:
            diag = analysis["logits"]
            row.update(analysis_step=analysis["step"], nonclass_error=diag["nonclass_error"],
                       class_error=diag["class_error"])
            for index, irrep in enumerate(diag["irrep_names"]):
                coefficients.append({
                    "run_name": name, "step": analysis["step"], "irrep": irrep,
                    "dimension": diag["dimensions"][index], "mean_train": diag["mean_coefficients_train"][index],
                    "mean_evaluation": diag["mean_coefficients_eval"][index],
                    "std_evaluation": diag["coefficient_std_eval"][index], "signed_score": diag["signed_scores"][index],
                    "selected": irrep in diag["key_irreps"], "cutoff": diag["cutoff"],
                })
            features.extend({"run_name": name, "step": analysis["step"], **feature} for feature in analysis["features"])
            for irrep, modes in analysis.get("interventions", {}).items():
                if not isinstance(modes, dict):
                    continue
                for mode, scores in modes.items():
                    if isinstance(scores, dict) and "accuracy" in scores:
                        interventions.append({"run_name": name, "step": analysis["step"], "component": irrep,
                                              "intervention": mode, **scores})
        baselines.append(row)
        for checkpoint in run["curve"]:
            checkpoints.append({"run_name": name, **{key: checkpoint[key] for key in (
                "step", "train_accuracy", "train_loss", "eval_accuracy", "eval_loss",
                "nonclass_error", "class_error", "train_rms", "eval_rms", "eval_class_rms"
            ) if key in checkpoint}})
    for filename, rows in (
        ("final_run_metrics.csv", baselines), ("final_logit_coefficients.csv", coefficients),
        ("final_features.csv", features), ("final_interventions.csv", interventions),
        ("checkpoint_measurements.csv", checkpoints),
    ):
        write_csv(output / filename, rows)


def axis_style(ax, end, *, fraction=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DFE5EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(1, end) * 1.01)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    if fraction:
        ax.set_ylim(-0.015, 1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def plot_trace(ax, rows, column, run, *, linestyle="-"):
    points = [(row["step"], row.get(column)) for row in rows if row.get(column) is not None]
    if points:
        ax.plot(*zip(*points), color=COLORS[run["summary"]["config"]["embedding"]],
                linestyle=linestyle, linewidth=1.6, marker="o" if len(points) == 1 else None)


def save_figure(fig, output, name, title, *, metric_label):
    fig.suptitle(title, fontsize=13)
    handles = [Line2D([], [], color=color, linewidth=2, label=mode.capitalize()) for mode, color in COLORS.items()]
    handles += [Line2D([], [], color="#586579", linestyle="-", label=metric_label),
                Line2D([], [], color="#586579", linestyle="--", label="Training" if metric_label == "Validation" else "Validation accuracy")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output / name, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def learning_figures(output, runs):
    end = max(run["summary"]["planned_steps"] for run in runs)
    for metric, filename, label in (("accuracy", "learning_curves.png", "Accuracy"),
                                     ("loss", "loss_curves.png", "Cross-entropy")):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True, layout="constrained")
        for seed, ax in enumerate(axes):
            present = False
            for run in runs:
                if run["summary"]["config"]["initialization_seed"] != seed:
                    continue
                present = True
                for split, style in (("train", "--"), ("validation", "-")):
                    rows = [{"step": row["step"], "value": row[split][metric]} for row in run["metrics"]]
                    plot_trace(ax, rows, "value", run, linestyle=style)
            axis_style(ax, end, fraction=metric == "accuracy")
            ax.set_title(f"Initialization seed {seed}", loc="left")
            ax.set_xlabel("Optimizer updates")
            ax.set_ylabel(label)
            if not present:
                ax.text(0.5, 0.5, "No recorded run yet", transform=ax.transAxes, ha="center", color="#586579")
        positive_losses = all(row[split]["loss"] > 0 for run in runs for row in run["metrics"]
                              for split in ("train", "validation"))
        if metric == "loss" and positive_losses:
            axes[0].set_yscale("log")
        title = f"Borel subgroup of PSL3(F3) · {label.lower()}"
        if metric == "loss" and positive_losses:
            title += " (log scale)"
        save_figure(fig, output, filename, title, metric_label="Validation")


def coefficient_figure(output, runs):
    if not any(run["curve"] for run in runs):
        return
    end = max(run["summary"]["planned_steps"] for run in runs)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True, layout="constrained")
    for seed in (0, 1):
        for row, (metric, label) in enumerate((("class_error", "Class error"), ("nonclass_error", "Nonclass error"))):
            ax = axes[row, seed]
            for run in runs:
                if run["summary"]["config"]["initialization_seed"] == seed:
                    plot_trace(ax, run["curve"], metric, run)
                    plot_trace(ax, run["curve"], "eval_accuracy", run, linestyle="--")
            axis_style(ax, end)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylabel(label)
            ax.set_title(f"Initialization seed {seed}", loc="left")
            ax.set_xlabel("Optimizer updates")
    save_figure(fig, output, "coefficient_curves.png", "Borel subgroup of PSL3(F3) · Coefficient diagnostics",
                metric_label="Diagnostic error")


def ceiling_figure(output, runs):
    available = []
    for run in runs:
        start = run["summary"]["recorded_perfect_validation_suffix_start"]
        rows = [row for row in run["curve"] if start is not None and row["step"] >= start]
        if len(rows) >= 2:
            available.append((run, start, rows))
    if not available:
        return
    fig, axes = plt.subplots(2, len(available), figsize=(max(5.2, 4 * len(available)), 4.7),
                             squeeze=False, sharex="col", gridspec_kw={"height_ratios": [1, 3]}, layout="constrained")
    for column, (run, start, rows) in enumerate(available):
        summary = run["summary"]
        final_step = summary["final_step"]
        measurements = [row for row in run["metrics"] if row["step"] >= start]
        top, bottom = axes[:, column]
        color = COLORS[summary["config"]["embedding"]]
        top.plot([row["step"] for row in measurements], [row["validation"]["accuracy"] for row in measurements], color=color)
        for metric, style in (("class_error", "-"), ("nonclass_error", "--")):
            plot_trace(bottom, rows, metric, run, linestyle=style)
        for ax in (top, bottom):
            axis_style(ax, final_step)
            padding = max(1, (final_step - start) * 0.02)
            ax.set_xlim(start - padding, final_step + padding)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.set_ylim(0.985, 1.015)
        top.set_yticks([1])
        top.set_title(summary["run_name"].replace("_", " "), loc="left", fontsize=10)
        bottom.set_ylim(bottom=0)
        bottom.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        bottom.set_xlabel("Optimizer updates")
        if column == 0:
            top.set_ylabel("Validation")
            bottom.set_ylabel("Relative error")
    fig.suptitle("Coefficient errors at the validation accuracy ceiling", fontsize=12)
    fig.legend(handles=[Line2D([], [], color="#586579", label="Class error"),
                        Line2D([], [], color="#586579", linestyle="--", label="Nonclass error")],
               loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "after_accuracy_ceiling.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fmt(value, kind="number"):
    if value is None:
        return "—"
    if kind == "percent":
        return f"{100 * value:.2f}%"
    if kind == "step":
        return f"{value:,}"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def count(scores):
    if not scores:
        return "—"
    total = scores.get("count", scores.get("total"))
    return f"{scores['correct']:,}/{total:,}" if scores.get("correct") is not None and total else fmt(scores.get("accuracy"), "percent")


def add_table(lines, headings, rows):
    lines += ["| " + " | ".join(headings) + " |", "| " + " | ".join("---" for _ in headings) + " |"]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    lines.append("")


def readme(output, runs, missing):
    lines = [
        "# Group laws in the Borel subgroup of PSL3(F3)", "",
        "A bias-free ReLU MLP predicts products of randomly labeled group elements. "
        "Shared models use one lookup table for both operands, while separate models learn two tables. "
        "Both architectures retain independent operand maps into the hidden layer.", "",
    ]
    complete = not missing and all(
        run["summary"]["completed"] and run["summary"]["analysis_matches_last_training_step"] for run in runs
    )
    if not complete:
        lines += ["This report contains partial results. Missing runs or unfinished stages are listed below.", ""]
    lines += [
        "The group has 108 elements and 11,664 ordered pairs. The common split uses 4,666 training, "
        "1,166 validation and 5,832 reserved-test pairs, with label seed 2 and split seed 1. "
        "Each baseline has embedding dimension 256 and hidden width 128, and trains for 250,000 full-batch "
        "AdamW updates. Learning rate is 0.001, betas are (0.9, 0.98), epsilon is 1e-8, and weight decay is 1. "
        "The shared and separate parameter counts are 107,008 and 134,656. "
        "Within a seed, both architectures use matching initial left embeddings and operand/output weight draws.", "",
        "## Table 1 · Prediction results", "",
    ]
    rows = []
    for run in runs:
        s = run["summary"]
        test = s["test_evaluation"]
        rows.append([s["run_name"],fmt(s["parameter_count"],"step"),fmt(s["final_step"],"step"),
                     count(s["final_metrics"]["train"]),count(s["final_metrics"]["validation"]),
                     fmt(s["first_recorded_train_99_step"],"step"),fmt(s["first_recorded_validation_99_step"],"step"),
                     fmt(s["validation_minus_train_99_steps"],"step"),
                     fmt((test or {}).get("checkpoint",{}).get("step",(test or {}).get("step")),"step"),
                     count(test.get("test")) if test else "Not evaluated"])
    add_table(lines,["Run","Parameters","Last step","Train","Validation","Train ≥99%","Validation ≥99%","Delay","Selected test step","Reserved test"],rows)
    losses = []
    for run in runs:
        summary = run["summary"]
        test = summary["test_evaluation"] or {}
        losses.append([summary["run_name"], fmt(summary["final_metrics"]["train"]["loss"]),
                       fmt(summary["final_metrics"]["validation"]["loss"]), fmt(test.get("test", {}).get("loss"))])
    add_table(lines, ["Run", "Final training CE", "Final validation CE", "Selected-test CE"], losses)
    lines += ["Thresholds are first recorded crossings. Final prediction columns use the last logged optimizer "
              "step, and correct counts are reconstructed from logged accuracy if integer counts are absent. "
              "The test column is populated only from a supplied reserved-test evaluation. "
              "Validation-based checkpoint selection can choose a step different from the fixed final model.", ""]
    for name in missing:
        lines += [f"Run `{name}` has no usable training measurements yet.", ""]
    for run in runs:
        s=run["summary"]
        if not s["completed"]:
            lines += [f"Run `{s['run_name']}` has reached {s['final_step']:,} of {s['planned_steps']:,} planned updates.", ""]
        if not s["final_report"]:
            lines += [f"Frozen-weight diagnostics for `{s['run_name']}` are pending.", ""]
        elif not s["analysis_matches_last_training_step"]:
            lines += [f"Diagnostics for `{s['run_name']}` currently refer to step "
                      f"{s['final_report']['step']:,}. The latest training measurement is at "
                      f"{s['final_step']:,}.", ""]
    analyzed = [run["summary"] for run in runs if run["summary"]["final_report"]]
    lines += ["## Table 3 · Class-function diagnostics", "",
              "Tables 3–7 and the interventions refer to the checkpoint shown here. During a partial run, "
              "analysis can trail the latest training measurement in Table 1.", ""]
    add_table(lines,["Run","Checkpoint step","Validation","Nonclass error","Class error"],
              [[s["run_name"],fmt(s["final_report"]["step"],"step"),count({
                  "correct":s["final_report"]["logits"]["eval_correct"],"count":s["final_report"]["logits"]["eval_count"]}),
                fmt(s["final_report"]["logits"]["nonclass_error"],"percent"),
                fmt(s["final_report"]["logits"]["class_error"],"percent")] for s in analyzed])
    lines += ["Candidate logits are aligned by z=ghx⁻¹ and centered over candidate outputs. Nonclass error is "
              "the norm outside the class-function subspace divided by the centered-logit norm. Class error "
              "compares the evaluation character projection with the shared coefficient mean fitted on training "
              "pairs, divided by the evaluation class-projection norm. These errors can exceed 100% and measure "
              "score reconstruction separately from prediction accuracy.", "", "## Table 4 · Key logit representations", ""]
    add_table(lines,["Run","Signed cutoff","Selected irreducible types"],
              [[s["run_name"],fmt(s["final_report"]["logits"]["cutoff"]),
                ", ".join(s["final_report"]["logits"]["key_irreps"]) or "Empty"] for s in analyzed])
    lines += ["Signed scores are training coefficient means divided by the training centered-logit RMS. "
              "A type is selected when its score is at least 0.05. Characters enter the analysis after training.", ""]
    feature_rows=[]
    for s in analyzed:
        feature_rows += [(s["run_name"],row) for row in s["final_report"]["features"]]
    raw = [(name,row) for name,row in feature_rows if row["feature"].startswith("embed_") and (
        (row["feature"]=="embed_shared" and row["mode"]=="both") or
        (row["feature"]=="embed_left" and row["mode"]=="left") or
        (row["feature"]=="embed_right" and row["mode"]=="right"))]
    headings=["Run","Feature","Action","Rank","Initial energy","Corrected energy","Loss (pp)","Distance"]
    def feature_table(rows):
        return [[name,FEATURE_NAMES.get(r["feature"],r["feature"]),r["mode"],
                 f"{r['rank_before']} → {r['rank_after']}",fmt(r["initial_energy"],"percent"),
                 fmt(r["corrected_energy"],"percent"),fmt(r["energy_loss_pp"]),fmt(r["projector_distance"])]
                for name,r in rows]
    lines += ["## Table 5 · Raw embedding corrections", ""]
    add_table(lines,headings,feature_table(raw))
    lines += ["Separate raw tables use their corresponding one-sided action. The shared raw table uses both "
              "commuting actions. Centered SVD directions retain 99% energy subject to rank cap 54. "
              "Averaged projectors are thresholded at 1/2. Energy loss is signed, in percentage points, "
              "and can be negative if the corrected space adds directions.", "", "## Table 6 · All feature corrections", ""]
    add_table(lines,headings,feature_table(feature_rows))
    feature_file = ("[final feature CSV](final_features.csv)" if feature_rows
                    else "final feature CSV once frozen-weight diagnostics are available")
    lines += ["The left, right and joint corrections are reported for every raw, effective-input and output "
              "feature. A zero-rank result is empty. Its exact invariance follows from the correction procedure "
              "and should be read together with retained energy, projector distance and the original residuals "
              f"stored in the {feature_file}.", "",
              "## Table 7 · Constituents, cutoff agreement and faithfulness", ""]
    agreement=[]
    for s in analyzed:
        for row in role_rows(s["final_report"]["features"]):
            bounds=(f"({fmt(row['cutoff_lower'])}, {fmt(row['cutoff_upper'])}]" if row["cutoff_exists"] else "None")
            agreement.append([s["run_name"],FEATURE_NAMES.get(row["feature"],row["feature"]),row["mode"],
                              ", ".join(row["constituents"]) or "Empty",bounds,"Yes" if row["faithful"] else "No",row["kernel_size"]])
    add_table(lines,["Run","Feature","Action","Constituents","Positive cutoff interval","Faithful","Kernel size"],agreement)
    lines += ["Multiplicities are discarded when comparing the constituent set with logit scores. The lower "
              "cutoff bound is open and the upper bound is closed. An empty or incompatible set has no positive "
              "interval. Faithfulness means the direct sum's kernel contains only the identity.", ""]
    intervention_rows=[]
    for s in analyzed:
        for component, result in s["final_report"].get("interventions",{}).items():
            if all(key in result for key in ("original","keep_only","remove")):
                intervention_rows.append([s["run_name"],component,count(result["original"]),
                                          count(result["keep_only"]),count(result["remove"])])
    if intervention_rows:
        lines += ["## Projection interventions", ""]
        add_table(lines,["Run","Component","Original validation","Keep only","Remove"],intervention_rows)
        lines += ["The same known coefficient-space projector is applied to both effective inputs and output "
                  "without retraining. These interventions concern the frozen final model.", ""]
    lines += ["## Figures and scope", "",
              "[Prediction curves](learning_curves.png) · [Loss curves](loss_curves.png) · [Summary](summary.json)", ""]
    if (output/"coefficient_curves.png").is_file():
        lines += ["[Coefficient curves](coefficient_curves.png) overlay validation accuracy with the two errors.", ""]
    if (output/"after_accuracy_ceiling.png").is_file():
        lines += ["[Post-ceiling curves](after_accuracy_ceiling.png) begin at the start of the last recorded suffix "
                  "with 100% validation accuracy. This definition concerns the observed log interval.", ""]
    lines += ["Two initialization seeds and one fixed split limit architecture-level conclusions. Sharing changes "
              "parameter count and how weight decay acts on the factorization. Post-training character projection "
              "and prediction evaluation answer different questions. A faithful corrected representation alone "
              "does not establish that the original feature space already obeyed those transformations.", "",
              "Only final tables, checkpoint-level figure measurements and figures are exported here. "
              "Full training histories and optimizer checkpoints remain in the ignored local run directories.", ""]
    (output/"README.md").write_text("\n".join(lines))


def report(root, output):
    runs = [run for name in RUN_NAMES if (run := load_run(root / name)) is not None]
    if not runs:
        raise ValueError(f"No usable runs under {root}.")
    missing = [name for name in RUN_NAMES if name not in {run["summary"]["run_name"] for run in runs}]
    hashes = {run["summary"]["dataset_sha256"] for run in runs}
    if len(hashes) != 1:
        raise ValueError("Baseline runs use different mathematical datasets.")
    output.mkdir(parents=True, exist_ok=True)
    training_complete = not missing and all(run["summary"]["completed"] for run in runs)
    analysis_complete = not missing and all(run["summary"]["analysis_matches_last_training_step"] for run in runs)
    summary = {
        "group": "Borel subgroup of PSL3(F3)", "order": 108,
        "completed": training_complete and analysis_complete,
        "training_completed": training_complete, "analysis_completed": analysis_complete,
        "expected_runs": RUN_NAMES, "missing_runs": missing, "runs": [run["summary"] for run in runs],
        "threshold_rule": "First logged top-1 accuracy >=0.99; null if unobserved.",
        "ceiling_rule": "First step in the final logged suffix whose validation accuracies all equal 100%.",
        "figure_measurements": "Checkpoint-level diagnostic measurements; complete optimizer logs stay local.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    exports(output, runs)
    learning_figures(output, runs)
    coefficient_figure(output, runs)
    ceiling_figure(output, runs)
    readme(output, runs, missing)
    print(f"Reported {len(runs)} runs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.run_root, args.output)


if __name__ == "__main__":
    main()
