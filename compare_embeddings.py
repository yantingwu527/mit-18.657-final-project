"""Compare separate and shared embeddings from paired S5 training runs."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from plot_results import label_steps, plt, read_rows, style_axis


COLORS = {"separate": "#255D99", "shared": "#BC4D23"}
MARKERS = ("o", "D", "^", "s", "P", "v", "X")
LINE_STYLES = ("-", "--", "-.", ":")
MATCHED_SETTINGS = ("order", "seed", "label_seed", "split_seed", "train_fraction",
                    "train_count", "heldout_count", "label_to_canonical", "table",
                    "train_pair_indices", "weight_decay", "learning_rate", "betas",
                    "steps", "device", "torch_version")
OUTCOMES = ("parameter_count", "train_accuracy", "heldout_accuracy", "train_loss", "heldout_loss",
            "final_accuracy_gap", "final_loss_gap", "first_observed_train_99_step",
            "first_observed_heldout_99_step", "generalization_delay_99_steps")
FEATURE_VIEWS = (("Raw left", "embed_left", "left"), ("Raw right", "embed_right", "right"),
                 ("Effective left", "effective_left", "left"),
                 ("Effective right", "effective_right", "right"))
PLOT_FEATURE_VIEWS = (("Raw left\nleft action", "embed_left", "left"),
                      ("Raw left\nright action", "embed_left", "right"),
                      ("Raw right\nleft action", "embed_right", "left"),
                      ("Raw right\nright action", "embed_right", "right"),
                      ("Effective left\nleft action", "effective_left", "left"),
                      ("Effective right\nright action", "effective_right", "right"))
ORIGINAL_SCALE_ERROR = "heldout_original_scale_relative_rmse"
WHITENED_ERROR = "heldout_relative_rmse"
DIAGNOSTIC_LABELS = {"invariance_residual": "Full-table translation residual",
                     WHITENED_ERROR: "Held-out error (whitened PCs)",
                     ORIGINAL_SCALE_ERROR: "Held-out error (original PC scale)",
                     "composition_error": "Translation composition error"}


@dataclass
class Run:
    path: Path
    metadata: dict
    embedding: str
    width: tuple[int, int]
    seed: int
    metrics: list[dict]
    summary: dict


def final_rows(path, step):
    return [row for row in read_rows(path) if int(row["step"]) == step] if path.is_file() else []


def number(value):
    """Decode the optional numeric and Boolean fields emitted by analyze.py."""
    if not value:
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def load_run(path):
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["group"] != "S5":
        raise ValueError(f"{path} is not an S5 run.")
    embedding = metadata.get("embedding", "separate")
    if embedding not in COLORS:
        raise ValueError(f"Unrecognized embedding architecture in {path}: {embedding!r}")
    metrics = read_rows(path / "metrics.csv")
    if not metrics:
        raise ValueError(f"{path / 'metrics.csv'} contains no measurements.")
    for row in metrics:
        for key in ("step", "train_accuracy", "heldout_accuracy", "train_loss", "heldout_loss"):
            row[key] = int(row[key]) if key == "step" else float(row[key])

    embedding_dim, hidden_dim = metadata["embedding_dim"], metadata["hidden_dim"]
    order = metadata["order"]
    embeddings = order * embedding_dim * (2 if embedding == "separate" else 1)
    total = embeddings + 2 * embedding_dim * hidden_dim + order * hidden_dim
    final = metrics[-1]
    final_step = final["step"]
    first_train = next((row["step"] for row in metrics if row["train_accuracy"] >= 0.99), None)
    first_heldout = next((row["step"] for row in metrics if row["heldout_accuracy"] >= 0.99), None)
    translations = {}
    for row in final_rows(path / "translation_probe.csv", final_step):
        translations.setdefault(row["feature"], {})[row["side"]] = {
            key: number(value) for key, value in row.items() if key not in ("step", "feature", "side")
        }
    analysis = {
        row["feature"]: {key: number(value) for key, value in row.items() if key not in ("step", "feature")}
        for row in final_rows(path / "analysis.csv", final_step)
    }
    settings_path = path / "analysis_summary.json"
    analysis_settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
    final_irreps = [row for row in analysis_settings.pop("final_irreps", []) if row["step"] == final_step]
    analysis_settings.pop("steps_analyzed", None)
    analysis_settings.pop("final_features", None)
    logits = final_rows(path / "logits_characters.csv", final_step)
    summary = {
        "run": path.name, "embedding": embedding, "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim, "parameter_count": metadata.get("parameter_count", total),
        "embedding_parameter_count": embeddings, "seed": metadata["seed"],
        "label_seed": metadata["label_seed"], "split_seed": metadata["split_seed"],
        "train_count": metadata["train_count"], "heldout_count": metadata["heldout_count"],
        "train_fraction": metadata["train_fraction"], "weight_decay": metadata["weight_decay"],
        "learning_rate": metadata["learning_rate"], "betas": metadata["betas"],
        "device": metadata["device"], "torch_version": metadata.get("torch_version"),
        "planned_steps": metadata["steps"], "completed": final_step == metadata["steps"],
        "final": final,
        "final_accuracy_gap": final["train_accuracy"] - final["heldout_accuracy"],
        "final_loss_gap": final["heldout_loss"] - final["train_loss"],
        "first_observed_train_99_step": first_train, "first_observed_heldout_99_step": first_heldout,
        "generalization_delay_99_steps": (
            first_heldout - first_train if first_heldout is not None and first_train is not None else None
        ),
        "final_invariance": analysis, "final_translation_probe": translations, "final_irreps": final_irreps,
        "final_logit_heldout_relative_rmse": (
            float(logits[0]["heldout_relative_residual"]) if logits else None
        ),
        "analysis_settings": analysis_settings,
    }
    return Run(path, metadata, embedding, (embedding_dim, hidden_dim), metadata["seed"], metrics, summary)


def paired_runs(runs):
    groups = {}
    for run in runs:
        key = (*run.width, run.seed)
        pair = groups.setdefault(key, {})
        if run.embedding in pair:
            raise ValueError(f"More than one {run.embedding} run for {key}: {pair[run.embedding].path} and {run.path}")
        pair[run.embedding] = run
    return dict(sorted(groups.items()))


def outcome(run, name):
    return run.summary["final"][name] if name in run.summary["final"] else run.summary[name]


def feature_value(run, name, feature, side):
    if run.embedding == "shared" and feature.startswith("embed_"):
        feature = "embed_shared"
    if name == "invariance_residual":
        return run.summary["final_invariance"].get(feature, {}).get(f"{side}_residual")
    return run.summary["final_translation_probe"].get(feature, {}).get(side, {}).get(name)


def summarize_pairs(groups):
    summaries = []
    for (embedding_dim, hidden_dim, seed), runs in groups.items():
        pair = {"embedding_dim": embedding_dim, "hidden_dim": hidden_dim, "seed": seed,
                "runs": {name: run.path.name for name, run in runs.items()}}
        if len(runs) < 2:
            pair.update(status="missing_architecture")
        else:
            separate, shared = runs["separate"], runs["shared"]
            differences = [key for key in MATCHED_SETTINGS if separate.metadata.get(key) != shared.metadata.get(key)]
            if differences:
                fields = ", ".join(differences)
                raise ValueError(f"Pair d={embedding_dim}, m={hidden_dim}, seed={seed} differs in {fields}.")
            if not separate.summary["completed"] or not shared.summary["completed"]:
                pair.update(status="incomplete")
            else:
                changes = {}
                for name in OUTCOMES:
                    before, after = outcome(separate, name), outcome(shared, name)
                    changes[name] = after - before if before is not None and after is not None else None
                for name in DIAGNOSTIC_LABELS:
                    changes[name] = {}
                    for label, feature, side in FEATURE_VIEWS:
                        before = feature_value(separate, name, feature, side)
                        after = feature_value(shared, name, feature, side)
                        changes[name][label] = after - before if before is not None and after is not None else None
                pair.update(status="matched", shared_minus_separate=changes)
        summaries.append(pair)
    return summaries


def summarize_widths(runs, pairs, widths):
    summaries = []
    for width in widths:
        summary = {"embedding_dim": width[0], "hidden_dim": width[1]}
        for embedding in COLORS:
            completed = [run for run in runs if run.width == width and run.embedding == embedding
                         and run.summary["completed"]]
            group = {"completed_runs": len(completed)}
            group["heldout_99_reached"] = sum(outcome(run, "first_observed_heldout_99_step") is not None
                                             for run in completed)
            group["heldout_99_not_reached"] = len(completed) - group["heldout_99_reached"]
            group["medians"] = {}
            for name in OUTCOMES:
                observed = [outcome(run, name) for run in completed if outcome(run, name) is not None]
                group["medians"][name] = median(observed) if observed else None
            summary[embedding] = group
        changes = [pair["shared_minus_separate"] for pair in pairs if pair["status"] == "matched"
                   and (pair["embedding_dim"], pair["hidden_dim"]) == width]
        summary["matched_pairs"] = len(changes)
        summary["median_shared_minus_separate"] = {}
        for name in OUTCOMES:
            observed = [change[name] for change in changes if change[name] is not None]
            summary["median_shared_minus_separate"][name] = median(observed) if observed else None
        for name in DIAGNOSTIC_LABELS:
            diagnostics = {}
            for label, _, _ in FEATURE_VIEWS:
                observed = [change[name][label] for change in changes if change[name][label] is not None]
                diagnostics[label] = {"pairs": len(observed), "median": median(observed) if observed else None}
            summary["median_shared_minus_separate"][name] = diagnostics
        summaries.append(summary)
    return summaries


def width_label(width):
    return f"d={width[0]}, m={width[1]}"


def finish(fig, output, filename, title, seeds, subtitle=None, *, curves=False):
    fig.suptitle(title if subtitle is None else f"{title}\n{subtitle}", fontsize=12 if subtitle else 14)
    keys = [Line2D([], [], color=color, linewidth=2, label=embedding.capitalize())
            for embedding, color in COLORS.items()]
    for seed, index in seeds.items():
        style = {"linestyle": LINE_STYLES[index % len(LINE_STYLES)]} if curves else {
            "linestyle": "none", "marker": MARKERS[index % len(MARKERS)]
        }
        keys.append(Line2D([], [], color="#586579", label=f"Seed {seed}", **style))
    fig.legend(handles=keys, loc="outside lower center", ncols=min(6, len(keys)), frameon=False)
    path = output / filename
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(path)


def plot_curves(output, runs, widths, seeds):
    steps = [row["step"] for run in runs for row in run.metrics]
    losses = [row[f"{split}_loss"] for run in runs for row in run.metrics for split in ("train", "heldout")]
    loss_scale = "log" if min(losses) > 0 else "linear"
    for metric, filename, metric_label in (
        ("accuracy", "learning_curves.png", "accuracy"),
        ("loss", "loss_curves.png", "cross-entropy"),
    ):
        fig, axes = plt.subplots(len(widths), 2, figsize=(11, 3.15 * len(widths) + 1.0),
                                 squeeze=False, sharey=True, layout="constrained")
        for width, row_axes in zip(widths, axes):
            for ax, split, label in zip(row_axes, ("train", "heldout"), ("Training", "Held-out")):
                column = f"{split}_{metric}"
                for run in runs:
                    if run.width == width:
                        curve(ax, [row["step"] for row in run.metrics],
                              [row[column] for row in run.metrics], run, seeds)
                style_axis(ax, steps, f"{label} {metric_label}", fraction=metric == "accuracy")
                if column == "heldout_accuracy":
                    ax.axhline(0.99, color="#8592A1", linewidth=0.85, alpha=0.7)
                if metric == "loss":
                    ax.set_yscale(loss_scale)
                ax.set_title(width_label(width), loc="left")
                label_steps(ax, steps)
        scale = " (log scale)" if metric == "loss" and loss_scale == "log" else ""
        title = f"S5 training and held-out {metric_label}{scale}"
        finish(fig, output, filename, title, seeds, curves=True)


def curve(ax, steps, values, run, seeds, *, checkpoints=False):
    marker = "." if checkpoints else ("o" if len(steps) == 1 else None)
    ax.plot(steps, values, color=COLORS[run.embedding], marker=marker, markersize=4,
            linestyle=LINE_STYLES[seeds[run.seed] % len(LINE_STYLES)], linewidth=1.45, alpha=0.9)


def plot_translation_curves(output, runs, widths, seeds):
    analysis = {}
    for run in runs:
        path = run.path / "analysis.csv"
        if path.is_file():
            analysis[run.path] = read_rows(path)
    steps = [int(row["step"]) for rows in analysis.values() for row in rows]
    if len(set(steps)) < 2:
        return

    fig, axes = plt.subplots(len(widths), 2, figsize=(11, 3.15 * len(widths) + 1.0),
                             squeeze=False, sharey=True, layout="constrained")
    for width, row_axes in zip(widths, axes):
        for ax, side in zip(row_axes, ("left", "right")):
            for run in runs:
                if run.width != width:
                    continue
                feature = "embed_shared" if run.embedding == "shared" else f"embed_{side}"
                rows = [row for row in analysis.get(run.path, []) if row["feature"] == feature]
                if rows:
                    curve(ax, [int(row["step"]) for row in rows],
                          [float(row[f"{side}_residual"]) for row in rows], run, seeds, checkpoints=True)
            if not ax.lines:
                ax.text(0.5, 0.5, "No checkpoint data", transform=ax.transAxes, ha="center", color="#586579")
            style_axis(ax, steps, f"{side.capitalize()} translation residual")
            ax.set_ylim(-0.025, 1.025)
            ax.set_title(width_label(width), loc="left")
            label_steps(ax, steps)
    subtitle = "Full-table residual before correction. SVD rank can change across checkpoints."
    finish(fig, output, "raw_translation_curves.png", "S5 raw embedding invariance during training",
           seeds, subtitle, curves=True)


def point(ax, x, y, run, seeds, *, hollow=False):
    color = COLORS[run.embedding]
    ax.scatter(x, y, facecolor="white" if hollow else color, edgecolor=color,
               marker=MARKERS[seeds[run.seed] % len(MARKERS)], s=34, linewidth=1.15, zorder=3)


def category_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9EABB9")
    ax.grid(axis="y", color="#DFE5EB", linewidth=0.7)
    ax.set_axisbelow(True)


def plot_outcomes(output, groups, widths, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.3), layout="constrained")
    panels = (("heldout_accuracy", "Final held-out accuracy"), ("heldout_loss", "Final held-out loss"),
              ("first_observed_heldout_99_step", "First logged step at 99% held-out"),
              ("generalization_delay_99_steps", "Held-out minus training 99% step"))
    all_runs = [run for pair in groups.values() for run in pair.values()]
    last_logged = max(run.metrics[-1]["step"] for run in all_runs)
    not_reached = 1.25 * max(1, last_logged)
    for ax, (metric, label) in zip(axes.flat, panels):
        show_missing = False
        for (embedding_dim, hidden_dim, seed), pair in groups.items():
            center = widths.index((embedding_dim, hidden_dim))
            offset = (seeds[seed] - (len(seeds) - 1) / 2) * 0.035
            coordinates = []
            for embedding, position in (("separate", -0.17), ("shared", 0.17)):
                if embedding not in pair:
                    continue
                run = pair[embedding]
                value = outcome(run, metric)
                x = center + position + offset
                if value is None:
                    point(ax, x, not_reached, run, seeds, hollow=True)
                    show_missing = True
                else:
                    point(ax, x, value, run, seeds, hollow=not run.summary["completed"])
                    if run.summary["completed"]:
                        coordinates.append((x, value))
            if len(coordinates) == 2:
                ax.plot(*zip(*coordinates), color="#9EABB9", linewidth=0.85, zorder=2)
        category_axis(ax)
        ax.set_title(label, loc="left")
        ax.set_xlim(-0.42, len(widths) - 0.58)
        ax.set_xticks(range(len(widths)), [width_label(width) for width in widths])
        if metric == "heldout_accuracy":
            lo = min(outcome(run, metric) for run in all_runs)
            ax.set_ylim(max(-0.01, min(0.975, lo - 0.015)), 1.005)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        if metric == "heldout_loss" and all(outcome(run, metric) > 0 for run in all_runs):
            ax.set_yscale("log")
        if metric.endswith("step") or metric.endswith("steps"):
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            if show_missing:
                ticks = [v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= last_logged]
                ax.set_yticks(ticks + [not_reached], [f"{v:,.0f}" for v in ticks] + ["Not reached"])
    subtitle = "Lines connect matched seeds. Open marks indicate missing thresholds or incomplete runs."
    finish(fig, output, "paired_outcomes.png", "Separate and shared embedding outcomes", seeds, subtitle)


def plot_diagnostics(output, runs, widths, seeds):
    available = [(name, title) for name, title in DIAGNOSTIC_LABELS.items() if any(
        feature_value(run, name, feature, side) is not None
        for run in runs for _, feature, side in PLOT_FEATURE_VIEWS
    )]
    if any(name == ORIGINAL_SCALE_ERROR for name, _ in available):
        available = [(name, title) for name, title in available if name != WHITENED_ERROR]
    if not available:
        return

    fig, axes = plt.subplots(len(widths), len(available), figsize=(6.1 * len(available), 3.3 * len(widths) + 1.2),
                             squeeze=False, sharey="col", layout="constrained")
    for width, row_axes in zip(widths, axes):
        for ax, (name, title) in zip(row_axes, available):
            has_points = False
            for center, (_, feature, side) in enumerate(PLOT_FEATURE_VIEWS):
                for run in runs:
                    value = feature_value(run, name, feature, side)
                    if run.width == width and value is not None:
                        offset = (seeds[run.seed] - (len(seeds) - 1) / 2) * 0.04
                        x = center + (-0.17 if run.embedding == "separate" else 0.17) + offset
                        point(ax, x, value, run, seeds, hollow=not run.summary["completed"])
                        has_points = True
            category_axis(ax)
            ax.set_title(f"{width_label(width)} · {title}", loc="left", fontsize=10.5)
            ax.set_xticks(range(len(PLOT_FEATURE_VIEWS)), [label for label, _, _ in PLOT_FEATURE_VIEWS],
                          fontsize=8.5)
            ax.set_xlim(-0.5, len(PLOT_FEATURE_VIEWS) - 0.5)
            if not has_points:
                ax.text(0.5, 0.5, "No final-checkpoint data", transform=ax.transAxes, ha="center", color="#586579")
    for ax, (name, _) in zip(axes[-1], available):
        highest = max(value for run in runs for _, feature, side in PLOT_FEATURE_VIEWS
                      if (value := feature_value(run, name, feature, side)) is not None)
        upper = max(1e-4, highest * 1.07)
        ax.set_ylim(-upper * 0.04, upper)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    subtitle = "Shared models reuse one raw table in the raw-left and raw-right slots."
    finish(fig, output, "translation_diagnostics.png", "S5 translation structure in the learned features", seeds, subtitle)


def compare(run_paths, output):
    runs = sorted((load_run(path) for path in run_paths), key=lambda run: (run.width, run.seed, run.embedding))
    widths = sorted({run.width for run in runs})
    seeds = {seed: index for index, seed in enumerate(sorted({run.seed for run in runs}))}
    groups = paired_runs(runs)
    pairs = summarize_pairs(groups)
    summary = {
        "group": "S5",
        "accuracy_threshold": 0.99,
        "threshold_rule": "First recorded optimizer step at or above 99%; null if not observed.",
        "delay_rule": "First held-out crossing step minus first train crossing step; null if either is unavailable.",
        "accuracy_gap_rule": "Training accuracy minus held-out accuracy at the last logged step.",
        "loss_gap_rule": "Held-out loss minus training loss at the last logged step.",
        "pair_rule": "Same d/m, seed, labels, split, optimizer, horizon, and device; excludes incomplete runs from deltas.",
        "aggregate_rule": "Medians use completed runs and omit unavailable values; crossing counts are reported separately.",
        "runs": [run.summary for run in runs],
        "pairs": pairs,
        "widths": summarize_widths(runs, pairs, widths),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "comparison_summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path)
    plot_curves(output, runs, widths, seeds)
    plot_outcomes(output, groups, widths, seeds)
    plot_diagnostics(output, runs, widths, seeds)
    plot_translation_curves(output, runs, widths, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("run_directories", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.run_directories, args.output)


if __name__ == "__main__":
    main()
