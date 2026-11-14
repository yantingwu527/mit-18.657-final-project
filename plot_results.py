"""Render accuracy and optional checkpoint analysis plots for a training run."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


FEATURES = {
    "effective_left": ("Effective left input", "#255D99"),
    "effective_right": ("Effective right input", "#B9491F"),
    "unembed": ("Output weights", "#534891"),
    "embed_left": ("Raw left embedding", "#007C70"),
    "embed_right": ("Raw right embedding", "#805018"),
    "embed_shared": ("Raw shared embedding", "#007C70"),
}
IRREP_COLORS = ("#255D99", "#D67522", "#007C70", "#9C4389", "#958229",
                "#665BA8", "#A84F36", "#5D8CBA")
TRAIN_COLOR = "#596678"
HELDOUT_COLOR = "#007C70"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda row: int(row["step"]))


def trace(ax, rows, column, **style):
    if len(rows) == 1:
        style.setdefault("marker", "o")
    return ax.plot([int(row["step"]) for row in rows],
                   [float(row[column]) for row in rows], **style)[0]


def style_axis(ax, steps, ylabel, *, fraction=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9EABB9")
    ax.grid(axis="y", color="#DFE5EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    end = max(steps)
    if end >= 10_000:
        ax.set_xscale("symlog", linthresh=100, linscale=0.7)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    if len(set(steps)) == 1:
        margin = max(1, end * 0.12)
        ax.set_xlim(end - margin, end + margin)
        ax.set_xticks([end])
    else:
        margin = min(end * 0.012, 5)
        ax.set_xlim(-margin, end * 1.012)
    if fraction:
        ax.set_ylim(-0.02, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


def label_steps(ax, steps):
    label = "Optimizer steps"
    if max(steps) >= 10_000:
        label += " (log scale above 100)"
    ax.set_xlabel(label)


def save(fig, path, title, run_label):
    fig.suptitle(f"{title}\n{run_label}", fontsize=14)
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def accuracy_plot(output, metrics, run_label, order):
    steps = [int(row["step"]) for row in metrics]
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    trace(ax, metrics, "train_accuracy", color=TRAIN_COLOR, label="Training pairs", linewidth=2)
    trace(ax, metrics, "heldout_accuracy", color=HELDOUT_COLOR, label="Held-out pairs", linewidth=2)
    ax.axhline(1 / order, color="#8F99A5", linestyle=":", label="Uniform guessing")
    style_axis(ax, steps, "Top-1 accuracy", fraction=True)
    label_steps(ax, steps)
    ax.legend(loc="best", frameon=True)
    save(fig, output / "accuracy.png", "Group composition accuracy", run_label)


def irrep_energy_plot(output, rows, run_label):
    feature_names = [feature for feature in FEATURES if any(r["feature"] == feature for r in rows)]
    if not feature_names:
        return
    final_step = int(rows[-1]["step"])
    final_energy = {}
    for row in rows:
        irrep = row["irrep"]
        final_energy.setdefault(irrep, 0.0)
        if int(row["step"]) == final_step:
            final_energy[irrep] += float(row["energy"])
    ordered = sorted(final_energy, key=final_energy.get, reverse=True)
    shown = ordered[:len(IRREP_COLORS)]
    omitted = set(ordered) - set(shown)
    colors = list(IRREP_COLORS[:len(shown)])
    legend = shown.copy()
    if omitted:
        colors.append("#D5DDE5")
        legend.append("All others")

    columns = min(3, len(feature_names))
    row_count = math.ceil(len(feature_names) / columns)
    fig, axes = plt.subplots(row_count, columns, figsize=(4.3 * columns, 2.7 * row_count + 0.95),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for index, ax in enumerate(axes.flat):
        if index >= len(feature_names):
            ax.remove()
            continue
        feature = feature_names[index]
        energy_by_step = {}
        for row in rows:
            if row["feature"] == feature:
                energy_by_step.setdefault(int(row["step"]), {})[row["irrep"]] = float(row["energy"])
        steps = list(energy_by_step)
        values = [[e.get(irrep, 0.0) for e in energy_by_step.values()] for irrep in shown]
        if omitted:
            values.append([sum(e.get(irrep, 0.0) for irrep in omitted) for e in energy_by_step.values()])
        if len(steps) == 1:
            bottom = 0.0
            for band, color in zip(values, colors):
                ax.bar(steps[0], band[0], bottom=bottom, width=max(1, steps[0]) * 0.08, color=color)
                bottom += band[0]
        else:
            ax.stackplot(steps, *values, colors=colors, linewidth=0)
        style_axis(ax, steps, "Energy share" if index % columns == 0 else "", fraction=True)
        ax.set_title(FEATURES[feature][0], loc="left", fontsize=10.5)
        ax.tick_params(labelbottom=True)
        label_steps(ax, steps)

    keys = [Line2D([], [], color=color, linewidth=5) for color in colors]
    fig.legend(keys, legend, loc="outside lower center", ncols=min(len(legend), 5), frameon=False,
               title="Components ranked by total energy at the last checkpoint" if omitted else None)
    save(fig, output / "irrep_energy.png", "Projection onto known irreducible components", run_label)


def blind_extraction_plot(output, metrics, rows, run_label):
    steps = sorted({int(row["step"]) for row in metrics + rows})
    plotted_features = [f for f in ("effective_left", "effective_right", "unembed")
                        if any(r["feature"] == f for r in rows)]
    if not plotted_features:
        plotted_features = [feature for feature in FEATURES if any(r["feature"] == feature for r in rows)]
    if not plotted_features:
        return

    fig, axes = plt.subplots(4, 1, figsize=(9.0, 8.4), sharex=True, layout="constrained")
    trace(axes[0], metrics, "heldout_accuracy", color=HELDOUT_COLOR, linewidth=2)
    style_axis(axes[0], steps, "Held-out accuracy", fraction=True)
    diagnostics = (
        ("left_residual", "null_left_residual", "Left translation\nresidual"),
        ("right_residual", "null_right_residual", "Right translation\nresidual"),
        ("projector_distance", None, "Distance to\ncorrected space"),
    )
    for ax, (column, baseline, label) in zip(axes[1:], diagnostics):
        for feature in plotted_features:
            feature_rows = [row for row in rows if row["feature"] == feature]
            _, color = FEATURES[feature]
            trace(ax, feature_rows, column, color=color, linewidth=1.75, marker=".", markersize=3)
            if baseline:
                trace(ax, feature_rows, baseline, color=color, linestyle="--", linewidth=1, alpha=0.65)
        style_axis(ax, steps, label)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks((0, 0.25, 0.5, 0.75, 1))
    label_steps(axes[-1], steps)

    keys = [Line2D([], [], color=FEATURES[feature][1], linewidth=2) for feature in plotted_features]
    labels = [FEATURES[feature][0] for feature in plotted_features]
    keys.append(Line2D([], [], linestyle="--", color=TRAIN_COLOR))
    labels.append("Shuffled rows (null)")
    fig.legend(keys, labels, loc="outside lower center", ncols=min(len(keys), 4), frameon=False)
    save(fig, output / "blind_extraction.png", "Invariance of the learned feature spaces", run_label)


def logit_characters_plot(output, rows, run_label):
    steps = sorted({int(row["step"]) for row in rows})
    for row in rows:
        if "mean_abs" not in row:
            row["mean_abs"] = str(math.hypot(float(row["mean"]), float(row.get("mean_imag", 0))))
        row["deviation"] = str(math.sqrt(max(0.0, float(row["variance"]))))

    final_rows = [row for row in rows if int(row["step"]) == steps[-1]]
    ordered = sorted(final_rows, key=lambda row: float(row["mean_abs"]), reverse=True)
    shown = [row["irrep"] for row in ordered[:len(IRREP_COLORS)]]
    one_per_step = list({int(row["step"]): row for row in rows}.values())

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for ax, column, label in ((axes[0], "mean_abs", "Coefficient magnitude"),
                              (axes[1], "deviation", "Coefficient SD\nacross input pairs")):
        for irrep, color in zip(shown, IRREP_COLORS):
            trace(ax, [r for r in rows if r["irrep"] == irrep], column,
                  label=irrep, color=color, linewidth=1.6, marker=".", markersize=3)
        style_axis(ax, steps, label)
        ax.set_ylim(bottom=0)

    ax = axes[-1]
    trace(ax, one_per_step, "relative_residual", color=TRAIN_COLOR, linewidth=1.75,
          label="Fit and evaluated on all pairs")
    if "heldout_relative_residual" in rows[0]:
        trace(ax, one_per_step, "heldout_relative_residual", color=HELDOUT_COLOR, linewidth=1.75,
              label="Fit on training pairs, evaluated on held-out pairs")
    ax.axhline(1.0, color="#8F99A5", linestyle=":", label="Predict zero centered logits")
    style_axis(ax, steps, "Relative logit\nreconstruction error")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, loc="best", fontsize=8.5)
    label_steps(ax, steps)

    keys, labels = axes[0].get_legend_handles_labels()
    fig.legend(keys, labels, loc="outside lower center", ncols=min(len(keys), 5), frameon=False,
               title="Largest final coefficient magnitudes" if len(shown) < len(ordered) else None)
    save(fig, output / "logit_characters.png", "Shared character coefficients in centered logits", run_label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    output = args.run_dir
    metadata = json.loads((output / "metadata.json").read_text())
    metrics = read_rows(output / "metrics.csv")
    if not metrics:
        parser.error("metrics.csv contains no measurements")

    plt.rcParams.update({"font.size": 10, "text.color": "#172738", "axes.labelcolor": "#172738",
                         "axes.titlecolor": "#172738", "xtick.color": "#46576A", "ytick.color": "#46576A"})
    run_label = (f"{metadata['group']}  ·  Train fraction {metadata['train_fraction']:.0%}  ·  "
                 f"Seed {metadata['seed']}  ·  AdamW decay {metadata['weight_decay']:g}")
    accuracy_plot(output, metrics, run_label, metadata["order"])
    energy_file = output / "irrep_energy.csv"
    if energy_file.is_file() and (rows := read_rows(energy_file)):
        irrep_energy_plot(output, rows, run_label)
    analysis_file = output / "analysis.csv"
    if analysis_file.is_file() and (rows := read_rows(analysis_file)):
        blind_extraction_plot(output, metrics, rows, run_label)
    logits_file = output / "logits_characters.csv"
    if logits_file.is_file() and (rows := read_rows(logits_file)):
        logit_characters_plot(output, rows, run_label)


if __name__ == "__main__":
    main()
