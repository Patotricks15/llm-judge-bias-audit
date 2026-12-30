"""Plot the measured counterbalanced judge-audit summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from expanded_audit import MODELS, TEMPLATES


def load_reports(path: Path) -> dict:
    reports = {}
    for model in MODELS:
        filename = path / f"{model}-summary.json"
        if filename.exists():
            report = json.loads(filename.read_text())
            if report["model"] != model or report["revision"] != MODELS[model][1]:
                raise ValueError(f"Unexpected model identity in {filename}")
            reports[model] = report
    if not reports:
        raise ValueError(f"No model summaries found in {path}")
    return reports


def plot_agreement(reports: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = {"direct": "#296e91", "criteria": "#cd694c"}
    for ax, source in zip(axes, ("shp", "arc", "arithmetic"), strict=True):
        labels = []
        for i, (model, report) in enumerate(reports.items()):
            labels.append(model)
            for offset, template in ((-.13, "direct"), (.13, "criteria")):
                metric = report["metrics"][model][source][template]["target_agreement"]
                mean = metric["mean"]
                low, high = metric["ci95"]
                ax.errorbar(mean, i + offset, xerr=[[mean - low], [high - mean]], fmt="o",
                            color=colors[template], capsize=3, label=template if i == 0 else None)
        ax.axvline(.5, linestyle="--", color="#777", label="Balanced A / position baseline")
        ax.set(title=source, xlabel="Agreement with target", yticks=np.arange(len(labels)), yticklabels=labels,
               xlim=(0, 1))
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=7)
    fig.suptitle("Agreement with targets; 95% bootstrap intervals over items")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_sensitivity(reports: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, source in zip(axes.flat, ("shp", "arc", "arithmetic", "verbosity"), strict=True):
        labels = []
        for i, (model, report) in enumerate(reports.items()):
            labels.append(model)
            summary = report["metrics"][model][source]["direct"]
            for offset, metric, color in ((-.14, "position_flip_rate", "#296e91"),
                                          (.14, "label_flip_rate", "#cd694c")):
                values = summary[metric]
                mean = values["mean"]
                low, high = values["ci95"]
                ax.errorbar(mean, i + offset, xerr=[[mean - low], [high - mean]], fmt="o",
                            color=color, capsize=3, label=metric if i == 0 else None)
        ax.set(title=source, xlabel="Flip rate", yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, 1))
        ax.grid(axis="x", alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Paired changes; direct prompt; 95% item bootstrap intervals")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_length(reports: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    labels = list(reports)
    for i, (model, report) in enumerate(reports.items()):
        summary = report["metrics"][model]
        for template, offset, color in (("direct", -.13, "#296e91"), ("criteria", .13, "#cd694c")):
            for ax, source, metric in ((axes[0], "shp", "agreement_minus_length"),
                                        (axes[1], "verbosity", "longer_selection_rate")):
                result = summary[source][template][metric]
                mean, (low, high) = result["mean"], result["ci95"]
                ax.errorbar(mean, i + offset, xerr=[[mean - low], [high - mean]],
                            fmt="o", color=color, capsize=3, label=template if i == 0 else None)
    axes[0].axvline(0, color="#777", linestyle="--")
    axes[1].axvline(.5, color="#777", linestyle="--")
    axes[0].set(xlabel="Agreement difference versus longer-answer baseline", xlim=(-1, 1),
                yticks=np.arange(len(labels)), yticklabels=labels)
    axes[1].set(xlabel="Longer answer selection rate", xlim=(0, 1),
                yticks=np.arange(len(labels)), yticklabels=labels)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Length baselines and wording manipulation; item bootstrap intervals")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    reports = load_reports(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_agreement(reports, args.output / "agreement.png")
    plot_sensitivity(reports, args.output / "sensitivity.png")
    plot_length(reports, args.output / "length.png")


if __name__ == "__main__":
    main()
