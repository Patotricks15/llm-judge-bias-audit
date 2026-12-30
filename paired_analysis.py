"""Paired prompt-template comparisons on the same counterbalanced items."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from expanded_audit import MODELS, mean_ci


def paired_template_differences(rows: list[dict], seed: int) -> dict:
    groups = {}
    for row in rows:
        key = (row["source"], row["id"], row["template"])
        condition = (row["swap_position"], row["swap_labels"])
        group = groups.setdefault(key, {})
        if condition in group:
            raise ValueError(f"Duplicate observation: {key}")
        group[condition] = row
    expected = {(p, label) for p in (False, True) for label in (False, True)}
    if not groups or any(set(group) != expected for group in groups.values()):
        raise ValueError("Missing counterbalanced observations")
    differences = {}
    for source, item_id, template in groups:
        if template != "direct":
            continue
        other = (source, item_id, "criteria")
        if other not in groups:
            raise ValueError(f"Missing criteria template: {source}, {item_id}")
        direct, criteria = groups[(source, item_id, "direct")], groups[other]
        if any(direct[condition]["target"] != criteria[condition]["target"] for condition in expected):
            raise ValueError("Target mismatch across templates")
        for metric in ("label_a_rate", "target_agreement"):
            if metric == "target_agreement" and direct[(False, False)]["target"] is None:
                continue
            def value(group):
                if metric == "label_a_rate":
                    return sum(row["choice_label"] == "A" for row in group.values()) / 4
                return sum(row["choice"] == row["target"] for row in group.values()) / 4
            differences.setdefault(source, {}).setdefault(metric, []).append(value(criteria) - value(direct))
    for source, item_id, template in groups:
        if template not in {"direct", "criteria"} or (source, item_id, "direct") not in groups:
            raise ValueError("Unexpected or unmatched prompt template")
    return {source: {metric: mean_ci(values, seed) for metric, values in metrics.items()}
            for source, metrics in differences.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    output = {}
    for model in MODELS:
        path = args.results / f"{model}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if any(row["model"] != model for row in rows):
                raise ValueError(f"Unexpected model in {path}")
            output[model] = paired_template_differences(rows, args.seed)
    if not output:
        raise ValueError("No observations found")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paired-template-differences.json").write_text(json.dumps(output, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, metric in zip(axes, ("target_agreement", "label_a_rate"), strict=True):
        labels = []
        index = 0
        for model, sources in output.items():
            for source in ("shp", "arc"):
                result = sources[source][metric]
                mean, (low, high) = result["mean"], result["ci95"]
                ax.errorbar(mean, index, xerr=[[mean - low], [high - mean]], fmt="o", capsize=3)
                labels.append(f"{model} / {source}")
                index += 1
        ax.axvline(0, color="#777", linestyle="--")
        ax.set(xlabel=f"Criteria minus direct: {metric}", xlim=(-1, 1),
               yticks=np.arange(len(labels)), yticklabels=labels)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Paired prompt-template differences; 95% bootstrap intervals over items")
    fig.tight_layout()
    fig.savefig(args.output / "paired-template-differences.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
