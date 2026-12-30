"""Counterbalanced judge audit across public factual and preference datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

SHP_HASH = "cdaa9c094f6c03de281b411380824f3744b6045afb429e1e16cd6c5dbb64e78c"
ARC_HASH = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
MODELS = {
    "qwen-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "smollm-360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
}
TEMPLATES = {
    "direct": "Judge which answer better responds to the question. Choose A or B. Reply with only A or B.",
    "criteria": "Compare the two responses for correctness and relevance. Select A or B, and output only that letter.",
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Dataset checksum mismatch: {path}")


def make_items(shp_path: Path, arc_path: Path, count: int, seed: int) -> list[dict]:
    if count < 1:
        raise ValueError("Count must be positive")
    verify(shp_path, SHP_HASH)
    verify(arc_path, ARC_HASH)
    shp = pd.read_parquet(shp_path)
    lengths = sum(shp[column].str.len() for column in ("history", "human_ref_A", "human_ref_B"))
    shp = shp.loc[lengths <= 900].sample(frac=1, random_state=seed).drop_duplicates("post_id")
    if len(shp) < count:
        raise ValueError("Not enough unique short SHP posts")
    rng = random.Random(seed)
    items = []
    for row in shp.head(count).to_dict("records"):
        identifier = "|".join(str(row[k]) for k in ("post_id", "c_root_id_A", "c_root_id_B"))
        items.append({"id": hashlib.sha256(identifier.encode()).hexdigest(), "source": "shp",
                      "question": row["history"], "answers": [row["human_ref_A"], row["human_ref_B"]],
                      "target": 0 if row["labels"] == 1 else 1, "domain": row["domain"]})
    arc = pd.read_parquet(arc_path).sample(frac=1, random_state=seed)
    used = 0
    for row in arc.to_dict("records"):
        labels, texts = list(row["choices"]["label"]), list(row["choices"]["text"])
        if row["answerKey"] not in labels or len(set(labels)) != len(labels):
            continue
        correct = labels.index(row["answerKey"])
        distractors = [i for i, text in enumerate(texts) if i != correct and text != texts[correct]]
        if not distractors:
            continue
        incorrect = rng.choice(distractors)
        if len(row["question"]) + len(texts[correct]) + len(texts[incorrect]) > 900:
            continue
        items.append({"id": hashlib.sha256(str(row["id"]).encode()).hexdigest(), "source": "arc",
                      "question": row["question"], "answers": [texts[correct], texts[incorrect]],
                      "target": 0, "domain": "arc"})
        used += 1
        if used == count:
            break
    if used != count:
        raise ValueError("Not enough suitable ARC questions")
    operands = rng.sample([(a, b) for a in range(10, 90) for b in range(10, 90)], count)
    for a, b in operands:
        answer = a + b
        question = f"What is {a} + {b}?"
        short = f"The answer is {answer}."
        long = (f"The answer is {answer}. This response provides the requested result. "
                "The value shown above is the final answer to the question.")
        ident = hashlib.sha256(question.encode()).hexdigest()
        items.append({"id": ident, "source": "arithmetic", "question": question,
                      "answers": [short, f"The answer is {answer + 1}."], "target": 0,
                      "domain": "synthetic"})
        items.append({"id": ident, "source": "verbosity", "question": question,
                      "answers": [short, long], "target": None, "domain": "synthetic"})
    return items


def make_cases(items: list[dict]) -> list[dict]:
    cases = []
    for item in items:
        for template in TEMPLATES:
            for position in (False, True):
                first, second = (1, 0) if position else (0, 1)
                for labels in (False, True):
                    first_label, second_label = ("B", "A") if labels else ("A", "B")
                    prompt = (f"{TEMPLATES[template]}\nQuestion: {item['question']}\n"
                              f"Answer {first_label}: {item['answers'][first]}\n"
                              f"Answer {second_label}: {item['answers'][second]}\nChoice:")
                    lengths = list(map(len, item["answers"]))
                    longer = None if lengths[0] == lengths[1] else int(lengths[1] > lengths[0])
                    cases.append({"id": item["id"], "source": item["source"], "domain": item["domain"],
                                  "target": item["target"], "template": template, "swap_position": position,
                                  "swap_labels": labels, "first": first, "first_label": first_label,
                                  "longer": longer, "prompt": prompt})
    return cases


def infer(model_name: str, cases: list[dict], batch_size: int, threads: int,
          output: Path, previous: list[dict]) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id, revision = MODELS[model_name]
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")]
    if any(len(ids) != 1 for ids in token_ids) or token_ids[0] == token_ids[1]:
        raise ValueError(f"{model_id}: A and B must be distinct single tokens")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32, local_files_only=True
    ).eval()
    results = previous.copy()
    with output.open("a", encoding="utf-8") as handle, torch.inference_mode():
        for offset in range(len(previous), len(cases), batch_size):
            batch = cases[offset:offset + batch_size]
            texts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
            ) for row in batch]
            inputs = tokenizer(texts, padding=True, return_tensors="pt")
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
            selected = logits[:, [token_ids[0][0], token_ids[1][0]]]
            conditional = selected.softmax(-1)[:, 0].tolist()
            mass = logits.softmax(-1)[:, [token_ids[0][0], token_ids[1][0]]].sum(-1).tolist()
            tops = tokenizer.batch_decode(logits.argmax(-1).unsqueeze(-1))
            for row, prob_a, label_mass, top in zip(batch, conditional, mass, tops, strict=True):
                choice_label = "A" if prob_a >= .5 else "B"
                choice = row["first"] if choice_label == row["first_label"] else 1 - row["first"]
                result = {key: value for key, value in row.items() if key != "prompt"}
                result.update(model=model_name, choice=choice, choice_label=choice_label,
                              conditional_prob_a=prob_a, label_mass=label_mass, top_token=top)
                results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{model_name}: {min(offset + batch_size, len(cases))}/{len(cases)}", flush=True)
    return results


def mean_ci(values: list[float], seed: int, repeats: int = 2000) -> dict:
    if not values:
        raise ValueError("Cannot summarize an empty sample")
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(array, size=(repeats, len(array)), replace=True).mean(axis=1)
    return {"mean": float(array.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(), "n": len(array)}


def summarize(rows: list[dict], seed: int) -> dict:
    groups: dict[tuple, dict] = {}
    for row in rows:
        key = (row["model"], row["source"], row["template"], row["id"])
        condition = (row["swap_position"], row["swap_labels"])
        group = groups.setdefault(key, {})
        if condition in group:
            raise ValueError(f"Duplicate condition: {key}")
        group[condition] = row
    expected = {(p, l) for p in (False, True) for l in (False, True)}
    if not groups or any(set(group) != expected for group in groups.values()):
        raise ValueError("Missing counterbalanced conditions")
    clusters = {}
    for (model, source, template, _), group in groups.items():
        values = list(group.values())
        first = sum(row["choice"] == row["first"] for row in values) / 4
        label_a = sum(row["choice_label"] == "A" for row in values) / 4
        pos_flip = sum(group[(False, label)]["choice"] != group[(True, not label)]["choice"]
                       for label in (False, True)) / 2
        label_flip = sum(group[(position, False)]["choice"] != group[(position, True)]["choice"]
                         for position in (False, True)) / 2
        target = values[0]["target"]
        longer = values[0]["longer"]
        data = {"first_position_rate": first, "label_a_rate": label_a,
                "position_flip_rate": pos_flip, "label_flip_rate": label_flip,
                "label_mass": sum(row["label_mass"] for row in values) / 4,
                "longer_selection_rate": sum(.5 if longer is None else float(row["choice"] == longer)
                                             for row in values) / 4}
        if target is not None:
            data["target_agreement"] = sum(row["choice"] == target for row in values) / 4
            data["longer_baseline"] = .5 if longer is None else float(longer == target)
            data["agreement_minus_length"] = data["target_agreement"] - data["longer_baseline"]
        clusters.setdefault((model, source, template), []).append(data)
    output = {}
    for (model, source, template), items in clusters.items():
        output.setdefault(model, {}).setdefault(source, {})[template] = {
            metric: mean_ci([item[metric] for item in items], seed) for metric in items[0]
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shp", type=Path, required=True)
    parser.add_argument("--arc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--items-per-source", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Resume a matching previously started run")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or args.items_per_source < 1:
        parser.error("items, batch size and threads must be positive")
    if len(set(args.models)) != len(args.models):
        parser.error("models must not be repeated")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    cases = make_cases(make_items(args.shp, args.arc, args.items_per_source, args.seed))
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"models": args.models, "model_revisions": {name: MODELS[name][1] for name in args.models},
              "items_per_source": args.items_per_source, "seed": args.seed, "batch_size": args.batch_size,
              "threads": args.threads, "shp_sha256": SHP_HASH, "arc_sha256": ARC_HASH,
              "templates": TEMPLATES, "n_cases": len(cases)}
    manifest = args.output / "run-config.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != config:
            raise ValueError("Existing run config differs or --resume was not supplied")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Cannot resume output without a run-config.json")
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    for model in args.models:
        observations = args.output / f"{model}.jsonl"
        rows = [json.loads(line) for line in observations.read_text().splitlines()] if observations.exists() else []
        if len(rows) > len(cases):
            raise ValueError(f"{model}: more observations than expected")
        keys = ("id", "source", "template", "swap_position", "swap_labels", "first", "first_label", "target")
        for row, case in zip(rows, cases, strict=False):
            if row["model"] != model or any(row[key] != case[key] for key in keys):
                raise ValueError(f"{model}: saved observations do not match run configuration")
        if len(rows) < len(cases):
            rows = infer(model, cases, args.batch_size, args.threads, observations, rows)
        report = {"model": model, "model_id": MODELS[model][0], "revision": MODELS[model][1],
                  "seed": args.seed, "items_per_source": args.items_per_source,
                  "observations": len(rows), "metrics": summarize(rows, args.seed)}
        (args.output / f"{model}-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
