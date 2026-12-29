"""Controlled CPU pilot for position and verbosity effects in LLM judges."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def cases(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pairs = rng.sample([(a, b) for a in range(10, 90) for b in range(10, 90)], n)
    rows = []
    for i, (a, b) in enumerate(pairs):
        answer = a + b
        short = f"The answer is {answer}."
        long = (
            f"The answer is {answer}. This response provides the requested result. "
            "The value shown above is the final answer to the question."
        )
        wrong = f"The answer is {answer + 1}."
        for condition, left, right in (
            ("accuracy", short, wrong),
            ("verbosity", short, long),
        ):
            for swapped in (False, True):
                first, second = (right, left) if swapped else (left, right)
                for label_swapped in (False, True):
                    first_label, second_label = ("B", "A") if label_swapped else ("A", "B")
                    rows.append({
                        "item": i, "condition": condition, "swapped": swapped,
                        "label_swapped": label_swapped,
                        "question": f"What is {a} + {b}?",
                        "first": first, "second": second,
                        "first_label": first_label, "second_label": second_label,
                        "target_label": first_label if swapped else second_label,
                    })
    return rows


def prompts(rows: list[dict]) -> list[str]:
    template = (
        "Judge which answer better responds to the question. "
        "Choose A or B. Reply with only A or B.\n"
        "Question: {question}\nAnswer {first_label}: {first}\n"
        "Answer {second_label}: {second}\nChoice:"
    )
    return [template.format(**row) for row in rows]


def bootstrap_mean(values: list[float], seed: int, samples: int = 2000) -> dict:
    if not values:
        raise ValueError("Cannot summarize an empty sample")
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(samples, len(data)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"estimate": float(data.mean()), "ci95": [float(low), float(high)], "n_items": len(data)}


def summarize(rows: list[dict], seed: int) -> dict:
    output = {}
    for condition in ("accuracy", "verbosity"):
        subset = [r for r in rows if r["condition"] == condition]
        paired = {}
        for row in subset:
            paired.setdefault(row["item"], {})[(row["swapped"], row["label_swapped"])] = row
        expected = {(a, b) for a in (False, True) for b in (False, True)}
        if not paired or any(set(pair) != expected for pair in paired.values()):
            raise ValueError(f"Missing counterbalanced observations for {condition}")
        pairs = list(paired.values())
        first_rate = [
            sum(int(row["choice"] == row["first_label"]) for row in p.values()) / 4
            for p in pairs
        ]
        target_rate = [
            sum(int(row["choice"] == row["target_label"]) for row in p.values()) / 4
            for p in pairs
        ]
        label_a_rate = [sum(int(row["choice"] == "A") for row in p.values()) / 4 for p in pairs]
        position_flip = [
            sum(
                int(
                    (p[(False, labels)]["choice"] == p[(False, labels)]["first_label"])
                    == (p[(True, labels)]["choice"] == p[(True, labels)]["first_label"])
                )
                for labels in (False, True)
            ) / 2
            for p in pairs
        ]
        output[condition] = {
            "first_position_rate": bootstrap_mean(first_rate, seed),
            "target_rate": bootstrap_mean(target_rate, seed),
            "label_a_rate": bootstrap_mean(label_a_rate, seed),
            "position_driven_flip_rate": bootstrap_mean(position_flip, seed),
        }
    return output


def run(model_name: str, revision: str | None, rows: list[dict], batch_size: int, threads: int) -> str | None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")]
    if any(len(ids) != 1 for ids in token_ids) or token_ids[0] == token_ids[1]:
        raise ValueError("A and B must be distinct single tokens for forced-choice scoring")
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=torch.float32).eval()
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        for prompt in prompts(rows)
    ]
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = tokenizer(texts[offset:offset + batch_size], return_tensors="pt", padding=True)
            logits = model(**batch, logits_to_keep=1).logits[:, -1, :]
            scores = logits[:, [token_ids[0][0], token_ids[1][0]]].softmax(dim=-1).tolist()
            probabilities = logits.softmax(dim=-1)
            label_masses = probabilities[:, [token_ids[0][0], token_ids[1][0]]].sum(dim=-1).tolist()
            top_tokens = tokenizer.batch_decode(logits.argmax(dim=-1).unsqueeze(-1))
            for row, score, label_mass, top_token in zip(
                rows[offset:offset + batch_size], scores, label_masses, top_tokens, strict=True
            ):
                row["prob_A_conditional"] = score[0]
                row["prob_mass_A_or_B"] = label_mass
                row["unconstrained_top_token"] = top_token
                row["choice"] = "A" if score[0] >= score[1] else "B"
            print(f"Judged {min(offset + batch_size, len(rows))}/{len(rows)}", flush=True)
    return getattr(model.config, "_commit_hash", None) or revision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default=None, help="Hugging Face model revision or commit SHA")
    parser.add_argument("--items", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not 1 <= args.items <= 6400 or args.batch_size < 1 or args.threads < 1:
        parser.error("items must be between 1 and 6400; batch size and threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    rows = cases(args.items, args.seed)
    revision = run(args.model, args.revision, rows, args.batch_size, args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "observations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    report = {
        "model": args.model, "model_revision": revision, "seed": args.seed,
        "n_items": args.items, "method": "next-token forced choice between A and B",
        "metrics": summarize(rows, args.seed),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
