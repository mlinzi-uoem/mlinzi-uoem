"""Split a dataset into training, validation and test sets.

Examples made from the same template, including their reworded versions, are
near-twins. If some were in training and others in the test set, a model could
score well by remembering them, so every template's examples go to one set only.
Templates are shared out separately for each language and decision, so every set
keeps roughly the same mix.

From the repository root::

    python -m mlinzi.split data/generated/v1.0.jsonl --out-dir data/generated/v1.0
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from mlinzi.generate import write_jsonl

SPLITS = ("train", "validation", "test")


def split(
    examples: list[dict], validation: float = 0.1, test: float = 0.1, seed: int = 0
) -> dict[str, list[dict]]:
    """Return the examples grouped into train, validation and test sets."""
    by_template: dict[str, list[dict]] = defaultdict(list)
    for e in examples:
        by_template[e["template_id"]].append(e)

    # Share templates out within each language and decision.
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    for template_id, group in by_template.items():
        cells[(group[0]["lang"], group[0]["decision"])].append(template_id)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for cell in sorted(cells):
        templates = sorted(cells[cell])
        rng.shuffle(templates)
        size = sum(len(by_template[t]) for t in templates)
        targets = {"test": test * size, "validation": validation * size}
        filled = Counter()
        for i, template_id in enumerate(templates):
            remaining = len(templates) - i
            name = "train"
            # Always keep at least one template of each kind for training.
            if remaining > 1:
                for candidate in ("test", "validation"):
                    # Add the template only if that brings the set closer to its target.
                    if filled[candidate] + len(by_template[template_id]) / 2 <= targets[candidate]:
                        name = candidate
                        break
            assignment[template_id] = name
            filled[name] += len(by_template[template_id])

    result: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for e in examples:
        result[assignment[e["template_id"]]].append(e)
    return result


def summary(splits: dict[str, list[dict]]) -> str:
    lines = []
    for name in SPLITS:
        rows = splits[name]
        langs = Counter(e["lang"] for e in rows)
        decisions = Counter(e["decision"] for e in rows)
        templates = len({e["template_id"] for e in rows})
        lines.append(
            f"{name:<10} {len(rows):>5} examples, {templates:>3} templates | "
            + ", ".join(f"{k} {v}" for k, v in sorted(langs.items()))
            + " | "
            + ", ".join(f"{k} {v}" for k, v in sorted(decisions.items()))
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="the full dataset (.jsonl)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    with args.data.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    splits = split(examples, args.validation, args.test, args.seed)
    for name, rows in splits.items():
        write_jsonl(rows, args.out_dir / f"{name}.jsonl")
    print(summary(splits))
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
