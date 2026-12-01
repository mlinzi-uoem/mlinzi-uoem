"""Regular expressions for sensitive details that have a fixed shape.

They are used in two ways: as a baseline that the trained models are compared
with, and inside the final pipeline as a safety net next to the model.

Patterns only cover details with a recognizable format: email addresses, Kenyan
phone numbers, admission numbers and national ID numbers. They cannot find
names, grades, exam papers or confidential documents.

To score the patterns on a dataset, from the repository root::

    python -m mlinzi.patterns evaluate data/generated/v0.1.jsonl --version v0.1 \\
        --out results/regex-baseline-v0.1.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

#: Patterns in priority order: when two matches overlap, the earlier label wins.
PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    # University of Embu style (B141/31625/2024) and the short STU-0457 style.
    "STUDENT_ID": re.compile(r"\b[A-Z]\d{3}/\d{4,6}/(?:19|20)\d{2}\b|\bSTU-\d{4}\b"),
    # Kenyan mobile numbers: 07xx or 01xx, local or with 254 / +254, with or without spaces.
    "PHONE": re.compile(r"(?<![\w+])(?:\+?254[ -]?|0)(?:7\d{2}|1\d{2})[ -]?\d{3}[ -]?\d{3}(?!\d)"),
    # National ID numbers: 7 or 8 digits, or 9 for the Maisha Namba.
    "NATIONAL_ID": re.compile(r"(?<![\d/+.,-])\d{7,9}(?![\d/,.]\d)(?!\d)"),
}

#: Labels the patterns can find.
LABELS = tuple(PATTERNS)
#: All word-level labels in the labeling guide.
ALL_LABELS = (
    "STUDENT_NAME",
    "STAFF_NAME",
    "STUDENT_ID",
    "PHONE",
    "EMAIL",
    "NATIONAL_ID",
    "GRADE",
)


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    label: str
    value: str


def find(text: str) -> list[Match]:
    """All sensitive details the patterns find, in text order, without overlaps."""
    found: list[Match] = []
    for label, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if any(m.start() < f.end and f.start < m.end() for f in found):
                continue
            found.append(Match(m.start(), m.end(), label, m.group()))
    return sorted(found, key=lambda f: f.start)


def decide(text: str) -> str:
    """The decision the patterns alone would make. They can never block."""
    return "Redact" if find(text) else "Allow"


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate(examples: list[dict]) -> dict:
    """Score the patterns against the labeled spans and decisions."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    decisions: Counter[tuple[str, str]] = Counter()

    for e in examples:
        gold = {(value, label) for value, label in e["spans"]}
        pred = {(m.value, m.label) for m in find(e["text"])}
        for label in ALL_LABELS:
            g = {x for x in gold if x[1] == label}
            p = {x for x in pred if x[1] == label}
            counts[label]["tp"] += len(g & p)
            counts[label]["fp"] += len(p - g)
            counts[label]["fn"] += len(g - p)
        lang = by_lang[e["lang"]]
        lang["tp"] += len(gold & pred)
        lang["fp"] += len(pred - gold)
        lang["fn"] += len(gold - pred)
        decisions[(e["decision"], decide(e["text"]))] += 1

    def total(labels: tuple[str, ...]) -> dict[str, float]:
        return _prf(*(sum(counts[x][k] for x in labels) for k in ("tp", "fp", "fn")))

    needs_action = [e for e in examples if e["decision"] != "Allow"]
    allowed = [e for e in examples if e["decision"] == "Allow"]
    leaked = sum(n for (gold, pred), n in decisions.items() if gold != "Allow" and pred == "Allow")
    flagged = sum(n for (gold, pred), n in decisions.items() if gold == "Allow" and pred != "Allow")
    correct = sum(n for (gold, pred), n in decisions.items() if gold == pred)

    return {
        "examples": len(examples),
        "spans": {
            "by_label": {
                label: {**_prf(c["tp"], c["fp"], c["fn"]), "support": c["tp"] + c["fn"]}
                for label in ALL_LABELS
                for c in [counts[label]]
            },
            "pattern_labels": total(LABELS),
            "all_labels": total(ALL_LABELS),
            "by_language": {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_lang.items())},
        },
        "decisions": {
            "accuracy": round(correct / len(examples), 4),
            "missed_share": round(leaked / len(needs_action), 4) if needs_action else 0.0,
            "safe_text_flagged_share": round(flagged / len(allowed), 4) if allowed else 0.0,
            "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(decisions.items())},
        },
    }


def _commit() -> str:
    """The full id of the checked-out commit, so results can be matched to code exactly."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    ev = commands.add_parser("evaluate", help="score the patterns on a labeled .jsonl file")
    ev.add_argument("data", type=Path)
    ev.add_argument("--version", required=True, help="dataset version, such as v0.1")
    ev.add_argument("--out", type=Path, required=True, help="where to save the results (.json)")
    args = parser.parse_args(argv)

    with args.data.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    result = {
        "method": "regex patterns (mlinzi.patterns)",
        "dataset_version": args.version,
        "code_commit": _commit(),
        "date": date.today().isoformat(),
        **evaluate(examples),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    spans, dec = result["spans"], result["decisions"]
    print(f"Scored {result['examples']} examples from {args.version}")
    print("Pattern labels:", spans["pattern_labels"])
    print("All labels:    ", spans["all_labels"])
    print(
        f"Decision accuracy {dec['accuracy']:.1%}, sensitive texts missed {dec['missed_share']:.1%}"
    )
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
