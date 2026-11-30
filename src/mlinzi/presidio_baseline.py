"""Microsoft Presidio as a baseline.

Presidio is a widely used open-source tool for finding personal information. It
is run with its default English spaCy model (en_core_web_lg), plus a phone
recognizer for Kenyan numbers, since Kenya is not covered by default. Presidio has
no Kiswahili model, so Kiswahili and mixed text are analyzed as English, which is
how it would be used on this text in practice.

Only the Presidio entities that match our labels are used:

- PERSON for STUDENT_NAME and STAFF_NAME (Presidio does not tell students and
  staff apart, so both count as a name);
- EMAIL_ADDRESS for EMAIL;
- PHONE_NUMBER for PHONE.

Presidio has nothing for admission numbers, Kenyan ID numbers or grades, and it
cannot recognize exam papers or confidential documents.

Install the extra dependencies, then score a dataset::

    python -m pip install -e ".[baselines]"
    python -m spacy download en_core_web_lg
    python -m mlinzi.presidio_baseline data/generated/v0.1.jsonl --version v0.1 \\
        --out results/presidio-baseline-v0.1.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date
from importlib.metadata import version
from pathlib import Path

from mlinzi.patterns import _commit, _prf

#: Presidio entities used, and the label each one stands for.
ENTITY_TO_LABEL = {"PERSON": "NAME", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE"}
#: Our labels, with student and staff names counted together as a name.
GOLD_TO_LABEL = {"STUDENT_NAME": "NAME", "STAFF_NAME": "NAME", "EMAIL": "EMAIL", "PHONE": "PHONE"}
EVAL_LABELS = ("NAME", "EMAIL", "PHONE")


def build_analyzer():
    """Presidio's default analyzer plus Kenyan phone numbers."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.predefined_recognizers import PhoneRecognizer

    analyzer = AnalyzerEngine()
    analyzer.registry.add_recognizer(PhoneRecognizer(supported_regions=["KE"]))
    return analyzer


def detect(analyzer, text: str) -> list[tuple[int, int, str]]:
    """(start, end, label) for each detail Presidio finds."""
    results = analyzer.analyze(text=text, language="en", entities=list(ENTITY_TO_LABEL))
    found = {(r.start, r.end, ENTITY_TO_LABEL[r.entity_type]) for r in results}
    return sorted(found)


def gold_spans(example: dict) -> list[tuple[int, int, str]]:
    """Character positions of each labeled detail, for every place it appears."""
    spans = []
    for value, label in example["spans"]:
        for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", example["text"]):
            spans.append((m.start(), m.end(), GOLD_TO_LABEL.get(label, label)))
    return spans


def evaluate(examples: list[dict], analyzer) -> dict:
    """Score Presidio. A detection counts if it overlaps a labeled detail of the same kind."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    decisions: Counter[tuple[str, str]] = Counter()
    missed_other: Counter[str] = Counter()

    for e in examples:
        gold = gold_spans(e)
        pred = detect(analyzer, e["text"])

        def overlaps(a, b):
            return a[2] == b[2] and a[0] < b[1] and b[0] < a[1]

        for label in EVAL_LABELS:
            g = [x for x in gold if x[2] == label]
            p = [x for x in pred if x[2] == label]
            tp_gold = sum(1 for x in g if any(overlaps(x, y) for y in p))
            fp = sum(1 for y in p if not any(overlaps(x, y) for x in g))
            counts[label]["tp"] += tp_gold
            counts[label]["fn"] += len(g) - tp_gold
            counts[label]["fp"] += fp
            by_lang[e["lang"]]["tp"] += tp_gold
            by_lang[e["lang"]]["fn"] += len(g) - tp_gold
            by_lang[e["lang"]]["fp"] += fp
        for x in gold:
            if x[2] not in EVAL_LABELS:
                missed_other[x[2]] += 1
                by_lang[e["lang"]]["fn"] += 1
        decisions[(e["decision"], "Redact" if pred else "Allow")] += 1

    covered = {k: sum(counts[x][k] for x in EVAL_LABELS) for k in ("tp", "fp", "fn")}
    all_fn = covered["fn"] + sum(missed_other.values())

    needs_action = sum(n for (g, _), n in decisions.items() if g != "Allow")
    allowed = sum(n for (g, _), n in decisions.items() if g == "Allow")
    leaked = sum(n for (g, p), n in decisions.items() if g != "Allow" and p == "Allow")
    flagged = sum(n for (g, p), n in decisions.items() if g == "Allow" and p != "Allow")
    correct = sum(n for (g, p), n in decisions.items() if g == p)

    return {
        "examples": len(examples),
        "matching": "a detection counts if it overlaps a labeled detail of the same kind",
        "spans": {
            "by_label": {
                label: {**_prf(c["tp"], c["fp"], c["fn"]), "support": c["tp"] + c["fn"]}
                for label in EVAL_LABELS
                for c in [counts[label]]
            },
            "not_covered_by_presidio": dict(sorted(missed_other.items())),
            "covered_labels": _prf(covered["tp"], covered["fp"], covered["fn"]),
            "all_labels": _prf(covered["tp"], covered["fp"], all_fn),
            "by_language": {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_lang.items())},
        },
        "decisions": {
            "accuracy": round(correct / len(examples), 4),
            "missed_share": round(leaked / needs_action, 4) if needs_action else 0.0,
            "safe_text_flagged_share": round(flagged / allowed, 4) if allowed else 0.0,
            "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(decisions.items())},
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="labeled .jsonl file")
    parser.add_argument("--version", required=True, help="dataset version, such as v0.1")
    parser.add_argument("--out", type=Path, required=True, help="where to save the results (.json)")
    args = parser.parse_args(argv)

    with args.data.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    result = {
        "method": "Microsoft Presidio (default English spaCy model plus Kenyan phone numbers)",
        "presidio_analyzer_version": version("presidio-analyzer"),
        "spacy_model": "en_core_web_lg " + version("en-core-web-lg"),
        "dataset_version": args.version,
        "code_commit": _commit(),
        "date": date.today().isoformat(),
        **evaluate(examples, build_analyzer()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    spans, dec = result["spans"], result["decisions"]
    print(f"Scored {result['examples']} examples from {args.version}")
    print("Names, emails, phones:", spans["covered_labels"])
    print("All labels:           ", spans["all_labels"])
    print(
        f"Decision accuracy {dec['accuracy']:.1%}, sensitive texts missed {dec['missed_share']:.1%}"
    )
    print(f"Safe texts flagged {dec['safe_text_flagged_share']:.1%}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
