"""The final evaluation, run once, by the rules in docs/model-choice.md.

Three parts, each saved to its own file under results/final/:

- ``tool``: the chosen models with the chosen threshold and the decision rules,
  on both test sets. This is how the tool performs.
- ``runs``: all 20 recorded training runs (5 seeds x 2 base models x 2 tasks)
  on their raw predictions, without the threshold, so no run is favored by
  tuning. This compares AfroXLMR-base and XLM-R-base.
- ``baselines``: the regular expressions in mlinzi.patterns and, if installed,
  Microsoft Presidio, on both test sets.

The hand-written set is private, so no result file holds a message or a
detail: mistakes are listed by example id only.

From the repository root, with a Hugging Face token that can read the private
models and datasets in HF_TOKEN::

    python -m mlinzi.evaluate tool --out results/final/tool.json
    python -m mlinzi.evaluate runs --out results/final/runs.json
    python -m mlinzi.evaluate baselines --out results/final/baselines.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

from mlinzi import patterns
from mlinzi.decide import (
    CHOSEN_MODELS,
    CHOSEN_THRESHOLD,
    DATASET,
    DATASET_COMMIT,
    DATASET_REVISION,
    Detector,
    _covered,
    decide,
    every_match,
    gold_occurrences,
    score,
)
from mlinzi.patterns import _commit

#: The two test sets, each pinned to an exact commit.
TEST_SETS = {
    "v1.0-test": (DATASET, DATASET_COMMIT, "v1.0/test.jsonl"),
    "handwritten": (
        "mlinzi-uoem/mlinzi-test-handwritten",
        "7b2405d1841323863b2627780d6253a978f5ff2c",
        "test.jsonl",
    ),
}
RUNS = Path("results/v1.0")
LANGUAGES = ("en", "sw", "mixed")


def load_test_sets(token: str | None) -> dict[str, list[dict]]:
    from huggingface_hub import HfApi

    from mlinzi.train import load_rows

    tagged = HfApi().dataset_info(DATASET, revision=DATASET_REVISION, token=token).sha
    if tagged != DATASET_COMMIT:
        raise SystemExit(f"{DATASET_REVISION} now points to {tagged}, not {DATASET_COMMIT}.")
    return {name: load_rows(*where) for name, where in TEST_SETS.items()}


def decision_summary(pairs: list[tuple[str, str]]) -> dict:
    """Decision scores in the same form as the baselines report them."""
    needs_action = [p for p in pairs if p[0] != "Allow"]
    allowed = [p for p in pairs if p[0] == "Allow"]
    return {
        "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 4) if pairs else None,
        "missed_share": (
            round(sum(p == "Allow" for _, p in needs_action) / len(needs_action), 4)
            if needs_action
            else None
        ),
        "safe_text_flagged_share": (
            round(sum(p != "Allow" for _, p in allowed) / len(allowed), 4) if allowed else None
        ),
        "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(Counter(pairs).items())},
    }


def tool_report(rows: list[dict], outputs: dict, threshold: float | None) -> dict:
    """How the tool does on one test set: overall, by language, for each kind
    of blocked content, and which examples it got wrong (by id only)."""
    results = {row["id"]: decide(row["text"], outputs[row["id"]], threshold) for row in rows}

    def summary(subset: list[dict]) -> dict:
        counts = score(subset, outputs, threshold)
        details = sum(len(gold_occurrences(r)) for r in subset)
        pairs = [(r["decision"], results[r["id"]].decision) for r in subset]
        return {
            "examples": len(subset),
            "details": details,
            **decision_summary(pairs),
            **{k: v for k, v in counts.items() if k not in ("threshold", "decisions")},
        }

    blocked_content = {}
    for label in ("EXAM_CONTENT", "CONFIDENTIAL_INTERNAL"):
        subset = [r for r in rows if r["doc_label"] == label]
        blocked_content[label] = {
            "examples": len(subset),
            "blocked": sum(results[r["id"]].decision == "Block" for r in subset),
        }

    mistakes = []
    for row in rows:
        result = results[row["id"]]
        leaked = []
        if result.decision != "Block":
            leaked = sorted(
                label
                for start, end, label in labeled_occurrences(row)
                if not _covered(start, end, result.spans)
            )
        if result.decision != row["decision"] or leaked:
            mistakes.append(
                {
                    "id": row["id"],
                    "lang": row["lang"],
                    "expected": row["decision"],
                    "got": result.decision,
                    "rule": result.rule,
                    "leaked": leaked,
                }
            )

    return {
        "overall": summary(rows),
        "by_language": {
            lang: summary([r for r in rows if r["lang"] == lang])
            for lang in LANGUAGES
            if any(r["lang"] == lang for r in rows)
        },
        "blocked_content": blocked_content,
        "mistakes": mistakes,
    }


def labeled_occurrences(row: dict) -> list[tuple[int, int, str]]:
    """Every place a labeled detail appears, with its label: the same places
    as decide.gold_occurrences(), which the counts in score() use."""
    return [
        (m.start(), m.end(), label)
        for value, label in row["spans"]
        for m in every_match(re.compile(rf"(?<!\w){re.escape(value)}(?!\w)"), row["text"])
    ]


def _header(test_sets: dict[str, list[dict]]) -> dict:
    return {
        "test_sets": {
            name: {"dataset": d, "commit": c, "file": f, "examples": len(test_sets[name])}
            for name, (d, c, f) in TEST_SETS.items()
        },
        "code_commit": _commit(),
        "date": date.today().isoformat(),
    }


def run_tool(args: argparse.Namespace) -> dict:
    token = os.environ.get("HF_TOKEN")
    test_sets = load_test_sets(token)
    detector = Detector(token=token)
    report = {}
    for name, rows in test_sets.items():
        outputs = {row["id"]: detector(row["text"]) for row in rows}
        report[name] = tool_report(rows, outputs, CHOSEN_THRESHOLD)
    return {
        "models": {task: {"repo": r, "commit": c} for task, (r, c) in CHOSEN_MODELS.items()},
        "threshold": CHOSEN_THRESHOLD,
        **_header(test_sets),
        "results": report,
    }


def predict(model, tokenizer, encoded: list[dict], task: str, batch_size: int = 32):
    """Predicted and gold label ids for each encoded example."""
    import torch
    from transformers import DataCollatorForTokenClassification, DataCollatorWithPadding

    collate = (
        DataCollatorForTokenClassification(tokenizer=tokenizer)
        if task == "tokens"
        else DataCollatorWithPadding(tokenizer=tokenizer)
    )
    device = next(model.parameters()).device
    predictions, gold = [], []
    for i in range(0, len(encoded), batch_size):
        batch = collate(encoded[i : i + batch_size])
        labels = batch.pop("labels")
        with torch.inference_mode():
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        predictions += logits.argmax(-1).cpu().tolist()
        gold += labels.tolist()
    return predictions, gold


def spread(values: list[float]) -> dict:
    return {
        "mean": round(statistics.mean(values), 4),
        "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


#: The headline score of each task, used for the mean and spread.
HEADLINE = {"tokens": "detail_f1", "document": "macro_f1"}


def run_runs(args: argparse.Namespace) -> dict:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
    )

    from mlinzi.train import (
        DOC_LABELS,
        document_metrics,
        encode_document,
        encode_tokens,
        token_metrics,
    )

    token = os.environ.get("HF_TOKEN")
    test_sets = load_test_sets(token)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for path in sorted(RUNS.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        task, repo, commit = record["task"], record["pushed_to"], record["model_commit"]
        model_class = (
            AutoModelForTokenClassification
            if task == "tokens"
            else AutoModelForSequenceClassification
        )
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=commit, token=token)
        model = model_class.from_pretrained(repo, revision=commit, token=token).to(device).eval()
        encode = encode_tokens if task == "tokens" else encode_document
        scores = {}
        for name, rows in test_sets.items():
            encoded = [
                {k: v for k, v in encode(tokenizer, r).items() if k != "token_type_ids"}
                for r in rows
            ]
            predictions, gold = predict(model, tokenizer, encoded, task)
            if task == "tokens":
                scores[name] = token_metrics(predictions, gold)
            else:
                metrics = document_metrics(predictions, gold)
                metrics["macro_f1"] = round(
                    statistics.mean(metrics[label]["f1"] for label in DOC_LABELS), 4
                )
                scores[name] = metrics
        runs.append(
            {
                "base_model": record["base_model"],
                "task": task,
                "seed": record["settings"]["seed"],
                "repo": repo,
                "commit": commit,
                "scores": scores,
            }
        )
        del model
    summary = {}
    for base_model in sorted({r["base_model"] for r in runs}):
        for task in ("tokens", "document"):
            chosen = [r for r in runs if r["base_model"] == base_model and r["task"] == task]
            summary[f"{base_model} {task}"] = {
                "score": HEADLINE[task],
                **{
                    name: spread([r["scores"][name][HEADLINE[task]] for r in chosen])
                    for name in TEST_SETS
                },
            }
    return {
        "note": "raw predictions of every recorded run, without the decision threshold",
        **_header(test_sets),
        "summary": summary,
        "runs": runs,
    }


def run_baselines(args: argparse.Namespace) -> dict:
    test_sets = load_test_sets(os.environ.get("HF_TOKEN"))
    report = {"regex": {name: patterns.evaluate(rows) for name, rows in test_sets.items()}}
    try:
        from mlinzi import presidio_baseline

        analyzer = presidio_baseline.build_analyzer()
    except ImportError:
        report["presidio"] = "not run: install the baselines extra and en_core_web_lg"
    else:
        report["presidio"] = {
            name: presidio_baseline.evaluate(rows, analyzer) for name, rows in test_sets.items()
        }
    return {**_header(test_sets), **report}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("tool", "the chosen models with the threshold and rules, on both test sets"),
        ("runs", "all 20 recorded runs on their raw predictions"),
        ("baselines", "the regex and Presidio baselines on both test sets"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--out", type=Path, required=True, help="where to save (.json)")
    args = parser.parse_args(argv)
    run = {"tool": run_tool, "runs": run_runs, "baselines": run_baselines}[args.command]
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
