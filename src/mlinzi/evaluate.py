"""The final evaluation, run once, by the rules in docs/model-choice.md.

Three parts, each saved to its own file under results/final/:

- ``tool``: the chosen models with the chosen threshold and the decision rules,
  on both test sets. This is how the tool performs.
- ``runs``: all 20 recorded training runs (5 seeds x 2 base models x 2 tasks)
  on their raw predictions, without the threshold, so no run is favored by
  tuning. This compares AfroXLMR-base and XLM-R-base.
- ``baselines``: the regular expressions in mlinzi.patterns and Microsoft
  Presidio, on both test sets.

Each part checks everything it needs before it opens a test set: the models
exist at their commits, the hand-written set is still private, Presidio is
installed, and, for ``runs``, that scoring each run on the validation set
reproduces the scores recorded when it was trained. A part refuses to replace
a saved result unless given ``--overwrite``, so a rerun is never silent.

The hand-written set is private, so no result file holds a message or a
detail: mistakes are listed by example id only. A failure is reported by its
error type only, since an error message could quote a test message.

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
    VALIDATION_FILE,
    Detector,
    Span,
    _covered,
    decide,
    every_match,
    gold_occurrences,
    score,
)
from mlinzi.patterns import _commit

HANDWRITTEN = "mlinzi-uoem/mlinzi-test-handwritten"
#: The two test sets, each pinned to an exact commit.
TEST_SETS = {
    "v1.0-test": (DATASET, DATASET_COMMIT, "v1.0/test.jsonl"),
    "handwritten": (HANDWRITTEN, "7b2405d1841323863b2627780d6253a978f5ff2c", "test.jsonl"),
}
RUNS = Path("results/v1.0")
EXPECTED_RUNS = 20
LANGUAGES = ("en", "sw", "mixed")
#: The evaluation batch size the recorded runs were scored with.
BATCH_SIZE = 16


def _rows(dataset: str, commit: str, filename: str, token: str | None) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, filename, repo_type="dataset", revision=commit, token=token)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_test_sets(token: str | None) -> dict[str, list[dict]]:
    """Both test sets, after checking the v1.0 tag and that the hand-written
    set is still private."""
    from huggingface_hub import HfApi

    api = HfApi()
    tagged = api.dataset_info(DATASET, revision=DATASET_REVISION, token=token).sha
    if tagged != DATASET_COMMIT:
        raise SystemExit(f"{DATASET_REVISION} now points to {tagged}, not {DATASET_COMMIT}.")
    if not api.dataset_info(HANDWRITTEN, token=token).private:
        raise SystemExit(f"{HANDWRITTEN} is public. It must stay private until it is released.")
    return {name: _rows(*where, token=token) for name, where in TEST_SETS.items()}


def check_models(models: list[tuple[str, str]], token: str | None) -> None:
    """Stop before any test set is opened if a model is missing at its commit."""
    from huggingface_hub import HfApi

    api = HfApi()
    for repo, commit in models:
        if api.model_info(repo, revision=commit, token=token).sha != commit:
            raise SystemExit(f"{repo} has no commit {commit}.")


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


def labeled_occurrences(row: dict) -> list[tuple[int, int, str]]:
    """Every place a labeled detail appears, with its label: the same places
    as decide.gold_occurrences(), which the counts in score() use."""
    return [
        (m.start(), m.end(), label)
        for value, label in row["spans"]
        for m in every_match(re.compile(rf"(?<!\w){re.escape(value)}(?!\w)"), row["text"])
    ]


def visible_details(rows: list[dict], hidden: dict[str, list[Span] | None]) -> dict:
    """The same measure for every method: how many places where a labeled
    detail appears would still be visible, in full or in part, in what is
    sent on. ``hidden`` gives the spans each method hides for each example,
    or None when the whole text is blocked, so nothing is sent."""
    total = visible = 0
    for row in rows:
        places = labeled_occurrences(row)
        total += len(places)
        spans = hidden[row["id"]]
        if spans is not None:
            visible += sum(not _covered(start, end, spans) for start, end, _ in places)
    return {
        "details": total,
        "left_visible": visible,
        "left_visible_share": round(visible / total, 4) if total else None,
    }


def tool_report(rows: list[dict], outputs: dict, threshold: float | None) -> dict:
    """How the tool does on one test set: overall, by language, for each kind
    of blocked content, and which examples it got wrong (by id only)."""
    results = {row["id"]: decide(row["text"], outputs[row["id"]], threshold) for row in rows}
    hidden = {i: None if r.decision == "Block" else r.spans for i, r in results.items()}

    def summary(subset: list[dict]) -> dict:
        counts = score(subset, outputs, threshold)
        pairs = [(r["decision"], results[r["id"]].decision) for r in subset]
        return {
            "examples": len(subset),
            **decision_summary(pairs),
            **{k: v for k, v in counts.items() if k not in ("threshold", "decisions")},
            "same_measure_for_all_methods": visible_details(subset, hidden),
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
        leaked, over_redacted = [], 0
        if result.decision != "Block":
            places = labeled_occurrences(row)
            leaked = sorted(
                label for start, end, label in places if not _covered(start, end, result.spans)
            )
            # The same count as over_redactions in decide.score().
            gold = gold_occurrences(row)
            over_redacted = sum(
                not any(x.start < end and start < x.end for start, end in gold)
                for x in result.spans
            )
        if result.decision != row["decision"] or leaked or over_redacted:
            mistakes.append(
                {
                    "id": row["id"],
                    "lang": row["lang"],
                    "expected": row["decision"],
                    "got": result.decision,
                    "rule": result.rule,
                    "leaked": leaked,
                    "over_redacted": over_redacted,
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
    check_models(list(CHOSEN_MODELS.values()), token)
    detector = Detector(token=token)
    test_sets = load_test_sets(token)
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


def predict(model, tokenizer, encoded: list[dict], task: str, batch_size: int = BATCH_SIZE):
    """Predicted and gold label ids for each encoded example, as the Trainer
    computed them when the runs were trained: the same collators, batches of
    16, and, on a GPU, float16 mixed precision."""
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
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"),
        ):
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        predictions += logits.argmax(-1).cpu().tolist()
        gold += labels.tolist()
    return predictions, gold


def macro_f1(predictions: list[int], gold: list[int], n_labels: int) -> float:
    """The unweighted mean of each class's F1, rounded once at the end."""
    scores = []
    for i in range(n_labels):
        tp = sum(p == i and g == i for p, g in zip(predictions, gold, strict=True))
        fp = sum(p == i and g != i for p, g in zip(predictions, gold, strict=True))
        fn = sum(p != i and g == i for p, g in zip(predictions, gold, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return round(statistics.mean(scores), 4)


def spread(values: list[float]) -> dict:
    return {
        "mean": round(statistics.mean(values), 4),
        "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


#: The headline score of each task, used for the mean and spread.
HEADLINE = {"tokens": "detail_f1", "document": "macro_f1"}
#: Recorded validation scores that rescoring must reproduce exactly.
CHECKED = {"tokens": ("detail_f1", "token_f1"), "document": ("accuracy",)}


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
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))]
    if len(records) != EXPECTED_RUNS:
        raise SystemExit(
            f"Expected the {EXPECTED_RUNS} recorded runs in {RUNS}, found {len(records)}."
        )
    check_models([(r["pushed_to"], r["model_commit"]) for r in records], token)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def scores(model, tokenizer, task, rows):
        encode = encode_tokens if task == "tokens" else encode_document
        encoded = [
            {k: v for k, v in encode(tokenizer, r).items() if k != "token_type_ids"} for r in rows
        ]
        predictions, gold = predict(model, tokenizer, encoded, task)
        if task == "tokens":
            return token_metrics(predictions, gold)
        return {
            **document_metrics(predictions, gold),
            "macro_f1": macro_f1(predictions, gold, len(DOC_LABELS)),
        }

    def load(record):
        task, repo, commit = record["task"], record["pushed_to"], record["model_commit"]
        model_class = (
            AutoModelForTokenClassification
            if task == "tokens"
            else AutoModelForSequenceClassification
        )
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=commit, token=token)
        model = model_class.from_pretrained(repo, revision=commit, token=token)
        return tokenizer, model.to(device).eval()

    # Rescore every run on the validation set first. If the recorded scores are
    # not reproduced exactly, stop before the test sets are opened: the
    # prediction loop would not match how the runs were scored. Models are
    # loaded one at a time (20 would not fit in memory) and come from the
    # local cache the second time.
    validation = _rows(DATASET, DATASET_COMMIT, VALIDATION_FILE, token)
    for record in records:
        tokenizer, model = load(record)
        again = scores(model, tokenizer, record["task"], validation)
        del model
        for key in CHECKED[record["task"]]:
            recorded = record["metrics"][f"eval_{key}"]
            if again[key] != recorded:
                raise SystemExit(
                    f"Rescoring {record['pushed_to']} at {record['model_commit'][:7]} on the "
                    f"validation set gives {key} {again[key]}, but {recorded} was recorded."
                )

    test_sets = load_test_sets(token)
    runs = []
    for record in records:
        tokenizer, model = load(record)
        runs.append(
            {
                "base_model": record["base_model"],
                "task": record["task"],
                "seed": record["settings"]["seed"],
                "repo": record["pushed_to"],
                "commit": record["model_commit"],
                "scores": {
                    name: scores(model, tokenizer, record["task"], rows)
                    for name, rows in test_sets.items()
                },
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
        "note": "raw predictions of every recorded run, without the decision threshold; "
        "each run first reproduced its recorded validation scores",
        **_header(test_sets),
        "summary": summary,
        "runs": runs,
    }


def run_baselines(args: argparse.Namespace) -> dict:
    try:
        from mlinzi import presidio_baseline

        analyzer = presidio_baseline.build_analyzer()
    except (ImportError, OSError) as error:
        raise SystemExit(
            f"Presidio is not ready ({type(error).__name__}). Install the baselines extra "
            "and en_core_web_lg."
        ) from None
    test_sets = load_test_sets(os.environ.get("HF_TOKEN"))
    report = {"regex": {}, "presidio": {}}
    for name, rows in test_sets.items():
        regex_hidden = {
            r["id"]: [Span(m.start, m.end, m.label) for m in patterns.find(r["text"])] for r in rows
        }
        presidio_hidden = {
            r["id"]: [Span(*found) for found in presidio_baseline.detect(analyzer, r["text"])]
            for r in rows
        }
        report["regex"][name] = {
            **patterns.evaluate(rows),
            "same_measure_for_all_methods": visible_details(rows, regex_hidden),
        }
        report["presidio"][name] = {
            **presidio_baseline.evaluate(rows, analyzer),
            "same_measure_for_all_methods": visible_details(rows, presidio_hidden),
        }
    return {
        **_header(test_sets),
        "note": "each baseline keeps its own detail scores (see results/README.md); "
        "same_measure_for_all_methods counts, for every method alike, the places where "
        "a labeled detail would still be visible in full or in part",
        **report,
    }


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
        command.add_argument(
            "--overwrite", action="store_true", help="replace a result that is already saved"
        )
    args = parser.parse_args(argv)
    if args.out.exists() and not args.overwrite:
        raise SystemExit(
            f"{args.out} already exists. The evaluation is run once; add --overwrite only "
            "if this run is meant to replace it."
        )
    run = {"tool": run_tool, "runs": run_runs, "baselines": run_baselines}[args.command]
    try:
        result = run(args)
    except SystemExit:
        raise
    except Exception as error:
        # Only the error type: its message could quote a test message.
        raise SystemExit(f"Stopped ({type(error).__name__}).") from None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
