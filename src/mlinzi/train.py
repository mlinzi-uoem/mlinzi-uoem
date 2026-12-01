"""Fine-tune a model on the MLINZI-UoEm dataset.

Two tasks are trained separately:

- ``tokens``: word-level labeling, which marks sensitive words such as names,
  admission numbers and phone numbers (labels from the labeling guide, in
  B-/I- form so neighboring details stay apart);
- ``document``: whole-text labeling, which tells exam content and confidential
  documents apart from ordinary text.

Run on a GPU, for example in Colab::

    python -m mlinzi.train --task tokens --base-model Davlan/afro-xlmr-base \\
        --dataset mlinzi-uoem/mlinzi-data --revision v1.0 \\
        --train-file v1.0/train.jsonl --eval-file v1.0/validation.jsonl \\
        --push-to mlinzi-uoem/mlinzi-afroxlmr-tokens --results results/afroxlmr-tokens-v1.0.json

The Hugging Face token is read from the ``HF_TOKEN`` environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from mlinzi.patterns import ALL_LABELS, _commit, _prf

TOKEN_LABELS = ["O"] + [f"{prefix}-{label}" for label in ALL_LABELS for prefix in ("B", "I")]
DOC_LABELS = ["NONE", "EXAM_CONTENT", "CONFIDENTIAL_INTERNAL"]


def char_spans(example: dict) -> list[tuple[int, int, str]]:
    """Character positions of each labeled detail, for every place it appears.

    Where two details overlap, such as a grade "18" inside "18@example.com", the
    longer one is kept and the shorter one is dropped at that place.
    """
    found = []
    for value, label in example["spans"]:
        for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", example["text"]):
            found.append((m.start(), m.end(), label))
    spans: list[tuple[int, int, str]] = []
    for span in sorted(found, key=lambda s: (s[0] - s[1], s[0])):
        if all(span[1] <= kept[0] or span[0] >= kept[1] for kept in spans):
            spans.append(span)
    return sorted(spans)


def bio_labels(
    offsets: list[tuple[int, int]], spans: list[tuple[int, int, str]]
) -> list[str | None]:
    """A B-/I-/O label for each token, or None for special tokens.

    A token belongs to the detail it overlaps most, so a token such as "(18)"
    that joins the grade "18" with punctuation is still marked. The first token
    of each detail gets B-, the rest I-.
    """
    labels: list[str | None] = []
    previous_span = None
    for start, end in offsets:
        if start == end:
            labels.append(None)
            previous_span = None
            continue
        overlap, span = max(
            ((min(end, s[1]) - max(start, s[0]), s) for s in spans),
            default=(0, None),
        )
        if overlap <= 0:
            span = None
            labels.append("O")
        else:
            labels.append(("I-" if span == previous_span else "B-") + span[2])
        previous_span = span
    return labels


def encode_tokens(tokenizer, example: dict, max_length: int = 256) -> dict:
    """Tokenize a text and label each token.

    A detail cut off by the length limit is left out of training and scoring
    (label -100), so the model is not taught that part of a name is a whole name.
    """
    enc = tokenizer(
        example["text"], truncation=True, max_length=max_length, return_offsets_mapping=True
    )
    offsets = enc.pop("offset_mapping")
    spans = char_spans(example)
    labels = bio_labels(offsets, spans)
    kept_end = max((end for start, end in offsets if start != end), default=0)
    for start, end, _ in spans:
        if start < kept_end < end:
            for i, (t_start, t_end) in enumerate(offsets):
                if t_start != t_end and t_start < end and t_end > start:
                    labels[i] = None
    label_ids = TOKEN_LABELS.index
    enc["labels"] = [-100 if x is None else label_ids(x) for x in labels]
    return dict(enc)


def encode_document(tokenizer, example: dict, max_length: int = 256) -> dict:
    enc = tokenizer(example["text"], truncation=True, max_length=max_length)
    enc["labels"] = DOC_LABELS.index(example["doc_label"])
    return dict(enc)


def details(labels: list[str]) -> set[tuple[int, int, str]]:
    """Each detail in a BIO label sequence as (first token, end token, label).

    An I- label that does not continue a detail of the same kind starts a new one.
    """
    found, start, kind = set(), None, None
    for i, label in enumerate([*labels, "O"]):
        prefix, _, name = label.partition("-")
        if start is not None and (prefix != "I" or name != kind):
            found.add((start, i, kind))
            start = kind = None
        if prefix in ("B", "I") and start is None:
            start, kind = i, name
    return found


def token_metrics(predictions, label_ids) -> dict[str, float]:
    """Scores for word-level labeling.

    ``detail_*`` counts a detail as found only when its exact tokens and kind
    match, which is what redaction needs. ``token_*`` scores each token that
    belongs to a detail, so it also gives credit for partly found details.
    Tokens labeled -100 (special tokens, padding, cut-off details) are skipped.
    """
    tp = fp = fn = 0
    found = predicted = expected = 0
    for pred_row, gold_row in zip(predictions, label_ids, strict=True):
        keep = [(p, g) for p, g in zip(pred_row, gold_row, strict=True) if g != -100]
        for p, g in keep:
            if g != 0 and p == g:
                tp += 1
            else:
                fp += p != 0
                fn += g != 0
        pred_details = details([TOKEN_LABELS[p] for p, _ in keep])
        gold_details = details([TOKEN_LABELS[g] for _, g in keep])
        found += len(pred_details & gold_details)
        predicted += len(pred_details)
        expected += len(gold_details)
    detail = _prf(found, predicted - found, expected - found)
    token = _prf(tp, fp, fn)
    return {f"detail_{k}": v for k, v in detail.items()} | {
        f"token_{k}": v for k, v in token.items()
    }


def document_metrics(predictions, label_ids) -> dict:
    result = {
        "accuracy": round(
            sum(int(p == g) for p, g in zip(predictions, label_ids, strict=True)) / len(label_ids),
            4,
        )
    }
    for i, name in enumerate(DOC_LABELS):
        tp = sum(1 for p, g in zip(predictions, label_ids, strict=True) if p == i and g == i)
        fp = sum(1 for p, g in zip(predictions, label_ids, strict=True) if p == i and g != i)
        fn = sum(1 for p, g in zip(predictions, label_ids, strict=True) if p != i and g == i)
        result[name] = _prf(tp, fp, fn)
    return result


def upload_model(api, model, tokenizer, repo_id: str, branch: str, message: str) -> str:
    """Save the model and tokenizer together and upload them in one commit.

    Returns that commit's id. One commit means the id names exactly this
    model and tokenizer, even if something else is pushed to the branch
    before or after.
    """
    from huggingface_hub import CommitOperationAdd

    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        files = sorted(path for path in Path(folder).rglob("*") if path.is_file())
        operations = [
            CommitOperationAdd(
                path_in_repo=path.relative_to(folder).as_posix(), path_or_fileobj=str(path)
            )
            for path in files
        ]
        commit = api.create_commit(
            repo_id, operations=operations, commit_message=message, revision=branch
        )
    return commit.oid


def load_rows(dataset: str, revision: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, filename, repo_type="dataset", revision=revision)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train(args: argparse.Namespace) -> dict:
    import numpy as np
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from mlinzi.split import split

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("No GPU found. Use a GPU runtime, or add --allow-cpu to train anyway.")

    if args.push_branch is not None and not args.push_to:
        raise SystemExit("--push-branch needs --push-to.")
    push_branch = args.push_branch or "main"
    if args.push_to:
        # create_repo ignores private=True when the repository already exists.
        api = HfApi()
        api.create_repo(args.push_to, private=True, exist_ok=True)
        if not api.model_info(args.push_to).private:
            raise SystemExit(f"{args.push_to} is public. Make it private or choose another name.")
        if push_branch != "main":
            api.create_branch(args.push_to, branch=push_branch, exist_ok=True)

    # Read every file from the same dataset commit, and record it.
    dataset_commit = HfApi().dataset_info(args.dataset, revision=args.revision).sha
    if args.dataset_commit and dataset_commit != args.dataset_commit:
        raise SystemExit(
            f"{args.revision} now points to {dataset_commit}, not {args.dataset_commit}. "
            "Runs meant to be compared must use the same data."
        )
    rows = load_rows(args.dataset, dataset_commit, args.train_file)
    if args.limit:
        rows = rows[: args.limit]
    if args.eval_file:
        train_rows, eval_rows = rows, load_rows(args.dataset, dataset_commit, args.eval_file)
    else:
        parts = split(rows, validation=0.15, test=0.0, seed=args.seed)
        train_rows, eval_rows = parts["train"], parts["validation"]
    if not train_rows or not eval_rows:
        raise SystemExit(
            f"{len(train_rows)} training and {len(eval_rows)} validation examples. "
            "Use more examples (examples from one template stay in one set) or give --eval-file."
        )

    # Seed before the model is built, so its new classification layer starts the same.
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if args.task == "tokens":
        labels = TOKEN_LABELS
        model = AutoModelForTokenClassification.from_pretrained(
            args.base_model,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={x: i for i, x in enumerate(labels)},
        )
        encode = encode_tokens
        collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

        def compute_metrics(p):
            return token_metrics(np.argmax(p.predictions, axis=-1), p.label_ids)
    else:
        labels = DOC_LABELS
        model = AutoModelForSequenceClassification.from_pretrained(
            args.base_model,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={x: i for i, x in enumerate(labels)},
        )
        encode = encode_document
        collator = DataCollatorWithPadding(tokenizer=tokenizer)

        def compute_metrics(p):
            return document_metrics(
                np.argmax(p.predictions, axis=-1).tolist(), p.label_ids.tolist()
            )

    columns = ["input_ids", "attention_mask", "labels"]
    train_ds = Dataset.from_list([encode(tokenizer, r) for r in train_rows]).select_columns(columns)
    eval_ds = Dataset.from_list([encode(tokenizer, r) for r in eval_rows]).select_columns(columns)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=0.01,
        eval_strategy="epoch" if args.max_steps < 0 else "steps",
        eval_steps=None if args.max_steps < 0 else args.max_steps,
        save_strategy="no",
        logging_steps=10,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()

    model_commit = None
    if args.push_to:
        model_commit = upload_model(
            HfApi(),
            trainer.model,
            tokenizer,
            args.push_to,
            push_branch,
            f"Upload model and tokenizer trained with seed {args.seed}",
        )

    return {
        "task": args.task,
        "base_model": args.base_model,
        "dataset": args.dataset,
        "dataset_revision": args.revision,
        "dataset_commit": dataset_commit,
        "train_file": args.train_file,
        "eval_file": args.eval_file or "15% of the training file, split by template",
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "train_languages": dict(Counter(r["lang"] for r in train_rows)),
        "settings": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "fp16": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        },
        "pushed_to": args.push_to,
        "pushed_branch": push_branch if args.push_to else None,
        "model_commit": model_commit,
        "code_commit": _commit(),
        "date": date.today().isoformat(),
        "metrics": {k: v for k, v in metrics.items() if not k.startswith("eval_runtime")},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["tokens", "document"], required=True)
    parser.add_argument("--base-model", required=True, help="such as Davlan/afro-xlmr-base")
    parser.add_argument("--dataset", default="mlinzi-uoem/mlinzi-data")
    parser.add_argument("--revision", required=True, help="dataset tag, such as v1.0")
    parser.add_argument(
        "--dataset-commit", help="stop unless --revision still points to this dataset commit"
    )
    parser.add_argument("--train-file", required=True, help="path inside the dataset repository")
    parser.add_argument("--eval-file", help="path inside the dataset repository")
    parser.add_argument("--limit", type=int, help="use only this many training examples")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many steps")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true", help="train even without a GPU")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--push-to", help="private model repository, such as mlinzi-uoem/mlinzi-test"
    )
    parser.add_argument(
        "--push-branch",
        help="branch of the --push-to repository to save the model to, created if missing "
        "(default: main)",
    )
    parser.add_argument("--results", type=Path, required=True, help="where to save results (.json)")
    args = parser.parse_args(argv)

    if not os.environ.get("HF_TOKEN"):
        parser.error("set HF_TOKEN first")
    result = train(args)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved to {args.results}")


if __name__ == "__main__":
    main()
