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
from collections import Counter
from datetime import date
from pathlib import Path

from mlinzi.patterns import ALL_LABELS, _commit, _prf

TOKEN_LABELS = ["O"] + [f"{prefix}-{label}" for label in ALL_LABELS for prefix in ("B", "I")]
DOC_LABELS = ["NONE", "EXAM_CONTENT", "CONFIDENTIAL_INTERNAL"]


def char_spans(example: dict) -> list[tuple[int, int, str]]:
    """Character positions of each labeled detail, for every place it appears."""
    spans = []
    for value, label in example["spans"]:
        for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", example["text"]):
            spans.append((m.start(), m.end(), label))
    return sorted(spans)


def bio_labels(
    offsets: list[tuple[int, int]], spans: list[tuple[int, int, str]]
) -> list[str | None]:
    """A B-/I-/O label for each token, or None for special tokens.

    A token belongs to a detail if it starts inside it. The first token of each
    detail gets B-, the rest I-.
    """
    labels: list[str | None] = []
    previous_span = None
    for start, end in offsets:
        if start == end:
            labels.append(None)
            previous_span = None
            continue
        span = next((s for s in spans if s[0] <= start < s[1]), None)
        if span is None:
            labels.append("O")
        else:
            labels.append(("I-" if span == previous_span else "B-") + span[2])
        previous_span = span
    return labels


def encode_tokens(tokenizer, example: dict, max_length: int = 256) -> dict:
    enc = tokenizer(
        example["text"], truncation=True, max_length=max_length, return_offsets_mapping=True
    )
    label_ids = TOKEN_LABELS.index
    labels = bio_labels(enc.pop("offset_mapping"), char_spans(example))
    enc["labels"] = [-100 if x is None else label_ids(x) for x in labels]
    return dict(enc)


def encode_document(tokenizer, example: dict, max_length: int = 256) -> dict:
    enc = tokenizer(example["text"], truncation=True, max_length=max_length)
    enc["labels"] = DOC_LABELS.index(example["doc_label"])
    return dict(enc)


def token_metrics(predictions, label_ids) -> dict[str, float]:
    """Precision, recall and F1 over tokens that belong to a sensitive detail."""
    tp = fp = fn = 0
    for pred_row, gold_row in zip(predictions, label_ids, strict=True):
        for p, g in zip(pred_row, gold_row, strict=True):
            if g == -100:
                continue
            if g != 0 and p == g:
                tp += 1
            else:
                fp += p != 0
                fn += g != 0
    return _prf(tp, fp, fn)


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


def load_rows(dataset: str, revision: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, filename, repo_type="dataset", revision=revision)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train(args: argparse.Namespace) -> dict:
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    from mlinzi.split import split

    rows = load_rows(args.dataset, args.revision, args.train_file)
    if args.limit:
        rows = rows[: args.limit]
    if args.eval_file:
        train_rows, eval_rows = rows, load_rows(args.dataset, args.revision, args.eval_file)
    else:
        parts = split(rows, validation=0.15, test=0.0, seed=args.seed)
        train_rows, eval_rows = parts["train"], parts["validation"]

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

    if args.push_to:
        from huggingface_hub import create_repo

        create_repo(args.push_to, private=True, exist_ok=True)
        trainer.model.push_to_hub(args.push_to, private=True, commit_message="Upload trained model")
        tokenizer.push_to_hub(args.push_to, private=True, commit_message="Upload tokenizer")

    return {
        "task": args.task,
        "base_model": args.base_model,
        "dataset": args.dataset,
        "dataset_revision": args.revision,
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
    parser.add_argument("--train-file", required=True, help="path inside the dataset repository")
    parser.add_argument("--eval-file", help="path inside the dataset repository")
    parser.add_argument("--limit", type=int, help="use only this many training examples")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many steps")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--push-to", help="private model repository, such as mlinzi-uoem/mlinzi-test"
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
