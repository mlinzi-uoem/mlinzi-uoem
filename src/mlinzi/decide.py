"""Turn model and pattern outputs into Allow, Redact or Block.

Follows docs/decision-rules.md: the rules, the risk score, redaction with
numbered placeholders, reasons, and the way the risk threshold is chosen on
the validation set.

To tune the threshold with the chosen models on the v1.0 validation set, from
the repository root (needs the ``train`` extras and ``HF_TOKEN``)::

    python -m mlinzi.decide tune --out results/threshold-v1.0.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from mlinzi import patterns
from mlinzi.patterns import _commit

#: The models chosen in docs/model-choice.md, loaded by exact commit.
CHOSEN_MODELS = {
    "tokens": ("mlinzi-uoem/mlinzi-afroxlmr-tokens", "ff12898a6d7209acaafb8488f99307300caea7df"),
    "document": (
        "mlinzi-uoem/mlinzi-afroxlmr-document",
        "55961f37d7695bee54742bc6897868a1a8c7abc9",
    ),
}
#: The only data the threshold is tuned on: the v1.0 validation set, at the
#: dataset commit tagged v1.0. Test sets can never be read by tuning.
DATASET = "mlinzi-uoem/mlinzi-data"
DATASET_REVISION = "v1.0"
DATASET_COMMIT = "f35d26bfed9328a13abc053a7e2341d9bc802e3a"
VALIDATION_FILE = "v1.0/validation.jsonl"
#: The longest input the models were trained to read, in tokens.
MAX_TOKENS = 256
#: The risk threshold chosen by the team on the v1.0 validation set; see
#: "Chosen threshold" in docs/decision-rules.md and results/threshold-v1.0.json.
CHOSEN_THRESHOLD = 0.5
#: Thresholds scored when tuning, from least to most blocking.
THRESHOLDS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)
#: Highest share of texts that should be allowed that may be blocked.
MAX_FALSE_BLOCK_RATE = 0.05
BLOCK_LABELS = ("EXAM_CONTENT", "CONFIDENTIAL_INTERNAL")

PLACEHOLDER_NAMES = {
    "STUDENT_NAME": "STUDENT NAME",
    "STAFF_NAME": "STAFF NAME",
    "STUDENT_ID": "STUDENT ID",
    "PHONE": "PHONE",
    "EMAIL": "EMAIL",
    "NATIONAL_ID": "NATIONAL ID",
    "GRADE": "GRADE",
}
CATEGORY_PHRASES = {
    "STUDENT_NAME": "student names",
    "STAFF_NAME": "staff names",
    "STUDENT_ID": "admission numbers",
    "PHONE": "phone numbers",
    "EMAIL": "email addresses",
    "NATIONAL_ID": "national ID numbers",
    "GRADE": "grades",
}
REASONS = {
    "too_long": (
        "This text is too long to check fully. Please shorten it or check it before sharing."
    ),
    "EXAM_CONTENT": "The text appears to contain examination material that has not been released.",
    "CONFIDENTIAL_INTERNAL": "The text appears to be a confidential internal document.",
    "uncertain": "The tool is not sure this text is safe to share. Please check it before sharing.",
    "allow": "No sensitive details found.",
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


@dataclass
class ModelOutputs:
    """What the two models said about one text."""

    doc_probs: dict[str, float]
    #: Character offsets of each real token (no special tokens or padding).
    offsets: list[tuple[int, int]] = field(default_factory=list)
    #: The word-level label predicted for each token, such as "B-PHONE" or "O".
    token_labels: list[str] = field(default_factory=list)
    #: The word-level model's probability that each token is not a detail.
    p_outside: list[float] = field(default_factory=list)
    too_long: bool = False


@dataclass
class Result:
    decision: str
    reason: str
    text: str
    spans: list[Span]
    risk: float | None
    rule: str


def spans_from_tokens(offsets: list[tuple[int, int]], labels: list[str]) -> list[Span]:
    """Join B-/I- token labels into details with character positions.

    An I- label that does not continue a detail of the same kind starts a new one.
    """
    spans: list[Span] = []
    start = end = kind = None
    for (t_start, t_end), label in zip(offsets, labels, strict=True):
        prefix, _, name = label.partition("-")
        if start is not None and (prefix != "I" or name != kind):
            spans.append(Span(start, end, kind))
            start = kind = None
        if prefix in ("B", "I"):
            if start is None:
                start, kind = t_start, name
            end = t_end
    if start is not None:
        spans.append(Span(start, end, kind))
    return spans


def widen_to_words(text: str, span: Span) -> Span:
    """Widen a detail whose edge cuts through a word to cover the whole word.

    An edge that already falls between a word and punctuation or space is left
    as it is, so neighboring words are not swallowed.
    """
    start, end = span.start, span.end
    if 0 < start < len(text) and text[start - 1].isalnum() and text[start].isalnum():
        while start > 0 and text[start - 1].isalnum():
            start -= 1
    if 0 < end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        while end < len(text) and text[end].isalnum():
            end += 1
    return Span(start, end, span.label)


def merge(spans: list[Span], text: str | None = None) -> list[Span]:
    """Combine overlapping details so that no part of any is left visible.

    With ``text``, each detail is first widened to whole words. The longest
    detail as found, before widening, sets the kind of the merged detail.
    """
    pairs = [(widen_to_words(text, s) if text is not None else s, s) for s in spans]
    groups: list[list[tuple[Span, Span]]] = []
    for pair in sorted(pairs, key=lambda p: (p[0].start, -p[0].end)):
        if groups and pair[0].start < max(w.end for w, _ in groups[-1]):
            groups[-1].append(pair)
        else:
            groups.append([pair])
    result = []
    for group in groups:
        _, longest = max(group, key=lambda p: (p[1].end - p[1].start, -p[1].start))
        start = min(w.start for w, _ in group)
        result.append(Span(start, max(w.end for w, _ in group), longest.label))
    return result


def every_match(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    """Matches starting at every position, including matches that overlap.

    ``finditer`` skips a match that overlaps an earlier one, which would leave
    part of a detail visible. Trying each start position finds all of them.
    """
    found = (pattern.match(text, start) for start in range(len(text)))
    return [m for m in found if m and m.end() > m.start()]


def pattern_spans(text: str) -> list[Span]:
    """Every pattern match, including matches that overlap, so merging can
    cover all of them."""
    return [
        Span(m.start(), m.end(), label)
        for label, pattern in patterns.PATTERNS.items()
        for m in every_match(pattern, text)
    ]


def redact(text: str, spans: list[Span]) -> str:
    """Replace each detail with a numbered placeholder by kind. The same value
    of the same kind gets the same placeholder; numbers follow the order of
    first appearance."""
    numbers: dict[tuple[str, str], int] = {}
    counts: dict[str, int] = {}
    placeholders = []
    for span in sorted(spans, key=lambda s: s.start):
        key = (span.label, text[span.start : span.end])
        if key not in numbers:
            counts[span.label] = counts.get(span.label, 0) + 1
            numbers[key] = counts[span.label]
        placeholders.append((span, f"[{PLACEHOLDER_NAMES[span.label]} {numbers[key]}]"))
    for span, placeholder in reversed(placeholders):
        text = text[: span.start] + placeholder + text[span.end :]
    return text


def redact_reason(spans: list[Span]) -> str:
    kinds = [k for k in CATEGORY_PHRASES if any(s.label == k for s in spans)]
    phrases = [CATEGORY_PHRASES[k] for k in kinds]
    listed = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return f"The text contains {listed}, which have been replaced with placeholders."


def _covered(start: int, end: int, spans: list[Span]) -> bool:
    return all(any(s.start <= i < s.end for s in spans) for i in range(start, end))


def risk_score(outputs: ModelOutputs, spans: list[Span]) -> float:
    """The larger of document risk and miss risk (docs/decision-rules.md).

    A token counts toward miss risk unless every one of its characters is
    redacted, so a partly visible token still counts.
    """
    doc_risk = sum(outputs.doc_probs.get(label, 0.0) for label in BLOCK_LABELS)
    miss_risk = max(
        (
            1.0 - p
            for (t_start, t_end), p in zip(outputs.offsets, outputs.p_outside, strict=True)
            if not _covered(t_start, t_end, spans)
        ),
        default=0.0,
    )
    return max(doc_risk, miss_risk)


def decide(text: str, outputs: ModelOutputs, threshold: float | None) -> Result:
    """Apply the rules in order. ``threshold=None`` turns rule 3 off."""
    if outputs.too_long:
        return Result("Block", REASONS["too_long"], text, [], None, "too_long")
    doc_label = max(outputs.doc_probs, key=outputs.doc_probs.get)
    if doc_label in BLOCK_LABELS:
        return Result("Block", REASONS[doc_label], text, [], None, "document")
    found = spans_from_tokens(outputs.offsets, outputs.token_labels) + pattern_spans(text)
    spans = merge(found, text)
    risk = risk_score(outputs, spans)
    if threshold is not None and risk >= threshold:
        return Result("Block", REASONS["uncertain"], text, spans, risk, "uncertain")
    if spans:
        return Result("Redact", redact_reason(spans), redact(text, spans), spans, risk, "details")
    return Result("Allow", REASONS["allow"], text, [], risk, "allow")


def gold_occurrences(row: dict) -> list[tuple[int, int]]:
    """Every place a labeled detail appears as a whole word, including places
    where two labeled details overlap, so a partly visible detail is a leak."""
    return [
        (m.start(), m.end())
        for value, _ in row["spans"]
        for m in every_match(re.compile(rf"(?<!\w){re.escape(value)}(?!\w)"), row["text"])
    ]


def score(rows: list[dict], outputs: dict[str, ModelOutputs], threshold: float | None) -> dict:
    """Count the outcomes in docs/decision-rules.md for one threshold."""
    counts = dict.fromkeys(
        (
            "unsafe_forwards",
            "leak_texts",
            "leaked_details",
            "false_blocks",
            "over_blocks",
            "over_redactions",
        ),
        0,
    )
    decisions: dict[str, dict[str, int]] = {}
    for row in rows:
        result = decide(row["text"], outputs[row["id"]], threshold)
        gold, got = row["decision"], result.decision
        decisions.setdefault(gold, {}).setdefault(got, 0)
        decisions[gold][got] += 1
        if got == "Block":
            counts["false_blocks"] += gold == "Allow"
            counts["over_blocks"] += gold == "Redact"
            continue
        if gold == "Block" or (gold == "Redact" and got == "Allow"):
            counts["unsafe_forwards"] += 1
        gold_spans = gold_occurrences(row)
        leaked = [(s, e) for s, e in gold_spans if not _covered(s, e, result.spans)]
        counts["leaked_details"] += len(leaked)
        counts["leak_texts"] += bool(leaked)
        counts["over_redactions"] += sum(
            not any(x.start < e and s < x.end for s, e in gold_spans) for x in result.spans
        )
    allow_total = sum(r["decision"] == "Allow" for r in rows)
    counts["allow_total"] = allow_total
    # Rounded for reporting only; the threshold rule compares the counts.
    counts["false_block_rate"] = (
        round(counts["false_blocks"] / allow_total, 4) if allow_total else None
    )
    return {"threshold": threshold, **counts, "decisions": decisions}


def choose_threshold(rows: list[dict], outputs: dict[str, ModelOutputs]) -> dict:
    """Score every threshold and pick one by the rule in docs/decision-rules.md."""
    if not any(r["decision"] == "Allow" for r in rows):
        raise ValueError("Tuning needs validation texts that should be allowed.")
    table = [score(rows, outputs, None)] + [score(rows, outputs, t) for t in THRESHOLDS]
    meets = [
        row
        for row in table[1:]
        if row["unsafe_forwards"] == 0
        and row["leak_texts"] == 0
        and row["false_blocks"] <= MAX_FALSE_BLOCK_RATE * row["allow_total"]
    ]
    chosen = max(meets, key=lambda row: row["threshold"]) if meets else None
    return {"chosen_threshold": chosen["threshold"] if chosen else None, "table": table}


class Detector:
    """Runs the two chosen models on a text."""

    def __init__(self, models: dict = CHOSEN_MODELS, token: str | None = None):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoModelForTokenClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        loaded = {}
        for task, model_class in (
            ("tokens", AutoModelForTokenClassification),
            ("document", AutoModelForSequenceClassification),
        ):
            repo, commit = models[task]
            tokenizer = AutoTokenizer.from_pretrained(repo, revision=commit, token=token)
            model = model_class.from_pretrained(repo, revision=commit, token=token)
            loaded[task] = (tokenizer, model.to(self.device).eval())
        self.models = loaded

    def _run(self, task: str, text: str):
        tokenizer, model = self.models[task]
        enc = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > MAX_TOKENS:
            return None
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        with self.torch.inference_mode():
            logits = model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        return offsets, logits.softmax(-1).cpu(), model.config.id2label

    def __call__(self, text: str) -> ModelOutputs:
        tokens = self._run("tokens", text)
        document = self._run("document", text)
        if tokens is None or document is None:
            return ModelOutputs(doc_probs={}, too_long=True)
        _, doc_probs, doc_names = document
        offsets, probs, names = tokens
        outside = next(i for i, name in names.items() if name == "O")
        keep = [i for i, (start, end) in enumerate(offsets) if start != end]
        return ModelOutputs(
            doc_probs={doc_names[i]: float(p) for i, p in enumerate(doc_probs)},
            offsets=[offsets[i] for i in keep],
            token_labels=[names[int(probs[i].argmax())] for i in keep],
            p_outside=[float(probs[i][outside]) for i in keep],
        )


def tune(args: argparse.Namespace) -> dict:
    """Score the thresholds on the v1.0 validation set with the chosen models."""
    from huggingface_hub import HfApi

    from mlinzi.train import load_rows

    token = os.environ.get("HF_TOKEN")
    tagged = HfApi().dataset_info(DATASET, revision=DATASET_REVISION, token=token).sha
    if tagged != DATASET_COMMIT:
        raise SystemExit(f"{DATASET_REVISION} now points to {tagged}, not {DATASET_COMMIT}.")
    rows = load_rows(DATASET, DATASET_COMMIT, VALIDATION_FILE)
    detector = Detector(token=token)
    outputs = {row["id"]: detector(row["text"]) for row in rows}
    choice = choose_threshold(rows, outputs)
    return {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_commit": DATASET_COMMIT,
        "file": VALIDATION_FILE,
        "examples": len(rows),
        "models": {task: {"repo": r, "commit": c} for task, (r, c) in CHOSEN_MODELS.items()},
        "rule": "highest threshold with no unsafe forwards, no leaks and at most "
        f"{MAX_FALSE_BLOCK_RATE:.0%} of texts that should be allowed blocked",
        **choice,
        "code_commit": _commit(),
        "date": date.today().isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("tune", help="score the thresholds on the v1.0 validation set")
    t.add_argument("--out", type=Path, required=True, help="where to save the results (.json)")
    args = parser.parse_args(argv)
    result = tune(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in result["table"]:
        keys = ("unsafe_forwards", "leak_texts", "false_blocks", "over_blocks", "over_redactions")
        print(row["threshold"], {k: row[k] for k in keys})
    print("Chosen threshold:", result["chosen_threshold"], f"(saved to {args.out})")


if __name__ == "__main__":
    main()
