"""Turn the hand-written test workbook into the dataset format, and upload it.

The hand-written messages stay private and unseen until the final evaluation,
so this prints only counts and, for any problem, the row number and what is
wrong. It never prints a message or a detail.

From the repository root, with the ``handwritten`` and ``train`` extras
installed and a Hugging Face token that can write to the private dataset::

    python -m mlinzi.handwritten path/to/mlinzi-test-messages.xlsx
    python -m mlinzi.handwritten path/to/mlinzi-test-messages.xlsx \
        --push-to mlinzi-uoem/mlinzi-test-handwritten

The first command only checks. The second also uploads ``test.jsonl`` in one
commit and prints that commit's id, which the final evaluation pins.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from mlinzi.generate import count_word

LANGUAGES = {"english": "en", "kiswahili": "sw", "mixed": "mixed"}
DECISIONS = {"allow": "Allow", "redact": "Redact", "block": "Block"}
TYPES = {"none": "NONE", "exam": "EXAM_CONTENT", "confidential": "CONFIDENTIAL_INTERNAL"}
KINDS = {
    "student name": "STUDENT_NAME",
    "staff name": "STAFF_NAME",
    "admission number": "STUDENT_ID",
    "phone": "PHONE",
    "email": "EMAIL",
    "national id": "NATIONAL_ID",
    "grade": "GRADE",
}
COLUMNS = {
    "number": "No.",
    "text": "Message",
    "lang": "Language",
    "decision": "Decision",
    "type": "Type",
    "details": "Personal details",
}
FILENAME = "test.jsonl"


def _cell(value) -> str:
    return "" if value is None else str(value).replace("\r\n", "\n").replace("\r", "\n")


def parse_details(cell: str) -> tuple[list[list[str]], list[str]]:
    """Split "detail | kind" lines (or ";"-separated items) into spans, and
    return any problems. Problems never include the detail itself."""
    spans, found = [], []
    items = [item.strip() for line in cell.split("\n") for item in line.split(";")]
    for position, item in enumerate((i for i in items if i), start=1):
        value, bar, kind = item.rpartition("|")
        value, kind = value.strip(), kind.strip().lower()
        if not bar or not value:
            found.append(f'detail {position} is not written as "detail | kind"')
        elif kind not in KINDS:
            found.append(f"detail {position} has an unknown kind")
        else:
            spans.append([value, KINDS[kind]])
    return spans, found


def convert_row(values: dict) -> tuple[dict | None, list[str]]:
    """One workbook row as a dataset example, or None and the problems."""
    text = _cell(values["text"]).strip()
    lang = LANGUAGES.get(_cell(values["lang"]).strip().lower())
    decision = DECISIONS.get(_cell(values["decision"]).strip().lower())
    doc_label = TYPES.get(_cell(values["type"]).strip().lower())
    found = []
    if not text:
        found.append("the message is empty")
    if lang is None:
        found.append("Language is not English, Kiswahili or Mixed")
    if decision is None:
        found.append("Decision is not Allow, Redact or Block")
    if doc_label is None:
        found.append("Type is not None, Exam or Confidential")
    spans, detail_problems = parse_details(_cell(values["details"]))
    found += detail_problems
    for position, (value, _) in enumerate(spans, start=1):
        if text and count_word(value, text) == 0:
            found.append(f"detail {position} is not in the message exactly as written")
    if decision == "Block" and doc_label == "NONE":
        found.append("a Block message needs Type Exam or Confidential")
    if decision in ("Allow", "Redact") and doc_label not in (None, "NONE"):
        found.append(f"an {decision} message needs Type None")
    if decision == "Redact" and not spans and not detail_problems:
        found.append("a Redact message needs at least one personal detail")
    if decision == "Allow" and spans:
        found.append("an Allow message should have no personal details")
    if found:
        return None, found
    return {
        "id": f"hw-{values['number']:03d}",
        "lang": lang,
        "text": text,
        "spans": spans,
        "doc_label": doc_label,
        "decision": decision,
    }, []


def read_workbook(path: Path) -> list[tuple[int, dict]]:
    """The filled-in rows of the Messages sheet, with their row numbers."""
    from openpyxl import load_workbook

    sheet = load_workbook(path, read_only=True, data_only=True)["Messages"]
    rows = sheet.iter_rows(values_only=True)
    header = [_cell(h).strip() for h in next(rows)]
    where = {}
    for key, name in COLUMNS.items():
        matches = [i for i, h in enumerate(header) if h.startswith(name)]
        if len(matches) != 1:
            raise SystemExit(f'The Messages sheet needs one column named "{name}".')
        where[key] = matches[0]
    filled = []
    for row_number, row in enumerate(rows, start=2):
        values = {key: row[i] if i < len(row) else None for key, i in where.items()}
        try:
            values["number"] = int(values["number"])
        except TypeError, ValueError:
            values["number"] = row_number - 1
        if any(_cell(values[k]).strip() for k in ("text", "lang", "decision", "details")):
            filled.append((row_number, values))
    return filled


def convert(rows: list[tuple[int, dict]]) -> tuple[list[dict], list[str]]:
    examples, problems = [], []
    for row_number, values in rows:
        example, found = convert_row(values)
        problems += [f"row {row_number}: {p}" for p in found]
        if example:
            examples.append(example)
    if not rows:
        problems.append("no filled-in rows were found on the Messages sheet")
    ids = Counter(e["id"] for e in examples)
    problems += [f"No. {int(i[3:])} is used more than once" for i, n in ids.items() if n > 1]
    texts = Counter(e["text"] for e in examples)
    problems += [f"{n - 1} message(s) appear twice" for n in texts.values() if n > 1]
    return examples, problems


def summary(examples: list[dict]) -> str:
    """Counts only, so it is safe to share."""
    lines = [f"{len(examples)} messages"]
    for key in ("lang", "decision", "doc_label"):
        counts = Counter(e[key] for e in examples)
        lines.append(f"{key}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    kinds = Counter(label for e in examples for _, label in e["spans"])
    lines.append("details: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    return "\n".join(lines)


def upload(api, examples: list[dict], repo_id: str) -> str:
    """Upload test.jsonl to the private dataset in one commit; return its id."""
    from huggingface_hub import CommitOperationAdd

    if not api.dataset_info(repo_id).private:
        raise SystemExit(f"{repo_id} is public. The hand-written set must stay private.")
    data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    commit = api.create_commit(
        repo_id,
        repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=FILENAME, path_or_fileobj=data.encode())],
        commit_message=f"Add the hand-written test set ({len(examples)} messages)",
    )
    return commit.oid


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--push-to", help="private Hugging Face dataset to upload to")
    args = parser.parse_args(argv)
    examples, problems = convert(read_workbook(args.workbook))
    print(summary(examples))
    if problems:
        print(f"\n{len(problems)} problem(s) to fix in the workbook:")
        print("\n".join(problems))
        sys.exit(1)
    if args.push_to:
        from huggingface_hub import HfApi

        print(f"\nUploaded in commit {upload(HfApi(), examples, args.push_to)}")
    else:
        print("\nNo problems. Add --push-to to upload.")


if __name__ == "__main__":
    main()
