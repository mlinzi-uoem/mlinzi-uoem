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
import os
import re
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


#: Excel stores some characters, such as a carriage return, as "_x000D_".
#: openpyxl can return these escapes as they are, so undo them. A literal
#: "_x0041_" typed in Excel is stored as "_x005F_x0041_" and comes back right.
_EXCEL_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")
#: Values Excel shows when a formula fails.
EXCEL_ERRORS = {
    "#NULL!",
    "#DIV/0!",
    "#VALUE!",
    "#REF!",
    "#NAME?",
    "#NUM!",
    "#N/A",
    "#SPILL!",
    "#CALC!",
}


def _cell(value) -> str:
    if value is None:
        return ""
    text = _EXCEL_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), str(value))
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_details(cell) -> tuple[list[list[str]], list[str]]:
    """Split "detail | kind" lines (or ";"-separated items) into spans, and
    return any problems. Problems never include the detail itself."""
    spans, found = [], []
    items = [item.strip() for line in _cell(cell).split("\n") for item in line.split(";")]
    for position, item in enumerate((i for i in items if i), start=1):
        value, bar, kind = item.rpartition("|")
        value, kind = value.strip(), kind.strip().lower()
        if not bar or not value:
            found.append(f'detail {position} is not written as "detail | kind"')
        elif kind not in KINDS:
            found.append(f"detail {position} has an unknown kind")
        elif any(value == earlier for earlier, _ in spans):
            found.append(f"detail {position} repeats an earlier detail; list each one once")
        else:
            spans.append([value, KINDS[kind]])
    return spans, found


def convert_row(values: dict) -> tuple[dict | None, list[str]]:
    """One workbook row as a dataset example, or None and the problems."""
    found = []
    for key in ("text", "lang", "decision", "type", "details"):
        raw = _cell(values[key]).strip()
        if raw.startswith("="):
            found.append(f"{COLUMNS[key]} is a formula; type the text itself")
        elif raw in EXCEL_ERRORS:
            found.append(f"{COLUMNS[key]} shows an Excel error")
    if found:
        return None, found
    number = values["number"]
    if isinstance(number, float) and number.is_integer():
        number = int(number)
    elif isinstance(number, str) and number.strip().isdigit():
        number = int(number)
    if not isinstance(number, int) or isinstance(number, bool) or number < 1:
        return None, ["No. is not a whole number"]
    text = _cell(values["text"]).strip()
    lang = LANGUAGES.get(_cell(values["lang"]).strip().lower())
    decision = DECISIONS.get(_cell(values["decision"]).strip().lower())
    doc_label = TYPES.get(_cell(values["type"]).strip().lower())
    if not text:
        found.append("the message is empty")
    if lang is None:
        found.append("Language is not English, Kiswahili or Mixed")
    if decision is None:
        found.append("Decision is not Allow, Redact or Block")
    if doc_label is None:
        found.append("Type is not None, Exam or Confidential")
    spans, detail_problems = parse_details(values["details"])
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
        "id": f"hw-{number:03d}",
        "lang": lang,
        "text": text,
        "spans": spans,
        "doc_label": doc_label,
        "decision": decision,
    }, []


def read_workbook(path: Path) -> list[tuple[int, dict]]:
    """The filled-in rows of the Messages sheet, with their row numbers.

    The workbook is read in full (not streamed), so a wrong sheet size stored
    in the file cannot hide rows, and the file is closed afterwards. Formulas
    are read as formulas, so convert_row() can refuse them.
    """
    from openpyxl import load_workbook

    book = load_workbook(path, data_only=False)
    try:
        sheet = book["Messages"]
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
            if any(_cell(values[k]).strip() for k in where if k != "number"):
                filled.append((row_number, values))
        return filled
    finally:
        book.close()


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


def upload(api, examples: list[dict], repo_id: str) -> tuple[str, bool]:
    """Upload test.jsonl to the private dataset in one commit.

    Returns the commit id and whether anything changed. If the file on the
    Hub is already identical, the Hub makes no commit and the id is the
    existing one.
    """
    from huggingface_hub import CommitOperationAdd

    before = api.dataset_info(repo_id)
    if not before.private:
        raise SystemExit(f"{repo_id} is public. The hand-written set must stay private.")
    data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    commit = api.create_commit(
        repo_id,
        repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=FILENAME, path_or_fileobj=data.encode())],
        commit_message=f"Add the hand-written test set ({len(examples)} messages)",
    )
    # The Hub cannot check visibility and accept the upload in one step, so
    # check again: if someone made the dataset public meanwhile, say so loudly.
    if not api.dataset_info(repo_id).private:
        raise SystemExit(f"{repo_id} became public during the upload. Make it private again now.")
    return commit.oid, commit.oid != before.sha


#: These make the Hub client log what it uploads, including message text.
_LOUD_SETTINGS = ("HF_DEBUG", "HF_HUB_VERBOSITY")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--push-to", help="private Hugging Face dataset to upload to")
    args = parser.parse_args(argv)
    # Errors are reported by type only: their messages and tracebacks can
    # quote a cell or a server reply that contains a message.
    try:
        rows = read_workbook(args.workbook)
    except SystemExit:
        raise
    except Exception as error:
        raise SystemExit(f"The workbook could not be read ({type(error).__name__}).") from None
    examples, problems = convert(rows)
    print(summary(examples))
    if problems:
        print(f"\n{len(problems)} problem(s) to fix in the workbook:")
        print("\n".join(problems))
        sys.exit(1)
    if not args.push_to:
        print("\nNo problems. Add --push-to to upload.")
        return
    loud = [name for name in _LOUD_SETTINGS if os.environ.get(name)]
    if loud:
        raise SystemExit(f"Unset {', '.join(loud)} first: it makes the upload log message text.")
    from huggingface_hub import HfApi

    try:
        commit, changed = upload(HfApi(), examples, args.push_to)
    except SystemExit:
        raise
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status else type(error).__name__
        raise SystemExit(f"The upload failed ({detail}).") from None
    if changed:
        print(f"\nUploaded in commit {commit}")
    else:
        print(f"\nAlready uploaded; nothing changed. The set is at commit {commit}")


if __name__ == "__main__":
    main()
