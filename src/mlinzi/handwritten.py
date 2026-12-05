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
import hashlib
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


#: Excel stores control characters, such as the carriage return in a line
#: break, as escapes like "_x000D_", and openpyxl can return them as they are.
#: Only control characters are undone: openpyxl itself already turns Excel's
#: escaped literal "_x005F_x0041_" into the text "_x0041_", which must stay.
_EXCEL_ESCAPE = re.compile(r"_x(00[01][0-9A-Fa-f])_")


class ExcelValue:
    """A cell that held a formula or an Excel error instead of typed text.

    Checked by cell type, not by looking at the text, so typed text such as
    "=1 + 1" is still allowed.
    """

    def __init__(self, what: str):
        self.what = what


def _cell(value) -> str:
    if value is None or isinstance(value, ExcelValue):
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
    found = [
        f"{COLUMNS[key]} holds {value.what}; type the text itself"
        for key, value in values.items()
        if isinstance(value, ExcelValue)
    ]
    if found:
        return None, found
    number = values["number"]
    if isinstance(number, float) and number.is_integer():
        number = int(number)
    elif isinstance(number, str) and re.fullmatch(r"[0-9]{1,6}", number.strip()):
        number = int(number.strip())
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


def _value(cell):
    """A cell's value, or an ExcelValue for formulas and Excel errors."""
    if cell is None:
        return None
    if cell.data_type == "f":
        return ExcelValue("a formula")
    if cell.data_type == "e":
        return ExcelValue("an Excel error")
    return cell.value


def read_workbook(path: Path) -> list[tuple[int, dict]]:
    """The filled-in rows of the Messages sheet, with their row numbers.

    The whole sheet is read (not streamed), so a wrong sheet size stored in
    the file cannot hide rows. The file is opened here, so it is closed even
    if openpyxl fails, and Windows does not keep it locked.
    """
    from openpyxl import load_workbook

    with open(path, "rb") as file:
        book = load_workbook(file, data_only=False)
        try:
            rows = book["Messages"].iter_rows()
            header = [_cell(cell.value).strip() for cell in next(rows)]
            where = {}
            for key, name in COLUMNS.items():
                matches = [i for i, h in enumerate(header) if h.startswith(name)]
                if len(matches) != 1:
                    raise SystemExit(f'The Messages sheet needs one column named "{name}".')
                where[key] = matches[0]
            filled = []
            for row_number, row in enumerate(rows, start=2):
                values = {k: _value(row[i] if i < len(row) else None) for k, i in where.items()}
                if any(
                    isinstance(v, ExcelValue) or (k != "number" and _cell(v).strip())
                    for k, v in values.items()
                ):
                    filled.append((row_number, values))
            return filled
        finally:
            book.close()


def convert(rows: list[tuple[int, dict]]) -> tuple[list[dict], list[str]]:
    examples, problems, rows_by_id = [], [], {}
    for row_number, values in rows:
        example, found = convert_row(values)
        problems += [f"row {row_number}: {p}" for p in found]
        if example:
            examples.append(example)
            rows_by_id.setdefault(example["id"], []).append(row_number)
    if not rows:
        problems.append("no filled-in rows were found on the Messages sheet")
    # Name the rows, not the number: a value pasted into No. by mistake could
    # be a detail from a message.
    problems += [
        "rows " + ", ".join(map(str, numbers)) + " have the same No."
        for numbers in rows_by_id.values()
        if len(numbers) > 1
    ]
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


def _same_file(api, repo_id: str, revision: str, data: bytes) -> bool:
    """Whether test.jsonl at that commit already holds exactly these bytes."""
    files = api.get_paths_info(repo_id, [FILENAME], revision=revision, repo_type="dataset")
    if not files:
        return False
    lfs = getattr(files[0], "lfs", None)
    if lfs is not None:
        return lfs.sha256 == hashlib.sha256(data).hexdigest()
    return files[0].blob_id == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _still_private(api, repo_id: str, uploaded: str) -> None:
    """Check visibility after data may have been sent. The Hub cannot check
    visibility and accept the upload in one step, so this is an alarm."""
    try:
        private = api.dataset_info(repo_id).private
    except Exception as error:
        raise SystemExit(
            f"{uploaded}, but {repo_id}'s visibility could not be checked "
            f"({type(error).__name__}). Check on the Hub that it is private."
        ) from None
    if not private:
        raise SystemExit(f"{uploaded}, and {repo_id} is public. Make it private again now.")


def upload(api, examples: list[dict], repo_id: str) -> tuple[str, bool]:
    """Upload test.jsonl to the private dataset in one commit.

    Returns the commit id and whether this run made it. If the file on the
    Hub is already identical, nothing is sent and the current commit id is
    returned.
    """
    from huggingface_hub import CommitOperationAdd

    before = api.dataset_info(repo_id)
    if not before.private:
        raise SystemExit(f"{repo_id} is public. The hand-written set must stay private.")
    data = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples).encode()
    if _same_file(api, repo_id, before.sha, data):
        return before.sha, False
    try:
        commit = api.create_commit(
            repo_id,
            repo_type="dataset",
            operations=[CommitOperationAdd(path_in_repo=FILENAME, path_or_fileobj=data)],
            commit_message=f"Add the hand-written test set ({len(examples)} messages)",
        )
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        _still_private(api, repo_id, "The upload may have reached the Hub")
        raise SystemExit(
            f"The upload failed ({f'HTTP {status}' if status else type(error).__name__}). "
            "It may still have reached the Hub: check whether test.jsonl changed."
        ) from None
    _still_private(api, repo_id, f"The upload went through at commit {commit.oid}")
    return commit.oid, True


#: These make the Hub client log what it uploads, including message text.
_LOUD_SETTINGS = ("HF_DEBUG", "HF_HUB_VERBOSITY")


def run(args) -> None:
    examples, problems = convert(read_workbook(args.workbook))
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

    commit, made = upload(HfApi(), examples, args.push_to)
    if made:
        print(f"\nUploaded in commit {commit}")
    else:
        print(f"\nAlready uploaded; nothing changed. The set is at commit {commit}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--push-to", help="private Hugging Face dataset to upload to")
    args = parser.parse_args(argv)
    # Errors are reported by type or HTTP status only: their messages and
    # tracebacks can quote a cell or a server reply that contains a message.
    try:
        run(args)
    except SystemExit:
        raise
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        raise SystemExit(
            f"Stopped ({f'HTTP {status}' if status else type(error).__name__})."
        ) from None


if __name__ == "__main__":
    main()
