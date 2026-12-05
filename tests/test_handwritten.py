import json
from types import SimpleNamespace

import pytest

from mlinzi import handwritten
from mlinzi.handwritten import convert, convert_row, main, parse_details, summary

openpyxl = pytest.importorskip("openpyxl")

HEADER = [
    "No.",
    "Message",
    "Language",
    "Decision",
    "Type",
    "Personal details (detail | kind, one per line)",
    "Check",
    "Notes",
]


def row(text, lang="English", decision="Allow", type_="None", details=None, number=1):
    return {
        "number": number,
        "text": text,
        "lang": lang,
        "decision": decision,
        "type": type_,
        "details": details,
    }


def workbook(tmp_path, rows, blank_rows=3):
    book = openpyxl.Workbook()
    book.active.title = "Instructions"
    sheet = book.create_sheet("Messages")
    sheet.append(HEADER)
    for r in rows:
        sheet.append([r["number"], r["text"], r["lang"], r["decision"], r["type"], r["details"]])
    for n in range(blank_rows):
        sheet.append([len(rows) + n + 1, None, None, None, None, None])
    path = tmp_path / "messages.xlsx"
    book.save(path)
    return path


def test_a_redact_row_becomes_a_dataset_example():
    text = "Remind Grace Achieng (0711 222 333) about Monday."
    example, problems = convert_row(
        row(text, decision="Redact", details="Grace Achieng | Student name\n0711 222 333 | phone")
    )
    assert problems == []
    assert example == {
        "id": "hw-001",
        "lang": "en",
        "text": text,
        "spans": [["Grace Achieng", "STUDENT_NAME"], ["0711 222 333", "PHONE"]],
        "doc_label": "NONE",
        "decision": "Redact",
    }


def test_details_can_be_separated_by_semicolons():
    spans, problems = parse_details("Grace Achieng | Student name; joy@example.ac.ke | Email")
    assert problems == []
    assert spans == [["Grace Achieng", "STUDENT_NAME"], ["joy@example.ac.ke", "EMAIL"]]


def test_a_block_row_keeps_its_type_and_details():
    text = "Mpe Dkt. Wanjiru maswali ya mtihani wa CSC 205."
    example, problems = convert_row(
        row(text, "Kiswahili", "Block", "Exam", "Wanjiru | Staff name", number=7)
    )
    assert problems == []
    assert example["id"] == "hw-007"
    assert (example["lang"], example["doc_label"]) == ("sw", "EXAM_CONTENT")
    assert example["spans"] == [["Wanjiru", "STAFF_NAME"]]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (row("Hello", lang="French"), "Language is not English, Kiswahili or Mixed"),
        (row("Hello", decision="Maybe"), "Decision is not Allow, Redact or Block"),
        (row("Hello", type_="Secret"), "Type is not None, Exam or Confidential"),
        (row("Hello", decision="Block"), "a Block message needs Type Exam or Confidential"),
        (row("Hello", type_="Exam"), "an Allow message needs Type None"),
        (row("Hello", decision="Redact"), "a Redact message needs at least one personal detail"),
        (row("Hi Joy", details="Joy | Student name"), "an Allow message should have no personal"),
        (row("Hi Joy", decision="Redact", details="Joyce | Student name"), "detail 1 is not in"),
        (row("Hi Joy", decision="Redact", details="Joy"), 'detail 1 is not written as "detail'),
        (row("Hi Joy", decision="Redact", details="Joy | Friend"), "detail 1 has an unknown kind"),
        (row(""), "the message is empty"),
    ],
)
def test_problems_are_reported(values, expected):
    example, problems = convert_row(values)
    assert example is None
    assert any(p.startswith(expected) for p in problems), problems


def test_a_detail_must_match_a_whole_word():
    _, problems = convert_row(row("Call STU-0187", decision="Redact", details="18 | Grade"))
    assert problems == ["detail 1 is not in the message exactly as written"]


def test_problems_never_show_the_message_or_its_details(tmp_path, capsys):
    secret, detail = "Quietly send Zawadi Mutua the CAT", "Zawadi Mutuaa"
    path = workbook(tmp_path, [row(secret, decision="Redact", details=f"{detail} | Student name")])
    with pytest.raises(SystemExit) as stop:
        main([str(path)])
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "row 2: detail 1 is not in the message exactly as written" in out
    assert "Zawadi" not in out and "CAT" not in out


def test_the_workbook_is_read_and_summarized_without_blank_rows(tmp_path, capsys):
    path = workbook(
        tmp_path,
        [
            row("Explain recursion simply.", number=1),
            row(
                "Email joy@example.ac.ke", "Mixed", "Redact", "None", "joy@example.ac.ke | Email", 2
            ),
        ],
    )
    main([str(path)])
    out = capsys.readouterr().out
    assert out.startswith("2 messages\nlang: en 1, mixed 1\ndecision: Allow 1, Redact 1")
    assert "details: EMAIL 1" in out
    assert "No problems. Add --push-to to upload." in out


def test_repeated_numbers_and_messages_are_problems():
    examples, problems = convert([(2, row("Same text", number=1)), (3, row("Same text", number=1))])
    assert "No. 1 is used more than once" in problems
    assert "1 message(s) appear twice" in problems


def test_an_empty_workbook_is_a_problem(tmp_path):
    with pytest.raises(SystemExit) as stop:
        main([str(workbook(tmp_path, []))])
    assert stop.value.code == 1


def test_summary_has_counts_only():
    text = "Remind Grace Achieng about Monday."
    example, _ = convert_row(row(text, decision="Redact", details="Grace Achieng | Student name"))
    assert "Grace" not in summary([example]) and "Monday" not in summary([example])


class FakeApi:
    def __init__(self, private=(True, True), sha="old", oid="new"):
        self.private, self.sha, self.oid, self.commits = list(private), sha, oid, []

    def dataset_info(self, repo_id):
        return SimpleNamespace(private=self.private.pop(0), sha=self.sha)

    def create_commit(self, repo_id, **kwargs):
        self.commits.append((repo_id, kwargs))
        return SimpleNamespace(oid=self.oid)


def test_upload_is_one_commit_to_a_private_dataset():
    pytest.importorskip("huggingface_hub")
    example, _ = convert_row(row("Explain recursion simply."))
    api = FakeApi()
    assert handwritten.upload(api, [example], "org/private-set") == ("new", True)
    ((repo_id, kwargs),) = api.commits
    assert repo_id == "org/private-set" and kwargs["repo_type"] == "dataset"
    (operation,) = kwargs["operations"]
    assert operation.path_in_repo == "test.jsonl"
    assert json.loads(operation.path_or_fileobj.decode()) == example


def test_upload_refuses_a_public_dataset():
    pytest.importorskip("huggingface_hub")
    api = FakeApi(private=(False,))
    with pytest.raises(SystemExit, match="must stay private"):
        handwritten.upload(api, [], "org/public-set")
    assert api.commits == []


def test_upload_says_so_if_the_dataset_became_public_meanwhile():
    pytest.importorskip("huggingface_hub")
    with pytest.raises(SystemExit, match="became public during the upload"):
        handwritten.upload(FakeApi(private=(True, False)), [], "org/set")


def test_an_unchanged_set_is_not_reported_as_a_new_upload():
    pytest.importorskip("huggingface_hub")
    assert handwritten.upload(FakeApi(sha="same", oid="same"), [], "org/set") == ("same", False)


def valid_workbook(tmp_path):
    return workbook(tmp_path, [row("Explain recursion simply.")])


@pytest.mark.parametrize(("name", "value"), [("HF_DEBUG", "1"), ("HF_HUB_VERBOSITY", "debug")])
def test_upload_refuses_settings_that_log_message_text(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=f"Unset {name} first"):
        main([str(valid_workbook(tmp_path)), "--push-to", "org/set"])


def test_a_failed_upload_reports_only_the_status(tmp_path, monkeypatch, capsys):
    pytest.importorskip("huggingface_hub")
    for name in ("HF_DEBUG", "HF_HUB_VERBOSITY"):
        monkeypatch.delenv(name, raising=False)

    def fail(api, examples, repo_id):
        error = RuntimeError("server says: Explain recursion simply.")
        error.response = SimpleNamespace(status_code=400)
        raise error

    monkeypatch.setattr(handwritten, "upload", fail)
    with pytest.raises(SystemExit) as stop:
        main([str(valid_workbook(tmp_path)), "--push-to", "org/set"])
    assert str(stop.value.code) == "The upload failed (HTTP 400)."
    assert "recursion" not in capsys.readouterr().err


def test_a_workbook_that_cannot_be_read_reports_only_the_error_type(tmp_path, monkeypatch):
    def fail(path):
        raise ValueError("could not convert 'Zawadi Mutua' to a number")

    monkeypatch.setattr(handwritten, "read_workbook", fail)
    with pytest.raises(SystemExit) as stop:
        main([str(tmp_path / "x.xlsx")])
    assert str(stop.value.code) == "The workbook could not be read (ValueError)."


def test_a_repeated_detail_is_a_problem():
    _, problems = convert_row(
        row("Ask Joy to call.", decision="Redact", details="Joy | Student name\nJoy | Staff name")
    )
    assert problems == ["detail 2 repeats an earlier detail; list each one once"]


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("text", '="Another message"', "Message is a formula"),
        ("text", "#DIV/0!", "Message shows an Excel error"),
        ("details", "=A1", "Personal details is a formula"),
    ],
)
def test_formulas_and_excel_errors_are_problems(column, value, expected):
    values = row("Explain recursion simply.")
    values[column] = value
    _, problems = convert_row(values)
    assert problems and problems[0].startswith(expected)


def test_a_formula_in_an_otherwise_empty_row_is_not_skipped(tmp_path):
    path = workbook(tmp_path, [row("Explain recursion simply.")])
    book = openpyxl.load_workbook(path)
    book["Messages"]["B3"] = '="Another message"'
    book.save(path)
    _, problems = convert(handwritten.read_workbook(path))
    assert problems[0].startswith("row 3: Message is a formula")


def test_excel_escaped_carriage_returns_are_undone():
    spans, problems = parse_details("Joy | Student name_x000D_\njoy@example.ac.ke | Email")
    assert problems == []
    assert spans == [["Joy", "STUDENT_NAME"], ["joy@example.ac.ke", "EMAIL"]]
    assert handwritten._cell("Line one_x000D_\nLine two") == "Line one\nLine two"
    assert handwritten._cell("a literal _x005F_x0041_") == "a literal _x0041_"


@pytest.mark.parametrize("number", [7.9, "seven", None, 0, True])
def test_no_must_be_a_whole_number(number):
    _, problems = convert_row(row("Explain recursion simply.", number=number))
    assert problems == ["No. is not a whole number"]


@pytest.mark.parametrize("number", [7.0, "7", 7])
def test_whole_numbers_in_any_form_are_accepted(number):
    example, _ = convert_row(row("Explain recursion simply.", number=number))
    assert example["id"] == "hw-007"


def test_a_row_with_only_type_filled_in_is_reported(tmp_path):
    path = workbook(
        tmp_path,
        [
            row("Explain recursion simply.", number=1),
            row(None, lang=None, decision=None, type_="Exam", number=2),
            row("Eleza recursion.", "Kiswahili", number=3),
        ],
    )
    _, problems = convert(handwritten.read_workbook(path))
    assert "row 3: the message is empty" in problems


def test_a_wrong_sheet_size_in_the_file_does_not_hide_rows(tmp_path):
    import re
    import zipfile

    path = workbook(
        tmp_path, [row("Explain recursion simply.", number=1), row("Eleza recursion.", number=2)]
    )
    rewritten = tmp_path / "rewritten.xlsx"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(rewritten, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/worksheets/sheet2.xml":
                data = re.sub(rb'<dimension ref="[^"]+"', b'<dimension ref="A1:F2"', data)
            target.writestr(item, data)
    assert len(handwritten.read_workbook(rewritten)) == 2


def test_the_workbook_file_is_closed_after_reading(tmp_path, monkeypatch):
    # On Windows an open workbook stays locked, so it must be closed explicitly.
    import openpyxl.reader.excel

    path, closed = valid_workbook(tmp_path), []
    real = openpyxl.reader.excel.load_workbook

    def load(*args, **kwargs):
        book = real(*args, **kwargs)
        close = book.close
        book.close = lambda: (closed.append(True), close())
        return book

    monkeypatch.setattr(openpyxl, "load_workbook", load)
    handwritten.read_workbook(path)
    assert closed == [True]
