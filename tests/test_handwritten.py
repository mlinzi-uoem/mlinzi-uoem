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
    def __init__(self, private):
        self.private, self.commits = private, []

    def dataset_info(self, repo_id):
        return SimpleNamespace(private=self.private)

    def create_commit(self, repo_id, **kwargs):
        self.commits.append((repo_id, kwargs))
        return SimpleNamespace(oid="abc123")


def test_upload_is_one_commit_to_a_private_dataset():
    example, _ = convert_row(row("Explain recursion simply."))
    api = FakeApi(private=True)
    assert handwritten.upload(api, [example], "org/private-set") == "abc123"
    ((repo_id, kwargs),) = api.commits
    assert repo_id == "org/private-set" and kwargs["repo_type"] == "dataset"
    (operation,) = kwargs["operations"]
    assert operation.path_in_repo == "test.jsonl"
    assert json.loads(operation.path_or_fileobj.decode()) == example


def test_upload_refuses_a_public_dataset():
    pytest.importorskip("huggingface_hub")
    api = FakeApi(private=False)
    with pytest.raises(SystemExit, match="must stay private"):
        handwritten.upload(api, [], "org/public-set")
    assert api.commits == []
