import hashlib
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
    assert "rows 2, 3 have the same No." in problems
    assert "1 message(s) appear twice" in problems


def test_an_empty_workbook_is_a_problem(tmp_path):
    with pytest.raises(SystemExit) as stop:
        main([str(workbook(tmp_path, []))])
    assert stop.value.code == 1


def test_summary_has_counts_only():
    text = "Remind Grace Achieng about Monday."
    example, _ = convert_row(row(text, decision="Redact", details="Grace Achieng | Student name"))
    assert "Grace" not in summary([example]) and "Monday" not in summary([example])


def edit_cells(path, edit):
    """Change cells in the Messages sheet of a saved workbook."""
    book = openpyxl.load_workbook(path)
    edit(book["Messages"])
    book.save(path)
    return path


def valid_workbook(tmp_path):
    return workbook(tmp_path, [row("Explain recursion simply.")])


def to_shared_strings(source, target, raw):
    """Rewrite a workbook so its text sits in a shared-string table, as Excel
    writes it. `raw` maps a cell's text to the raw XML text stored for it."""
    import re
    import zipfile

    strings = []

    def swap(match):
        strings.append(raw.get(match.group(2).decode(), match.group(2).decode()))
        return match.group(1) + b' t="s"><v>%d</v></c>' % (len(strings) - 1)

    inline = rb'(<c r="[A-Z]+\d+"(?: s="\d+")?) t="inlineStr"><is><t[^>]*>(.*?)</t></is></c>'
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.startswith("xl/worksheets/sheet"):
                data = re.sub(inline, swap, data, flags=re.S)
            elif item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"</Types>",
                    b'<Override PartName="/xl/sharedStrings.xml" ContentType="application/'
                    b'vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/></Types>',
                )
            elif item.filename == "xl/_rels/workbook.xml.rels":
                data = data.replace(
                    b"</Relationships>",
                    b'<Relationship Id="rIdSST" Type="http://schemas.openxmlformats.org/'
                    b'officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
                    b"</Relationships>",
                )
            dst.writestr(item, data)
        items = "".join(f'<si><t xml:space="preserve">{s}</t></si>' for s in strings)
        dst.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{items}</sst>',
        )
    return target


class FakeApi:
    """Records calls in order. `private` is what each dataset_info() returns."""

    def __init__(self, private=(True, True), sha="head", remote=None, fail=None):
        self.private, self.sha, self.remote, self.fail = list(private), sha, remote, fail
        self.calls = []

    def dataset_info(self, repo_id):
        self.calls.append("dataset_info")
        return SimpleNamespace(private=self.private.pop(0), sha=self.sha)

    def get_paths_info(self, repo_id, paths, revision, repo_type):
        self.calls.append("get_paths_info")
        self.compared_at = revision
        if self.remote is None:
            return []
        blob = hashlib.sha1(b"blob %d\0" % len(self.remote) + self.remote).hexdigest()
        return [SimpleNamespace(blob_id=blob, lfs=None)]

    def create_commit(self, repo_id, **kwargs):
        self.calls.append("create_commit")
        self.commit = (repo_id, kwargs)
        if self.fail:
            raise self.fail
        return SimpleNamespace(oid="new")


def jsonl(examples):
    return "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples).encode()


@pytest.fixture
def example():
    return convert_row(row("Explain recursion simply."))[0]


def test_upload_is_one_commit_then_a_visibility_check(example):
    pytest.importorskip("huggingface_hub")
    api = FakeApi()
    assert handwritten.upload(api, [example], "org/set") == ("new", True)
    assert api.calls == ["dataset_info", "get_paths_info", "create_commit", "dataset_info"]
    repo_id, kwargs = api.commit
    assert repo_id == "org/set" and kwargs["repo_type"] == "dataset"
    (operation,) = kwargs["operations"]
    assert operation.path_in_repo == "test.jsonl"
    assert json.loads(operation.path_or_fileobj.decode()) == example


def test_upload_refuses_a_public_dataset(example):
    pytest.importorskip("huggingface_hub")
    api = FakeApi(private=(False,))
    with pytest.raises(SystemExit, match="must stay private"):
        handwritten.upload(api, [example], "org/set")
    assert "create_commit" not in api.calls


def test_upload_says_so_if_the_dataset_became_public_meanwhile(example):
    pytest.importorskip("huggingface_hub")
    with pytest.raises(SystemExit, match="went through at commit new, and org/set is public"):
        handwritten.upload(FakeApi(private=(True, False)), [example], "org/set")


def test_an_identical_set_sends_nothing_even_if_others_committed(example):
    pytest.importorskip("huggingface_hub")
    api = FakeApi(remote=jsonl([example]), sha="someone-elses-commit")
    assert handwritten.upload(api, [example], "org/set") == ("someone-elses-commit", False)
    assert "create_commit" not in api.calls
    # The file compared is the one at the commit that is reported.
    assert api.compared_at == "someone-elses-commit"


def test_an_uncertain_upload_still_checks_visibility(example):
    pytest.importorskip("huggingface_hub")
    api = FakeApi(private=(True, False), fail=TimeoutError("message text"))
    with pytest.raises(SystemExit, match="may have reached the Hub, and org/set is public"):
        handwritten.upload(api, [example], "org/set")
    api = FakeApi(fail=TimeoutError("message text"))
    with pytest.raises(SystemExit) as stop:
        handwritten.upload(api, [example], "org/set")
    assert str(stop.value.code).startswith("The upload failed (TimeoutError). It may still")
    assert api.calls[-2:] == ["create_commit", "dataset_info"]


def test_a_failed_visibility_check_after_upload_is_reported(example):
    pytest.importorskip("huggingface_hub")

    class Api(FakeApi):
        def dataset_info(self, repo_id):
            if "create_commit" in self.calls:
                raise ConnectionError("message text")
            return super().dataset_info(repo_id)

    with pytest.raises(SystemExit, match="went through at commit new, but .* could not be"):
        handwritten.upload(Api(), [example], "org/set")


@pytest.fixture
def hub(monkeypatch):
    """Replace HfApi for main(), and clear settings that make the Hub loud."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    for name in ("HF_DEBUG", "HF_HUB_VERBOSITY"):
        monkeypatch.delenv(name, raising=False)
    apis = []

    def use(api):
        apis.append(api)
        monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
        return api

    return use


def test_the_command_reports_a_new_upload_and_an_unchanged_set(tmp_path, hub, capsys, example):
    path = valid_workbook(tmp_path)
    hub(FakeApi())
    main([str(path), "--push-to", "org/set"])
    assert capsys.readouterr().out.endswith("\nUploaded in commit new\n")
    hub(FakeApi(remote=jsonl([example])))
    main([str(path), "--push-to", "org/set"])
    assert "Already uploaded; nothing changed. The set is at commit head" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "value"), [("HF_DEBUG", "1"), ("HF_HUB_VERBOSITY", "debug")])
def test_upload_refuses_settings_that_log_message_text(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=f"Unset {name} first"):
        main([str(valid_workbook(tmp_path)), "--push-to", "org/set"])


def test_a_failed_upload_prints_only_the_status(tmp_path, hub, capsys):
    error = RuntimeError("server says: Explain recursion simply.")
    error.response = SimpleNamespace(status_code=400)
    hub(FakeApi(fail=error))
    with pytest.raises(SystemExit) as stop:
        main([str(valid_workbook(tmp_path)), "--push-to", "org/set"])
    assert str(stop.value.code).startswith("The upload failed (HTTP 400).")
    printed = capsys.readouterr()
    assert "recursion" not in printed.out + printed.err + str(stop.value.code)


def test_a_workbook_that_fails_to_load_prints_only_the_error_type(tmp_path, monkeypatch, capsys):
    import openpyxl.reader.excel

    files = []

    def fail(file, **kwargs):
        files.append(file)
        raise ValueError("could not convert 'Zawadi Mutua' to a number")

    monkeypatch.setattr(openpyxl.reader.excel, "load_workbook", fail)
    monkeypatch.setattr(openpyxl, "load_workbook", fail)
    with pytest.raises(SystemExit) as stop:
        main([str(valid_workbook(tmp_path))])
    assert str(stop.value.code) == "Stopped (ValueError)."
    printed = capsys.readouterr()
    assert "Zawadi" not in printed.out + printed.err
    # The file is closed even though openpyxl never returned a workbook.
    assert files and files[0].closed


def test_the_workbook_is_closed_after_a_successful_read(tmp_path, monkeypatch):
    real, closed = openpyxl.load_workbook, []

    def load(*args, **kwargs):
        book = real(*args, **kwargs)
        close = book.close
        book.close = lambda: (closed.append(True), close())
        return book

    monkeypatch.setattr(openpyxl, "load_workbook", load)
    handwritten.read_workbook(valid_workbook(tmp_path))
    assert closed == [True]


def test_a_bad_no_with_a_detail_in_it_never_reaches_a_traceback(tmp_path, capsys):
    path = workbook(
        tmp_path,
        [row("Call 0711 222 333", decision="Redact", details="0711 222 333 | Phone")],
    )
    edit_cells(path, lambda sheet: sheet.__setitem__("A2", "0711222333\u00b2"))
    with pytest.raises(SystemExit) as stop:
        main([str(path)])
    assert stop.value.code == 1
    printed = capsys.readouterr()
    assert "row 2: No. is not a whole number" in printed.out
    assert "0711" not in printed.out + printed.err


def test_a_repeated_no_does_not_print_the_value(tmp_path, capsys):
    same = 711222333
    path = workbook(
        tmp_path,
        [row("Explain recursion simply.", number=same), row("Eleza recursion.", number=same)],
    )
    with pytest.raises(SystemExit):
        main([str(path)])
    out = capsys.readouterr().out
    assert "rows 2, 3 have the same No." in out and str(same) not in out


def test_a_repeated_detail_is_a_problem():
    _, problems = convert_row(
        row("Ask Joy to call.", decision="Redact", details="Joy | Student name\nJoy | Staff name")
    )
    assert problems == ["detail 2 repeats an earlier detail; list each one once"]


def set_cell(where, value, data_type=None):
    def edit(sheet):
        sheet[where] = value
        if data_type:
            sheet[where].data_type = data_type

    return edit


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (set_cell("B2", '="Another message"'), "row 2: Message holds a formula"),
        (set_cell("B2", "#BLOCKED!", "e"), "row 2: Message holds an Excel error"),
        (set_cell("F2", "=A1"), "row 2: Personal details holds a formula"),
        (set_cell("A2", "=1+1"), "row 2: No. holds a formula"),
        (set_cell("B3", '="Another message"'), "row 3: Message holds a formula"),
    ],
)
def test_formulas_and_excel_errors_are_found_by_cell_type(tmp_path, edit, expected):
    path = edit_cells(valid_workbook(tmp_path), edit)
    _, problems = convert(handwritten.read_workbook(path))
    assert problems and problems[0].startswith(expected), problems


def test_an_array_formula_is_a_problem(tmp_path):
    from openpyxl.worksheet.formula import ArrayFormula

    path = edit_cells(
        valid_workbook(tmp_path), set_cell("B2", ArrayFormula("B2:B2", '="Another message"'))
    )
    _, problems = convert(handwritten.read_workbook(path))
    assert problems == ["row 2: Message holds a formula; type the text itself"]


def test_typed_text_starting_with_an_equals_sign_is_allowed(tmp_path):
    path = edit_cells(valid_workbook(tmp_path), set_cell("B2", "=1 + 1 is two, explain why", "s"))
    examples, problems = convert(handwritten.read_workbook(path))
    assert problems == [] and examples[0]["text"] == "=1 + 1 is two, explain why"


def test_excel_escapes_in_shared_strings_are_read_as_excel_means(tmp_path):
    source = workbook(
        tmp_path,
        [row("TEXT", decision="Redact", details="DETAILS")],
    )
    path = to_shared_strings(
        source,
        tmp_path / "shared.xlsx",
        {
            "TEXT": "Ask Joy about _x005F_x0041_ and Call",
            "DETAILS": "Joy | Student name_x000D_\nCall | Staff name",
        },
    )
    examples, problems = convert(handwritten.read_workbook(path))
    assert problems == []
    assert examples[0]["text"] == "Ask Joy about _x0041_ and Call"
    assert examples[0]["spans"] == [["Joy", "STUDENT_NAME"], ["Call", "STAFF_NAME"]]


@pytest.mark.parametrize("number", [7.9, "seven", "7\u00b2", 0, True])
def test_no_must_be_a_whole_number_in_the_workbook(tmp_path, number):
    path = edit_cells(valid_workbook(tmp_path), set_cell("A2", number))
    _, problems = convert(handwritten.read_workbook(path))
    assert problems == ["row 2: No. is not a whole number"]


@pytest.mark.parametrize("number", [7.0, "7", 7])
def test_whole_numbers_in_any_form_are_accepted(tmp_path, number):
    path = edit_cells(valid_workbook(tmp_path), set_cell("A2", number))
    examples, _ = convert(handwritten.read_workbook(path))
    assert examples[0]["id"] == "hw-007"


def test_an_empty_no_is_a_problem_not_the_row_position(tmp_path):
    path = edit_cells(valid_workbook(tmp_path), set_cell("A2", None))
    _, problems = convert(handwritten.read_workbook(path))
    assert problems == ["row 2: No. is not a whole number"]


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
