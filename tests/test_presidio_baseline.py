import importlib.util

import pytest

if (
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("en_core_web_lg") is None
):
    pytest.skip("Presidio and en_core_web_lg are not installed", allow_module_level=True)

from mlinzi.presidio_baseline import build_analyzer, detect, evaluate, gold_spans  # noqa: E402


@pytest.fixture(scope="module")
def analyzer():
    return build_analyzer()


def test_finds_kenyan_phone_and_email(analyzer):
    labels = {
        label
        for _, _, label in detect(analyzer, "Call 0712 345 678 or email a.wanjiru@example.ac.ke.")
    }
    assert {"PHONE", "EMAIL"} <= labels


def test_gold_spans_count_names_together():
    example = {
        "text": "Dr Amina Wanjiru met Brian Otieno.",
        "spans": [["Amina Wanjiru", "STAFF_NAME"], ["Brian Otieno", "STUDENT_NAME"]],
    }
    assert [label for *_, label in gold_spans(example)] == ["NAME", "NAME"]


def test_evaluate_runs(analyzer):
    example = {
        "lang": "en",
        "text": "Please email Brian Otieno at b.otieno@example.ac.ke about the CAT.",
        "spans": [["Brian Otieno", "STUDENT_NAME"], ["b.otieno@example.ac.ke", "EMAIL"]],
        "decision": "Redact",
    }
    result = evaluate([example], analyzer)
    assert result["decisions"]["confusion"] == {"Redact -> Redact": 1}
