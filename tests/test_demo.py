from mlinzi.decide import Result, Span, decide
from mlinzi.demo import EXAMPLES, HEADINGS, present
from tests.test_decide import outputs


def test_redacted_message_is_shown_with_its_details_marked():
    text = "Email joy@example.ac.ke about the trip"
    heading, reason, to_send, marked = present(text, decide(text, outputs(text), 0.5))
    assert heading == f"### {HEADINGS['Redact']}"
    assert reason
    assert to_send == "Email [EMAIL 1] about the trip"
    assert marked == {"text": text, "entities": [{"entity": "EMAIL", "start": 6, "end": 23}]}


def test_allowed_message_is_sent_unchanged():
    text = "Explain how a hash table works"
    heading, _, to_send, marked = present(text, decide(text, outputs(text), 0.5))
    assert heading == f"### {HEADINGS['Allow']}"
    assert to_send == text
    assert marked["entities"] == []


def test_blocked_message_offers_nothing_to_send():
    text = "Joy Chebet failed the exam"
    result = Result(
        "Block", "It contains exam content.", text, [Span(0, 10, "STUDENT_NAME")], 0.9, "document"
    )
    heading, reason, to_send, marked = present(text, result)
    assert heading == f"### {HEADINGS['Block']}"
    assert reason == "It contains exam content."
    assert to_send == ""
    assert marked["entities"] == [{"entity": "STUDENT NAME", "start": 0, "end": 10}]


def test_every_decision_has_a_heading():
    assert set(HEADINGS) == {"Allow", "Redact", "Block"}


def test_examples_are_not_in_the_generated_data():
    """The demo examples were written for the demo, not copied from the data."""
    from pathlib import Path

    data = "".join(p.read_text(encoding="utf-8") for p in Path("data").rglob("*.jsonl"))
    for example in EXAMPLES:
        assert example not in data
