from pathlib import Path

from test_decide import outputs

from mlinzi.decide import REASONS, decide
from mlinzi.demo import EMPTY, EXAMPLES, MAX_CHARS, MEANINGS, check, present, verdict_html

EXAM = {"NONE": 0.01, "EXAM_CONTENT": 0.98, "CONFIDENTIAL_INTERNAL": 0.01}


def test_redacted_message_is_shown_with_its_details_marked():
    text = "Email joy@example.ac.ke about the trip"
    heading, reason, suggested, marked = check(text, outputs)
    assert heading == verdict_html("Redact")
    assert reason
    assert suggested == "Email [EMAIL 1] about the trip"
    assert marked == {"text": text, "entities": [{"entity": "EMAIL", "start": 6, "end": 23}]}


def test_allowed_message_is_suggested_unchanged():
    text = "Explain how a hash table works"
    heading, _, suggested, marked = check(text, outputs)
    assert heading == verdict_html("Allow")
    assert suggested == text
    assert marked["entities"] == []


def test_document_block_offers_nothing_to_send_and_marks_nothing():
    text = "Joy Chebet will sit the exam"
    result = decide(text, outputs(text, doc=EXAM), 0.5)
    heading, reason, suggested, marked = present(text, result)
    assert heading == verdict_html("Block")
    assert reason == REASONS["EXAM_CONTENT"]
    assert suggested == ""
    assert marked["entities"] == []


def test_uncertain_block_keeps_the_details_found():
    text = "Ask joy@example.ac.ke about it"
    result = decide(text, outputs(text, p_outside=[0.999, 0.999, 0.2, 0.999]), 0.5)
    assert result.rule == "uncertain"
    _, _, suggested, marked = present(text, result)
    assert suggested == ""
    assert marked["entities"] == [{"entity": "EMAIL", "start": 4, "end": 21}]


def test_blank_or_missing_input_shows_nothing_and_skips_the_models():
    def no_models(text):
        raise AssertionError("the models should not run")

    for text in (None, "", "  \n\t"):
        assert check(text, no_models) == EMPTY


def test_text_is_checked_exactly_as_typed():
    text = "  Habari\n"
    seen = []
    _, _, suggested, marked = check(text, lambda t: seen.append(t) or outputs(t))
    assert seen == [text]
    assert suggested == text
    assert marked["text"] == text


def test_very_long_text_is_blocked_without_running_the_models():
    def no_models(text):
        raise AssertionError("the models should not run")

    text = "a" * (MAX_CHARS + 1)
    assert check(text, no_models) == (verdict_html("Block"), REASONS["too_long"], "", None)


def test_text_at_the_limit_is_still_checked():
    text = "a" * MAX_CHARS
    heading, *_ = check(text, outputs)
    assert heading == verdict_html("Allow")


def test_redact_asks_people_to_check_the_suggested_message():
    assert "Check the suggested message before sharing it." in MEANINGS["Redact"]


def test_every_decision_has_a_meaning_and_its_own_shape():
    assert set(MEANINGS) == {"Allow", "Redact", "Block"}
    shapes = set()
    for decision, meaning in MEANINGS.items():
        html = verdict_html(decision)
        assert f'class="verdict verdict-{decision.lower()}"' in html
        assert f'<p class="verdict-word">{decision}</p>' in html
        assert meaning in html
        assert 'role="status"' in html
        shapes.add(html[html.index("<svg") : html.index("</svg>")])
    assert len(shapes) == 3


def test_examples_are_not_in_the_generated_data():
    """The demo examples were written for the demo, not copied from the data."""
    data = "".join(p.read_text(encoding="utf-8") for p in Path("data").rglob("*.jsonl"))
    for example in EXAMPLES:
        assert example not in data
