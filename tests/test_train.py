from mlinzi.train import (
    DOC_LABELS,
    TOKEN_LABELS,
    bio_labels,
    char_spans,
    document_metrics,
    token_metrics,
)

EXAMPLE = {
    "text": "Email Joy Chebet (B141/73012/2024) and Joy Chebet's tutor.",
    "spans": [["Joy Chebet", "STUDENT_NAME"], ["B141/73012/2024", "STUDENT_ID"]],
}


def test_char_spans_find_every_occurrence():
    spans = char_spans(EXAMPLE)
    assert [(EXAMPLE["text"][s:e], label) for s, e, label in spans] == [
        ("Joy Chebet", "STUDENT_NAME"),
        ("B141/73012/2024", "STUDENT_ID"),
        ("Joy Chebet", "STUDENT_NAME"),
    ]


def test_bio_labels_mark_first_and_following_tokens():
    # Offsets as a tokenizer would give them: special tokens are (0, 0).
    offsets = [(0, 0), (0, 5), (6, 9), (10, 16), (17, 18), (18, 22), (22, 33), (33, 34), (0, 0)]
    labels = bio_labels(offsets, char_spans(EXAMPLE))
    assert labels == [
        None,
        "O",
        "B-STUDENT_NAME",
        "I-STUDENT_NAME",
        "O",
        "B-STUDENT_ID",
        "I-STUDENT_ID",
        "O",
        None,
    ]


def test_neighboring_details_start_with_b():
    text = "Joy Chebet Amina Wanjiru"
    spans = [(0, 10, "STUDENT_NAME"), (11, 24, "STUDENT_NAME")]
    labels = bio_labels([(0, 3), (4, 10), (11, 16), (17, 24)], spans)
    assert labels == ["B-STUDENT_NAME", "I-STUDENT_NAME", "B-STUDENT_NAME", "I-STUDENT_NAME"]
    assert text[11:24] == "Amina Wanjiru"


def test_label_lists():
    assert TOKEN_LABELS[0] == "O"
    assert len(TOKEN_LABELS) == 15
    assert DOC_LABELS == ["NONE", "EXAM_CONTENT", "CONFIDENTIAL_INTERNAL"]


def test_token_metrics_ignore_special_tokens_and_o():
    gold = [[-100, 0, 1, 2, -100]]
    pred = [[5, 0, 1, 0, 7]]
    assert token_metrics(pred, gold) == {"precision": 1.0, "recall": 0.5, "f1": 0.6667}


def test_document_metrics():
    result = document_metrics([0, 1, 2, 0], [0, 1, 1, 0])
    assert result["accuracy"] == 0.75
    assert result["NONE"]["f1"] == 1.0
