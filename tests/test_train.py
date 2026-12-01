import argparse
import re
import sys
import types

import pytest

from mlinzi import train as train_module
from mlinzi.train import (
    DOC_LABELS,
    TOKEN_LABELS,
    bio_labels,
    char_spans,
    details,
    document_metrics,
    encode_tokens,
    token_metrics,
)

ID = TOKEN_LABELS.index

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
    gold = [[-100, 0, ID("B-STUDENT_NAME"), ID("I-STUDENT_NAME"), -100]]
    pred = [[5, 0, ID("B-STUDENT_NAME"), 0, 7]]
    result = token_metrics(pred, gold)
    assert (result["token_precision"], result["token_recall"]) == (1.0, 0.5)
    # Only part of the name was found, so the detail itself was not.
    assert (result["detail_precision"], result["detail_recall"]) == (0.0, 0.0)


def test_detail_scores_need_the_exact_tokens():
    gold = [[ID("B-STUDENT_NAME"), ID("I-STUDENT_NAME"), 0]]
    too_long = [[ID("B-STUDENT_NAME"), ID("I-STUDENT_NAME"), ID("I-STUDENT_NAME")]]
    assert token_metrics(too_long, gold)["detail_f1"] == 0.0
    assert token_metrics(gold, gold)["detail_f1"] == 1.0


def test_details_from_bio_labels():
    labels = ["B-PHONE", "I-PHONE", "O", "I-EMAIL", "B-EMAIL", "I-GRADE"]
    assert details(labels) == {(0, 2, "PHONE"), (3, 4, "EMAIL"), (4, 5, "EMAIL"), (5, 6, "GRADE")}


def test_token_joining_a_detail_and_punctuation_is_marked():
    example = {"text": "The grade was (18).", "spans": [["18", "GRADE"]]}
    offsets = [(0, 0), (0, 3), (4, 9), (10, 13), (14, 18), (18, 19), (0, 0)]
    labels = bio_labels(offsets, char_spans(example))
    assert labels == [None, "O", "O", "O", "B-GRADE", "O", None]


def test_longer_detail_wins_where_details_overlap():
    example = {
        "text": "Email 18@example.com. Joy scored 18.",
        "spans": [["18@example.com", "EMAIL"], ["18", "GRADE"], ["Joy", "STUDENT_NAME"]],
    }
    spans = char_spans(example)
    assert [(example["text"][s:e], label) for s, e, label in spans] == [
        ("18@example.com", "EMAIL"),
        ("Joy", "STUDENT_NAME"),
        ("18", "GRADE"),
    ]
    offsets = [(0, 5), (6, 8), (8, 9), (9, 16), (16, 20), (20, 21), (22, 25), (26, 32), (33, 35)]
    assert bio_labels(offsets, spans) == [
        "O",
        "B-EMAIL",
        "I-EMAIL",
        "I-EMAIL",
        "I-EMAIL",
        "O",
        "B-STUDENT_NAME",
        "O",
        "B-GRADE",
    ]


class WordTokenizer:
    """Splits on spaces and adds two special tokens, like a real tokenizer."""

    def __call__(self, text, truncation, max_length, return_offsets_mapping):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        offsets = [(0, 0), *offsets[: max_length - 2], (0, 0)]
        ids = list(range(len(offsets)))
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": offsets}


def test_detail_cut_by_the_length_limit_is_ignored():
    example = {
        "text": "Please call Joy Chebet today",
        "spans": [["Joy Chebet", "STUDENT_NAME"]],
    }
    cut = encode_tokens(WordTokenizer(), example, max_length=5)  # keeps "Please call Joy"
    assert cut["labels"] == [-100, 0, 0, -100, -100]
    whole = encode_tokens(WordTokenizer(), example, max_length=10)
    assert whole["labels"] == [-100, 0, 0, ID("B-STUDENT_NAME"), ID("I-STUDENT_NAME"), 0, -100]


def test_document_metrics():
    result = document_metrics([0, 1, 2, 0], [0, 1, 1, 0])
    assert result["accuracy"] == 0.75
    assert result["NONE"]["f1"] == 1.0


def fake_training_libraries(monkeypatch, dataset_commit):
    """Stand-ins for the training libraries, so the checks that run before any
    data or model is loaded can be tested without installing them."""
    loaded = []

    class FakeApi:
        def dataset_info(self, repo_id, revision):
            return types.SimpleNamespace(sha=dataset_commit)

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    names = [
        "AutoModelForSequenceClassification",
        "AutoModelForTokenClassification",
        "AutoTokenizer",
        "DataCollatorForTokenClassification",
        "DataCollatorWithPadding",
        "Trainer",
        "TrainingArguments",
        "set_seed",
    ]
    modules = {
        "numpy": types.SimpleNamespace(),
        "torch": torch,
        "datasets": types.SimpleNamespace(Dataset=None),
        "huggingface_hub": types.SimpleNamespace(HfApi=FakeApi),
        "transformers": types.SimpleNamespace(**dict.fromkeys(names)),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(train_module, "load_rows", lambda *a: loaded.append(a) or [])
    return loaded


def test_run_stops_if_the_dataset_tag_moved(monkeypatch):
    loaded = fake_training_libraries(monkeypatch, dataset_commit="b" * 40)
    args = argparse.Namespace(
        allow_cpu=False,
        push_to=None,
        dataset="mlinzi-uoem/mlinzi-data",
        revision="v1.0-rc1",
        dataset_commit="a" * 40,
    )
    with pytest.raises(SystemExit, match="now points to b"):
        train_module.train(args)
    assert loaded == []
