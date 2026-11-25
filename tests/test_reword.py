from collections import Counter

from mlinzi.generate import generate
from mlinzi.reword import check, problems, sample

ORIGINAL = {
    "id": "gen-00001",
    "lang": "en",
    "text": (
        "Draft an email to Joy Chebet, admission number B141/73012/2024, "
        "saying her CAT is 22 out of 30."
    ),
    "spans": [
        ["Joy Chebet", "STUDENT_NAME"],
        ["B141/73012/2024", "STUDENT_ID"],
        ["22", "GRADE"],
    ],
    "doc_label": "NONE",
    "decision": "Redact",
    "template_id": "en-marks-01",
}


def test_good_rewording_passes():
    text = "Hi, please help me write to Joy Chebet (B141/73012/2024)? Her CAT was 22 out of 30."
    assert problems(ORIGINAL, text) == []


def test_changed_value_is_rejected():
    text = "Write to Joy Chebeti (B141/73012/2024) about her CAT score of 22 out of 30."
    assert any("STUDENT_NAME" in p for p in problems(ORIGINAL, text))


def test_dropped_value_is_rejected():
    text = "Write to Joy Chebet about her CAT score of 22 out of 30."
    assert any("STUDENT_ID" in p for p in problems(ORIGINAL, text))


def test_new_number_or_email_is_rejected():
    text = "Write to Joy Chebet (B141/73012/2024, joy@example.com) about her CAT: 22 out of 30."
    assert any("new detail" in p for p in problems(ORIGINAL, text))
    text = "Call Joy Chebet on 0712345678 about B141/73012/2024 and her CAT of 22 out of 30."
    assert any("new detail" in p for p in problems(ORIGINAL, text))


def test_unchanged_text_is_rejected():
    assert "not reworded" in problems(ORIGINAL, ORIGINAL["text"])


def test_check_copies_labels_from_the_original():
    reworded = [
        {
            "source_id": "gen-00001",
            "text": "Please email Joy Chebet, B141/73012/2024: CAT 22 out of 30.",
        },
        {"source_id": "gen-00001", "text": "Email Joy Chebet about her CAT."},
        {"source_id": "gen-99999", "text": "Anything."},
    ]
    kept, rejected = check(reworded, [ORIGINAL])
    assert len(kept) == 1
    assert kept[0]["id"] == "gen-00001-r1"
    assert kept[0]["spans"] == ORIGINAL["spans"]
    assert kept[0]["decision"] == "Redact"
    assert kept[0]["reworded"] is True
    assert [source_id for source_id, _ in rejected] == ["gen-00001", "gen-99999"]


def test_sample_keeps_the_language_mix():
    examples = generate(200, seed=3)
    chosen = sample(examples, 40, seed=1)
    langs_all = Counter(e["lang"] for e in examples)
    langs_chosen = Counter(e["lang"] for e in chosen)
    for lang, n in langs_all.items():
        assert abs(langs_chosen[lang] - round(40 * n / 200)) <= 1
    assert len(chosen) == 40
    assert len(sample(examples, 10, seed=1)) == 10
    assert {"id", "lang", "text", "keep"} == set(chosen[0])
