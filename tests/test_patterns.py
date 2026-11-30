import pytest

from mlinzi.generate import generate
from mlinzi.patterns import decide, evaluate, find


def found(text):
    return [(m.label, m.value) for m in find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # English
        ("Call me on 0712 345 678 after class.", [("PHONE", "0712 345 678")]),
        ("Her number is +254 110 123 456.", [("PHONE", "+254 110 123 456")]),
        ("Text 254712345678 or 0118123456.", [("PHONE", "254712345678"), ("PHONE", "0118123456")]),
        ("Send it to a.wanjiru@example.ac.ke today.", [("EMAIL", "a.wanjiru@example.ac.ke")]),
        ("Admission number B141/31625/2024 is missing.", [("STUDENT_ID", "B141/31625/2024")]),
        ("Student STU-0457 asked for a transcript.", [("STUDENT_ID", "STU-0457")]),
        ("My ID number is 28540070.", [("NATIONAL_ID", "28540070")]),
        ("The Maisha Namba 123456789 is on the form.", [("NATIONAL_ID", "123456789")]),
        # Kiswahili
        ("Nipigie kwa 0712 345 678 kesho asubuhi.", [("PHONE", "0712 345 678")]),
        (
            "Barua pepe yangu ni 31625@student.example.ac.ke.",
            [("EMAIL", "31625@student.example.ac.ke")],
        ),
        ("Nambari yangu ya usajili ni E220/29798/2024.", [("STUDENT_ID", "E220/29798/2024")]),
        ("Kitambulisho changu ni 31234567.", [("NATIONAL_ID", "31234567")]),
        # Mixed
        (
            "Admission number yangu ni A101/15366/2018, nitumie email.",
            [("STUDENT_ID", "A101/15366/2018")],
        ),
    ],
)
def test_patterns_find_details(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The CAT for CSC 211 is out of 30 and the exam out of 70.",
        "The meeting is on 10/12/2026 at 2 pm in the Senate boardroom.",
        "Fees of 40,000 are due by 2027.",
        "Swali la 2 lina alama 10, na mtihani ni wa saa 3.",
        "Explain the difference between IPv4 and IPv6 addresses.",
        "Kikao kitafanyika tarehe 7/12/2026 saa 11:00.",
    ],
)
def test_patterns_ignore_ordinary_numbers(text):
    assert find(text) == []


def test_overlapping_matches_keep_one_label():
    # The serial inside an email or admission number is not also an ID number.
    assert found("31625@student.example.ac.ke") == [("EMAIL", "31625@student.example.ac.ke")]
    assert [m.label for m in find("B141/31625/2024")] == ["STUDENT_ID"]


def test_patterns_never_block():
    assert decide("Here is the unreleased exam paper for CSC 223.") == "Allow"
    assert decide("Call 0712 345 678.") == "Redact"


def test_evaluate_reports_scores():
    result = evaluate(generate(200, seed=5))
    spans = result["spans"]
    assert result["examples"] == 200
    assert set(spans["by_label"]) >= {"PHONE", "EMAIL", "STUDENT_ID", "NATIONAL_ID", "STUDENT_NAME"}
    assert spans["by_label"]["STUDENT_NAME"]["recall"] == 0.0
    assert spans["pattern_labels"]["recall"] > 0.9
    assert 0 <= result["decisions"]["accuracy"] <= 1
