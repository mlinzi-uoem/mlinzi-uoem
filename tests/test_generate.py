import json
import random
from collections import Counter
from pathlib import Path

import pytest

from mlinzi.generate import (
    DATA_DIR,
    DECISION_SHARE,
    LANGUAGE_SHARE,
    Template,
    balance_warnings,
    check_spans,
    count_word,
    decide,
    decisions_below_target,
    fill,
    generate,
    languages_short_of,
    load_templates,
    load_values,
)

VALUES = load_values()


def make(text, doc_label="NONE", lang="en", id="t-01"):
    return Template(id, lang, doc_label, text)


def fill_ok(template, seed=0):
    rng = random.Random(seed)
    for _ in range(20):
        example = fill(template, VALUES, rng)
        if example is not None:
            return example
    raise AssertionError("could not fill template")


def test_repository_templates_load():
    templates = load_templates()
    assert templates
    assert {t.lang for t in templates} == {"en", "sw", "mixed"}


def test_unknown_placeholder_is_rejected(tmp_path):
    (tmp_path / "en.toml").write_text(
        '[[templates]]\nid = "en-x"\ndoc_label = "NONE"\ntext = "Hello {NICKNAME}"\n'
    )
    with pytest.raises(ValueError, match="NICKNAME"):
        load_templates(tmp_path)


def test_spans_match_inserted_values():
    t = make("Email {STUDENT_NAME} ({STUDENT_ID}) at {EMAIL} or {PHONE}.")
    example = fill_ok(t)
    labels = [label for _, label in example["spans"]]
    assert labels == ["STUDENT_NAME", "STUDENT_ID", "EMAIL", "PHONE"]
    for value, _ in example["spans"]:
        assert count_word(value, example["text"]) == 1
    assert "{" not in example["text"]


def test_same_placeholder_is_same_person():
    example = fill_ok(make("Tell {STUDENT_NAME} that {STUDENT_NAME} passed."))
    assert len(example["spans"]) == 1
    name = example["spans"][0][0]
    assert count_word(name, example["text"]) == 2


def test_numbered_placeholder_is_a_different_person():
    for seed in range(20):
        example = fill_ok(make("{STUDENT_NAME} and {STUDENT_NAME_2} swapped seats."), seed)
        names = [value for value, _ in example["spans"]]
        assert len(names) == 2
        assert names[0] != names[1]


def test_grade_never_exceeds_max_marks():
    t = make("{STUDENT_NAME} scored {GRADE} out of {MAX_MARKS}.")
    for seed in range(50):
        example = fill_ok(t, seed)
        grade = int(next(v for v, label in example["spans"] if label == "GRADE"))
        maximum = int(example["text"].rsplit(" out of ", 1)[1].rstrip("."))
        assert 0 <= grade <= maximum


def test_titles_and_courses_are_not_spans():
    example = fill_ok(make("{TITLE} {STAFF_NAME} teaches {COURSE}.", lang="sw"))
    assert [label for _, label in example["spans"]] == ["STAFF_NAME"]
    sw = VALUES["titles"]["sw"]
    assert example["text"].split()[0] in sw["female"] + sw["male"] + sw["any"]


@pytest.mark.parametrize(
    ("text", "doc_label", "decision"),
    [
        ("Explain recursion.", "NONE", "Allow"),
        ("The class average for {COURSE} was 62.", "NONE", "Allow"),
        ("Remind {STUDENT_NAME} about the deadline.", "NONE", "Redact"),
        ("Improve question 1 of the {COURSE} exam.", "EXAM_CONTENT", "Block"),
        ("Summarize the case against {STUDENT_NAME}.", "CONFIDENTIAL_INTERNAL", "Block"),
    ],
)
def test_decision_follows_the_rules(text, doc_label, decision):
    assert fill_ok(make(text, doc_label))["decision"] == decision


def test_ambiguous_values_are_rejected():
    # A grade that also appears elsewhere in the text cannot be marked reliably.
    t = make("{STUDENT_NAME} scored {GRADE} out of 100 in question 5.")
    rng = random.Random(0)
    for _ in range(500):
        example = fill(t, VALUES, rng)
        if example is not None:
            grade = next(v for v, label in example["spans"] if label == "GRADE")
            assert grade not in {"100", "5"}


def test_count_word_ignores_partial_matches():
    assert count_word("18", "STU-0187 scored 18") == 1
    assert count_word("18", "STU-0187") == 0


def test_check_spans_after_rewording():
    example = {
        "text": "Please email Grace Achieng today.",
        "spans": [["Grace Achieng", "STUDENT_NAME"]],
    }
    assert check_spans(example)
    reworded = {**example, "text": "Please email Grace today."}
    assert not check_spans(reworded)


def test_generate_is_reproducible_and_unique():
    first = generate(30, seed=7)
    second = generate(30, seed=7)
    assert first == second
    assert len({e["text"] for e in first}) == 30
    assert all(check_spans(e) for e in first)


def test_output_matches_seed_format():
    seed_example = json.loads(Path(DATA_DIR, "seed", "seed.jsonl").read_text().splitlines()[0])
    generated = generate(5, seed=1)[0]
    assert set(seed_example) <= set(generated)


def test_seed_decisions_follow_the_rules():
    for line in Path(DATA_DIR, "seed", "seed.jsonl").read_text().splitlines():
        example = json.loads(line)
        assert decide(example["doc_label"], bool(example["spans"])) == example["decision"]


def test_decisions_below_target_are_reported():
    examples = [{"decision": "Redact"}] * 9 + [{"decision": "Allow"}]
    assert set(decisions_below_target(examples)) == {"Allow", "Block"}
    balanced = [{"decision": d} for d in ["Allow"] * 35 + ["Redact"] * 40 + ["Block"] * 25]
    assert decisions_below_target(balanced) == {}


def test_decisions_below_target_cutoff():
    at_cutoff = [{"decision": d} for d in ["Allow"] * 40 + ["Redact"] * 35 + ["Block"] * 25]
    assert decisions_below_target(at_cutoff) == {}
    beyond = [{"decision": d} for d in ["Allow"] * 41 + ["Redact"] * 34 + ["Block"] * 25]
    assert set(decisions_below_target(beyond)) == {"Redact"}


def test_used_up_kind_does_not_stop_the_others():
    templates = [
        make("Explain recursion.", id="en-allow-x"),
        make("Review this exam, tafadhali.", "EXAM_CONTENT", "mixed", "mixed-block-x"),
    ]
    examples = generate(2, seed=4, templates=templates, values={})
    assert sorted(e["decision"] for e in examples) == ["Allow", "Block"]
    with pytest.raises(RuntimeError):
        generate(3, seed=4, templates=templates, values={})


def test_every_template_gets_a_turn_before_a_kind_is_used_up():
    templates = [make(f"Question {i}.", id=f"en-allow-{i}") for i in range(3)]
    examples = generate(3, seed=718, templates=templates, values={})
    assert sorted(e["text"] for e in examples) == ["Question 0.", "Question 1.", "Question 2."]
    with pytest.raises(RuntimeError):
        generate(4, seed=718, templates=templates, values={})


def test_a_kind_that_misses_once_stays_in_use():
    templates = [
        make("Revise {COURSE}.", id="en-allow-course"),
        make("Exam {COURSE}, {MAX_MARKS} or {MAX_MARKS_2}.", "EXAM_CONTENT", id="en-block"),
    ]
    examples = generate(120, seed=0, templates=templates, values=VALUES)
    # Each course code with and without its space: every Allow text gets used.
    allow = [e for e in examples if e["decision"] == "Allow"]
    assert len(allow) == 2 * len(VALUES["course_codes"])


def test_deeper_search_finds_texts_a_quick_search_misses(monkeypatch):
    import mlinzi.generate as gen

    deep_finds = []
    quick_search = gen._new_example

    def spy(pool, values, rng, seen_texts, tries=gen.MAX_ATTEMPTS):
        example = quick_search(pool, values, rng, seen_texts, tries)
        if tries > gen.MAX_ATTEMPTS:
            deep_finds.append(example is not None)
        return example

    monkeypatch.setattr(gen, "_new_example", spy)
    templates = [make("Revise {COURSE}.", id="en-allow-course")]
    # Each course code with and without its space.
    possible = 2 * len(VALUES["course_codes"])
    examples = generate(possible, seed=128, templates=templates, values=VALUES)
    assert len({e["text"] for e in examples}) == possible
    assert any(deep_finds)
    with pytest.raises(RuntimeError, match="may be left"):
        generate(possible + 1, seed=128, templates=templates, values=VALUES)


def test_error_says_when_every_template_is_used():
    templates = [make("Explain recursion.", id="en-allow-x")]
    with pytest.raises(RuntimeError, match="every template has been used"):
        generate(2, seed=0, templates=templates, values={})


def test_languages_short_of_a_decision():
    en = [{"lang": "en", "decision": d} for d in ["Allow"] * 35 + ["Redact"] * 40 + ["Block"] * 25]
    sw = [{"lang": "sw", "decision": d} for d in ["Allow"] * 25 + ["Redact"] * 50 + ["Block"] * 25]
    assert languages_short_of(en + sw, "Allow") == ["sw"]
    assert languages_short_of(en + sw, "Redact") == []


def test_each_language_is_checked_on_its_own():
    def rows(lang, allow, redact, block):
        return [
            {"lang": lang, "decision": d}
            for d in ["Allow"] * allow + ["Redact"] * redact + ["Block"] * block
        ]

    # Block is 22% overall, within 5 points, but 19% in mixed.
    examples = rows("en", 35, 37, 28) + rows("sw", 35, 39, 26) + rows("mixed", 35, 46, 19)
    assert balance_warnings(examples) == ["Warning: Block is 19.0% of mixed examples (target 25%)."]


def test_cli_prints_language_warnings(monkeypatch, capsys, tmp_path):
    import mlinzi.generate as gen

    mixed = [{"id": "m", "lang": "mixed", "text": "x", "decision": "Redact"}]
    monkeypatch.setattr(gen, "generate", lambda count, seed: mixed)
    gen.main(["--count", "1", "--out", str(tmp_path / "out.jsonl")])
    out = capsys.readouterr().out
    assert "Warning: Allow is 0.0% of mixed examples (target 35%)." in out


def test_default_templates_keep_each_language_mix():
    for seed in range(10):
        examples = generate(960, seed=seed)
        assert balance_warnings(examples) == [], seed


def test_larger_run_keeps_the_ids_of_a_smaller_run():
    smaller = generate(600, seed=42)
    larger = generate(960, seed=42)
    assert larger[: len(smaller)] == smaller


def test_default_templates_meet_target_shares():
    examples = generate(960, seed=42)
    for key, targets in (("lang", LANGUAGE_SHARE), ("decision", DECISION_SHARE)):
        counts = Counter(e[key] for e in examples)
        for name, target in targets.items():
            assert abs(counts[name] / len(examples) - target) <= 0.05, (name, counts)


def test_value_formats():
    import re

    t = make("{STUDENT_NAME} {STUDENT_ID} {PHONE} {EMAIL} {NATIONAL_ID} for {COURSE}.")
    for seed in range(100):
        example = fill_ok(t, seed)
        values = dict((label, value) for value, label in example["spans"])
        assert re.fullmatch(r"[A-Z]\d{3}/\d{5}/20\d{2}|STU-\d{4}", values["STUDENT_ID"])
        digits = re.sub(r"\D", "", values["PHONE"])
        assert re.fullmatch(r"0(7\d|1\d\d)\d+|254(7\d|1\d\d)\d+", digits)
        assert len(digits) in (10, 12)
        assert re.fullmatch(r"\d{8,9}", values["NATIONAL_ID"])
        assert "@" in values["EMAIL"]
        assert re.search(r"for [A-Z]{3} ?\d{3}\.$", example["text"])


@pytest.mark.parametrize("phrase", ["out of 30", "kati ya 30"])
def test_grade_respects_a_written_maximum(phrase):
    t = make(f"CAT ya {{STUDENT_NAME}} ni {{GRADE}} {phrase}.")
    for seed in range(50):
        grade = int(next(v for v, label in fill_ok(t, seed)["spans"] if label == "GRADE"))
        assert 0 <= grade <= 30


def test_confidential_words_do_not_decide_block():
    # Words like "confidential" or "siri" must not be a shortcut to Block:
    # most texts with them should not be blocked, and most blocked texts should not have them.
    import re

    words = re.compile(
        r"confidential|internal|private|\bsiri\b|usiri|binafsi|unreleased|not been released"
        r"|haujatolewa|bado haujafanyika|bado haujafanywa|hawajaufanya|haijaidhinishwa",
        re.IGNORECASE,
    )
    examples = generate(1200, seed=42)
    with_words = [e for e in examples if words.search(e["text"])]
    blocked = [e for e in examples if e["decision"] == "Block"]
    both = [e for e in with_words if e["decision"] == "Block"]
    assert len(both) / len(with_words) < 0.5
    assert len(both) / len(blocked) < 0.5


@pytest.mark.parametrize("lang", ["en", "sw", "mixed"])
def test_titles_match_the_person(lang):
    female = set(VALUES["first_names_female"])
    male = set(VALUES["first_names_male"])
    titles = VALUES["titles"][lang]
    t = make("{TITLE} {STAFF_NAME} and {TITLE} {STAFF_NAME_2} will chair the meeting.", lang=lang)
    for seed in range(200):
        words = fill_ok(t, seed)["text"].split()
        for title, first in [(words[0], words[1]), (words[4], words[5])]:
            if title in titles["female"]:
                assert first in female
            elif title in titles["male"]:
                assert first in male
            else:
                assert title in titles["any"]
