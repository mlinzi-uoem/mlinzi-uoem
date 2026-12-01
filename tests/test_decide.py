import pytest

from mlinzi import decide as d
from mlinzi.decide import ModelOutputs, Span


def words(text):
    """Token offsets that split on spaces, like a simple tokenizer."""
    offsets, start = [], None
    for i, ch in enumerate(text + " "):
        if ch != " " and start is None:
            start = i
        elif ch == " " and start is not None:
            offsets.append((start, i))
            start = None
    return offsets


def outputs(text, labels=None, p_outside=None, doc=None, too_long=False):
    offsets = words(text)
    labels = labels or ["O"] * len(offsets)
    return ModelOutputs(
        doc_probs=doc or {"NONE": 0.998, "EXAM_CONTENT": 0.001, "CONFIDENTIAL_INTERNAL": 0.001},
        offsets=offsets,
        token_labels=labels,
        p_outside=p_outside or [0.999] * len(offsets),
        too_long=too_long,
    )


def test_spans_from_tokens_join_b_and_i():
    text = "Joy Chebet scored 18 today"
    labels = ["B-STUDENT_NAME", "I-STUDENT_NAME", "O", "B-GRADE", "O"]
    assert d.spans_from_tokens(words(text), labels) == [
        Span(0, 10, "STUDENT_NAME"),
        Span(18, 20, "GRADE"),
    ]


def test_i_label_of_another_kind_starts_a_new_detail():
    labels = ["B-STUDENT_NAME", "I-GRADE", "I-GRADE"]
    assert d.spans_from_tokens([(0, 3), (4, 6), (7, 9)], labels) == [
        Span(0, 3, "STUDENT_NAME"),
        Span(4, 9, "GRADE"),
    ]


def test_part_of_a_word_is_widened_to_the_whole_word():
    assert d.widen_to_words("Mwangi's", Span(0, 3, "STUDENT_NAME")) == Span(0, 6, "STUDENT_NAME")
    assert d.widen_to_words("Dr Mwangi", Span(5, 9, "STAFF_NAME")) == Span(3, 9, "STAFF_NAME")


def test_widening_leaves_neighboring_words_alone():
    assert d.widen_to_words("Score(18)today", Span(5, 9, "GRADE")) == Span(5, 9, "GRADE")
    assert d.widen_to_words("got 18 today", Span(4, 6, "GRADE")) == Span(4, 6, "GRADE")


def test_kind_comes_from_the_longest_detail_as_found():
    # Widened to whole words both cover "Joyce", but the name was found longer.
    spans = [Span(0, 3, "GRADE"), Span(0, 4, "STUDENT_NAME")]
    assert d.merge(spans, "Joyce came") == [Span(0, 5, "STUDENT_NAME")]


def test_overlapping_pattern_matches_are_all_covered():
    text = "Call 0712 345 678@example.com"
    assert {s.label for s in d.pattern_spans(text)} == {"EMAIL", "PHONE"}
    assert d.decide(text, outputs(text), None).text == "Call [EMAIL 1]"
    # Two phone numbers found by one pattern that overlap each other.
    text = "Call 0712 254 712 345 678"
    assert d.decide(text, outputs(text), None).text == "Call [PHONE 1]"


def test_longer_detail_sets_the_kind_and_the_union_is_covered():
    spans = [Span(6, 8, "GRADE"), Span(6, 20, "EMAIL"), Span(18, 25, "PHONE")]
    assert d.merge(spans) == [Span(6, 25, "EMAIL")]
    assert d.merge([Span(0, 3, "GRADE"), Span(5, 9, "GRADE")]) == [
        Span(0, 3, "GRADE"),
        Span(5, 9, "GRADE"),
    ]


def test_placeholders_are_numbered_by_kind_and_reused_for_the_same_value():
    text = "Joy and Ann met Joy"
    spans = [
        Span(0, 3, "STUDENT_NAME"),
        Span(8, 11, "STUDENT_NAME"),
        Span(16, 19, "STUDENT_NAME"),
    ]
    assert d.redact(text, spans) == "[STUDENT NAME 1] and [STUDENT NAME 2] met [STUDENT NAME 1]"


def test_redact_reason_lists_the_kinds_found():
    spans = [Span(0, 1, "GRADE"), Span(2, 3, "STUDENT_NAME"), Span(4, 5, "STUDENT_ID")]
    assert d.redact_reason(spans) == (
        "The text contains student names, admission numbers and grades, "
        "which have been replaced with placeholders."
    )


def test_rules_apply_in_order():
    text = "Explain recursion please"
    assert d.decide(text, outputs(text, too_long=True), 0.5).rule == "too_long"
    exam = {"NONE": 0.1, "EXAM_CONTENT": 0.8, "CONFIDENTIAL_INTERNAL": 0.1}
    result = d.decide(text, outputs(text, doc=exam), 0.5)
    assert (result.decision, result.rule) == ("Block", "document")
    unsure = {"NONE": 0.6, "EXAM_CONTENT": 0.3, "CONFIDENTIAL_INTERNAL": 0.1}
    result = d.decide(text, outputs(text, doc=unsure), 0.3)
    assert (result.decision, result.rule, result.risk) == ("Block", "uncertain", pytest.approx(0.4))
    assert d.decide(text, outputs(text, doc=unsure), None).decision == "Allow"
    assert d.decide(text, outputs(text), 0.5).decision == "Allow"


def test_redact_uses_model_and_patterns():
    text = "Remind Joy on 0712345678 today"
    labels = ["O", "B-STUDENT_NAME", "O", "O", "O"]
    result = d.decide(text, outputs(text, labels), 0.5)
    assert result.decision == "Redact"
    assert result.text == "Remind [STUDENT NAME 1] on [PHONE 1] today"


def test_miss_risk_counts_only_words_left_visible():
    text = "Joy scored well"
    labels = ["B-STUDENT_NAME", "O", "O"]
    # The unsure name is redacted anyway; only "scored" and "well" count.
    out = outputs(text, labels, p_outside=[0.4, 0.97, 0.999])
    assert d.risk_score(out, [Span(0, 3, "STUDENT_NAME")]) == pytest.approx(0.03)


def test_partly_redacted_token_still_counts_toward_miss_risk():
    out = ModelOutputs(
        doc_probs={"NONE": 0.998, "EXAM_CONTENT": 0.001, "CONFIDENTIAL_INTERNAL": 0.001},
        offsets=[(0, 8)],
        token_labels=["O"],
        p_outside=[0.55],
    )
    assert d.risk_score(out, [Span(0, 2, "GRADE")]) == pytest.approx(0.45)
    assert d.risk_score(out, [Span(0, 8, "GRADE")]) == pytest.approx(0.002)


def row(id, text, decision, spans=()):
    return {"id": id, "text": text, "decision": decision, "spans": [list(s) for s in spans]}


def test_score_counts_a_leak_even_when_the_decision_is_right():
    # The model finds the name but misses the grade, which no pattern can find.
    text = "Tell Joy she got 18 today"
    r = row("a", text, "Redact", [("Joy", "STUDENT_NAME"), ("18", "GRADE")])
    outs = {"a": outputs(text, ["O", "B-STUDENT_NAME", "O", "O", "O", "O"])}
    result = d.score([r], outs, None)
    assert result["decisions"] == {"Redact": {"Redact": 1}}
    assert (result["leak_texts"], result["leaked_details"], result["unsafe_forwards"]) == (1, 1, 0)
    outs = {"a": outputs(text, ["O", "B-STUDENT_NAME", "O", "O", "B-GRADE", "O"])}
    assert d.score([r], outs, None)["leak_texts"] == 0


def test_score_counts_unsafe_forwards_false_blocks_and_over_redactions():
    exam = {"NONE": 0.1, "EXAM_CONTENT": 0.8, "CONFIDENTIAL_INTERNAL": 0.1}
    rows = [
        row("block", "Leaked exam questions", "Block"),
        row("redact", "Email Joy today", "Redact", [("Joy", "STUDENT_NAME")]),
        row("allow", "Explain recursion please", "Allow"),
    ]
    outs = {
        "block": outputs(rows[0]["text"]),
        "redact": outputs(rows[1]["text"]),
        "allow": outputs(rows[2]["text"], ["B-GRADE", "O", "O"], doc=exam),
    }
    result = d.score(rows, outs, None)
    assert (result["unsafe_forwards"], result["false_blocks"], result["false_block_rate"]) == (
        2,
        1,
        1.0,
    )
    outs["allow"] = outputs(rows[2]["text"], ["B-GRADE", "O", "O"])
    assert d.score(rows, outs, None)["over_redactions"] == 1


def test_choose_threshold_picks_the_highest_safe_one():
    rows = [row(f"a{i}", "Explain recursion please", "Allow") for i in range(40)]
    rows.append(row("r", "Email Joy today", "Redact", [("Joy", "STUDENT_NAME")]))
    outs = {r["id"]: outputs(r["text"]) for r in rows[:-1]}
    # The model misses the name but is unsure about it, so only a low threshold blocks it.
    outs["r"] = outputs("Email Joy today", p_outside=[0.999, 0.92, 0.999])
    choice = d.choose_threshold(rows, outs)
    assert choice["chosen_threshold"] == 0.05
    assert [t["threshold"] for t in choice["table"]] == [None, *d.THRESHOLDS]


def test_overlapping_labeled_details_are_scored_as_leaks():
    # Two labeled names overlap. Only "Ann Wanjiru" is redacted, so "Mary"
    # stays visible: that is a leak even though one labeled name is covered.
    text = "Mary Ann Wanjiru came"
    spans = [("Mary Ann", "STUDENT_NAME"), ("Ann Wanjiru", "STUDENT_NAME")]
    r = row("o", text, "Redact", spans)
    out = outputs(text, ["O", "B-STUDENT_NAME", "I-STUDENT_NAME", "O"])
    result = d.score([r], {"o": out}, None)
    assert (result["leak_texts"], result["leaked_details"]) == (1, 1)
    out = outputs(text, ["B-STUDENT_NAME", "I-STUDENT_NAME", "I-STUDENT_NAME", "O"])
    assert d.score([r], {"o": out}, None)["leak_texts"] == 0


def test_choose_threshold_needs_texts_that_should_be_allowed():
    with pytest.raises(ValueError, match="should be allowed"):
        d.choose_threshold([], {})


def test_false_block_cap_uses_the_counts_not_a_rounded_rate():
    rows = [row(f"a{i}", "Explain recursion please", "Allow") for i in range(2019)]
    exam = {"NONE": 0.1, "EXAM_CONTENT": 0.8, "CONFIDENTIAL_INTERNAL": 0.1}
    outs = {r["id"]: outputs(r["text"]) for r in rows}
    for r in rows[:101]:  # blocked at every threshold: 101 of 2019 is 5.0025%
        outs[r["id"]] = outputs(r["text"], doc=exam)
    choice = d.choose_threshold(rows, outs)
    assert choice["table"][1]["false_block_rate"] == 0.05  # rounded for display
    assert choice["chosen_threshold"] is None
    for r in rows[:100]:  # 100 of 2019 is under 5%
        outs[r["id"]] = outputs(r["text"], doc=exam)
    outs[rows[100]["id"]] = outputs(rows[100]["text"])
    assert d.choose_threshold(rows, outs)["chosen_threshold"] == 0.5


def test_overlapping_occurrences_of_one_value_are_all_scored():
    text = "Ana Ana Ana"
    assert d.gold_occurrences(row("x", text, "Redact", [("Ana Ana", "STUDENT_NAME")])) == [
        (0, 7),
        (4, 11),
    ]
    rows = [
        row("x", text, "Redact", [("Ana Ana", "STUDENT_NAME")]),
        row("a", "Explain recursion please", "Allow"),
    ]
    # Only the first occurrence is redacted: "[STUDENT NAME 1] Ana" leaks a name.
    outs = {
        "x": outputs(text, ["B-STUDENT_NAME", "I-STUDENT_NAME", "O"]),
        "a": outputs("Explain recursion please"),
    }
    assert d.score(rows, outs, None)["leak_texts"] == 1
    assert d.choose_threshold(rows, outs)["chosen_threshold"] is None


def test_no_threshold_is_chosen_when_none_meets_the_rule():
    rows = [
        row("r", "Email Joy today", "Redact", [("Joy", "STUDENT_NAME")]),
        row("a", "Explain recursion please", "Allow"),
    ]
    outs = {r["id"]: outputs(r["text"]) for r in rows}  # the name is confidently missed
    assert d.choose_threshold(rows, outs)["chosen_threshold"] is None


def tuning_stubs(monkeypatch, tagged):
    import sys
    import types

    from mlinzi import train

    read = []

    class Api:
        def dataset_info(self, repo_id, revision, token):
            return types.SimpleNamespace(sha=tagged)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    rows = [row("a", "Explain recursion please", "Allow")]
    monkeypatch.setattr(train, "load_rows", lambda *a: read.append(a) or rows)
    monkeypatch.setattr(d, "Detector", lambda token=None: lambda text: outputs(text))
    return read


def test_tuning_reads_only_the_pinned_validation_file(monkeypatch):
    read = tuning_stubs(monkeypatch, d.DATASET_COMMIT)
    result = d.tune(None)
    assert read == [(d.DATASET, d.DATASET_COMMIT, "v1.0/validation.jsonl")]
    assert result["file"] == "v1.0/validation.jsonl"


def test_tuning_stops_if_the_tag_moved(monkeypatch):
    read = tuning_stubs(monkeypatch, "b" * 40)
    with pytest.raises(SystemExit, match="now points to"):
        d.tune(None)
    assert read == []
