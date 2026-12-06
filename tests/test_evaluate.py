import json

import pytest
from test_decide import outputs

from mlinzi import evaluate
from mlinzi.decide import gold_occurrences

EXAM = {"NONE": 0.01, "EXAM_CONTENT": 0.98, "CONFIDENTIAL_INTERNAL": 0.01}

ROWS = [
    # Allowed, and correctly so.
    {"id": "a1", "lang": "en", "text": "Explain recursion simply", "spans": [],
     "doc_label": "NONE", "decision": "Allow"},
    # The email is found by the patterns, so it is redacted.
    {"id": "r1", "lang": "sw", "text": "Mtumie joy@example.ac.ke leo",
     "spans": [["joy@example.ac.ke", "EMAIL"]], "doc_label": "NONE", "decision": "Redact"},
    # The stand-in model finds no names, so this name leaks.
    {"id": "r2", "lang": "mixed", "text": "Mwambie Joy Chebet aje",
     "spans": [["Joy Chebet", "STUDENT_NAME"]], "doc_label": "NONE", "decision": "Redact"},
    # Exam content the document model is told about, so it is blocked.
    {"id": "b1", "lang": "en", "text": "Polish the CAT questions", "spans": [],
     "doc_label": "EXAM_CONTENT", "decision": "Block"},
    # Confidential content the document model misses.
    {"id": "b2", "lang": "en", "text": "Summarize the board minutes", "spans": [],
     "doc_label": "CONFIDENTIAL_INTERNAL", "decision": "Block"},
]  # fmt: skip


@pytest.fixture
def report():
    model = {r["id"]: outputs(r["text"], doc=EXAM if r["id"] == "b1" else None) for r in ROWS}
    return evaluate.tool_report(ROWS, model, 0.5)


def test_overall_scores(report):
    overall = report["overall"]
    assert overall["examples"] == 5 and overall["details"] == 2
    assert overall["confusion"] == {
        "Allow -> Allow": 1,
        "Block -> Allow": 1,
        "Block -> Block": 1,
        "Redact -> Allow": 1,
        "Redact -> Redact": 1,
    }
    assert overall["accuracy"] == 0.6
    assert overall["missed_share"] == 0.5  # 2 of the 4 that needed action were allowed
    assert overall["safe_text_flagged_share"] == 0.0
    assert overall["unsafe_forwards"] == 2 and overall["leaked_details"] == 1


def test_scores_by_language(report):
    assert set(report["by_language"]) == {"en", "sw", "mixed"}
    assert report["by_language"]["sw"]["accuracy"] == 1.0
    assert report["by_language"]["mixed"]["leak_texts"] == 1


def test_blocked_content_by_kind(report):
    assert report["blocked_content"] == {
        "EXAM_CONTENT": {"examples": 1, "blocked": 1},
        "CONFIDENTIAL_INTERNAL": {"examples": 1, "blocked": 0},
    }


def test_mistakes_are_listed_by_id_with_what_leaked(report):
    assert report["mistakes"] == [
        {"id": "r2", "lang": "mixed", "expected": "Redact", "got": "Allow",
         "rule": "allow", "leaked": ["STUDENT_NAME"]},
        {"id": "b2", "lang": "en", "expected": "Block", "got": "Allow",
         "rule": "allow", "leaked": []},
    ]  # fmt: skip


def test_no_result_holds_a_message_or_a_detail(report):
    saved = json.dumps(report)
    for row in ROWS:
        assert row["text"] not in saved
        for value, _ in row["spans"]:
            assert value not in saved


def test_labeled_occurrences_are_the_places_the_scorer_counts():
    row = {
        "text": "Joy Chebet met Joy",
        "spans": [["Joy Chebet", "STUDENT_NAME"], ["Joy", "STAFF_NAME"]],
    }
    places = evaluate.labeled_occurrences(row)
    assert [(s, e) for s, e, _ in places] == gold_occurrences(row)
    assert [label for *_, label in places] == ["STUDENT_NAME", "STAFF_NAME", "STAFF_NAME"]


def test_spread():
    assert evaluate.spread([0.9, 1.0, 0.95]) == {"mean": 0.95, "sd": 0.05, "min": 0.9, "max": 1.0}
    assert evaluate.spread([0.9])["sd"] == 0.0


def test_baselines_run_on_both_test_sets(monkeypatch):
    sets = {"v1.0-test": ROWS[:2], "handwritten": ROWS[2:]}
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: sets)
    result = evaluate.run_baselines(None)
    assert set(result["regex"]) == {"v1.0-test", "handwritten"}
    assert result["regex"]["v1.0-test"]["decisions"]["confusion"] == {
        "Allow -> Allow": 1,
        "Redact -> Redact": 1,
    }
    assert result["test_sets"]["handwritten"]["examples"] == 3
    assert "Joy Chebet" not in json.dumps(result["regex"])


def test_test_sets_are_pinned_to_full_commits():
    for _, commit, filename in evaluate.TEST_SETS.values():
        assert len(commit) == 40 and filename.endswith(".jsonl")


def test_runs_score_every_recorded_run(tmp_path, monkeypatch):
    """Runs the 20-run comparison end to end with tiny untrained models."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from mlinzi.train import DOC_LABELS, TOKEN_LABELS

    words = sorted({w for r in ROWS for w in r["text"].split()} | {"[PAD]", "[UNK]"})
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )

    def tiny(num_labels):
        torch.manual_seed(0)
        config = transformers.BertConfig(
            vocab_size=len(words), hidden_size=8, num_hidden_layers=1,
            num_attention_heads=1, intermediate_size=8, num_labels=num_labels,
        )  # fmt: skip
        return config

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(
        transformers.AutoModelForTokenClassification,
        "from_pretrained",
        lambda *a, **k: transformers.BertForTokenClassification(tiny(len(TOKEN_LABELS))),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *a, **k: transformers.BertForSequenceClassification(tiny(len(DOC_LABELS))),
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    for base in ("org/base-a", "org/base-b"):
        for task in ("tokens", "document"):
            for seed in (1, 2):
                record = {
                    "task": task, "base_model": base, "pushed_to": f"{base}-{task}",
                    "model_commit": "c" * 40, "settings": {"seed": seed},
                }  # fmt: skip
                name = f"{base[-6:]}-{task}-{seed}.json"
                (runs / name).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(evaluate, "RUNS", runs)
    sets = {"v1.0-test": ROWS[:3], "handwritten": ROWS[3:]}
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: sets)

    result = evaluate.run_runs(None)
    assert len(result["runs"]) == 8
    tokens = next(r for r in result["runs"] if r["task"] == "tokens")
    assert set(tokens["scores"]) == {"v1.0-test", "handwritten"}
    assert "detail_f1" in tokens["scores"]["v1.0-test"]
    document = next(r for r in result["runs"] if r["task"] == "document")
    assert 0 <= document["scores"]["handwritten"]["macro_f1"] <= 1
    assert set(result["summary"]) == {
        "org/base-a tokens", "org/base-a document", "org/base-b tokens", "org/base-b document",
    }  # fmt: skip
    assert result["summary"]["org/base-a tokens"]["score"] == "detail_f1"
    assert "Joy Chebet" not in json.dumps(result)


def test_tool_runs_on_both_test_sets(monkeypatch):
    sets = {"v1.0-test": ROWS[:3], "handwritten": ROWS[3:]}
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: sets)
    monkeypatch.setattr(evaluate, "Detector", lambda token: outputs)
    result = evaluate.run_tool(None)
    assert result["threshold"] == 0.5
    assert set(result["results"]) == {"v1.0-test", "handwritten"}
    assert result["results"]["handwritten"]["overall"]["examples"] == 2
    assert result["models"]["tokens"]["commit"] == evaluate.CHOSEN_MODELS["tokens"][1]
