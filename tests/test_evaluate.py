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
    assert overall["examples"] == 5
    assert overall["same_measure_for_all_methods"] == {
        "details": 2,
        "left_visible": 1,
        "left_visible_share": 0.5,
    }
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
         "rule": "allow", "leaked": ["STUDENT_NAME"], "over_redacted": 0},
        {"id": "b2", "lang": "en", "expected": "Block", "got": "Allow",
         "rule": "allow", "leaked": [], "over_redacted": 0},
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


@pytest.fixture
def fake_presidio(monkeypatch):
    """Presidio stand-in that finds only the first name in "Joy Chebet"."""
    from mlinzi import presidio_baseline

    def detect(analyzer, text):
        start = text.find("Joy")
        return [(start, start + 3, "NAME")] if start >= 0 else []

    monkeypatch.setattr(presidio_baseline, "build_analyzer", lambda: "analyzer")
    monkeypatch.setattr(presidio_baseline, "detect", detect)
    monkeypatch.setattr(presidio_baseline, "evaluate", lambda rows, analyzer: {"own": "scores"})


def test_baselines_run_on_both_test_sets(monkeypatch, fake_presidio):
    sets = {"v1.0-test": ROWS[:2], "handwritten": ROWS[2:]}
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: sets)
    result = evaluate.run_baselines(None)
    assert set(result["regex"]) == set(result["presidio"]) == {"v1.0-test", "handwritten"}
    assert result["regex"]["v1.0-test"]["decisions"]["confusion"] == {
        "Allow -> Allow": 1,
        "Redact -> Redact": 1,
    }
    assert result["presidio"]["handwritten"]["own"] == "scores"
    # The shared measure: the regex hides the email; Presidio's "Joy" leaves
    # part of "Joy Chebet" visible, so that detail still counts as visible.
    assert result["regex"]["v1.0-test"]["same_measure_for_all_methods"]["left_visible"] == 0
    shared = result["presidio"]["handwritten"]["same_measure_for_all_methods"]
    assert shared == {"details": 1, "left_visible": 1, "left_visible_share": 1.0}
    assert result["test_sets"]["handwritten"]["examples"] == 3
    assert "Joy Chebet" not in json.dumps(result)


def test_baselines_stop_before_opening_the_test_sets_without_presidio(monkeypatch):
    from mlinzi import presidio_baseline

    def missing():
        raise ImportError("No module named 'presidio_analyzer'")

    opened = []
    monkeypatch.setattr(presidio_baseline, "build_analyzer", missing)
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: opened.append(True))
    with pytest.raises(evaluate.Stop, match="Presidio is not ready"):
        evaluate.run_baselines(None)
    assert opened == []


def test_test_sets_are_pinned_to_full_commits():
    for _, commit, filename in evaluate.TEST_SETS.values():
        assert len(commit) == 40 and filename.endswith(".jsonl")


def test_runs_score_every_recorded_run(tmp_path, monkeypatch):
    """Runs the 20-run comparison end to end with tiny untrained models."""
    pytest.importorskip("datasets")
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
                    "metrics": {},
                }  # fmt: skip
                name = f"{base[-6:]}-{task}-{seed}.json"
                (runs / name).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(evaluate, "RUNS", runs)
    sets = {"v1.0-test": ROWS[:3], "handwritten": ROWS[3:]}
    opened = []
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: opened.append(1) or sets)
    monkeypatch.setattr(evaluate, "check_models", lambda models, token: None)
    monkeypatch.setattr(evaluate, "_rows", lambda *a, **k: ROWS)
    monkeypatch.setattr(evaluate, "EXPECTED_RUNS", 8)

    # A record without its validation scores is refused.
    with pytest.raises(evaluate.Stop, match="has no recorded"):
        evaluate.run_runs(None)

    # Record the scores these models really give on the "validation" rows,
    # then change one: a run that does not reproduce its recorded scores
    # stops the evaluation before any test set is opened.
    paths = sorted(runs.glob("*.json"))
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        tokenizer, model = evaluate.load_run(record, None)
        scores = evaluate.score_run(model, tokenizer, record["task"], ROWS)
        record["metrics"] = {
            f"eval_{k}": scores[k] for k in evaluate.VALIDATION_SCORES[record["task"]]
        }
        path.write_text(json.dumps(record), encoding="utf-8")
    honest = paths[0].read_text(encoding="utf-8")
    changed = json.loads(honest)
    key = next(iter(changed["metrics"]))
    changed["metrics"][key] = "something else"
    paths[0].write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(evaluate.Stop, match="on the validation set gives"):
        evaluate.run_runs(None)
    assert opened == []

    paths[0].write_text(honest, encoding="utf-8")
    result = evaluate.run_runs(None)
    assert opened == [1]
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
    monkeypatch.setattr(evaluate, "check_models", lambda models, token: None)
    result = evaluate.run_tool(None)
    assert result["threshold"] == 0.5
    assert set(result["results"]) == {"v1.0-test", "handwritten"}
    assert result["results"]["handwritten"]["overall"]["examples"] == 2
    assert result["models"]["tokens"]["commit"] == evaluate.CHOSEN_MODELS["tokens"][1]


def test_the_recorded_runs_are_all_there():
    assert len(list(evaluate.RUNS.glob("*.json"))) == evaluate.EXPECTED_RUNS


def test_over_redactions_are_listed_even_when_the_decision_is_right():
    row = {
        "id": "r9",
        "lang": "en",
        "text": "Ask Joy Chebet or mail joy@example.ac.ke",
        "spans": [["Joy Chebet", "STUDENT_NAME"]],
        "doc_label": "NONE",
        "decision": "Redact",
    }
    labels = ["O", "B-STUDENT_NAME", "I-STUDENT_NAME", "O", "O", "O"]
    report = evaluate.tool_report([row], {"r9": outputs(row["text"], labels=labels)}, 0.5)
    assert report["overall"]["over_redactions"] == 1
    assert report["mistakes"] == [
        {"id": "r9", "lang": "en", "expected": "Redact", "got": "Redact",
         "rule": "details", "leaked": [], "over_redacted": 1},
    ]  # fmt: skip


def test_macro_f1_is_rounded_once():
    assert evaluate.macro_f1([0, 1, 1, 2], [0, 1, 2, 0], 3) == 0.4444


def test_a_blocked_text_leaves_nothing_visible():
    row = ROWS[1]
    assert evaluate.visible_details([row], {row["id"]: None})["left_visible"] == 0
    assert evaluate.visible_details([row], {row["id"]: []})["left_visible"] == 1


class FakeHub:
    def __init__(self, tag=evaluate.DATASET_COMMIT, private=True):
        self.tag, self.private = tag, private

    def dataset_info(self, repo_id, revision=None, token=None):
        from types import SimpleNamespace

        return SimpleNamespace(sha=self.tag, private=self.private)


def test_the_hand_written_set_must_still_be_private(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeHub(private=False))
    monkeypatch.setattr(evaluate, "_rows", lambda *a, **k: pytest.fail("a test set was opened"))
    with pytest.raises(evaluate.Stop, match="is public"):
        evaluate.load_test_sets("token")


def test_the_v1_tag_must_not_have_moved(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeHub(tag="0" * 40))
    with pytest.raises(evaluate.Stop, match="now points to"):
        evaluate.load_test_sets("token")


def test_the_token_is_passed_to_every_download(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    tokens = []

    def download(dataset, filename, repo_type, revision, token):
        tokens.append(token)
        raise FileNotFoundError

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeHub())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(FileNotFoundError):
        evaluate.load_test_sets("secret-token")
    assert tokens == ["secret-token"]


def test_a_saved_result_is_not_replaced_without_overwrite(tmp_path, monkeypatch):
    out = tmp_path / "tool.json"
    out.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evaluate, "run_tool", lambda args: pytest.fail("the evaluation ran"))
    with pytest.raises(SystemExit, match="already exists"):
        evaluate.main(["tool", "--out", str(out)])


def test_a_failure_shows_only_its_type(tmp_path, monkeypatch, capsys):
    preflight_done(tmp_path)

    def fail(args):
        raise ValueError("could not read 'Mwambie Joy Chebet aje'")

    monkeypatch.setattr(evaluate, "run_tool", fail)
    with pytest.raises(SystemExit) as stop:
        evaluate.main(["tool", "--out", str(tmp_path / "tool.json")])
    assert str(stop.value.code) == "Stopped (ValueError)."
    printed = capsys.readouterr()
    assert "Joy" not in printed.out + printed.err
    assert not (tmp_path / "tool.json").exists()


def preflight_done(folder):
    (folder / "preflight.json").write_text(
        json.dumps({"code_commit": evaluate._commit()}), encoding="utf-8"
    )


def test_a_library_exit_shows_only_its_type(tmp_path, monkeypatch, capsys):
    preflight_done(tmp_path)

    def fail(args):
        raise SystemExit("Mwambie Joy Chebet aje")

    monkeypatch.setattr(evaluate, "run_tool", fail)
    with pytest.raises(SystemExit) as stop:
        evaluate.main(["tool", "--out", str(tmp_path / "tool.json")])
    assert str(stop.value.code) == "Stopped (SystemExit)."
    printed = capsys.readouterr()
    assert "Joy" not in printed.out + printed.err


def test_the_evaluators_own_stops_keep_their_message(tmp_path, monkeypatch):
    preflight_done(tmp_path)

    def stop(args):
        raise evaluate.Stop("v1.0 now points to 000, not 111.")

    monkeypatch.setattr(evaluate, "run_tool", stop)
    with pytest.raises(SystemExit) as stopped:
        evaluate.main(["tool", "--out", str(tmp_path / "tool.json")])
    assert str(stopped.value.code) == "v1.0 now points to 000, not 111."


def test_a_failed_save_keeps_the_previous_result(tmp_path, monkeypatch):
    preflight_done(tmp_path)
    out = tmp_path / "tool.json"
    out.write_text('{"previous": true}', encoding="utf-8")
    # Not JSON: fails while the result is being written.
    monkeypatch.setattr(evaluate, "run_tool", lambda args: {"bad": {1, 2}})
    with pytest.raises(SystemExit, match="Stopped"):
        evaluate.main(["tool", "--out", str(out), "--overwrite"])
    assert out.read_text(encoding="utf-8") == '{"previous": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preflight.json", "tool.json"]


def test_a_failed_move_keeps_the_previous_result(tmp_path, monkeypatch):
    out = tmp_path / "tool.json"
    out.write_text('{"previous": true}', encoding="utf-8")

    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(evaluate.os, "replace", full)
    with pytest.raises(OSError):
        evaluate.save({"new": True}, out)
    assert out.read_text(encoding="utf-8") == '{"previous": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["tool.json"]


def test_preflight_checks_everything_without_opening_a_test_set(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    import shutil
    from types import SimpleNamespace

    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=80e9))
    done = []
    monkeypatch.setattr(evaluate, "check_test_sets", lambda token: done.append("test sets"))
    monkeypatch.setattr(
        evaluate, "recorded_runs", lambda: [{"pushed_to": "r", "model_commit": "c"}]
    )
    monkeypatch.setattr(evaluate, "check_models", lambda models, token: done.append(len(models)))
    monkeypatch.setattr(evaluate, "presidio_analyzer", lambda: done.append("presidio"))
    monkeypatch.setattr(evaluate, "check_runs", lambda records, token: done.append("runs"))
    monkeypatch.setattr(evaluate, "load_test_sets", lambda token: pytest.fail("opened"))
    monkeypatch.setattr(evaluate, "_rows", lambda *a, **k: pytest.fail("opened"))
    result = evaluate.run_preflight(None)
    assert done == ["test sets", 2, 1, "presidio", "runs"]
    assert len(result["checked"]) == 5


def test_preflight_stops_without_enough_disk(monkeypatch):
    pytest.importorskip("huggingface_hub")
    import shutil
    from types import SimpleNamespace

    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=5e9))
    with pytest.raises(evaluate.Stop, match="5 GB free"):
        evaluate.run_preflight(None)


def test_scoring_parts_need_preflight_on_this_code(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "run_tool", lambda args: pytest.fail("scored"))
    out = str(tmp_path / "tool.json")
    with pytest.raises(SystemExit, match="Run preflight first"):
        evaluate.main(["tool", "--out", out])
    (tmp_path / "preflight.json").write_text('{"code_commit": "other"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="from other code"):
        evaluate.main(["tool", "--out", out])
    preflight_done(tmp_path)
    monkeypatch.setattr(evaluate, "run_tool", lambda args: {"scored": True})
    evaluate.main(["tool", "--out", out])
    assert json.loads((tmp_path / "tool.json").read_text(encoding="utf-8")) == {"scored": True}


def test_preflight_itself_does_not_need_a_previous_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "run_preflight", lambda args: {"checked": []})
    evaluate.main(["preflight", "--out", str(tmp_path / "preflight.json")])
    assert (tmp_path / "preflight.json").exists()


def test_a_failed_close_removes_the_temporary_file(tmp_path, monkeypatch):
    out = tmp_path / "tool.json"
    out.write_text('{"previous": true}', encoding="utf-8")
    real = evaluate.os.fdopen

    class Full:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self.file

        def __exit__(self, *exc):
            self.file.close()
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(evaluate.os, "fdopen", lambda *a, **k: Full(real(*a, **k)))
    with pytest.raises(OSError):
        evaluate.save({"new": True}, out)
    assert out.read_text(encoding="utf-8") == '{"previous": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["tool.json"]


def test_check_runs_requires_and_compares_the_recorded_scores(monkeypatch):
    record = {
        "task": "document",
        "pushed_to": "org/model",
        "model_commit": "c" * 40,
        "metrics": {"eval_accuracy": 0.9, "eval_NONE": {"f1": 1.0}},
    }
    with pytest.raises(evaluate.Stop, match="no recorded EXAM_CONTENT, CONFIDENTIAL_INTERNAL"):
        evaluate.check_runs([record], None)
    scores = {"accuracy": 0.9, "NONE": {"f1": 1.0}, "EXAM_CONTENT": {"f1": 0.5},
              "CONFIDENTIAL_INTERNAL": {"f1": 0.7}, "macro_f1": 0.7333}  # fmt: skip
    record["metrics"] |= {
        "eval_EXAM_CONTENT": {"f1": 0.5},
        "eval_CONFIDENTIAL_INTERNAL": {"f1": 0.7},
    }
    record["metrics"]["eval_loss"] = 0.123  # not compared
    monkeypatch.setattr(evaluate, "_rows", lambda *a, **k: [])
    monkeypatch.setattr(evaluate, "load_run", lambda record, token: (None, None))
    monkeypatch.setattr(evaluate, "score_run", lambda *a: scores)
    evaluate.check_runs([record], None)
    scores["EXAM_CONTENT"] = {"f1": 0.0}
    with pytest.raises(evaluate.Stop, match="gives EXAM_CONTENT"):
        evaluate.check_runs([record], None)
