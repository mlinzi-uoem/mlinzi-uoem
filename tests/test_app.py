"""The demo page's settings for a public server, checked on a running page."""

import importlib.util
import json
import time
from pathlib import Path

import pytest
from test_decide import outputs

from mlinzi.decide import REASONS
from mlinzi.demo import MAX_CHARS

gr = pytest.importorskip("gradio")
httpx = pytest.importorskip("httpx")
gradio_client = pytest.importorskip("gradio_client")


def load_app():
    spec = importlib.util.spec_from_file_location("demo_app", Path("app/app.py"))
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app


@pytest.fixture(scope="module")
def app():
    return load_app()


@pytest.fixture(scope="module")
def page(app):
    page = app.build(outputs)
    app.launch(page, server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
    yield page
    page.close()


def test_main_starts_the_page_with_the_public_settings(app, monkeypatch):
    started = {}
    monkeypatch.setattr(app, "Detector", lambda token: outputs)
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **options: started.update(options))
    monkeypatch.setattr("sys.argv", ["app.py", "--host", "0.0.0.0"])
    app.main()
    assert started["server_name"] == "0.0.0.0"
    assert started["run_history"] is False
    assert started["app_kwargs"] == app.LAUNCH["app_kwargs"]


def test_messages_are_not_kept_in_the_browser_run_history(page):
    config = httpx.get(page.local_url + "config", timeout=30).json()
    assert config["run_history"] is False


def test_the_textbox_does_not_cut_long_pastes(page):
    config = httpx.get(page.local_url + "config", timeout=30).json()
    (message,) = [c for c in config["components"] if c["props"].get("label") == "Your message"]
    assert message["props"].get("max_length") is None


def test_requests_cannot_skip_the_queue(page):
    url = page.local_url + "gradio_api/run/check"
    response = httpx.post(url, json={"data": ["hello"]}, timeout=30)
    assert response.status_code != 200


def test_queue_is_bounded_and_runs_one_message_at_a_time(page):
    assert page._queue.max_size == 20
    assert page._queue.default_concurrency_limit == 1
    assert all(fn.concurrency_limit in ("default", 1) for fn in page.fns.values())


@pytest.mark.parametrize("route", ["upload", "upload/", "process_recording", "component_server"])
@pytest.mark.parametrize("content", [b"", b"a", b"abc"])
def test_uploads_are_refused_on_every_route(page, route, content):
    url = page.local_url + "gradio_api/" + route
    for field in ("files", "file", "data"):
        response = httpx.post(url, files={field: ("x.wav", content)}, timeout=30)
        assert response.status_code == 403


def test_upload_route_is_refused_without_multipart(page):
    url = page.local_url + "gradio_api/upload"
    response = httpx.post(url, content=b"abc", timeout=30)
    assert response.status_code == 403


def test_conflicting_content_type_headers_are_refused(page):
    url = page.local_url + "gradio_api/queue/join"
    headers = [("content-type", "application/json"), ("content-type", "multipart/form-data")]
    response = httpx.post(url, content=b"{}", headers=headers, timeout=30)
    assert response.status_code == 400


def join(page, fn_name, data):
    (fn_index,) = [i for i, fn in page.fns.items() if fn.name == fn_name]
    body = {"data": data, "fn_index": fn_index, "session_hash": "test", "event_data": None}
    return httpx.post(page.local_url + "gradio_api/queue/join", json=body, timeout=30)


@pytest.mark.parametrize(
    "value",
    [
        {"path": "https://example.com/x.txt", "meta": {"_type": "gradio.FileData"}},
        {"path": "https://example.com/x.txt"},
        [{"nested": {"path": "/etc/hostname"}}],
    ],
)
def test_file_objects_in_event_data_are_refused(page, value, monkeypatch):
    fetched = []

    async def move(*args, **kwargs):
        fetched.append(args)
        raise AssertionError("the page should not fetch files")

    monkeypatch.setattr(gr.processing_utils, "async_move_files_to_cache", move)
    assert join(page, "<lambda>", [value]).status_code == 422
    time.sleep(0.5)
    assert fetched == []


def test_text_and_example_clicks_still_join_the_queue(page):
    assert join(page, "<lambda>", ["hello"]).status_code == 200
    assert join(page, "load_example", [0]).status_code == 200


@pytest.mark.parametrize("url", ["https://example.com/x.txt", "HTTP://example.com/x.txt"])
def test_file_route_does_not_fetch_urls(page, url, monkeypatch):
    fetched = []

    async def fetch(url, request):
        fetched.append(url)
        raise AssertionError("the page should not fetch URLs")

    monkeypatch.setattr(gr.routes, "secure_url_stream_response", fetch)
    for method in ("GET", "HEAD"):
        response = httpx.request(method, page.local_url + "gradio_api/file=" + url, timeout=30)
        assert response.status_code == 403
    assert fetched == []


def test_holds_a_file_finds_paths_at_any_depth(app):
    assert app.holds_a_file({"a": [1, {"b": {"path": "x"}}]})
    assert not app.holds_a_file({"data": ["path"], "fn_index": 0})
    assert not app.holds_a_file(None)


def test_large_requests_are_refused_before_they_reach_the_queue(app, page):
    url = page.local_url + "gradio_api/queue/join"
    body = {"data": ["a" * app.MAX_BODY_BYTES], "fn_index": 0, "session_hash": "x"}
    response = httpx.post(url, json=body, timeout=30)
    assert response.status_code == 413


def test_the_suggested_message_field_is_named_for_screen_readers(app, page):
    # Gradio puts the copy button inside the field's label, so the page names
    # the field itself when it loads.
    config = httpx.get(page.local_url + "config", timeout=30).json()
    (field,) = [c for c in config["components"] if c["props"].get("elem_id") == "suggested"]
    assert field["props"]["label"] == "Suggested message"
    assert app.LAUNCH["js"] == app.NAME_FIELDS
    assert '"#suggested textarea"' in app.NAME_FIELDS
    assert '"aria-label", "Suggested message"' in app.NAME_FIELDS


def test_show_hides_the_parts_of_a_result_that_are_empty(app):
    from mlinzi.demo import EMPTY

    _, reason, suggested, marked = app.show(*EMPTY)
    assert not reason["visible"] and not suggested["visible"] and not marked["visible"]
    blocked = ("<div/>", "Too long.", "", None)
    _, reason, suggested, marked = app.show(*blocked)
    assert reason["visible"] and not suggested["visible"] and not marked["visible"]
    found = {"text": "a", "entities": [{"entity": "EMAIL", "start": 0, "end": 1}]}
    _, reason, suggested, marked = app.show("<div/>", "Why.", "[EMAIL 1]", found)
    assert reason["visible"] and suggested["visible"] and marked["visible"]


def test_page_still_answers_through_the_queue(page):
    client = gradio_client.Client(page.local_url, verbose=False)
    heading, *_ = client.predict("Email joy@example.ac.ke today", api_name="/check")
    assert "verdict-redact" in heading


def test_message_over_the_character_limit_is_blocked_whole(app, page):
    # Over MAX_CHARS, but under the request limit even as escaped JSON.
    text = "😀" * (MAX_CHARS + 1)
    assert len(json.dumps(text, ensure_ascii=True)) < app.MAX_BODY_BYTES
    client = gradio_client.Client(page.local_url, verbose=False)
    heading, reason, suggested, marked = client.predict(text, api_name="/check")
    assert "verdict-block" in heading
    assert reason["value"] == REASONS["too_long"]
    assert suggested["value"] == "" and not suggested["visible"]
    assert marked["value"] is None and not marked["visible"]
