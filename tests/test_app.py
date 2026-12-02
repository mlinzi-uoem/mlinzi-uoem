"""The demo page's settings for a public server, checked on a running page."""

import importlib.util
from pathlib import Path

import pytest

from tests.test_decide import outputs

gr = pytest.importorskip("gradio")
httpx = pytest.importorskip("httpx")
gradio_client = pytest.importorskip("gradio_client")


@pytest.fixture(scope="module")
def page():
    spec = importlib.util.spec_from_file_location("demo_app", Path("app/app.py"))
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    page = app.build(outputs)
    page.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True, **app.LAUNCH)
    yield page
    page.close()


def test_messages_are_not_kept_in_the_browser_run_history(page):
    config = httpx.get(page.local_url + "config", timeout=30).json()
    assert config["run_history"] is False


def test_requests_cannot_skip_the_queue(page):
    url = page.local_url + "gradio_api/run/check"
    response = httpx.post(url, json={"data": ["hello"]}, timeout=30)
    assert response.status_code != 200


def test_queue_is_bounded_and_runs_one_message_at_a_time(page):
    assert page._queue.max_size == 20
    assert page._queue.default_concurrency_limit == 1
    assert all(fn.concurrency_limit in ("default", 1) for fn in page.fns.values())


def test_uploads_are_refused(page):
    url = page.local_url + "gradio_api/upload"
    response = httpx.post(url, files={"files": ("x.txt", b"abc")}, timeout=30)
    assert response.status_code == 413


def test_page_still_answers_through_the_queue(page):
    client = gradio_client.Client(page.local_url, verbose=False)
    heading, *_ = client.predict("Email joy@example.ac.ke today", api_name="/check")
    assert heading.startswith("### Redact")
