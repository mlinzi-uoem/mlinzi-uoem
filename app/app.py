"""Demo page for MLINZI-UoEm: paste a message, see Allow, Redact or Block.

Runs the chosen models with the reviewed rules in src/mlinzi/decide.py.
From the repository root, with the ``train`` and ``demo`` extras installed and
access to the models::

    python app/app.py            # on this computer only
    python app/app.py --share    # also a temporary public link
    python app/app.py --host 0.0.0.0 --port 7860   # on a server
"""

from __future__ import annotations

import argparse
import json
import os

import gradio as gr
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse

from mlinzi.decide import Detector
from mlinzi.demo import EXAMPLES, check

ABOUT = """# MLINZI-UoEm

Checks a message before it is pasted into an AI tool such as ChatGPT. It suggests
whether the message can be shared (**Allow**), should have personal details
replaced first (**Redact**), or should not be shared (**Block**), and says why.
It reads English, Kiswahili and messages that mix the two.

This is a research prototype trained on synthetic data. It can miss sensitive
details, so its decisions are not proof that a message is safe. Please do not
enter real personal information. This page does not save messages. It reads up
to 256 tokens (small pieces of words, so fewer than 256 words); longer messages
are blocked.
"""

FOOTER = """The rules behind each decision are in `docs/decision-rules.md`. The tool must
never be used to monitor or report on what individual people type into AI tools."""

#: Requests larger than this are refused before Gradio reads them. A message
#: just over MAX_CHARS still fits, even as escaped JSON (up to 12 bytes per
#: character), so the page blocks it as too long; this limit only bounds what
#: can wait in the queue.
MAX_BODY_BYTES = 64 * 1024


def holds_a_file(value) -> bool:
    """Whether parsed JSON holds an object with a "path" key anywhere. That is
    how Gradio recognizes a file in event data, and it fetches such files,
    even from a URL, before the textbox sees the input."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "path" in item:
                return True
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


class RequestLimits:
    """Keeps a text-only page from taking in or fetching files, and bounds
    request size. Pure ASGI middleware, as the Starlette docs recommend.

    - Refuses requests with more than one Content-Type header, since the
      check below and Starlette could read different ones.
    - Refuses uploads on any route: the upload route itself and any
      multipart request, before its body is read.
    - Refuses request bodies over MAX_BODY_BYTES.
    - Refuses JSON bodies that hold a file object.
    - Refuses requests that ask the file route to fetch a URL.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def refuse(status: int, text: str):
            await PlainTextResponse(text, status)(scope, receive, send)

        path = scope["path"]
        if "/file=" in path and path.split("/file=", 1)[1].lower().startswith(
            ("http://", "https://")
        ):
            return await refuse(403, "Fetching URLs is turned off.")
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        content_types = [value for name, value in scope["headers"] if name == b"content-type"]
        if len(content_types) > 1:
            return await refuse(400, "More than one Content-Type header.")
        content_type = content_types[0].lower().lstrip() if content_types else b""
        if path.rstrip("/").endswith("/gradio_api/upload") or content_type.startswith(
            b"multipart/"
        ):
            return await refuse(403, "Uploads are turned off.")
        messages, size = [], 0
        while True:
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_BODY_BYTES:
                return await refuse(413, "Request too large.")
            messages.append(message)
            if message["type"] != "http.request" or not message.get("more_body", False):
                break
        try:
            body = json.loads(b"".join(m.get("body", b"") for m in messages))
        except ValueError, RecursionError:
            body = None
        if holds_a_file(body):
            return await refuse(422, "Files are turned off.")
        replay = iter(messages)

        async def replay_receive():
            return next(replay, None) or await receive()

        await self.app(scope, replay_receive, send)


#: Settings for a page open to the public.
QUEUE = {
    # Every request waits in the queue; the REST routes that skip it are closed.
    "api_open": False,
    # Turn people away when this many are already waiting.
    "max_size": 20,
    # One message at a time, so the small server is not overloaded.
    "default_concurrency_limit": 1,
}
LAUNCH = {
    # Gradio would otherwise keep each message in the browser's run history.
    "run_history": False,
    "app_kwargs": {"middleware": [Middleware(RequestLimits)]},
}


def build(detector) -> gr.Blocks:
    with gr.Blocks(title="MLINZI-UoEm", analytics_enabled=False) as page:
        gr.Markdown(ABOUT)
        message = gr.Textbox(
            label="Message",
            lines=6,
            placeholder="Paste a message here, then press Check or Shift+Enter",
            # No max_length: the browser would silently cut a long paste, and
            # the cut text could pass. check() blocks the whole message instead.
        )
        button = gr.Button("Check", variant="primary")
        heading = gr.Markdown()
        reason = gr.Textbox(label="Reason", interactive=False)
        suggested = gr.Textbox(label="Suggested message", lines=6, interactive=False)
        marked = gr.HighlightedText(label="Details found", show_legend=True)
        gr.on(
            [button.click, message.submit],
            lambda text: check(text, detector),
            inputs=message,
            outputs=[heading, reason, suggested, marked],
            api_name="check",
        )
        gr.Examples(EXAMPLES, inputs=message)
        gr.Markdown(FOOTER)
    return page.queue(**QUEUE)


def launch(page: gr.Blocks, **options):
    """Start the page with the public settings. Used by main() and the tests."""
    return page.launch(**options, **LAUNCH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also create a temporary public link")
    args = parser.parse_args()
    detector = Detector(token=os.environ.get("HF_TOKEN"))
    launch(build(detector), server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
