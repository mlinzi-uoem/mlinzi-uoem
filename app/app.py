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

from mlinzi.decide import PLACEHOLDER_NAMES, Detector
from mlinzi.demo import EMPTY_VERDICT, EXAMPLES, check

MASTHEAD = """
<header class="masthead">
  <h1>MLINZI-UoEm</h1>
  <p class="tagline">Detects sensitive university information in a message before it
  reaches an AI tool such as ChatGPT. It reads English, Kiswahili and messages that mix
  the two.</p>
  <p class="caution">Research prototype trained on synthetic data. It can miss sensitive
  details, so please do not enter real personal information.</p>
</header>
"""

ABOUT = """
- **Allow** means no sensitive details were found. **Redact** means personal details
  were found and replaced; check the suggested message before sharing it. **Block**
  means the message should not be shared, for example because it contains exam content.
- Decisions are not proof that a message is safe. The rules behind them are in
  `docs/decision-rules.md` in the project repository.
- The models read up to 256 tokens (small pieces of words, so fewer than 256 words).
  Longer messages are blocked.
- This page does not save messages.
- The tool must never be used to monitor or report on what individual people type into
  AI tools.
"""

THEME = gr.themes.Base(
    font=[gr.themes.LocalFont("Lexend"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.LocalFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#F1F4F2",
    body_background_fill_dark="#111815",
    body_text_color="#1B2620",
    body_text_color_dark="#E3EAE6",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#18221E",
    block_border_color="#D5DDD8",
    block_border_color_dark="#2C3A34",
    block_shadow="none",
    block_shadow_dark="none",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#111815",
    input_placeholder_color="#5E6C65",
    input_placeholder_color_dark="#97A79F",
    button_primary_background_fill="#0E5A4F",
    button_primary_background_fill_hover="#0A463D",
    button_primary_background_fill_dark="#3FA08F",
    button_primary_background_fill_hover_dark="#58B5A4",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#0B1411",
    color_accent="#0E5A4F",
    loader_color="#0E5A4F",
)

CSS = """
:root {
  --allow: #1D6B43; --allow-tint: #E3F0E7;
  --redact: #8A5000; --redact-tint: #FAEEDB;
  --block: #A3241A; --block-tint: #F7E2DF;
  --quiet: #5C6B63;
}
.dark {
  --allow: #6CC795; --allow-tint: #15291F;
  --redact: #E7AC54; --redact-tint: #2E2410;
  --block: #F2897D; --block-tint: #341A17;
  --quiet: #9DAEA5;
}
.gradio-container { max-width: 1160px !important; margin: 0 auto !important; }
.masthead { padding: 2.5rem 0 1.25rem; max-width: 46rem; }
.masthead h1 {
  margin: 0; font-size: clamp(2.25rem, 5vw, 3.5rem); font-weight: 600;
  letter-spacing: -0.03em; line-height: 1;
}
.masthead .tagline { margin: 0.9rem 0 0; font-size: 1.2rem; line-height: 1.5; }
.masthead .caution { margin: 0.6rem 0 0; font-size: 0.95rem; color: var(--quiet); }
.flush .html-container { padding: 0 !important; }
.hint { margin: 0; font-size: 0.9rem; color: var(--quiet); }
.verdict {
  --tone: var(--quiet); --tint: transparent;
  display: flex; gap: 1rem; align-items: center;
  padding: 1.25rem 1.5rem; border-left: 0.5rem solid var(--tone);
  background: var(--tint); border-radius: 4px; color: var(--body-text-color);
}
.verdict-allow { --tone: var(--allow); --tint: var(--allow-tint); }
.verdict-redact { --tone: var(--redact); --tint: var(--redact-tint); }
.verdict-block { --tone: var(--block); --tint: var(--block-tint); }
.verdict-empty { border: 1px dashed var(--block-border-color); }
.verdict-icon { flex: none; width: 2.75rem; height: 2.75rem; }
/* Gradio colors every element inside HTML blocks with the body text color. */
.verdict .verdict-icon, .verdict .verdict-icon *, .verdict .verdict-word {
  color: var(--tone) !important;
}
.verdict-word {
  margin: 0; font-size: clamp(2rem, 4vw, 2.75rem); font-weight: 600;
  line-height: 1; letter-spacing: -0.02em; color: var(--tone);
}
.verdict-meaning { margin: 0.4rem 0 0; font-size: 1.05rem; line-height: 1.45; }
.verdict-empty .verdict-meaning { margin: 0; color: var(--quiet); }
#workspace { gap: 2rem; align-items: flex-start; }
footer, footer * { opacity: 1 !important; color: var(--quiet) !important; }
/* Details found: solid colors with enough contrast in both modes. */
.token.highlighted { background: #F3D7A6 !important; }
.token.highlighted, .token.highlighted * { color: #1B2620 !important; }
/* One selector per rule: Gradio rewrites a leading .dark only once per rule. */
.dark .token.highlighted { background: #5C4210 !important; color: #FBF0DD !important; }
.dark .token.highlighted .text { color: #FBF0DD !important; }
"""

#: Gradio puts the copy button inside the field's <label>, so the label names
#: the button and the field itself has no name for screen readers. Name it.
NAME_FIELDS = """() => {
  const name = () => {
    const field = document.querySelector("#suggested textarea");
    if (field && !field.hasAttribute("aria-label")) {
      field.setAttribute("aria-label", "Suggested message");
    }
  };
  new MutationObserver(name).observe(document.body, {childList: true, subtree: true});
  name();
}"""

#: On a narrow screen the result is below the message box; bring it into view.
SHOW_RESULT = """() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.querySelector(".verdict")
    ?.scrollIntoView({block: "nearest", behavior: reduce ? "auto" : "smooth"});
}"""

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
    "theme": THEME,
    "css": CSS,
    "js": NAME_FIELDS,
    # Only the "Built with Gradio" link; the page is not meant to be used as an API.
    "footer_links": ["gradio"],
    "app_kwargs": {"middleware": [Middleware(RequestLimits)]},
}


def show(verdict, reason, suggested, marked):
    """Show only the parts of the result that have something in them."""
    found = marked is not None and bool(marked["entities"])
    return (
        verdict,
        gr.update(value=reason, visible=bool(reason)),
        gr.update(value=suggested, visible=bool(suggested)),
        gr.update(value=marked, visible=found),
    )


def build(detector) -> gr.Blocks:
    with gr.Blocks(
        title="MLINZI-UoEm: check a message before an AI tool", analytics_enabled=False
    ) as page:
        gr.HTML(MASTHEAD, elem_classes="flush")
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=5, min_width=320):
                message = gr.Textbox(
                    label="Your message",
                    lines=9,
                    placeholder="Paste a message in English, Kiswahili or both",
                    # No max_length: the browser would silently cut a long paste, and
                    # the cut text could pass. check() blocks the whole message instead.
                )
                button = gr.Button("Check message", variant="primary", size="lg")
                gr.HTML(
                    '<p class="hint">Or press Shift+Enter in the message box.</p>',
                    elem_classes="flush",
                )
                gr.Examples(EXAMPLES, inputs=message, label="Try an example")
            with gr.Column(scale=6, min_width=320):
                verdict = gr.HTML(EMPTY_VERDICT, elem_classes="flush")
                reason = gr.Textbox(label="Why", interactive=False, visible=False)
                suggested = gr.Textbox(
                    label="Suggested message",
                    lines=4,
                    interactive=False,
                    buttons=["copy"],
                    visible=False,
                    elem_id="suggested",
                )
                marked = gr.HighlightedText(
                    label="Details found",
                    visible=False,
                    color_map=dict.fromkeys(PLACEHOLDER_NAMES.values(), "#E7AC54"),
                )
        with gr.Accordion("About this prototype", open=False):
            gr.Markdown(ABOUT)
        gr.on(
            [button.click, message.submit],
            lambda text: show(*check(text, detector)),
            inputs=message,
            outputs=[verdict, reason, suggested, marked],
            api_name="check",
        ).then(None, js=SHOW_RESULT)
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
