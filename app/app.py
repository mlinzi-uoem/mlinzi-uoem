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
import os

import gradio as gr

from mlinzi.decide import Detector
from mlinzi.demo import EXAMPLES, MAX_CHARS, check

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
    # The page takes no files; refuse anything sent to the upload route.
    "max_file_size": 1,
}


def build(detector) -> gr.Blocks:
    with gr.Blocks(title="MLINZI-UoEm", analytics_enabled=False) as page:
        gr.Markdown(ABOUT)
        message = gr.Textbox(
            label="Message",
            lines=6,
            max_length=MAX_CHARS,
            placeholder="Paste a message here, then press Check or Shift+Enter",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also create a temporary public link")
    args = parser.parse_args()
    detector = Detector(token=os.environ.get("HF_TOKEN"))
    build(detector).launch(server_name=args.host, server_port=args.port, share=args.share, **LAUNCH)


if __name__ == "__main__":
    main()
