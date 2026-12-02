"""Demo page for MLINZI-UoEm: paste a message, see Allow, Redact or Block.

Runs the chosen models with the reviewed rules in src/mlinzi/decide.py.
From the repository root, with the ``train`` and ``demo`` extras installed and
HF_TOKEN set::

    python app/app.py            # on this computer only
    python app/app.py --share    # also a temporary public link
    python app/app.py --host 0.0.0.0 --port 7860   # on a server
"""

from __future__ import annotations

import argparse
import os

import gradio as gr

from mlinzi.decide import CHOSEN_THRESHOLD, Detector, decide
from mlinzi.demo import EXAMPLES, present

ABOUT = """# MLINZI-UoEm

Checks a message before it is pasted into an AI tool such as ChatGPT. It decides
whether the message can be sent as it is (**Allow**), should have personal
details replaced first (**Redact**), or should not be sent (**Block**), and says
why. It reads English, Kiswahili and messages that mix the two.

This is a research prototype trained on synthetic data. Its decisions are not
proof that a message is safe. Please do not enter real personal information.
Messages are checked and not stored. It reads up to about one paragraph; longer
messages are blocked for review.
"""

FOOTER = """The rules behind each decision are in `docs/decision-rules.md`. The tool must
never be used to monitor or report on what individual people type into AI tools."""


def build(detector: Detector) -> gr.Blocks:
    def check(text: str):
        text = text.strip()
        if not text:
            return "", "", "", None
        return present(text, decide(text, detector(text), CHOSEN_THRESHOLD))

    with gr.Blocks(title="MLINZI-UoEm", analytics_enabled=False) as page:
        gr.Markdown(ABOUT)
        message = gr.Textbox(label="Message", lines=6, placeholder="Paste a message here")
        button = gr.Button("Check", variant="primary")
        heading = gr.Markdown()
        reason = gr.Textbox(label="Reason", interactive=False)
        to_send = gr.Textbox(label="Message to send", lines=6, interactive=False)
        marked = gr.HighlightedText(label="Details found", show_legend=True)
        outputs = [heading, reason, to_send, marked]
        gr.on(
            [button.click, message.submit], check, inputs=message, outputs=outputs, api_name="check"
        )
        gr.Examples(EXAMPLES, inputs=message)
        gr.Markdown(FOOTER)
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also create a temporary public link")
    args = parser.parse_args()
    detector = Detector(token=os.environ.get("HF_TOKEN"))
    build(detector).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
