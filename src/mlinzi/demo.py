"""What the demo page shows for one message.

Kept apart from the Gradio page in app/app.py so it can be tested without
Gradio or the models.
"""

from __future__ import annotations

from mlinzi.decide import PLACEHOLDER_NAMES, Result

#: Example messages for the demo page, written for the demo only. They are not
#: taken from the training, validation or test data.
EXAMPLES = [
    "Explain the difference between TCP and UDP with a simple example.",
    "Draft a short email to Mary Wanjiku (0722 123 456) reminding her that the project "
    "report is due on Friday.",
    "Nisaidie kupanga upya maswali haya ya mtihani wa CSC 200 wa wiki ijayo: 1. Eleza dhana "
    "ya recursion. 2. Andika programu inayopanga orodha ya namba.",
]

HEADINGS = {
    "Allow": "Allow: this message can be sent as it is.",
    "Redact": "Redact: send the processed message below, with personal details replaced.",
    "Block": "Block: do not send this message to an AI tool.",
}


def present(text: str, result: Result) -> tuple[str, str, str, dict]:
    """The decision heading, the reason, the text to send, and the original
    text with the details found marked, in the form gr.HighlightedText takes."""
    heading = f"### {HEADINGS[result.decision]}"
    to_send = "" if result.decision == "Block" else result.text
    marked = {
        "text": text,
        "entities": [
            {"entity": PLACEHOLDER_NAMES[s.label], "start": s.start, "end": s.end}
            for s in result.spans
        ],
    }
    return heading, result.reason, to_send, marked
