"""What the demo page shows for one message.

Kept apart from the Gradio page in app/app.py so it can be tested without
Gradio or the models.
"""

from __future__ import annotations

from collections.abc import Callable

from mlinzi.decide import CHOSEN_THRESHOLD, PLACEHOLDER_NAMES, ModelOutputs, Result, decide

#: Longer messages are blocked as too long without running the models. The
#: models read at most 256 tokens, and real text that long has far more tokens.
MAX_CHARS = 5000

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
    "Allow": "Allow: no sensitive details were found.",
    "Redact": "Redact: check the suggested replacements before sharing.",
    "Block": "Block: do not share this message with an AI tool.",
}

EMPTY = ("", "", "", None)


def present(text: str, result: Result) -> tuple[str, str, str, dict]:
    """The decision heading, the reason, the suggested message, and the
    original text with the details found marked, in the form
    gr.HighlightedText takes."""
    heading = f"### {HEADINGS[result.decision]}"
    suggested = "" if result.decision == "Block" else result.text
    marked = {
        "text": text,
        "entities": [
            {"entity": PLACEHOLDER_NAMES[s.label], "start": s.start, "end": s.end}
            for s in result.spans
        ],
    }
    return heading, result.reason, suggested, marked


def check(text: str | None, detector: Callable[[str], ModelOutputs]):
    """What the page shows for ``text``. Blank input shows nothing. Text over
    MAX_CHARS is blocked as too long without running the models or sending
    the text back. Other text is checked exactly as given, so the marked
    details line up with what was typed."""
    if text is None or not text.strip():
        return EMPTY
    if len(text) > MAX_CHARS:
        heading, reason, suggested, _ = present(
            text, decide(text, ModelOutputs(doc_probs={}, too_long=True), CHOSEN_THRESHOLD)
        )
        return heading, reason, suggested, None
    return present(text, decide(text, detector(text), CHOSEN_THRESHOLD))
