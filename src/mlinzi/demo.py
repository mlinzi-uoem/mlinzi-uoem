"""What the demo page shows for one message.

Kept apart from the Gradio page in app/app.py so it can be tested without
Gradio or the models.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape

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

#: For each decision: what it means for the person about to share the message.
MEANINGS = {
    "Allow": "No sensitive details were found.",
    "Redact": (
        "Personal details were found and replaced. Check the suggested message before sharing it."
    ),
    "Block": "Do not share this message with an AI tool.",
}

#: Simple shapes beside the decision, so it is not shown by color alone: a tick,
#: a crossed-out eye (hidden details) and a no-entry sign.
_ICONS = {
    "Allow": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "Redact": (
        '<path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z"/>'
        '<circle cx="12" cy="12" r="2.5"/><path d="M4 4l16 16"/>'
    ),
    "Block": '<circle cx="12" cy="12" r="8"/><path d="M6.5 17.5l11-11"/>',
}

EMPTY_VERDICT = (
    '<div class="verdict verdict-empty" role="status">'
    '<p class="verdict-meaning">The result appears here.</p></div>'
)

EMPTY = (EMPTY_VERDICT, "", "", None)


def verdict_html(decision: str) -> str:
    """The decision as the page shows it: the word, a shape and its meaning."""
    icon = (
        '<svg class="verdict-icon" viewBox="0 0 24 24" aria-hidden="true" fill="none"'
        f' stroke="currentColor" stroke-width="2.4" stroke-linecap="round">{_ICONS[decision]}</svg>'
    )
    return (
        f'<div class="verdict verdict-{decision.lower()}" role="status">{icon}'
        f'<div><p class="verdict-word">{escape(decision)}</p>'
        f'<p class="verdict-meaning">{escape(MEANINGS[decision])}</p></div></div>'
    )


def present(text: str, result: Result) -> tuple[str, str, str, dict]:
    """The decision, the reason, the suggested message, and the original text
    with the details found marked, in the form gr.HighlightedText takes."""
    suggested = "" if result.decision == "Block" else result.text
    marked = {
        "text": text,
        "entities": [
            {"entity": PLACEHOLDER_NAMES[s.label], "start": s.start, "end": s.end}
            for s in result.spans
        ],
    }
    return verdict_html(result.decision), result.reason, suggested, marked


def check(text: str | None, detector: Callable[[str], ModelOutputs]):
    """What the page shows for ``text``. Blank input shows nothing. Text over
    MAX_CHARS is blocked as too long without running the models or sending
    the text back. Other text is checked exactly as given, so the marked
    details line up with what was typed."""
    if text is None or not text.strip():
        return EMPTY
    if len(text) > MAX_CHARS:
        verdict, reason, suggested, _ = present(
            text, decide(text, ModelOutputs(doc_probs={}, too_long=True), CHOSEN_THRESHOLD)
        )
        return verdict, reason, suggested, None
    return present(text, decide(text, detector(text), CHOSEN_THRESHOLD))
