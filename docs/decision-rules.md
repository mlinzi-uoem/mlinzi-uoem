# Decision rules

**Status: draft for team agreement.**

These rules turn the model and pattern outputs into one of three decisions. They are applied in order; the first rule that matches decides.

| Order | Condition | Decision |
|---|---|---|
| 1 | The model's confidence is below the threshold tuned on the validation set | **Block**, with a note asking the user to check the text |
| 2 | The whole-text label is `EXAM_CONTENT` or `CONFIDENTIAL_INTERNAL` | **Block** |
| 3 | At least one word-level label or pattern match is found | **Redact** |
| 4 | Nothing sensitive is found | **Allow** |

## Redaction

- Each detected detail is replaced with a numbered placeholder by type, for example `[STUDENT NAME 1]`, `[STUDENT ID 1]`, `[STUDENT NAME 2]`.
- The same value always gets the same placeholder within one text, so the processed text still makes sense.
- The rest of the text is left unchanged.

## Reasons

The reason shown to the user is built from the categories found, for example:

- Redact: "The text contains student names and admission numbers that could identify individual students."
- Block: "The text contains questions from an examination that has not yet been sat."
- Allow: "No sensitive details found."

## Why uncertain text is blocked

Allowing text that should have been blocked is the most serious error this tool can make. When the model is unsure, blocking is the safer choice. Over-blocking is tracked as a separate metric so this choice does not hide poor performance.

## Not allowed uses

The prototype must never be used to monitor or report on what individual staff type into AI tools, and its decisions must not be presented as proof that a text is safe.
