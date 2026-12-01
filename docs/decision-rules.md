# Decision rules

These rules turn the model and pattern outputs into one of three decisions. They are applied in order; the first rule that matches decides.

| Order | Condition | Decision |
|---|---|---|
| 1 | The text is longer than the models can read (256 tokens) | **Block**, with a note asking the user to check the text |
| 2 | The whole-text label is `EXAM_CONTENT` or `CONFIDENTIAL_INTERNAL` | **Block** |
| 3 | The risk score is at or above the threshold | **Block**, with a note asking the user to check the text |
| 4 | At least one word-level label or pattern match is found | **Redact** |
| 5 | Nothing sensitive is found | **Allow** |

## Risk score

The risk score applies to text that would otherwise be sent on (rules 4 and 5). It is the larger of two signals:

- **Document risk:** the whole-text model's probability that the text is exam content or a confidential document, `p(EXAM_CONTENT) + p(CONFIDENTIAL_INTERNAL)`.
- **Miss risk:** among the tokens that will not be fully redacted, the highest probability from the word-level model that a token is part of a sensitive detail, `1 - p(O)`. A token that is only partly redacted still counts. Special tokens and padding are ignored.

Both signals point at the errors that matter: an exam or confidential text sent on, or a detail left visible. Uncertainty about the exact edges or kind of a detail that is redacted anyway does not raise the score. The probabilities are used to rank texts by risk, not as calibrated chances; they have not been calibrated on separate data.

## Choosing the threshold

The threshold is chosen once, on the validation set, with the models in [model-choice.md](model-choice.md), before either test set is used. Each threshold in a fixed list (0.5, 0.3, 0.2, 0.1, 0.05, 0.02 and 0.01) is scored, together with no threshold, by counting:

- **Unsafe forwards:** texts that should be blocked but are not, and texts that should be redacted but are allowed.
- **Leaks:** labeled details left fully or partly visible in text that is sent on, even when the decision is right. Every place a labeled detail appears counts, including places where two labeled details overlap.
- **False blocks:** texts that should be allowed but are blocked.
- **Over-blocks:** texts that should be redacted but are blocked.
- **Over-redactions:** redactions that do not match a labeled detail.

The threshold is tuned only on the v1.0 validation file, at the dataset commit tagged v1.0; the tuning code cannot read any other file. The chosen threshold is the highest one in the list, which blocks the least, with no unsafe forwards, no leaks, and at most 5% of the texts that should be allowed blocked, compared on the counts themselves, not a rounded rate. If no threshold meets all three, none is chosen automatically: the counts for every threshold are reported, and the team chooses one and records the reason.

The validation set has about 43 texts that should be allowed. Even with no false blocks among them, the true rate on similar text could be several percent, and real text differs from the synthetic data. The threshold is therefore a development choice, recorded with its counts.

## Chosen threshold

The threshold is **0.5**, chosen by the team after tuning on the v1.0 validation set with the chosen models (`results/threshold-v1.0.json`).

No threshold met the rule, so none was chosen automatically. Every threshold in the list, and no threshold, gave the same counts on the 126 validation texts:

| Unsafe forwards | Leaks | False blocks | Over-blocks | Over-redactions |
|---|---|---|---|---|
| 1 | 0 | 0 of 43 | 0 | 0 |

- No validation text had a risk score of 0.01 or more, so no text was blocked as uncertain at any threshold. The models were very confident on this synthetic data, and the validation set could not show how often each threshold would block real text.
- Since every threshold was equally safe on validation, the team followed the stated preference for the threshold that blocks least.
- The one unsafe forward cannot be fixed by any threshold. The text, a reworded exam request, was labeled exam content: "Would you go through these questions for Wednesday's SPH 102 CAT, correct any errors and rearrange them into a better sequence?" The whole-text model gave it a 0.9995 probability of `NONE`. The three other examples from the same template, all in validation and so unseen in training, begin "Here are the questions for the … CAT" and were blocked. This suggests the model relies partly on such phrasing rather than the request's meaning. The text itself contains no exam questions, which makes its label borderline; labels were not changed after seeing the models' errors.
- The final evaluation reports results on exam content separately, to show whether this is a wider weakness. More varied exam wording in the training data is a possible improvement for a later version.

## Redaction

- Details found by the word-level model and by the patterns are combined, including pattern matches that overlap each other. Where details overlap, the redaction covers all of them, so no part of any is left visible, and the longest detail as found sets the kind. A detail whose edge cuts through a word is widened to cover that whole word; an edge next to punctuation or a space is left as it is.
- Each detected detail is replaced with a numbered placeholder by type, numbered in order of first appearance, for example `[STUDENT NAME 1]`, `[STUDENT ID 1]`, `[STUDENT NAME 2]`.
- The same value of the same kind always gets the same placeholder within one text, so the processed text still makes sense.
- The rest of the text is left unchanged.

## Reasons

The reason shown to the user is built from the categories found, for example:

- Redact: "The text contains student names and admission numbers that could identify individual students."
- Block: "The text contains questions from an examination that has not yet been sat."
- Allow: "No sensitive details found."
- Blocked for review (rules 1 and 3): the reason says the text needs checking, without claiming that a particular kind of detail was found.

## Why uncertain text is blocked

Allowing text that should have been blocked is the most serious error this tool can make. When the model is unsure, blocking is the safer choice. We also measure how often safe text is blocked, so this choice cannot hide a weak model.

## Uses that are not allowed

The prototype must never be used to monitor or report on what individual staff type into AI tools, and its decisions must not be presented as proof that a text is safe.
